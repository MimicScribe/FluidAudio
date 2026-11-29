import Foundation

/// On-disk model-cache knowledge for the download stack (#765 Wave 4):
/// existence/completeness checks, corrupt-cache purging, robust directory
/// creation, and the cache-clearing operations behind the ModelHub
/// public API.
enum ModelCache {

    /// Historical log category retained deliberately across the 0.16 rename so
    /// existing `category == "DownloadUtils"` predicates keep capturing the
    /// whole download trail; renaming it is a separate, opt-in decision.
    private static let logger = AppLogger(category: "DownloadUtils")

    /// Robustly create a directory, removing any conflicting files in the path.
    ///
    /// This handles cases where a file exists where a directory should be, which can happen
    /// during corrupted cache recovery when partial deletion leaves files in place of directories.
    ///
    /// - Parameter url: The directory path to create
    /// - Throws: Errors from FileManager if directory creation fails after cleanup
    static func createDirectoryRobustly(at url: URL) throws {
        let fm = FileManager.default

        // Hot path: the directory usually already exists (one stat instead of
        // one per ancestor component on every per-file call).
        var isDirectory: ObjCBool = false
        if fm.fileExists(atPath: url.path, isDirectory: &isDirectory), isDirectory.boolValue {
            return
        }

        var pathComponents = url.pathComponents

        // Remove leading "/" if present
        if pathComponents.first == "/" {
            pathComponents.removeFirst()
        }

        // Build path incrementally, checking each component
        var currentPath = "/"
        for component in pathComponents {
            currentPath = (currentPath as NSString).appendingPathComponent(component)
            let componentURL = URL(fileURLWithPath: currentPath)

            var isDirectory: ObjCBool = false
            if fm.fileExists(atPath: currentPath, isDirectory: &isDirectory) {
                if !isDirectory.boolValue {
                    // A file exists where a directory should be - remove it
                    logger.warning("Removing file blocking directory creation: \(currentPath)")
                    try fm.removeItem(at: componentURL)
                    try fm.createDirectory(at: componentURL, withIntermediateDirectories: false)
                }
                // If it's already a directory, continue
            } else {
                // Path doesn't exist, create remaining path with intermediate directories
                try fm.createDirectory(at: url, withIntermediateDirectories: true)
                return
            }
        }
    }

    /// `true` when every model in `models` exists under `repoPath`.
    static func allModelsExist(at repoPath: URL, models: Set<String>) -> Bool {
        missingModels(at: repoPath, models: models).isEmpty
    }

    /// The subset of `models` missing under `repoPath`, sorted for stable
    /// error reporting.
    static func missingModels(at repoPath: URL, models: Set<String>) -> [String] {
        models.filter { model in
            !FileManager.default.fileExists(atPath: repoPath.appendingPathComponent(model).path)
        }.sorted()
    }

    /// Throw `modelNotFound` for the (deterministically first, sorted)
    /// required model absent under `repoPath` — the post-download verify pass.
    static func verifyModelsPresent(at repoPath: URL, models: Set<String>) throws {
        if let missing = missingModels(at: repoPath, models: models).first {
            throw DownloadError.modelNotFound(path: missing)
        }
    }

    /// Validate the on-disk shape of a compiled CoreML model before loading:
    /// it must be a directory containing a non-empty `coremldata.bin` and no
    /// stale unowned `*.partial` download staging files.
    ///
    /// Staging files owned by an in-flight download (`activePartialURLs`) or
    /// modified more recently than `minPartialAgeSeconds` (default 600s,
    /// matching `sweepPartialDownloads`) are tolerated so concurrent downloads
    /// or freshly preserved orphan `.partial` files do not fail layout
    /// validation and trigger a destructive cache purge + full re-download.
    static func validateCompiledModelLayout(
        at modelPath: URL,
        name: String,
        minPartialAgeSeconds: TimeInterval = defaultOrphanPartialMinAge,
        now: Date = Date(),
        activePartialURLs: Set<URL>? = nil
    ) throws {
        guard FileManager.default.fileExists(atPath: modelPath.path) else {
            throw CocoaError(
                .fileNoSuchFile,
                userInfo: [
                    NSFilePathErrorKey: modelPath.path,
                    NSLocalizedDescriptionKey: "Model file not found: \(name)",
                ])
        }

        var isDirectory: ObjCBool = false
        guard
            FileManager.default.fileExists(atPath: modelPath.path, isDirectory: &isDirectory),
            isDirectory.boolValue
        else {
            throw CocoaError(
                .fileReadCorruptFile,
                userInfo: [
                    NSFilePathErrorKey: modelPath.path,
                    NSLocalizedDescriptionKey: "Model path is not a directory: \(name)",
                ])
        }

        let coremlDataPath = modelPath.appendingPathComponent("coremldata.bin")
        guard FileManager.default.fileExists(atPath: coremlDataPath.path) else {
            logger.error("Missing coremldata.bin in \(name)")
            throw CocoaError(
                .fileReadCorruptFile,
                userInfo: [
                    NSFilePathErrorKey: coremlDataPath.path,
                    NSLocalizedDescriptionKey: "Missing coremldata.bin in model: \(name)",
                ])
        }

        let coremlDataSize =
            ((try? FileManager.default.attributesOfItem(atPath: coremlDataPath.path))?[.size]
            as? NSNumber)?.int64Value ?? 0
        guard coremlDataSize > 0 else {
            logger.error("Empty coremldata.bin in \(name)")
            throw CocoaError(
                .fileReadCorruptFile,
                userInfo: [
                    NSFilePathErrorKey: coremlDataPath.path,
                    NSLocalizedDescriptionKey: "Empty coremldata.bin in model: \(name)",
                ])
        }

        if containsStalePartialDownload(
            at: modelPath,
            minAgeSeconds: minPartialAgeSeconds,
            now: now,
            activePartialURLs: activePartialURLs
        ) {
            logger.error("Incomplete download (.partial file present) in \(name)")
            throw CocoaError(
                .fileReadCorruptFile,
                userInfo: [
                    NSFilePathErrorKey: modelPath.path,
                    NSLocalizedDescriptionKey:
                        "Incomplete download (.partial file present) in model: \(name)",
                ])
        }
    }

    /// The subset of `requiredFiles` that is missing or not load-ready under
    /// `repoPath`, sorted for stable error reporting. Compiled bundles
    /// (`.mlmodelc`) must pass `validateCompiledModelLayout` (which checks
    /// directory shape, non-empty `coremldata.bin`, and absence of stale
    /// unowned `*.partial` download staging files); non-`.mlmodelc`
    /// directories and plain files tolerate active (`activePartialURLs`) or
    /// fresh (`< minPartialAgeSeconds`) `.partial` files using the same rules
    /// as `validateCompiledModelLayout` and `sweepPartialDownloads`.
    static func incompleteFiles(
        at repoPath: URL,
        requiredFiles: Set<String>,
        minPartialAgeSeconds: TimeInterval = defaultOrphanPartialMinAge,
        now: Date = Date(),
        activePartialURLs: Set<URL>? = nil
    ) -> [String] {
        let fm = FileManager.default
        let activeSet: Set<URL> =
            if let activePartialURLs {
                Set(activePartialURLs.map(\.standardizedFileURL))
            } else {
                FileDownloader.activePartialDownloadURLs()
            }
        return requiredFiles.filter { file in
            let path = repoPath.appendingPathComponent(file)
            if file.hasSuffix(".mlmodelc") {
                return
                    (try? validateCompiledModelLayout(
                        at: path,
                        name: file,
                        minPartialAgeSeconds: minPartialAgeSeconds,
                        now: now,
                        activePartialURLs: activeSet
                    )) == nil
            }
            var isDirectory: ObjCBool = false
            guard fm.fileExists(atPath: path.path, isDirectory: &isDirectory) else {
                return true
            }
            if isDirectory.boolValue {
                return containsStalePartialDownload(
                    at: path,
                    minAgeSeconds: minPartialAgeSeconds,
                    now: now,
                    activePartialURLs: activeSet
                )
            }
            let partial = path.appendingPathExtension("partial")
            guard fm.fileExists(atPath: partial.path) else {
                return false
            }
            return isStagingFileEligibleForSweep(
                partial,
                activeSet: activeSet,
                minAgeSeconds: minPartialAgeSeconds,
                now: now
            )
        }.sorted()
    }

    /// `true` when every file in `requiredFiles` is present and load-ready
    /// under `repoPath` — see `incompleteFiles(at:requiredFiles:minPartialAgeSeconds:now:activePartialURLs:)`.
    static func isCacheComplete(
        at repoPath: URL,
        requiredFiles: Set<String>,
        minPartialAgeSeconds: TimeInterval = defaultOrphanPartialMinAge,
        now: Date = Date(),
        activePartialURLs: Set<URL>? = nil
    ) -> Bool {
        incompleteFiles(
            at: repoPath,
            requiredFiles: requiredFiles,
            minPartialAgeSeconds: minPartialAgeSeconds,
            now: now,
            activePartialURLs: activePartialURLs
        ).isEmpty
    }

    /// `true` when any `*.partial` staging file from an interrupted
    /// `FileDownloader` fetch remains under `url`.
    static func containsPartialDownload(at url: URL) -> Bool {
        guard
            let enumerator = FileManager.default.enumerator(
                at: url, includingPropertiesForKeys: nil)
        else { return false }
        for case let item as URL in enumerator where item.pathExtension == "partial" {
            return true
        }
        return false
    }

    /// `true` when any stale, unowned `*.partial` staging file (matching the
    /// age and active-owner rules of `sweepPartialDownloads`) remains under `url`.
    static func containsStalePartialDownload(
        at url: URL,
        minAgeSeconds: TimeInterval = defaultOrphanPartialMinAge,
        now: Date = Date(),
        activePartialURLs: Set<URL>? = nil
    ) -> Bool {
        guard
            let enumerator = FileManager.default.enumerator(
                at: url, includingPropertiesForKeys: nil)
        else { return false }
        let activeSet: Set<URL> =
            if let activePartialURLs {
                Set(activePartialURLs.map(\.standardizedFileURL))
            } else {
                FileDownloader.activePartialDownloadURLs()
            }
        for case let item as URL in enumerator where item.pathExtension == "partial" {
            if isStagingFileEligibleForSweep(
                item, activeSet: activeSet, minAgeSeconds: minAgeSeconds, now: now)
            {
                return true
            }
        }
        return false
    }

    /// `true` when any required file or bundle under `repoPath` has an
    /// in-progress `*.partial` staging file. Unrelated optional bundles or
    /// sibling variants outside `requiredFiles` are ignored so their partial
    /// files cannot block recovery of a corrupted required bundle.
    static func containsPartialDownload(at repoPath: URL, requiredFiles: Set<String>) -> Bool {
        let fm = FileManager.default
        for file in requiredFiles {
            let path = repoPath.appendingPathComponent(file)
            var isDirectory: ObjCBool = false
            if fm.fileExists(atPath: path.path, isDirectory: &isDirectory), isDirectory.boolValue {
                if containsPartialDownload(at: path) {
                    return true
                }
            } else {
                let partialPath = path.appendingPathExtension("partial").path
                if fm.fileExists(atPath: partialPath) {
                    return true
                }
            }
        }
        return false
    }

    /// Default minimum modification age (seconds) before an orphan staging file
    /// is eligible for deletion. Protects concurrent processes actively writing
    /// `.partial` / `.etag` files in a shared model cache.
    static let defaultOrphanPartialMinAge: TimeInterval = 600

    /// Remove any stale orphan `*.partial` and `*.etag` download staging files under
    /// `url` (for a directory bundle) or alongside `url` (for a plain file),
    /// e.g. leftovers from files renamed or removed upstream after a successful
    /// download pass.
    ///
    /// Files owned by an in-flight download (`activePartialURLs`) or modified more
    /// recently than `minAgeSeconds` (default 600s / 10 min) are preserved so
    /// concurrent processes or in-flight tasks never lose active staging files.
    static func sweepPartialDownloads(
        at url: URL,
        minAgeSeconds: TimeInterval = defaultOrphanPartialMinAge,
        now: Date = Date(),
        activePartialURLs: Set<URL>? = nil,
        shouldSkipPath: ((URL) -> Bool)? = nil
    ) {
        let fm = FileManager.default
        var isDirectory: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDirectory) else { return }

        let activeSet: Set<URL> =
            if let activePartialURLs {
                Set(activePartialURLs.map(\.standardizedFileURL))
            } else {
                FileDownloader.activePartialDownloadURLs()
            }

        if !isDirectory.boolValue {
            let partial = url.appendingPathExtension("partial")
            let validator = FileDownloader.resumeValidatorURL(for: partial)
            let removePartial =
                fm.fileExists(atPath: partial.path)
                && shouldSkipPath?(partial) != true
                && isStagingFileEligibleForSweep(
                    partial, activeSet: activeSet, minAgeSeconds: minAgeSeconds, now: now)
            let removeValidator =
                fm.fileExists(atPath: validator.path)
                && shouldSkipPath?(validator) != true
                && isStagingFileEligibleForSweep(
                    validator, activeSet: activeSet, minAgeSeconds: minAgeSeconds, now: now)
            if removePartial {
                logger.warning("Removing orphan staging file: \(partial.path)")
                try? fm.removeItem(at: partial)
            }
            if removeValidator {
                logger.warning("Removing orphan staging file: \(validator.path)")
                try? fm.removeItem(at: validator)
            }
            return
        }

        guard let enumerator = fm.enumerator(at: url, includingPropertiesForKeys: nil) else {
            return
        }
        var candidates: [URL] = []
        for case let item as URL in enumerator {
            if shouldSkipPath?(item) == true {
                var itemIsDir: ObjCBool = false
                if fm.fileExists(atPath: item.path, isDirectory: &itemIsDir), itemIsDir.boolValue {
                    enumerator.skipDescendants()
                }
                continue
            }
            if item.pathExtension == "partial" || item.pathExtension == "etag" {
                candidates.append(item)
            }
        }
        // Evaluate eligibility before deleting any item so `.etag` checks still see
        // an active or fresh sibling `.partial` file.
        let stale = candidates.filter {
            isStagingFileEligibleForSweep(
                $0, activeSet: activeSet, minAgeSeconds: minAgeSeconds, now: now)
        }
        for item in stale {
            logger.warning("Removing orphan staging file: \(item.path)")
            try? fm.removeItem(at: item)
        }
    }

    private static func isStagingFileEligibleForSweep(
        _ item: URL,
        activeSet: Set<URL>,
        minAgeSeconds: TimeInterval,
        now: Date
    ) -> Bool {
        let standardized = item.standardizedFileURL
        if activeSet.contains(standardized) {
            return false
        }
        if item.pathExtension == "etag" {
            let pairedPartial = item.deletingPathExtension().standardizedFileURL
            if activeSet.contains(pairedPartial) {
                return false
            }
            if minAgeSeconds > 0,
                FileManager.default.fileExists(atPath: pairedPartial.path),
                !isOlderThanThreshold(pairedPartial, minAgeSeconds: minAgeSeconds, now: now)
            {
                return false
            }
        }
        if minAgeSeconds > 0, !isOlderThanThreshold(item, minAgeSeconds: minAgeSeconds, now: now) {
            return false
        }
        return true
    }

    private static func isOlderThanThreshold(
        _ url: URL,
        minAgeSeconds: TimeInterval,
        now: Date
    ) -> Bool {
        guard
            let attributes = try? FileManager.default.attributesOfItem(atPath: url.path),
            let modified = attributes[.modificationDate] as? Date
        else {
            return false
        }
        return now.timeIntervalSince(modified) >= minAgeSeconds
    }

    /// Files whose on-disk size is smaller than (or missing versus) the
    /// published remote size, as `"path (local/remote bytes)"`, sorted.
    ///
    /// The pure comparison behind `ModelHub.logLoadFailureSizeDiagnosis`:
    /// a truncated weight file and a full-size model that cannot run on
    /// this hardware produce the same CoreML "Unable to load model" error
    /// (issue #819 discussion / #828); byte counts are what separates
    /// them. `subPath` is stripped from remote paths to form local paths
    /// under `repoPath`; remote entries with unreported sizes (-1) are
    /// skipped.
    static func undersizedFiles(
        remote: [RemoteFile], at repoPath: URL, subPath: String?
    ) -> [String] {
        var short: [String] = []
        for file in remote where file.size > 0 {
            var localRel = file.path
            if let sub = subPath, localRel.hasPrefix("\(sub)/") {
                localRel = String(localRel.dropFirst(sub.count + 1))
            }
            let localPath = repoPath.appendingPathComponent(localRel).path
            let attributes = try? FileManager.default.attributesOfItem(atPath: localPath)
            let localSize = (attributes?[.size] as? NSNumber)?.int64Value ?? 0
            if localSize < Int64(file.size) {
                short.append("\(localRel) (\(localSize)/\(file.size) bytes)")
            }
        }
        return short.sorted()
    }

    /// Delete a corrupted repo cache, tolerating an already-missing path
    /// (robust directory creation handles any remnants on re-download).
    ///
    /// Callers MUST check `RetryPolicy.isCancellation` first: cancellation is
    /// not corruption, and purging on a cancelled load threw away valid
    /// multi-hundred-MB caches before the guard existed (see loadModels).
    static func purgeCorruptedCache(at repoPath: URL) {
        do {
            try FileManager.default.removeItem(at: repoPath)
            logger.info("Successfully deleted corrupted cache at \(repoPath.path)")
        } catch {
            let nsError = error as NSError
            if nsError.domain == NSCocoaErrorDomain && nsError.code == NSFileNoSuchFileError {
                // Already gone — fine.
            } else {
                logger.warning("Failed to delete cache: \(error.localizedDescription)")
                logger.info("Will attempt to overwrite during re-download")
            }
        }
    }
}
