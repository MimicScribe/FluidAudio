import Foundation
import XCTest
import os

#if canImport(Darwin)
import Darwin
#endif

@testable import FluidAudio

/// Regression tests for Pin 2D download hardening:
/// - `#1150`: reject incomplete `.mlmodelc` bundles (0-byte `coremldata.bin`,
///   leftover `.partial` files) in `ModelCache.validateCompiledModelLayout` and
///   `ModelHub.loadModelsOnce`.
/// - `#1090`: preserve partial/incomplete caches on load failure so
///   `FileDownloader` resumes via HTTP `Range`/`If-Range` instead of purging.
/// - Shared `HFClient.session` + per-task `task.delegate` in
///   `FileDownloader.streamDownload`, isolating concurrent downloads and
///   preserving `NetworkActivity.observer` reporting.
final class DownloadHardeningTests: XCTestCase {

    override func setUpWithError() throws {
        HardeningStubURLProtocol.reset()
        ModelHub.offlineMode = false
    }

    override func tearDownWithError() throws {
        HardeningStubURLProtocol.reset()
        ModelHub.offlineMode = false
    }

    // MARK: - Helpers

    private func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private var stubConfiguration: URLSessionConfiguration {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [HardeningStubURLProtocol.self]
        return config
    }

    private func makeBundle(
        in repoPath: URL,
        name: String,
        coremldataBytes: Data? = Data("x".utf8),
        partialWeight: Bool = false
    ) throws -> URL {
        let bundle = repoPath.appendingPathComponent(name)
        let weights = bundle.appendingPathComponent("weights")
        try FileManager.default.createDirectory(at: weights, withIntermediateDirectories: true)
        if let coremldataBytes {
            try coremldataBytes.write(to: bundle.appendingPathComponent("coremldata.bin"))
        }
        if partialWeight {
            try Data("partial".utf8).write(to: weights.appendingPathComponent("weight.bin.partial"))
            try Data("\"v1\"".utf8).write(
                to: weights.appendingPathComponent("weight.bin.partial.etag"))
        } else {
            try Data("weights".utf8).write(to: weights.appendingPathComponent("weight.bin"))
        }
        return bundle
    }

    // MARK: - #1150: Compiled model layout & loadModelsOnce completeness

    func testValidateCompiledModelLayoutRejectsEmptyCoremldata() throws {
        let repoPath = try makeTempDir("layout-empty")
        defer { try? FileManager.default.removeItem(at: repoPath) }

        let bundle = try makeBundle(
            in: repoPath, name: "encoder.mlmodelc", coremldataBytes: Data())

        XCTAssertThrowsError(
            try ModelCache.validateCompiledModelLayout(at: bundle, name: "encoder.mlmodelc")
        ) { error in
            let cocoa = error as? CocoaError
            XCTAssertEqual(cocoa?.code, .fileReadCorruptFile)
        }
        XCTAssertEqual(
            ModelCache.incompleteFiles(at: repoPath, requiredFiles: ["encoder.mlmodelc"]),
            ["encoder.mlmodelc"])
        XCTAssertFalse(
            ModelCache.isCacheComplete(at: repoPath, requiredFiles: ["encoder.mlmodelc"]))
    }

    func testValidateCompiledModelLayoutRejectsPartialDownloadInsideBundle() throws {
        let repoPath = try makeTempDir("layout-partial")
        defer { try? FileManager.default.removeItem(at: repoPath) }

        let bundle = try makeBundle(
            in: repoPath, name: "encoder.mlmodelc",
            coremldataBytes: Data("x".utf8), partialWeight: true)
        let partialPath = bundle.appendingPathComponent("weights/weight.bin.partial")
        let staleDate = Date().addingTimeInterval(-(ModelCache.defaultOrphanPartialMinAge + 120))
        try FileManager.default.setAttributes([.modificationDate: staleDate], ofItemAtPath: partialPath.path)

        XCTAssertThrowsError(
            try ModelCache.validateCompiledModelLayout(at: bundle, name: "encoder.mlmodelc")
        ) { error in
            let cocoa = error as? CocoaError
            XCTAssertEqual(cocoa?.code, .fileReadCorruptFile)
        }
        XCTAssertEqual(
            ModelCache.incompleteFiles(at: repoPath, requiredFiles: ["encoder.mlmodelc"]),
            ["encoder.mlmodelc"])

        // Once the `.partial` staging file is cleared, layout validation passes.
        try FileManager.default.removeItem(at: partialPath)
        XCTAssertNoThrow(
            try ModelCache.validateCompiledModelLayout(at: bundle, name: "encoder.mlmodelc"))
        XCTAssertTrue(
            ModelCache.isCacheComplete(at: repoPath, requiredFiles: ["encoder.mlmodelc"]))
    }

    func testValidateCompiledModelLayoutAllowsFreshAndActivePartialDownloads() async throws {
        let baseDir = try makeTempDir("layout-fresh-active-partial")
        defer { try? FileManager.default.removeItem(at: baseDir) }
        let repoPath = baseDir.appendingPathComponent(Repo.vad.folderName)
        let modelName = ModelNames.VAD.sileroVadFile
        let now = Date()

        let coremldataBody = Data("COREMLDATA-OK".utf8)
        let weightBody = Data("WEIGHT-COMPLETE".utf8)
        let bundle = try makeBundle(
            in: repoPath, name: modelName, coremldataBytes: coremldataBody, partialWeight: false)
        let weightsDir = bundle.appendingPathComponent("weights")
        try weightBody.write(to: weightsDir.appendingPathComponent("weight.bin"))

        // 1. Fresh (< 600s) `.partial` file must NOT fail validateCompiledModelLayout or incompleteFiles.
        let freshPartial = weightsDir.appendingPathComponent("concurrent.bin.partial")
        try Data("in-flight-other-process".utf8).write(to: freshPartial)
        let freshDate = now.addingTimeInterval(-30)
        try FileManager.default.setAttributes([.modificationDate: freshDate], ofItemAtPath: freshPartial.path)
        XCTAssertNoThrow(
            try ModelCache.validateCompiledModelLayout(
                at: bundle, name: modelName, minPartialAgeSeconds: 600, now: now))
        XCTAssertEqual(
            ModelCache.incompleteFiles(
                at: repoPath, requiredFiles: [modelName],
                minPartialAgeSeconds: 600, now: now, activePartialURLs: []),
            [])

        // 2. Stale (>= 600s) `.partial` file actively owned by an in-flight download must NOT fail.
        let staleDate = now.addingTimeInterval(-1200)
        try FileManager.default.setAttributes([.modificationDate: staleDate], ofItemAtPath: freshPartial.path)
        XCTAssertNoThrow(
            try ModelCache.validateCompiledModelLayout(
                at: bundle, name: modelName, minPartialAgeSeconds: 600, now: now,
                activePartialURLs: [freshPartial]))
        XCTAssertEqual(
            ModelCache.incompleteFiles(
                at: repoPath, requiredFiles: [modelName],
                minPartialAgeSeconds: 600, now: now, activePartialURLs: [freshPartial]),
            [])

        // 3. Stale (>= 600s) unowned `.partial` file MUST fail validateCompiledModelLayout and incompleteFiles.
        XCTAssertThrowsError(
            try ModelCache.validateCompiledModelLayout(
                at: bundle, name: modelName, minPartialAgeSeconds: 600, now: now,
                activePartialURLs: [])
        ) { error in
            let cocoa = error as? CocoaError
            XCTAssertEqual(cocoa?.code, .fileReadCorruptFile)
        }
        XCTAssertEqual(
            ModelCache.incompleteFiles(
                at: repoPath, requiredFiles: [modelName],
                minPartialAgeSeconds: 600, now: now, activePartialURLs: []),
            [modelName])

        // 4. End-to-end ModelHub.loadWithRecovery: a fresh (< 600s) orphan `.partial`
        // preserved by sweepPartialDownloads must NOT cause validateCompiledModelLayout
        // to fail and trigger a destructive purge + full re-download.
        try FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: freshPartial.path)
        let sentinel = repoPath.appendingPathComponent("sentinel.txt")
        try Data("do-not-purge".utf8).write(to: sentinel)

        let rootURL = try ModelRegistry.apiModels(Repo.vad.remotePath, "tree/main").absoluteString
        let bundleTreeURL = try ModelRegistry.apiModels(
            Repo.vad.remotePath, "tree/main/\(modelName)"
        ).absoluteString
        let weightsTreeURL = try ModelRegistry.apiModels(
            Repo.vad.remotePath, "tree/main/\(modelName)/weights"
        ).absoluteString
        let coremldataURL = try ModelRegistry.resolveModel(
            Repo.vad.remotePath, "\(modelName)/coremldata.bin"
        ).absoluteString
        let weightURL = try ModelRegistry.resolveModel(
            Repo.vad.remotePath, "\(modelName)/weights/weight.bin"
        ).absoluteString

        try HardeningStubURLProtocol.setTree(url: rootURL, items: [.directory(modelName)])
        try HardeningStubURLProtocol.setTree(
            url: bundleTreeURL,
            items: [
                .file("\(modelName)/coremldata.bin", size: coremldataBody.count),
                .directory("\(modelName)/weights"),
            ])
        try HardeningStubURLProtocol.setTree(
            url: weightsTreeURL,
            items: [.file("\(modelName)/weights/weight.bin", size: weightBody.count)])
        HardeningStubURLProtocol.setFile(url: coremldataURL, body: coremldataBody, etag: "\"cm1\"")
        HardeningStubURLProtocol.setFile(url: weightURL, body: weightBody, etag: "\"w1\"")

        let attempts = AttemptCounter()
        let loaded = try await ModelHub.loadWithRecovery(
            .vad,
            directory: baseDir,
            requiredFiles: [modelName],
            configuration: stubConfiguration
        ) {
            _ = attempts.increment()
            try ModelCache.validateCompiledModelLayout(at: bundle, name: modelName)
            return try Data(contentsOf: weightsDir.appendingPathComponent("weight.bin"))
        }

        XCTAssertEqual(attempts.count, 1, "fresh orphan .partial must not trigger recovery retry/purge")
        XCTAssertEqual(loaded, weightBody)
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: sentinel.path),
            "cache must NOT be destructively purged when a fresh .partial is present")
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: freshPartial.path),
            "fresh .partial file must be preserved by sweepPartialDownloads")
        let fileDownloads = HardeningStubURLProtocol.recordedRequests().filter {
            $0.url?.absoluteString == weightURL || $0.url?.absoluteString == coremldataURL
        }
        XCTAssertTrue(fileDownloads.isEmpty, "must not re-download already-present files")
    }

    func testLoadModelsOfflineRejectsIncompleteBundleViaIncompleteFiles() async throws {
        let baseDir = try makeTempDir("load-models-1150")
        defer { try? FileManager.default.removeItem(at: baseDir) }
        let repoPath = baseDir.appendingPathComponent(Repo.vad.folderName)
        let modelName = ModelNames.VAD.sileroVadFile

        // Empty coremldata.bin: bare directory existence would pass, but
        // loadModelsOnce must route through ModelCache.incompleteFiles and
        // surface DownloadError.modelMissing in offline mode.
        _ = try makeBundle(in: repoPath, name: modelName, coremldataBytes: Data())

        ModelHub.offlineMode = true
        do {
            _ = try await ModelHub.loadModels(
                .vad, modelNames: [modelName], directory: baseDir)
            XCTFail("expected DownloadError.modelMissing for 0-byte coremldata.bin")
        } catch let DownloadError.modelMissing(repo, missing) {
            XCTAssertEqual(repo, Repo.vad.folderName)
            XCTAssertEqual(missing, [modelName])
        } catch {
            XCTFail("expected DownloadError.modelMissing, got \(error)")
        }

        // Non-empty coremldata.bin with a stale unowned .partial file must also
        // be treated as incomplete by loadModelsOnce.
        let bundle = repoPath.appendingPathComponent(modelName)
        try Data("x".utf8).write(to: bundle.appendingPathComponent("coremldata.bin"))
        let stalePartial = bundle.appendingPathComponent("weights/weight.bin.partial")
        try Data("partial".utf8).write(to: stalePartial)
        let staleDate = Date().addingTimeInterval(-(ModelCache.defaultOrphanPartialMinAge + 120))
        try FileManager.default.setAttributes([.modificationDate: staleDate], ofItemAtPath: stalePartial.path)

        do {
            _ = try await ModelHub.loadModels(
                .vad, modelNames: [modelName], directory: baseDir)
            XCTFail("expected DownloadError.modelMissing when stale .partial exists")
        } catch let DownloadError.modelMissing(repo, missing) {
            XCTAssertEqual(repo, Repo.vad.folderName)
            XCTAssertEqual(missing, [modelName])
        } catch {
            XCTFail("expected DownloadError.modelMissing, got \(error)")
        }

        // Fresh (< 600s) .partial alongside valid coremldata.bin must NOT throw
        // DownloadError.modelMissing in offline mode.
        try FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: stalePartial.path)
        let loadedOffline = try await ModelHub.loadWithRecovery(
            .vad,
            directory: baseDir,
            requiredFiles: [modelName]
        ) {
            try ModelCache.validateCompiledModelLayout(at: bundle, name: modelName)
            return "offline-ok"
        }
        XCTAssertEqual(loadedOffline, "offline-ok")
    }

    // MARK: - #1090: Resume interrupted downloads instead of purging

    func testShouldPurgeOnLoadFailurePreservesPartialAndIncompleteCaches() throws {
        let repoPath = try makeTempDir("purge-decision")
        defer { try? FileManager.default.removeItem(at: repoPath) }

        let bundle = try makeBundle(in: repoPath, name: "encoder.mlmodelc")
        XCTAssertTrue(
            ModelHub.shouldPurgeOnLoadFailure(at: repoPath, requiredFiles: ["encoder.mlmodelc"]),
            "complete cache that fails load should be purged")

        // Leftover `.partial` inside the required bundle: preserve for HTTP Range resume.
        let partialInBundle = bundle.appendingPathComponent("weights/weight.bin.partial")
        try Data("partial".utf8).write(to: partialInBundle)
        XCTAssertFalse(
            ModelHub.shouldPurgeOnLoadFailure(at: repoPath, requiredFiles: ["encoder.mlmodelc"]))
        try FileManager.default.removeItem(at: partialInBundle)

        // Leftover `.partial` for a required plain file: preserve for resume.
        let vocabPartial = repoPath.appendingPathComponent("vocab.json.partial")
        try Data("partial".utf8).write(to: vocabPartial)
        XCTAssertFalse(
            ModelHub.shouldPurgeOnLoadFailure(
                at: repoPath, requiredFiles: ["encoder.mlmodelc", "vocab.json"]))

        // Unrelated `.partial` outside requiredFiles (plain file or optional sibling
        // bundle) must NOT block purging a corrupt required bundle.
        _ = try makeBundle(in: repoPath, name: "optional_fp16.mlmodelc", partialWeight: true)
        XCTAssertTrue(
            ModelHub.shouldPurgeOnLoadFailure(at: repoPath, requiredFiles: ["encoder.mlmodelc"]),
            "unrelated .partial outside requiredFiles must not block purge")
        try FileManager.default.removeItem(at: vocabPartial)

        // 0-byte coremldata.bin: incomplete, preserve instead of wiping.
        try Data().write(to: bundle.appendingPathComponent("coremldata.bin"))
        XCTAssertFalse(
            ModelHub.shouldPurgeOnLoadFailure(at: repoPath, requiredFiles: ["encoder.mlmodelc"]))
    }

    func testLoadWithRecoveryPreservesPartialCacheAndResumesInsteadOfPurging() async throws {
        struct SimulatedLoadFailure: Error {}

        let baseDir = try makeTempDir("recovery-resume-1090")
        defer { try? FileManager.default.removeItem(at: baseDir) }
        let repoPath = baseDir.appendingPathComponent(Repo.vad.folderName)
        let modelName = ModelNames.VAD.sileroVadFile

        let coremldataBody = Data("COREMLDATA-HEADER".utf8)
        let weightBody = Data("WEIGHT-PAYLOAD-0123456789-ABCDEFGHIJ".utf8)
        let splitOffset = 14

        // Stub the HuggingFace tree and range-capable file endpoints for Repo.vad.
        let rootURL = try ModelRegistry.apiModels(Repo.vad.remotePath, "tree/main").absoluteString
        let bundleTreeURL = try ModelRegistry.apiModels(
            Repo.vad.remotePath, "tree/main/\(modelName)"
        ).absoluteString
        let weightsTreeURL = try ModelRegistry.apiModels(
            Repo.vad.remotePath, "tree/main/\(modelName)/weights"
        ).absoluteString
        let coremldataURL = try ModelRegistry.resolveModel(
            Repo.vad.remotePath, "\(modelName)/coremldata.bin"
        ).absoluteString
        let weightURL = try ModelRegistry.resolveModel(
            Repo.vad.remotePath, "\(modelName)/weights/weight.bin"
        ).absoluteString

        try HardeningStubURLProtocol.setTree(
            url: rootURL, items: [.directory(modelName)])
        try HardeningStubURLProtocol.setTree(
            url: bundleTreeURL,
            items: [
                .file("\(modelName)/coremldata.bin", size: coremldataBody.count),
                .directory("\(modelName)/weights"),
            ])
        try HardeningStubURLProtocol.setTree(
            url: weightsTreeURL,
            items: [.file("\(modelName)/weights/weight.bin", size: weightBody.count)])
        HardeningStubURLProtocol.setFile(
            url: coremldataURL, body: coremldataBody, etag: "\"cm1\"")
        HardeningStubURLProtocol.setFile(
            url: weightURL, body: weightBody, etag: "\"w1\"")

        // Seed an initially valid cache plus a sentinel file that proves
        // `purgeCorruptedCache` was NOT called.
        let bundle = try makeBundle(
            in: repoPath, name: modelName, coremldataBytes: coremldataBody, partialWeight: false)
        let sentinel = repoPath.appendingPathComponent("sentinel.txt")
        try Data("keep".utf8).write(to: sentinel)

        let attempts = AttemptCounter()
        let weightDest = bundle.appendingPathComponent("weights/weight.bin")
        let weightPartial = weightDest.appendingPathExtension("partial")
        let weightValidator = FileDownloader.resumeValidatorURL(for: weightPartial)

        let result = try await ModelHub.loadWithRecovery(
            .vad,
            directory: baseDir,
            requiredFiles: [modelName],
            configuration: stubConfiguration
        ) {
            let attempt = attempts.increment()
            if attempt == 1 {
                // Simulate an interrupted download state present when load fails:
                // partial bytes + strong validator on disk.
                try? FileManager.default.removeItem(at: weightDest)
                try Data(weightBody.prefix(splitOffset)).write(to: weightPartial)
                try "\"w1\"".write(to: weightValidator, atomically: true, encoding: .utf8)
                throw SimulatedLoadFailure()
            }
            return try Data(contentsOf: weightDest)
        }

        XCTAssertEqual(attempts.count, 2)
        XCTAssertEqual(result, weightBody, "resumed weight file must match full payload")
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: sentinel.path),
            "cache must NOT be purged when a .partial file is present for resume")

        let weightRequests = HardeningStubURLProtocol.recordedRequests().filter {
            $0.url?.absoluteString == weightURL
        }
        XCTAssertEqual(weightRequests.count, 1)
        XCTAssertEqual(
            weightRequests.first?.value(forHTTPHeaderField: "Range"),
            "bytes=\(splitOffset)-",
            "retry must resume from the preserved .partial via HTTP Range")
        XCTAssertEqual(
            weightRequests.first?.value(forHTTPHeaderField: "If-Range"), "\"w1\"")
    }

    func testLoadWithRecoveryPurgesAndRedownloadsWhenCompleteCacheFailsLoad() async throws {
        struct CorruptedModelFailure: Error {}

        let baseDir = try makeTempDir("recovery-purge-complete")
        defer { try? FileManager.default.removeItem(at: baseDir) }
        let repoPath = baseDir.appendingPathComponent(Repo.vad.folderName)
        let modelName = ModelNames.VAD.sileroVadFile
        let freshBody = Data("FRESH-COREMLDATA".utf8)

        let rootURL = try ModelRegistry.apiModels(Repo.vad.remotePath, "tree/main").absoluteString
        let bundleTreeURL = try ModelRegistry.apiModels(
            Repo.vad.remotePath, "tree/main/\(modelName)"
        ).absoluteString
        let coremldataURL = try ModelRegistry.resolveModel(
            Repo.vad.remotePath, "\(modelName)/coremldata.bin"
        ).absoluteString

        try HardeningStubURLProtocol.setTree(
            url: rootURL, items: [.directory(modelName)])
        try HardeningStubURLProtocol.setTree(
            url: bundleTreeURL,
            items: [.file("\(modelName)/coremldata.bin", size: freshBody.count)])
        HardeningStubURLProtocol.setFile(
            url: coremldataURL, body: freshBody, etag: "\"cm2\"")

        // Complete cache on disk (no `.partial`) + sentinel to verify purge ran.
        let bundle = try makeBundle(
            in: repoPath, name: modelName, coremldataBytes: Data("CORRUPT".utf8))
        let sentinel = repoPath.appendingPathComponent("sentinel.txt")
        try Data("wipe-me".utf8).write(to: sentinel)

        let attempts = AttemptCounter()
        let coremldataDest = bundle.appendingPathComponent("coremldata.bin")

        let loaded = try await ModelHub.loadWithRecovery(
            .vad,
            directory: baseDir,
            requiredFiles: [modelName],
            configuration: stubConfiguration
        ) {
            if attempts.increment() == 1 {
                throw CorruptedModelFailure()
            }
            return try Data(contentsOf: coremldataDest)
        }

        XCTAssertEqual(attempts.count, 2)
        XCTAssertEqual(loaded, freshBody)
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: sentinel.path),
            "complete cache that fails load must still be purged and re-downloaded")
    }

    func testAlreadyPresentCleansLeftoverPartialAndLoadsCleanly() async throws {
        let baseDir = try makeTempDir("already-present-partial-cleanup")
        defer { try? FileManager.default.removeItem(at: baseDir) }
        let repoPath = baseDir.appendingPathComponent(Repo.vad.folderName)
        let modelName = ModelNames.VAD.sileroVadFile

        let coremldataBody = Data("COREMLDATA-OK".utf8)
        let weightBody = Data("WEIGHT-COMPLETE".utf8)

        let rootURL = try ModelRegistry.apiModels(Repo.vad.remotePath, "tree/main").absoluteString
        let bundleTreeURL = try ModelRegistry.apiModels(
            Repo.vad.remotePath, "tree/main/\(modelName)"
        ).absoluteString
        let weightsTreeURL = try ModelRegistry.apiModels(
            Repo.vad.remotePath, "tree/main/\(modelName)/weights"
        ).absoluteString
        let coremldataURL = try ModelRegistry.resolveModel(
            Repo.vad.remotePath, "\(modelName)/coremldata.bin"
        ).absoluteString
        let weightURL = try ModelRegistry.resolveModel(
            Repo.vad.remotePath, "\(modelName)/weights/weight.bin"
        ).absoluteString

        try HardeningStubURLProtocol.setTree(url: rootURL, items: [.directory(modelName)])
        try HardeningStubURLProtocol.setTree(
            url: bundleTreeURL,
            items: [
                .file("\(modelName)/coremldata.bin", size: coremldataBody.count),
                .directory("\(modelName)/weights"),
            ])
        try HardeningStubURLProtocol.setTree(
            url: weightsTreeURL,
            items: [.file("\(modelName)/weights/weight.bin", size: weightBody.count)])
        HardeningStubURLProtocol.setFile(url: coremldataURL, body: coremldataBody, etag: "\"cm1\"")
        HardeningStubURLProtocol.setFile(url: weightURL, body: weightBody, etag: "\"w1\"")

        // Seed completed destination files PLUS a leftover raced .partial + .etag alongside weight.bin.
        let bundle = try makeBundle(
            in: repoPath, name: modelName, coremldataBytes: coremldataBody, partialWeight: false)
        let weightDest = bundle.appendingPathComponent("weights/weight.bin")
        try weightBody.write(to: weightDest)
        let stalePartial = weightDest.appendingPathExtension("partial")
        let staleValidator = FileDownloader.resumeValidatorURL(for: stalePartial)
        try Data("raced-partial".utf8).write(to: stalePartial)
        try "\"old\"".write(to: staleValidator, atomically: true, encoding: .utf8)

        // Direct FileDownloader.ensure contract: .alreadyPresent cleans sibling .partial + .etag
        // without issuing any network fetch.
        let outcome = try await FileDownloader.ensure(
            file: RemoteFile(path: "\(modelName)/weights/weight.bin", size: weightBody.count),
            from: Repo.vad.remotePath,
            at: weightDest,
            recoveringBlockedPaths: true,
            configuration: stubConfiguration
        )
        XCTAssertEqual(outcome, .alreadyPresent)
        XCTAssertFalse(FileManager.default.fileExists(atPath: stalePartial.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: staleValidator.path))
        XCTAssertTrue(HardeningStubURLProtocol.recordedRequests().isEmpty)

        // Re-plant the stale leftover .partial/.etag and verify end-to-end ModelHub.loadWithRecovery
        // cleans it on .alreadyPresent and passes validateCompiledModelLayout cleanly.
        try Data("raced-partial".utf8).write(to: stalePartial)
        try "\"old\"".write(to: staleValidator, atomically: true, encoding: .utf8)
        let staleDate = Date().addingTimeInterval(-(ModelCache.defaultOrphanPartialMinAge + 120))
        try FileManager.default.setAttributes([.modificationDate: staleDate], ofItemAtPath: stalePartial.path)

        let loaded = try await ModelHub.loadWithRecovery(
            .vad,
            directory: baseDir,
            requiredFiles: [modelName],
            configuration: stubConfiguration
        ) {
            try ModelCache.validateCompiledModelLayout(at: bundle, name: modelName)
            return try Data(contentsOf: weightDest)
        }

        XCTAssertEqual(loaded, weightBody)
        XCTAssertFalse(FileManager.default.fileExists(atPath: stalePartial.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: staleValidator.path))
        let fileDownloads = HardeningStubURLProtocol.recordedRequests().filter {
            $0.url?.absoluteString == weightURL || $0.url?.absoluteString == coremldataURL
        }
        XCTAssertTrue(
            fileDownloads.isEmpty,
            "completed files must resolve via .alreadyPresent without re-downloading")
    }

    func testUnrelatedPartialOutsideRequiredFilesDoesNotBlockPurgingCorruptBundle() async throws {
        struct CorruptedModelFailure: Error {}

        let baseDir = try makeTempDir("recovery-unrelated-partial")
        defer { try? FileManager.default.removeItem(at: baseDir) }
        let repoPath = baseDir.appendingPathComponent(Repo.vad.folderName)
        let modelName = ModelNames.VAD.sileroVadFile
        let freshBody = Data("FRESH-COREMLDATA".utf8)

        let rootURL = try ModelRegistry.apiModels(Repo.vad.remotePath, "tree/main").absoluteString
        let bundleTreeURL = try ModelRegistry.apiModels(
            Repo.vad.remotePath, "tree/main/\(modelName)"
        ).absoluteString
        let coremldataURL = try ModelRegistry.resolveModel(
            Repo.vad.remotePath, "\(modelName)/coremldata.bin"
        ).absoluteString

        try HardeningStubURLProtocol.setTree(url: rootURL, items: [.directory(modelName)])
        try HardeningStubURLProtocol.setTree(
            url: bundleTreeURL,
            items: [.file("\(modelName)/coremldata.bin", size: freshBody.count)])
        HardeningStubURLProtocol.setFile(url: coremldataURL, body: freshBody, etag: "\"cm3\"")

        // Required bundle is complete on disk (corrupt), while an UNRELATED optional
        // variant and plain file in the same repo directory carry `.partial` files.
        let bundle = try makeBundle(
            in: repoPath, name: modelName, coremldataBytes: Data("CORRUPT".utf8))
        _ = try makeBundle(in: repoPath, name: "optional_variant.mlmodelc", partialWeight: true)
        try Data("partial".utf8).write(to: repoPath.appendingPathComponent("unrelated.json.partial"))
        let sentinel = repoPath.appendingPathComponent("sentinel.txt")
        try Data("wipe-me".utf8).write(to: sentinel)

        let attempts = AttemptCounter()
        let coremldataDest = bundle.appendingPathComponent("coremldata.bin")

        let loaded = try await ModelHub.loadWithRecovery(
            .vad,
            directory: baseDir,
            requiredFiles: [modelName],
            configuration: stubConfiguration
        ) {
            if attempts.increment() == 1 {
                throw CorruptedModelFailure()
            }
            return try Data(contentsOf: coremldataDest)
        }

        XCTAssertEqual(attempts.count, 2)
        XCTAssertEqual(loaded, freshBody)
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: sentinel.path),
            "unrelated .partial outside requiredFiles must not block purging a corrupt required bundle"
        )
    }

    func testOrphanPartialInsideRequiredBundleNotInManifestIsSweptCleanly() async throws {
        let baseDir = try makeTempDir("orphan-partial-sweep")
        defer { try? FileManager.default.removeItem(at: baseDir) }
        let repoPath = baseDir.appendingPathComponent(Repo.vad.folderName)
        let modelName = ModelNames.VAD.sileroVadFile

        let coremldataBody = Data("COREMLDATA-CURRENT".utf8)
        let weightBody = Data("WEIGHT-CURRENT".utf8)

        let rootURL = try ModelRegistry.apiModels(Repo.vad.remotePath, "tree/main").absoluteString
        let bundleTreeURL = try ModelRegistry.apiModels(
            Repo.vad.remotePath, "tree/main/\(modelName)"
        ).absoluteString
        let weightsTreeURL = try ModelRegistry.apiModels(
            Repo.vad.remotePath, "tree/main/\(modelName)/weights"
        ).absoluteString
        let coremldataURL = try ModelRegistry.resolveModel(
            Repo.vad.remotePath, "\(modelName)/coremldata.bin"
        ).absoluteString
        let weightURL = try ModelRegistry.resolveModel(
            Repo.vad.remotePath, "\(modelName)/weights/weight.bin"
        ).absoluteString

        try HardeningStubURLProtocol.setTree(url: rootURL, items: [.directory(modelName)])
        try HardeningStubURLProtocol.setTree(
            url: bundleTreeURL,
            items: [
                .file("\(modelName)/coremldata.bin", size: coremldataBody.count),
                .directory("\(modelName)/weights"),
            ])
        try HardeningStubURLProtocol.setTree(
            url: weightsTreeURL,
            items: [.file("\(modelName)/weights/weight.bin", size: weightBody.count)])
        HardeningStubURLProtocol.setFile(url: coremldataURL, body: coremldataBody, etag: "\"cm1\"")
        HardeningStubURLProtocol.setFile(url: weightURL, body: weightBody, etag: "\"w1\"")

        // Seed a bundle with a stale (>10m old) orphan .partial/.etag whose filename was
        // removed/renamed upstream.
        let bundle = try makeBundle(
            in: repoPath, name: modelName, coremldataBytes: coremldataBody, partialWeight: false)
        let orphanPartial = bundle.appendingPathComponent("weights/removed_weight.bin.partial")
        let orphanValidator = FileDownloader.resumeValidatorURL(for: orphanPartial)
        try Data("orphan".utf8).write(to: orphanPartial)
        try "\"stale\"".write(to: orphanValidator, atomically: true, encoding: .utf8)
        let staleDate = Date().addingTimeInterval(-(ModelCache.defaultOrphanPartialMinAge + 120))
        try FileManager.default.setAttributes(
            [.modificationDate: staleDate], ofItemAtPath: orphanPartial.path)
        try FileManager.default.setAttributes(
            [.modificationDate: staleDate], ofItemAtPath: orphanValidator.path)

        let loaded = try await ModelHub.loadWithRecovery(
            .vad,
            directory: baseDir,
            requiredFiles: [modelName],
            configuration: stubConfiguration
        ) {
            try ModelCache.validateCompiledModelLayout(at: bundle, name: modelName)
            return try Data(contentsOf: bundle.appendingPathComponent("coremldata.bin"))
        }

        XCTAssertEqual(loaded, coremldataBody)
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: orphanPartial.path),
            "stale orphan .partial not in manifest must be swept after download")
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: orphanValidator.path),
            "stale orphan .etag not in manifest must be swept after download")
    }

    func testSweepPartialDownloadsRespectsMinAgeThresholdAndActiveOwnerGuard() throws {
        let repoPath = try makeTempDir("sweep-age-owner-guard")
        defer { try? FileManager.default.removeItem(at: repoPath) }

        let bundle = try makeBundle(in: repoPath, name: "encoder.mlmodelc")
        let weightsDir = bundle.appendingPathComponent("weights")
        let now = Date()

        // 1. Fresh orphan (age 30s < 600s) -> must be preserved.
        let freshPartial = weightsDir.appendingPathComponent("fresh.bin.partial")
        let freshValidator = FileDownloader.resumeValidatorURL(for: freshPartial)
        try Data("fresh".utf8).write(to: freshPartial)
        try "\"f\"".write(to: freshValidator, atomically: true, encoding: .utf8)
        let freshDate = now.addingTimeInterval(-30)
        try FileManager.default.setAttributes([.modificationDate: freshDate], ofItemAtPath: freshPartial.path)
        try FileManager.default.setAttributes([.modificationDate: freshDate], ofItemAtPath: freshValidator.path)

        // 2. Active-owned stale orphan (age 1200s >= 600s, in activePartialURLs) -> must be preserved.
        let ownedPartial = weightsDir.appendingPathComponent("owned.bin.partial")
        let ownedValidator = FileDownloader.resumeValidatorURL(for: ownedPartial)
        try Data("owned".utf8).write(to: ownedPartial)
        try "\"o\"".write(to: ownedValidator, atomically: true, encoding: .utf8)
        let staleDate = now.addingTimeInterval(-1200)
        try FileManager.default.setAttributes([.modificationDate: staleDate], ofItemAtPath: ownedPartial.path)
        try FileManager.default.setAttributes([.modificationDate: staleDate], ofItemAtPath: ownedValidator.path)

        // 3. Fresh .partial paired with an OLD .etag (long download still streaming bytes) -> both preserved.
        let streamingPartial = weightsDir.appendingPathComponent("streaming.bin.partial")
        let streamingValidator = FileDownloader.resumeValidatorURL(for: streamingPartial)
        try Data("streaming".utf8).write(to: streamingPartial)
        try "\"s\"".write(to: streamingValidator, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.modificationDate: freshDate], ofItemAtPath: streamingPartial.path)
        try FileManager.default.setAttributes([.modificationDate: staleDate], ofItemAtPath: streamingValidator.path)

        // 4. Stale unowned orphan (age 1200s >= 600s) -> must be swept.
        let stalePartial = weightsDir.appendingPathComponent("stale.bin.partial")
        let staleValidator = FileDownloader.resumeValidatorURL(for: stalePartial)
        try Data("stale".utf8).write(to: stalePartial)
        try "\"x\"".write(to: staleValidator, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.modificationDate: staleDate], ofItemAtPath: stalePartial.path)
        try FileManager.default.setAttributes([.modificationDate: staleDate], ofItemAtPath: staleValidator.path)

        ModelCache.sweepPartialDownloads(
            at: bundle,
            minAgeSeconds: 600,
            now: now,
            activePartialURLs: [ownedPartial]
        )

        XCTAssertTrue(FileManager.default.fileExists(atPath: freshPartial.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: freshValidator.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: ownedPartial.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: ownedValidator.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: streamingPartial.path))
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: streamingValidator.path),
            "old .etag paired with a fresh .partial must not be deleted")
        XCTAssertFalse(FileManager.default.fileExists(atPath: stalePartial.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: staleValidator.path))
    }

    func testSubdirectoryDownloadSweepsStaleOrphanPartialAndPreservesFreshPartial() async throws {
        let repoDir = try makeTempDir("nemotron-subdir-sweep")
        defer { try? FileManager.default.removeItem(at: repoDir) }

        let repo = Repo.nemotron3Diarization
        let subdir = "monolithic/v2/test_bundle.mlmodelc"
        let coremldataBody = Data("NEMOTRON-COREML".utf8)
        let weightBody = Data("NEMOTRON-WEIGHTS".utf8)

        let bundleTreeURL = try ModelRegistry.apiModels(
            repo.remotePath, "tree/main/\(subdir)"
        ).absoluteString
        let weightsTreeURL = try ModelRegistry.apiModels(
            repo.remotePath, "tree/main/\(subdir)/weights"
        ).absoluteString
        let coremldataURL = try ModelRegistry.resolveModel(
            repo.remotePath, "\(subdir)/coremldata.bin"
        ).absoluteString
        let weightURL = try ModelRegistry.resolveModel(
            repo.remotePath, "\(subdir)/weights/weight.bin"
        ).absoluteString

        try HardeningStubURLProtocol.setTree(
            url: bundleTreeURL,
            items: [
                .file("\(subdir)/coremldata.bin", size: coremldataBody.count),
                .directory("\(subdir)/weights"),
            ])
        try HardeningStubURLProtocol.setTree(
            url: weightsTreeURL,
            items: [.file("\(subdir)/weights/weight.bin", size: weightBody.count)])
        HardeningStubURLProtocol.setFile(url: coremldataURL, body: coremldataBody, etag: "\"n1\"")
        HardeningStubURLProtocol.setFile(url: weightURL, body: weightBody, etag: "\"n2\"")

        let weightsDir = repoDir.appendingPathComponent("\(subdir)/weights")
        try FileManager.default.createDirectory(at: weightsDir, withIntermediateDirectories: true)

        let staleOrphan = weightsDir.appendingPathComponent("old_weight.bin.partial")
        let staleOrphanEtag = FileDownloader.resumeValidatorURL(for: staleOrphan)
        try Data("old".utf8).write(to: staleOrphan)
        try "\"old\"".write(to: staleOrphanEtag, atomically: true, encoding: .utf8)
        let staleDate = Date().addingTimeInterval(-(ModelCache.defaultOrphanPartialMinAge + 120))
        try FileManager.default.setAttributes([.modificationDate: staleDate], ofItemAtPath: staleOrphan.path)
        try FileManager.default.setAttributes([.modificationDate: staleDate], ofItemAtPath: staleOrphanEtag.path)

        let freshSibling = weightsDir.appendingPathComponent("concurrent_other.bin.partial")
        try Data("active-in-other-process".utf8).write(to: freshSibling)

        try await ModelHub.download(
            repo,
            subdirectory: subdir,
            to: repoDir,
            configuration: stubConfiguration
        )

        XCTAssertEqual(
            try Data(contentsOf: repoDir.appendingPathComponent("\(subdir)/coremldata.bin")),
            coremldataBody)
        XCTAssertEqual(
            try Data(contentsOf: repoDir.appendingPathComponent("\(subdir)/weights/weight.bin")),
            weightBody)
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: staleOrphan.path),
            "subdirectory download must sweep stale orphan .partial files")
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: staleOrphanEtag.path),
            "subdirectory download must sweep stale orphan .etag files")
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: freshSibling.path),
            "subdirectory download must preserve fresh .partial files guarded by minAgeSeconds")
    }

    func testLoadWithRecoveryFallsBackToPurgeWhenResumeStillFailsLoad() async throws {
        struct CorruptedAfterResumeFailure: Error {}

        let baseDir = try makeTempDir("recovery-resume-then-purge")
        defer { try? FileManager.default.removeItem(at: baseDir) }
        let repoPath = baseDir.appendingPathComponent(Repo.vad.folderName)
        let modelName = ModelNames.VAD.sileroVadFile

        let freshCoremldata = Data("FRESH-COREMLDATA".utf8)
        let weightBody = Data("WEIGHT-PAYLOAD-0123456789-ABCDEFGHIJ".utf8)
        let splitOffset = 12

        let rootURL = try ModelRegistry.apiModels(Repo.vad.remotePath, "tree/main").absoluteString
        let bundleTreeURL = try ModelRegistry.apiModels(
            Repo.vad.remotePath, "tree/main/\(modelName)"
        ).absoluteString
        let weightsTreeURL = try ModelRegistry.apiModels(
            Repo.vad.remotePath, "tree/main/\(modelName)/weights"
        ).absoluteString
        let coremldataURL = try ModelRegistry.resolveModel(
            Repo.vad.remotePath, "\(modelName)/coremldata.bin"
        ).absoluteString
        let weightURL = try ModelRegistry.resolveModel(
            Repo.vad.remotePath, "\(modelName)/weights/weight.bin"
        ).absoluteString

        try HardeningStubURLProtocol.setTree(url: rootURL, items: [.directory(modelName)])
        try HardeningStubURLProtocol.setTree(
            url: bundleTreeURL,
            items: [
                .file("\(modelName)/coremldata.bin", size: freshCoremldata.count),
                .directory("\(modelName)/weights"),
            ])
        try HardeningStubURLProtocol.setTree(
            url: weightsTreeURL,
            items: [.file("\(modelName)/weights/weight.bin", size: weightBody.count)])
        HardeningStubURLProtocol.setFile(
            url: coremldataURL, body: freshCoremldata, etag: "\"cm-fresh\"")
        HardeningStubURLProtocol.setFile(url: weightURL, body: weightBody, etag: "\"w1\"")

        // Seed corrupt coremldata.bin alongside a sentinel file.
        let bundle = try makeBundle(
            in: repoPath, name: modelName, coremldataBytes: Data("CORRUPT".utf8))
        let sentinel = repoPath.appendingPathComponent("sentinel.txt")
        try Data("present-until-purge".utf8).write(to: sentinel)

        let weightDest = bundle.appendingPathComponent("weights/weight.bin")
        let weightPartial = weightDest.appendingPathExtension("partial")
        let weightValidator = FileDownloader.resumeValidatorURL(for: weightPartial)
        let coremldataDest = bundle.appendingPathComponent("coremldata.bin")

        let attempts = AttemptCounter()
        let sentinelAliveOnAttempt2 = AttemptCounter()

        let result = try await ModelHub.loadWithRecovery(
            .vad,
            directory: baseDir,
            requiredFiles: [modelName],
            configuration: stubConfiguration
        ) {
            let attempt = attempts.increment()
            if attempt == 1 {
                // First failure sees a resumable .partial -> recovery must try resuming first.
                try? FileManager.default.removeItem(at: weightDest)
                try Data(weightBody.prefix(splitOffset)).write(to: weightPartial)
                try "\"w1\"".write(to: weightValidator, atomically: true, encoding: .utf8)
                throw CorruptedAfterResumeFailure()
            }
            if attempt == 2 {
                if FileManager.default.fileExists(atPath: sentinel.path) {
                    _ = sentinelAliveOnAttempt2.increment()
                }
                // Resume finished weight.bin, but coremldata.bin is still corrupt.
                let data = try Data(contentsOf: coremldataDest)
                if data != freshCoremldata {
                    throw CorruptedAfterResumeFailure()
                }
                return data
            }
            return try Data(contentsOf: coremldataDest)
        }

        XCTAssertEqual(attempts.count, 3)
        XCTAssertEqual(
            sentinelAliveOnAttempt2.count, 1,
            "attempt 2 must preserve the cache to resume before falling back to purge")
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: sentinel.path),
            "failed resume attempt must fall back to purging and cleanly re-downloading")
        XCTAssertEqual(result, freshCoremldata)

        let weightRequests = HardeningStubURLProtocol.recordedRequests().filter {
            $0.url?.absoluteString == weightURL
        }
        XCTAssertEqual(weightRequests.count, 2)
        XCTAssertEqual(
            weightRequests.first?.value(forHTTPHeaderField: "Range"),
            "bytes=\(splitOffset)-",
            "attempt 2 must resume via HTTP Range")
        XCTAssertNil(
            weightRequests.last?.value(forHTTPHeaderField: "Range"),
            "attempt 3 after purge must perform a clean full download")
    }

    // MARK: - Shared URLSession, per-task delegate isolation, and NetworkActivity.observer

    func testConcurrentStreamDownloadsIsolatePerTaskDelegatesWithoutCrossTalk() async throws {
        let workDir = try makeTempDir("stream-concurrent-stub")
        defer { try? FileManager.default.removeItem(at: workDir) }

        let count = 6
        var expected: [(url: URL, dest: URL, body: Data)] = []
        for i in 0..<count {
            let url = try XCTUnwrap(
                URL(string: "https://hardening-stub.test/concurrent/file-\(i).bin"))
            let body = Data(String(repeating: "PAYLOAD-\(i)-", count: 64 + i * 17).utf8)
            HardeningStubURLProtocol.setFile(url: url.absoluteString, body: body, etag: "\"f\(i)\"")
            expected.append((url, workDir.appendingPathComponent("file-\(i).bin"), body))
        }

        let entries = expected
        try await withThrowingTaskGroup(of: Void.self) { group in
            for entry in entries {
                group.addTask {
                    let config = URLSessionConfiguration.ephemeral
                    config.protocolClasses = [HardeningStubURLProtocol.self]
                    let response = try await FileDownloader.streamDownload(
                        request: URLRequest(url: entry.url),
                        to: entry.dest,
                        path: entry.dest.lastPathComponent,
                        configuration: config
                    )
                    XCTAssertEqual(response.statusCode, 200)
                }
            }
            try await group.waitForAll()
        }

        for entry in expected {
            XCTAssertEqual(
                try Data(contentsOf: entry.dest), entry.body,
                "concurrent per-task delegates must never cross-talk for \(entry.dest.lastPathComponent)"
            )
        }
    }

    func testStreamDownloadReportsToNetworkActivityObserverWithStubConfiguration() async throws {
        let workDir = try makeTempDir("stream-activity-stub")
        defer { try? FileManager.default.removeItem(at: workDir) }

        let testID = UUID().uuidString
        let url = try XCTUnwrap(
            URL(string: "https://hardening-stub.test/\(testID)/failing.bin"))
        HardeningStubURLProtocol.setFailure(
            url: url.absoluteString, error: URLError(.cannotConnectToHost))

        let recorder = NetworkActivityRecorder()
        let previousObserver = NetworkActivity.observer
        NetworkActivity.observer = { request in
            if request.url?.absoluteString == url.absoluteString {
                recorder.append(request)
            }
        }
        defer { NetworkActivity.observer = previousObserver }

        let dest = workDir.appendingPathComponent("failing.bin")
        do {
            _ = try await FileDownloader.streamDownload(
                request: URLRequest(url: url),
                to: dest,
                path: "failing.bin",
                configuration: stubConfiguration
            )
            XCTFail("expected URLError(.cannotConnectToHost)")
        } catch let error as URLError {
            XCTAssertEqual(error.code, .cannotConnectToHost)
        }

        let events = recorder.snapshot()
        XCTAssertEqual(
            events.count, 1,
            "StreamingDownloadDelegate must report task metrics to NetworkActivity.observer")
        XCTAssertEqual(events.first?.url, url)
        XCTAssertNotNil(events.first?.errorDescription)
    }

    #if canImport(Darwin)
    func testConcurrentSharedSessionStreamDownloadsReportNetworkActivityOncePerTask() async throws {
        let workDir = try makeTempDir("stream-shared-session")
        defer { try? FileManager.default.removeItem(at: workDir) }

        var routes: [String: Data] = [:]
        for i in 0..<5 {
            routes["/file-\(i).bin"] = Data(
                String(repeating: "SHARED-\(i)-", count: 80 + i * 23).utf8)
        }

        let server: LoopbackHTTPServer
        do {
            server = try LoopbackHTTPServer(routes: routes)
        } catch {
            throw XCTSkip("Loopback socket unavailable in this environment: \(error)")
        }
        defer { server.stop() }

        let prefix = "http://127.0.0.1:\(server.port)/"
        let recorder = NetworkActivityRecorder()
        let previousObserver = NetworkActivity.observer
        NetworkActivity.observer = { request in
            if request.url?.absoluteString.hasPrefix(prefix) == true {
                recorder.append(request)
            }
        }
        defer { NetworkActivity.observer = previousObserver }

        // 4 concurrent downloads on the production shared `HFClient.session` (`configuration: nil`).
        let concurrentItems: [(url: URL, dest: URL, body: Data)] = try (0..<4).map { i in
            let path = "/file-\(i).bin"
            let url = try XCTUnwrap(URL(string: "http://127.0.0.1:\(server.port)\(path)"))
            let body = try XCTUnwrap(routes[path])
            return (url, workDir.appendingPathComponent("file-\(i).bin"), body)
        }

        try await withThrowingTaskGroup(of: Void.self) { group in
            for item in concurrentItems {
                group.addTask {
                    let response = try await FileDownloader.streamDownload(
                        request: URLRequest(url: item.url),
                        to: item.dest,
                        path: item.dest.lastPathComponent,
                        configuration: nil
                    )
                    XCTAssertEqual(response.statusCode, 200)
                }
            }
            try await group.waitForAll()
        }

        for item in concurrentItems {
            XCTAssertEqual(try Data(contentsOf: item.dest), item.body)
        }

        // Follow-up download proves `HFClient.session` was NOT invalidated.
        let followUpURL = try XCTUnwrap(
            URL(string: "http://127.0.0.1:\(server.port)/file-4.bin"))
        let followUpDest = workDir.appendingPathComponent("file-4.bin")
        let followUpBody = try XCTUnwrap(routes["/file-4.bin"])
        let followUpResponse = try await FileDownloader.streamDownload(
            request: URLRequest(url: followUpURL),
            to: followUpDest,
            path: "file-4.bin",
            configuration: nil
        )
        XCTAssertEqual(followUpResponse.statusCode, 200)
        XCTAssertEqual(try Data(contentsOf: followUpDest), followUpBody)

        let events = recorder.snapshot()
        XCTAssertEqual(
            events.count, 5,
            "each shared-session streamDownload must report exactly once to NetworkActivity.observer")
        let reportedPaths = Set(events.compactMap { $0.url?.path })
        XCTAssertEqual(reportedPaths, Set(routes.keys))
        for event in events {
            XCTAssertEqual(event.statusCode, 200)
            XCTAssertNil(event.errorDescription)
            if let path = event.url?.path, let body = routes[path] {
                XCTAssertEqual(event.responseBytes, body.count)
            }
        }
    }
    #endif
}

// MARK: - Test Support

private final class AttemptCounter: Sendable {
    private let value = OSAllocatedUnfairLock<Int>(initialState: 0)

    func increment() -> Int {
        value.withLock { count in
            count += 1
            return count
        }
    }

    var count: Int { value.withLock { $0 } }
}

private final class NetworkActivityRecorder: Sendable {
    private let items = OSAllocatedUnfairLock<[NetworkActivity.Request]>(initialState: [])

    func append(_ request: NetworkActivity.Request) {
        items.withLock { $0.append(request) }
    }

    func snapshot() -> [NetworkActivity.Request] {
        items.withLock { $0 }
    }
}

/// Thread-safe URLProtocol stub supporting JSON tree listings, range-aware
/// multi-chunk file responses, and scripted transport errors.
final class HardeningStubURLProtocol: URLProtocol {

    struct TreeEntry: Encodable, Sendable {
        let path: String
        let type: String
        let size: Int?

        static func directory(_ path: String) -> TreeEntry {
            TreeEntry(path: path, type: "directory", size: nil)
        }

        static func file(_ path: String, size: Int) -> TreeEntry {
            TreeEntry(path: path, type: "file", size: size)
        }
    }

    private enum Route: Sendable {
        case json(Data)
        case file(body: Data, etag: String)
        case failure(URLError)
    }

    private struct Storage: Sendable {
        var routes: [String: Route] = [:]
        var requests: [URLRequest] = []
    }

    private static let storage = OSAllocatedUnfairLock<Storage>(initialState: Storage())

    static func reset() {
        storage.withLock { $0 = Storage() }
    }

    static func setTree(url: String, items: [TreeEntry]) throws {
        let data = try JSONEncoder().encode(items)
        storage.withLock { $0.routes[url] = .json(data) }
    }

    static func setFile(url: String, body: Data, etag: String) {
        storage.withLock { $0.routes[url] = .file(body: body, etag: etag) }
    }

    static func setFailure(url: String, error: URLError) {
        storage.withLock { $0.routes[url] = .failure(error) }
    }

    static func recordedRequests() -> [URLRequest] {
        storage.withLock { $0.requests }
    }

    private static func route(recording request: URLRequest) -> Route? {
        storage.withLock { state in
            state.requests.append(request)
            guard let url = request.url?.absoluteString else { return nil }
            return state.routes[url]
        }
    }

    override static func canInit(with request: URLRequest) -> Bool { true }
    override static func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url, let route = Self.route(recording: request) else {
            client?.urlProtocol(self, didFailWithError: URLError(.unsupportedURL))
            return
        }

        switch route {
        case .failure(let error):
            client?.urlProtocol(self, didFailWithError: error)

        case .json(let data):
            guard
                let response = HTTPURLResponse(
                    url: url, statusCode: 200, httpVersion: "HTTP/1.1",
                    headerFields: [
                        "Content-Type": "application/json",
                        "Content-Length": String(data.count),
                    ])
            else {
                client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
                return
            }
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)

        case .file(let body, let etag):
            var offset = 0
            if let range = request.value(forHTTPHeaderField: "Range"),
                range.hasPrefix("bytes="), range.hasSuffix("-"),
                let start = Int(range.dropFirst("bytes=".count).dropLast()),
                start > 0, start < body.count
            {
                let ifRange = request.value(forHTTPHeaderField: "If-Range")
                if ifRange == nil || ifRange == etag {
                    offset = start
                }
            }

            let slice = Data(body.suffix(from: offset))
            var headers: [String: String] = [
                "ETag": etag,
                "Content-Length": String(slice.count),
            ]
            let status: Int
            if offset > 0 {
                status = 206
                headers["Content-Range"] = "bytes \(offset)-\(body.count - 1)/\(body.count)"
            } else {
                status = 200
            }

            guard
                let response = HTTPURLResponse(
                    url: url, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)
            else {
                client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
                return
            }
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            // Deliver in two chunks to exercise streaming multi-chunk delegate callbacks.
            let mid = slice.count / 2
            if mid > 0 {
                client?.urlProtocol(self, didLoad: Data(slice.prefix(mid)))
                client?.urlProtocol(self, didLoad: Data(slice.dropFirst(mid)))
            } else if !slice.isEmpty {
                client?.urlProtocol(self, didLoad: slice)
            }
            client?.urlProtocolDidFinishLoading(self)
        }
    }

    override func stopLoading() {}
}

#if canImport(Darwin)
/// Minimal ephemeral loopback HTTP/1.1 server for exercising `HFClient.session`
/// (`configuration: nil`) and real `.networkLoad` `URLSessionTaskMetrics`
/// without any external network traffic.
private final class LoopbackHTTPServer: Sendable {
    enum ServerError: Error {
        case socketFailed(Int32)
        case bindFailed(Int32)
        case listenFailed(Int32)
        case getsocknameFailed(Int32)
    }

    let port: UInt16
    private let routes: [String: Data]
    private let stopped = OSAllocatedUnfairLock<Bool>(initialState: false)
    private let acceptGroup = DispatchGroup()

    init(routes: [String: Data]) throws {
        self.routes = routes

        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw ServerError.socketFailed(errno) }

        var reuse: Int32 = 1
        _ = Darwin.setsockopt(
            fd, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr = in_addr(s_addr: UInt32(0x7f00_0001).bigEndian)

        let bindResult: Int32 = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindResult == 0 else {
            let err = errno
            Darwin.close(fd)
            throw ServerError.bindFailed(err)
        }

        guard Darwin.listen(fd, 16) == 0 else {
            let err = errno
            Darwin.close(fd)
            throw ServerError.listenFailed(err)
        }

        var boundAddr = sockaddr_in()
        var boundLen = socklen_t(MemoryLayout<sockaddr_in>.size)
        let nameResult: Int32 = withUnsafeMutablePointer(to: &boundAddr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.getsockname(fd, $0, &boundLen)
            }
        }
        guard nameResult == 0 else {
            let err = errno
            Darwin.close(fd)
            throw ServerError.getsocknameFailed(err)
        }
        self.port = UInt16(bigEndian: boundAddr.sin_port)

        acceptGroup.enter()
        let acceptQueue = DispatchQueue(label: "com.fluidaudio.test.loopback-accept")
        let routesSnapshot = routes
        let stoppedLock = stopped
        let group = acceptGroup
        acceptQueue.async {
            defer {
                Darwin.close(fd)
                group.leave()
            }
            while !stoppedLock.withLock({ $0 }) {
                var pfd = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                let ready = Darwin.poll(&pfd, 1, 50)
                if ready > 0 && (pfd.revents & Int16(POLLIN)) != 0 {
                    let clientFD = Darwin.accept(fd, nil, nil)
                    if clientFD >= 0 {
                        DispatchQueue.global().async {
                            Self.handleClient(fd: clientFD, routes: routesSnapshot)
                        }
                    }
                }
            }
        }
    }

    func stop() {
        stopped.withLock { $0 = true }
        acceptGroup.wait()
    }

    private static func handleClient(fd: Int32, routes: [String: Data]) {
        defer { Darwin.close(fd) }
        var noSigPipe: Int32 = 1
        _ = Darwin.setsockopt(
            fd, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))

        var buffer = [UInt8](repeating: 0, count: 4096)
        var requestData = Data()
        let headerTerminator = Data("\r\n\r\n".utf8)
        while requestData.range(of: headerTerminator) == nil && requestData.count < 16384 {
            let n = Darwin.read(fd, &buffer, buffer.count)
            if n <= 0 { break }
            requestData.append(contentsOf: buffer[..<n])
        }

        let firstLine =
            String(decoding: requestData, as: UTF8.self).components(separatedBy: "\r\n").first ?? ""
        let parts = firstLine.split(separator: " ")
        let path = parts.count >= 2 ? String(parts[1]) : "/"

        let responseData: Data
        if let body = routes[path] {
            let header =
                "HTTP/1.1 200 OK\r\nContent-Length: \(body.count)\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
            var full = Data(header.utf8)
            full.append(body)
            responseData = full
        } else {
            responseData = Data(
                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".utf8)
        }

        responseData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var sent = 0
            while sent < raw.count {
                let written = Darwin.write(fd, base.advanced(by: sent), raw.count - sent)
                if written <= 0 { break }
                sent += written
            }
        }
        _ = Darwin.shutdown(fd, SHUT_WR)
    }
}
#endif
