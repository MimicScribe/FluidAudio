@preconcurrency import CoreML
import Accelerate
import Foundation

/// Container for the Nemotron 3 Diarization CoreML model and the learned silence embedding.
///
/// Download with `loadFromHuggingFace`, or point `load` at a local directory holding the
/// variant's `.mlmodelc` (or `.mlpackage`) and `learnable_sil_emb.bin` (512 float32,
/// little-endian).
public struct Nemotron3Models {
    public let model: MLModel
    /// Learned silence embedding, [512]. Used for disabled frames during cache compression.
    public let silenceEmbedding: [Float]
    /// FeatureStacking projection, [1024, 512] row-major (W^T). Split-graph mode only.
    public let preEncodeProjection: [Float]?
    public let compilationDuration: TimeInterval

    private let chunkArray: MLMultiArray
    private let chunkLengthArray: MLMultiArray
    private let spkcacheArray: MLMultiArray
    private let spkcacheLengthArray: MLMultiArray
    private let fifoArray: MLMultiArray
    private let fifoLengthArray: MLMultiArray
    private let packedArray: MLMultiArray?
    private let attnBiasArray: MLMultiArray?
    private let outputMaskArray: MLMultiArray?
    private let monolithicInputs: MLDictionaryFeatureProvider
    private let splitInputs: MLDictionaryFeatureProvider?
    private let memoryOptimizer: ANEMemoryOptimizer

    /// Preallocated output backings (contiguous, in the model's declared output type).
    /// Reusing them removes the per-call output IOSurface allocation — the root cause of
    /// pool exhaustion on long ANE runs — and shaves per-call marshaling overhead.
    private let predsBacking: MLMultiArray
    private let hiresBacking: MLMultiArray
    private let embsBacking: MLMultiArray?
    private let predictionOptions: MLPredictionOptions
    private let unbackedPredictionOptions = MLPredictionOptions()
    internal let outputBackingsPolicy = OutputBackingsPolicy()

    private static let logger = AppLogger(category: "Nemotron3Models")

    public init(
        config: Nemotron3Config,
        model: MLModel,
        silenceEmbedding: [Float],
        preEncodeProjection: [Float]? = nil,
        compilationDuration: TimeInterval = 0
    ) throws {
        self.model = model
        self.silenceEmbedding = silenceEmbedding
        self.preEncodeProjection = preEncodeProjection
        self.compilationDuration = compilationDuration

        self.memoryOptimizer = .init()
        self.chunkArray = try memoryOptimizer.createAlignedArray(
            shape: [1, NSNumber(value: config.inputChunkMelFrames), NSNumber(value: config.melFeatures)],
            dataType: .float32)
        self.spkcacheArray = try memoryOptimizer.createAlignedArray(
            shape: [1, NSNumber(value: config.spkcacheLen), NSNumber(value: config.preEncoderDims)],
            dataType: .float32)
        self.fifoArray = try memoryOptimizer.createAlignedArray(
            shape: [1, NSNumber(value: config.fifoLen), NSNumber(value: config.preEncoderDims)],
            dataType: .float32)
        self.chunkLengthArray = try memoryOptimizer.createAlignedArray(shape: [1], dataType: .int32)
        self.spkcacheLengthArray = try memoryOptimizer.createAlignedArray(shape: [1], dataType: .int32)
        self.fifoLengthArray = try memoryOptimizer.createAlignedArray(shape: [1], dataType: .int32)
        self.monolithicInputs = try MLDictionaryFeatureProvider(dictionary: [
            "chunk": MLFeatureValue(multiArray: chunkArray),
            "chunk_lengths": MLFeatureValue(multiArray: chunkLengthArray),
            "spkcache": MLFeatureValue(multiArray: spkcacheArray),
            "spkcache_lengths": MLFeatureValue(multiArray: spkcacheLengthArray),
            "fifo": MLFeatureValue(multiArray: fifoArray),
            "fifo_lengths": MLFeatureValue(multiArray: fifoLengthArray),
        ])
        if config.splitGraph {
            let t = config.packedFrames
            // packed's innermost dim (512) is tile-aligned, so the aligned array is
            // contiguous. The mask inputs are NOT: the aligned helper pads innermost
            // dims to tile boundaries (output_mask [1,T,1] would get row stride 16,
            // scrambling linear writes) — use plain contiguous MLMultiArrays for them.
            let packed = try memoryOptimizer.createAlignedArray(
                shape: [1, NSNumber(value: t), NSNumber(value: config.preEncoderDims)],
                dataType: .float32)
            let attnBias = try MLMultiArray(
                shape: [1, 1, 1, NSNumber(value: t)], dataType: .float32)
            let outputMask = try MLMultiArray(
                shape: [1, NSNumber(value: t), 1], dataType: .float32)
            self.packedArray = packed
            self.attnBiasArray = attnBias
            self.outputMaskArray = outputMask
            self.splitInputs = try MLDictionaryFeatureProvider(dictionary: [
                "packed": MLFeatureValue(multiArray: packed),
                "attn_bias": MLFeatureValue(multiArray: attnBias),
                "output_mask": MLFeatureValue(multiArray: outputMask),
            ])
        } else {
            self.packedArray = nil
            self.attnBiasArray = nil
            self.outputMaskArray = nil
            self.splitInputs = nil
        }

        // Typed from the model's output description: some runtimes reject a backing whose
        // type differs from the declared one (#951). Plain MLMultiArrays are contiguous,
        // which also simplifies readback.
        let t = config.inputPackedFrames
        let up = config.upsampleFactor
        let s = config.numSpeakers
        self.predsBacking = try Self.outputBacking(
            model, "speaker_preds", shape: [1, t, s])
        self.hiresBacking = try Self.outputBacking(
            model, "speaker_preds_10ms", shape: [1, t * up, s])
        if config.splitGraph {
            self.embsBacking = nil
        } else {
            self.embsBacking = try Self.outputBacking(
                model, "chunk_pre_encode_embs", shape: [1, config.inputChunkEncFrames, config.preEncoderDims])
        }
        let options = MLPredictionOptions()
        var backings: [String: MLMultiArray] = [
            "speaker_preds": predsBacking,
            "speaker_preds_10ms": hiresBacking,
        ]
        if let embsBacking { backings["chunk_pre_encode_embs"] = embsBacking }
        options.outputBackings = backings
        self.predictionOptions = options
    }

    /// Contiguous backing for `name` in its declared output type.
    static func outputBacking(_ model: MLModel, _ name: String, shape: [Int]) throws -> MLMultiArray {
        try outputBacking(
            declaredType: model.modelDescription.outputDescriptionsByName[name]?.multiArrayConstraint?.dataType,
            shape: shape)
    }

    /// Contiguous backing of `declaredType` (fp16 if the model declares none).
    static func outputBacking(declaredType: MLMultiArrayDataType?, shape: [Int]) throws -> MLMultiArray {
        try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: declaredType ?? .float16)
    }

    /// Load from a local models directory holding `config.modelFileName` (or its
    /// `.mlpackage`) plus `learnable_sil_emb.bin` (and `pre_encode_proj_t.bin` for
    /// split-graph presets).
    public static func load(
        config: Nemotron3Config,
        directory: URL,
        computeUnits: MLComputeUnits = .all
    ) async throws -> Nemotron3Models {
        try await load(
            config: config,
            modelURL: directory.appendingPathComponent(config.modelFileName),
            assetsDirectory: directory,
            computeUnits: computeUnits)
    }

    /// Download the preset's bundle from `FluidInference/nemotron-3-diarization-coreml`
    /// (if not cached) and load it.
    ///
    /// Layout under `cacheDirectory` (default `~/Library/Application Support/FluidAudio/Models`):
    /// `nemotron-3-diarization/{monolithic/v2,split}/<bundle>.mlmodelc` plus the root `.bin` assets.
    /// Only the requested preset's bundle is fetched.
    public static func loadFromHuggingFace(
        config: Nemotron3Config,
        cacheDirectory: URL? = nil,
        computeUnits: MLComputeUnits = .all,
        progressHandler: ProgressHandler? = nil
    ) async throws -> Nemotron3Models {
        let repo = Repo.nemotron3Diarization
        let base =
            cacheDirectory
            ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("FluidAudio/Models")
        let repoDirectory = base.appendingPathComponent(repo.folderName)
        let bundlePath = "\(config.hubSubdirectory)/\(config.modelFileName)"
        let modelURL = repoDirectory.appendingPathComponent(bundlePath)
        let fm = FileManager.default

        // Drop a cache built from a superseded checkpoint before looking at what is on
        // disk. The bundles are keyed by preset name, not by weights, so a client holding
        // (say) the Nemotron 3 preview would pass every presence check below and keep
        // serving the old model indefinitely with no error.
        try discardStaleCache(at: repoDirectory)

        // A compiled bundle is complete once its layout is valid (non-empty coremldata.bin
        // and no leftover .partial files); partial downloads resume file-by-file inside
        // `download(subdirectory:)`.
        if !ModelCache.isCacheComplete(at: repoDirectory, requiredFiles: [bundlePath]) {
            logger.info("Downloading \(bundlePath) from \(repo.remotePath)...")
            try await ModelHub.download(
                repo, subdirectory: bundlePath, to: repoDirectory, progressHandler: progressHandler)
        }

        var assets = [ModelNames.Nemotron3.silenceEmbeddingFile]
        if config.splitGraph { assets.append(ModelNames.Nemotron3.preEncodeProjectionFile) }
        let missing = Set(assets.filter { !fm.fileExists(atPath: repoDirectory.appendingPathComponent($0).path) })
        if !missing.isEmpty {
            // Root listing with everything but the wanted files skipped (directories are
            // pruned before recursion, so the bundles are never re-listed).
            try await ModelHub.download(
                repo, subdirectory: "", to: repoDirectory, progressHandler: nil,
                shouldSkip: { !missing.contains($0) })
        }

        // Only now that the bundle and assets are both present does the cache represent a
        // complete copy of this weights version; an interrupted download leaves no marker
        // and is retried from scratch next time.
        try? Data((ModelNames.Nemotron3.weightsVersion + "\n").utf8).write(
            to: repoDirectory.appendingPathComponent(ModelNames.Nemotron3.weightsVersionFile), options: .atomic)

        return try await load(
            config: config, modelURL: modelURL, assetsDirectory: repoDirectory, computeUnits: computeUnits)
    }

    /// Remove a cached download that predates `ModelNames.Nemotron3.weightsVersion`.
    ///
    /// Caches written before markers existed have no marker at all and are treated as
    /// stale, which costs one re-download per client and is the only safe reading: the
    /// files could be from any earlier checkpoint.
    static func discardStaleCache(at repoDirectory: URL) throws {
        let fm = FileManager.default
        guard fm.fileExists(atPath: repoDirectory.path) else { return }

        let marker = repoDirectory.appendingPathComponent(ModelNames.Nemotron3.weightsVersionFile)
        let cached = (try? String(contentsOf: marker, encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard cached != ModelNames.Nemotron3.weightsVersion else { return }

        logger.info(
            "Cached Nemotron 3 models are from \(cached ?? "an earlier release"); replacing with \(ModelNames.Nemotron3.weightsVersion)."
        )
        try fm.removeItem(at: repoDirectory)
    }

    private static func load(
        config: Nemotron3Config,
        modelURL requestedModelURL: URL,
        assetsDirectory directory: URL,
        computeUnits: MLComputeUnits
    ) async throws -> Nemotron3Models {
        let start = Date()

        var modelURL = requestedModelURL
        if !FileManager.default.fileExists(atPath: modelURL.path) {
            // Fall back to the uncompiled mlpackage next to the expected mlmodelc.
            let packageURL = modelURL.deletingPathExtension().appendingPathExtension("mlpackage")
            guard FileManager.default.fileExists(atPath: packageURL.path) else {
                throw Nemotron3Error.modelLoadFailed(
                    "Neither \(config.modelFileName) nor its .mlpackage found at \(modelURL.deletingLastPathComponent().path)"
                )
            }
            modelURL = try await MLModel.compileModel(at: packageURL)
        }

        let mlConfig = MLModelConfiguration()
        mlConfig.computeUnits = computeUnits
        let model = try MLModel(contentsOf: modelURL, configuration: mlConfig)

        let silURL = directory.appendingPathComponent(ModelNames.Nemotron3.silenceEmbeddingFile)
        guard let silData = try? Data(contentsOf: silURL) else {
            throw Nemotron3Error.modelLoadFailed("Missing learnable_sil_emb.bin in \(directory.path)")
        }
        let silCount = silData.count / MemoryLayout<Float>.size
        guard silCount == config.preEncoderDims else {
            throw Nemotron3Error.modelLoadFailed(
                "learnable_sil_emb.bin has \(silCount) floats, expected \(config.preEncoderDims)")
        }
        let silenceEmbedding = silData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }

        var projection: [Float]? = nil
        if config.splitGraph {
            let projURL = directory.appendingPathComponent(ModelNames.Nemotron3.preEncodeProjectionFile)
            guard let projData = try? Data(contentsOf: projURL),
                projData.count == 1024 * 512 * MemoryLayout<Float>.size
            else {
                throw Nemotron3Error.modelLoadFailed(
                    "Split-graph mode requires pre_encode_proj_t.bin ([1024,512] fp32) in \(directory.path)")
            }
            projection = projData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }

        let duration = Date().timeIntervalSince(start)
        logger.info("Loaded Nemotron 3 diarization model in \(String(format: "%.2f", duration))s")
        return try Nemotron3Models(
            config: config, model: model, silenceEmbedding: silenceEmbedding,
            preEncodeProjection: projection, compilationDuration: duration)
    }

    // MARK: - Split-graph inference

    /// Run one streaming step through the split graph: host does feature stacking, the
    /// 1024->512 projection, state packing, and mask construction; the model is the pure
    /// transformer+head. Returns the same `Output` contract (chunk embeddings host-computed).
    public func runSplit(
        chunk: [Float],
        chunkLength: Int,
        state: Nemotron3StreamingState,
        config: Nemotron3Config
    ) throws -> Output {
        let exec = try executeSplit(
            chunk: chunk, chunkLength: chunkLength, state: state, config: config)
        let tReadback = Date()
        return Output(
            predictions: Self.floats(from: exec.predsArray),
            highResPredictions: Self.floats(from: exec.hiresArray),
            chunkEmbeddings: exec.chunkEmbs,
            chunkLength: exec.encLen,
            inputPrepSeconds: exec.inputPrepSeconds,
            predictSeconds: exec.predictSeconds,
            readbackSeconds: Date().timeIntervalSince(tReadback)
        )
    }

    /// Run one streaming step through the split graph, reading back only the rows consumed
    /// by `Nemotron3StateUpdater.updateCore`: valid `predictions` rows from 0 and core-only
    /// `highResPredictions` and `chunkEmbeddings`.
    func runSplitCore(
        chunk: [Float],
        chunkLength: Int,
        state: Nemotron3StreamingState,
        config: Nemotron3Config,
        lc: Int,
        rc: Int
    ) throws -> Output {
        let exec = try executeSplit(
            chunk: chunk, chunkLength: chunkLength, state: state, config: config)
        let tReadback = Date()
        let coreLen = Nemotron3StateUpdater.coreEncFrames(
            chunkEncLength: exec.encLen, lc: lc, rc: rc, config: config)
        let predsRowEnd = state.spkcacheLength + state.fifoLength + lc + coreLen
        let hiRowStart = (state.spkcacheLength + state.fifoLength + lc) * config.upsampleFactor
        let hiRowEnd = hiRowStart + coreLen * config.upsampleFactor
        let d = config.preEncoderDims
        let coreEmbs =
            coreLen > 0
            ? Array(exec.chunkEmbs[(lc * d)..<((lc + coreLen) * d)])
            : []
        return Output(
            predictions: Self.floats(from: exec.predsArray, rowRange: 0..<predsRowEnd),
            highResPredictions: Self.floats(from: exec.hiresArray, rowRange: hiRowStart..<hiRowEnd),
            chunkEmbeddings: coreEmbs,
            chunkLength: exec.encLen,
            inputPrepSeconds: exec.inputPrepSeconds,
            predictSeconds: exec.predictSeconds,
            readbackSeconds: Date().timeIntervalSince(tReadback)
        )
    }

    private func executeSplit(
        chunk: [Float],
        chunkLength: Int,
        state: Nemotron3StreamingState,
        config: Nemotron3Config
    ) throws -> (
        predsArray: MLMultiArray,
        hiresArray: MLMultiArray,
        chunkEmbs: [Float],
        encLen: Int,
        inputPrepSeconds: Double,
        predictSeconds: Double
    ) {
        guard let packedArray, let attnBiasArray, let outputMaskArray,
            let splitInputs, let projection = preEncodeProjection
        else {
            throw Nemotron3Error.invalidState("runSplit called on a non-split configuration")
        }
        let d = config.preEncoderDims
        let sub = config.subsamplingFactor
        let t = config.packedFrames

        var tStage = Date()
        // Feature stacking is a pure reshape of the zero-padded fixed-size mel buffer:
        // [mel, 128] row-major == [mel/8, 1024]. Project with one sgemm.
        let encCapacity = config.chunkMelFrames / sub
        var chunkEmbs = [Float](repeating: 0, count: encCapacity * d)
        chunk.withUnsafeBufferPointer { src in
            chunkEmbs.withUnsafeMutableBufferPointer { dst in
                projection.withUnsafeBufferPointer { proj in
                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        Int32(encCapacity), Int32(d), Int32(1024),
                        1.0, src.baseAddress, Int32(1024),
                        proj.baseAddress, Int32(d),
                        0.0, dst.baseAddress, Int32(d))
                }
            }
        }
        let encLen = (chunkLength + sub - 1) / sub

        // Pack [spkcache | fifo | chunk] valid frames, zero-pad, build masks.
        let packedPtr = packedArray.dataPointer.bindMemory(to: Float.self, capacity: t * d)
        var pos = 0
        for (buffer, n) in [
            (state.spkcache, state.spkcacheLength), (state.fifo, state.fifoLength),
            (chunkEmbs, encLen),
        ] {
            buffer.withUnsafeBufferPointer { src in
                if n > 0, let srcBase = src.baseAddress {
                    packedPtr.advanced(by: pos * d).update(from: srcBase, count: n * d)
                }
            }
            pos += n
        }
        if pos < t {
            packedPtr.advanced(by: pos * d).update(repeating: 0, count: (t - pos) * d)
        }
        let biasPtr = attnBiasArray.dataPointer.bindMemory(to: Float.self, capacity: t)
        let maskPtr = outputMaskArray.dataPointer.bindMemory(to: Float.self, capacity: t)
        biasPtr.update(repeating: 0, count: pos)
        biasPtr.advanced(by: pos).update(repeating: -30000.0, count: t - pos)
        maskPtr.update(repeating: 1, count: pos)
        maskPtr.advanced(by: pos).update(repeating: 0, count: t - pos)
        let inputPrepSeconds = Date().timeIntervalSince(tStage)

        tStage = Date()
        let output = try predict(splitInputs)
        let predictSeconds = Date().timeIntervalSince(tStage)

        let predsArray = output.featureValue(for: "speaker_preds")?.multiArrayValue ?? predsBacking
        let hiresArray = output.featureValue(for: "speaker_preds_10ms")?.multiArrayValue ?? hiresBacking
        return (predsArray, hiresArray, chunkEmbs, encLen, inputPrepSeconds, predictSeconds)
    }

    /// Predict with the preallocated output backings. On transient failure, retry
    /// without backings for that call; only disable backings permanently after
    /// `OutputBackingsPolicy.maxConsecutiveBackingFailures` consecutive backing-only
    /// failures (e.g. after a failed ANE compile on M3 Max, #951).
    private func predict(_ inputs: MLFeatureProvider) throws -> MLFeatureProvider {
        guard !predictionOptions.outputBackings.isEmpty else {
            return try model.prediction(from: inputs, options: unbackedPredictionOptions)
        }
        return try outputBackingsPolicy.attempt(
            backed: {
                try model.prediction(from: inputs, options: predictionOptions)
            },
            unbacked: {
                try model.prediction(from: inputs, options: unbackedPredictionOptions)
            },
            onBackingFallback: { errorDescription, failures, disabled in
                if disabled {
                    Self.logger.warning(
                        "Output backings permanently disabled after \(failures) consecutive failures (\(errorDescription)); retried without them"
                    )
                } else {
                    Self.logger.warning(
                        "Output backings failure \(failures)/\(OutputBackingsPolicy.maxConsecutiveBackingFailures) (\(errorDescription)); retried without them"
                    )
                }
            }
        )
    }

    // MARK: - Inference

    public struct Output {
        /// 80 ms packed predictions [spkcacheLen + fifoLen + chunkEncFrames, 8] flattened.
        public let predictions: [Float]
        /// 10 ms packed predictions [(spkcacheLen + fifoLen + chunkEncFrames) * 8, 8] flattened.
        public let highResPredictions: [Float]
        /// Chunk pre-encode embeddings [chunkEncFrames, 512] flattened.
        public let chunkEmbeddings: [Float]
        /// Valid encoder frames in `chunkEmbeddings`.
        public let chunkLength: Int
        /// Per-call wall time split: input tensor copies, CoreML predict, output readback.
        public let inputPrepSeconds: Double
        public let predictSeconds: Double
        public let readbackSeconds: Double
    }

    /// Run one streaming step.
    ///
    /// - Parameters:
    ///   - chunk: Mel features [chunkMelFrames * 128] flattened (zero-padded to capacity).
    ///   - chunkLength: Valid mel frames.
    ///   - state: Current streaming state (read-only here).
    public func run(
        chunk: [Float],
        chunkLength: Int,
        state: Nemotron3StreamingState,
        config: Nemotron3Config
    ) throws -> Output {
        let exec = try executeMonolithic(chunk: chunk, chunkLength: chunkLength, state: state)
        let tReadback = Date()
        let preds = Self.floats(from: exec.predsArray)
        let hires = Self.floats(from: exec.hiresArray)
        let embs = Self.floats(from: exec.embsArray)
        // Advisory only: on GPU-scheduled graphs its fp16 floor_div can be off by one for
        // large offline chunks, so derive the valid length host-side instead.
        let chunkEncLength = (chunkLength + config.subsamplingFactor - 1) / config.subsamplingFactor

        return Output(
            predictions: preds,
            highResPredictions: hires,
            chunkEmbeddings: embs,
            chunkLength: chunkEncLength,
            inputPrepSeconds: exec.inputPrepSeconds,
            predictSeconds: exec.predictSeconds,
            readbackSeconds: Date().timeIntervalSince(tReadback)
        )
    }

    /// Run one streaming step, reading back only the rows consumed by
    /// `Nemotron3StateUpdater.updateCore`: valid `predictions` rows from 0 and core-only
    /// `highResPredictions` and `chunkEmbeddings`.
    func runCore(
        chunk: [Float],
        chunkLength: Int,
        state: Nemotron3StreamingState,
        config: Nemotron3Config,
        lc: Int,
        rc: Int
    ) throws -> Output {
        let exec = try executeMonolithic(chunk: chunk, chunkLength: chunkLength, state: state)
        let tReadback = Date()
        // Advisory only: on GPU-scheduled graphs its fp16 floor_div can be off by one for
        // large offline chunks, so derive the valid length host-side instead.
        let chunkEncLength = (chunkLength + config.subsamplingFactor - 1) / config.subsamplingFactor
        let coreLen = Nemotron3StateUpdater.coreEncFrames(
            chunkEncLength: chunkEncLength, lc: lc, rc: rc, config: config)
        let predsRowEnd = state.spkcacheLength + state.fifoLength + lc + coreLen
        let hiRowStart = (state.spkcacheLength + state.fifoLength + lc) * config.upsampleFactor
        let hiRowEnd = hiRowStart + coreLen * config.upsampleFactor

        let preds = Self.floats(from: exec.predsArray, rowRange: 0..<predsRowEnd)
        let hires = Self.floats(from: exec.hiresArray, rowRange: hiRowStart..<hiRowEnd)
        let embs = Self.floats(from: exec.embsArray, rowRange: lc..<(lc + coreLen))

        return Output(
            predictions: preds,
            highResPredictions: hires,
            chunkEmbeddings: embs,
            chunkLength: chunkEncLength,
            inputPrepSeconds: exec.inputPrepSeconds,
            predictSeconds: exec.predictSeconds,
            readbackSeconds: Date().timeIntervalSince(tReadback)
        )
    }

    private func executeMonolithic(
        chunk: [Float],
        chunkLength: Int,
        state: Nemotron3StreamingState
    ) throws -> (
        predsArray: MLMultiArray,
        hiresArray: MLMultiArray,
        embsArray: MLMultiArray,
        inputPrepSeconds: Double,
        predictSeconds: Double
    ) {
        var tStage = Date()
        memoryOptimizer.optimizedCopy(from: chunk, to: chunkArray, pad: true)
        memoryOptimizer.optimizedCopy(from: state.spkcache, to: spkcacheArray, pad: true)
        memoryOptimizer.optimizedCopy(from: state.fifo, to: fifoArray, pad: true)
        chunkLengthArray.dataPointer.assumingMemoryBound(to: Int32.self).pointee = Int32(chunkLength)
        spkcacheLengthArray.dataPointer.assumingMemoryBound(to: Int32.self).pointee = Int32(state.spkcacheLength)
        fifoLengthArray.dataPointer.assumingMemoryBound(to: Int32.self).pointee = Int32(state.fifoLength)
        let inputPrepSeconds = Date().timeIntervalSince(tStage)

        tStage = Date()
        let output = try predict(monolithicInputs)
        let predictSeconds = Date().timeIntervalSince(tStage)

        // Outputs land in the preallocated backings; fall back to the provider's arrays
        // if the runtime declined a backing (e.g. shape/dtype mismatch on some OS).
        let predsArray = output.featureValue(for: "speaker_preds")?.multiArrayValue ?? predsBacking
        let hiresArray = output.featureValue(for: "speaker_preds_10ms")?.multiArrayValue ?? hiresBacking
        let embsArray =
            output.featureValue(for: "chunk_pre_encode_embs")?.multiArrayValue ?? embsBacking
        guard let embsArray else {
            throw Nemotron3Error.inferenceFailed("Missing chunk_pre_encode_embs output")
        }
        return (predsArray, hiresArray, embsArray, inputPrepSeconds, predictSeconds)
    }

    /// Direct-pointer MLMultiArray -> [Float] copy, honoring strides (reading a strided
    /// array through the contiguous fast path scrambles element order — FluidAudio #612).
    ///
    /// Uses a direct fp16->fp32 conversion into `result` when rows are contiguous
    /// (`rowStride == cols`, zero scratch and zero `vDSP_mmov`), and falls back to bulk
    /// fp16->fp32 conversion + `vDSP_mmov` 2D compaction for padded-row tensors.
    static func floats(from array: MLMultiArray) -> [Float] {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        let count = shape.reduce(1, *)
        guard count > 0 else { return [] }

        // Collapse leading singleton dims to a rows x cols view with unit column stride.
        // All model outputs are [1, R, C]; also handle fully contiguous arrays as one row.
        let rows: Int
        let cols: Int
        let rowStride: Int
        if let last = strides.last, last == 1 {
            if shape.count >= 2, shape.dropLast(2).allSatisfy({ $0 == 1 }) {
                rows = shape[shape.count - 2]
                cols = shape[shape.count - 1]
                rowStride = strides[strides.count - 2]
            } else if strides == (0..<shape.count).map({ d in shape[(d + 1)...].reduce(1, *) }) {
                rows = 1
                cols = count
                rowStride = count
            } else {
                return floatsViaSubscript(array, offset: 0, count: count)
            }
        } else {
            return floatsViaSubscript(array, offset: 0, count: count)
        }

        return extractRows(from: array, cols: cols, rowStride: rowStride, rowStart: 0, rowCount: rows)
    }

    /// Read only `rowRange` (clamped to `0..<rows`) of a `[1..., rows, cols]` `MLMultiArray`.
    static func floats(from array: MLMultiArray, rowRange: Range<Int>) -> [Float] {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        guard shape.count >= 2, shape.dropLast(2).allSatisfy({ $0 == 1 }) else {
            return floats(from: array)
        }
        let rows = shape[shape.count - 2]
        let cols = shape[shape.count - 1]
        let lo = max(0, min(rowRange.lowerBound, rows))
        let hi = max(lo, min(rowRange.upperBound, rows))
        let rowCount = hi - lo
        guard rowCount > 0, cols > 0 else { return [] }

        guard let last = strides.last, last == 1 else {
            return floatsViaSubscript(array, offset: lo * cols, count: rowCount * cols)
        }
        let rowStride = strides[strides.count - 2]
        return extractRows(from: array, cols: cols, rowStride: rowStride, rowStart: lo, rowCount: rowCount)
    }

    private static func extractRows(
        from array: MLMultiArray,
        cols: Int,
        rowStride: Int,
        rowStart: Int,
        rowCount: Int
    ) -> [Float] {
        guard rowCount > 0, cols > 0 else { return [] }
        let outCount = rowCount * cols
        let startElem = rowStart * rowStride
        let spanCount = (rowCount - 1) * rowStride + cols
        var result = [Float](repeating: 0, count: outCount)

        switch array.dataType {
        case .float32:
            let src = array.dataPointer
                .bindMemory(to: Float.self, capacity: startElem + spanCount)
                .advanced(by: startElem)
            result.withUnsafeMutableBufferPointer { dst in
                guard let dstBase = dst.baseAddress else { return }
                if rowStride == cols {
                    dstBase.update(from: src, count: outCount)
                } else {
                    vDSP_mmov(
                        src, dstBase, vDSP_Length(cols), vDSP_Length(rowCount),
                        vDSP_Length(rowStride), vDSP_Length(cols))
                }
            }
        #if arch(arm64)
        case .float16:
            let src = array.dataPointer
                .bindMemory(to: Float16.self, capacity: startElem + spanCount)
                .advanced(by: startElem)
            if rowStride == cols {
                let srcBuffer = UnsafeBufferPointer(start: src, count: outCount)
                result.withUnsafeMutableBufferPointer { dst in
                    vDSP.convertElements(of: srcBuffer, to: &dst)
                }
            } else {
                var scratch = [Float](repeating: 0, count: spanCount)
                let srcBuffer = UnsafeBufferPointer(start: src, count: spanCount)
                scratch.withUnsafeMutableBufferPointer { dst in
                    vDSP.convertElements(of: srcBuffer, to: &dst)
                }
                scratch.withUnsafeBufferPointer { s in
                    result.withUnsafeMutableBufferPointer { dst in
                        guard let sBase = s.baseAddress, let dstBase = dst.baseAddress else { return }
                        vDSP_mmov(
                            sBase, dstBase, vDSP_Length(cols), vDSP_Length(rowCount),
                            vDSP_Length(rowStride), vDSP_Length(cols))
                    }
                }
            }
        #endif
        default:
            return floatsViaSubscript(array, offset: rowStart * cols, count: outCount)
        }
        return result
    }

    private static func floatsViaSubscript(_ array: MLMultiArray, offset: Int, count: Int) -> [Float] {
        var result = [Float](repeating: 0, count: count)
        for i in 0..<count {
            result[i] = array[offset + i].floatValue
        }
        return result
    }
}
