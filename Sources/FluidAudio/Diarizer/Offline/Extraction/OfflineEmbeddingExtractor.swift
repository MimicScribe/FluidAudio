import Accelerate
@preconcurrency import CoreML
import Foundation
import OSLog
import os

/// Cached speaker embedding + the mask that generated it, for skip strategy comparisons.
private struct CachedSpeakerEmbedding {
    let mask: [Float]
    let embedding: [Float]
}

private struct OfflineEmbeddingPending: Sendable {
    let chunkIndex: Int
    let speakerIndex: Int
    let startFrame: Int
    let endFrame: Int
    let frameWeights: [Float]
    let startTime: Double
    let endTime: Double
    let embedding256: [Float]

    init(
        chunkIndex: Int,
        speakerIndex: Int,
        startFrame: Int,
        endFrame: Int,
        frameWeights: [Float],
        startTime: Double,
        endTime: Double,
        embedding256: [Float]
    ) {
        self.chunkIndex = chunkIndex
        self.speakerIndex = speakerIndex
        self.startFrame = startFrame
        self.endFrame = endFrame
        self.frameWeights = frameWeights
        self.startTime = startTime
        self.endTime = endTime
        self.embedding256 = embedding256
    }
}

private struct OfflineChunkBatchInfo: Sendable {
    let chunkIndex: Int
    let chunkOffsetSeconds: Double
    let frameDuration: Double
    let speakerWeights: ArraySlice<Float>
    let numFrames: Int
    let numSpeakers: Int
}

/// Lazy, zero-copy sequence over `SegmentationOutput`'s flat weight buffer so
/// non-streaming extraction reads one chunk slice on demand instead of copying
/// the entire flat buffer up front.
private struct SegmentationOutputChunkSequence: AsyncSequence, Sendable {
    typealias Element = OfflineChunkBatchInfo

    let segmentation: SegmentationOutput
    let defaultWindowDuration: Double

    struct AsyncIterator: AsyncIteratorProtocol {
        let segmentation: SegmentationOutput
        let defaultWindowDuration: Double
        let chunkCount: Int
        var nextIndex: Int = 0

        mutating func next() async -> OfflineChunkBatchInfo? {
            while nextIndex < chunkCount {
                let chunkIndex = nextIndex
                nextIndex += 1
                let slice = segmentation.speakerWeightsSlice(chunk: chunkIndex)
                guard !slice.isEmpty, segmentation.numFrames > 0, segmentation.numSpeakers > 0 else {
                    continue
                }
                let chunkOffsetSeconds =
                    segmentation.chunkOffsets.indices.contains(chunkIndex)
                    ? segmentation.chunkOffsets[chunkIndex]
                    : Double(chunkIndex) * defaultWindowDuration
                return OfflineChunkBatchInfo(
                    chunkIndex: chunkIndex,
                    chunkOffsetSeconds: chunkOffsetSeconds,
                    frameDuration: segmentation.frameDuration,
                    speakerWeights: slice,
                    numFrames: segmentation.numFrames,
                    numSpeakers: segmentation.numSpeakers
                )
            }
            return nil
        }
    }

    func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(
            segmentation: segmentation,
            defaultWindowDuration: defaultWindowDuration,
            chunkCount: segmentation.effectiveSpeakerWeightChunkCount
        )
    }
}

/// Adapts a stream of `SegmentationChunk`s into zero-copy `OfflineChunkBatchInfo`
/// items backed by `chunk.speakerWeightsFlat[...]`.
private struct SegmentationChunkAdapterSequence<Base: AsyncSequence>: AsyncSequence
where Base.Element == SegmentationChunk {
    typealias Element = OfflineChunkBatchInfo

    let base: Base

    struct AsyncIterator: AsyncIteratorProtocol {
        var iterator: Base.AsyncIterator

        mutating func next() async throws -> OfflineChunkBatchInfo? {
            while let chunk = try await iterator.next() {
                guard !chunk.speakerWeightsFlat.isEmpty, chunk.numFrames > 0, chunk.numSpeakers > 0 else {
                    continue
                }
                return OfflineChunkBatchInfo(
                    chunkIndex: chunk.chunkIndex,
                    chunkOffsetSeconds: chunk.chunkOffsetSeconds,
                    frameDuration: chunk.frameDuration,
                    speakerWeights: chunk.speakerWeightsFlat[...],
                    numFrames: chunk.numFrames,
                    numSpeakers: chunk.numSpeakers
                )
            }
            return nil
        }
    }

    func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(iterator: base.makeAsyncIterator())
    }
}

private struct UncheckedSendableBox<Value>: @unchecked Sendable {
    let value: Value
}

@available(macOS 14.0, iOS 17.0, *)
private struct PreparedFbankBatch: @unchecked Sendable {
    let infos: [OfflineChunkBatchInfo]
    var fbankOutputs: [MLMultiArray?]
    let fbankDuration: Duration
    let batchPhase: Int
}

@available(macOS 14.0, iOS 17.0, *)
private struct FbankProducerResult: Sendable {
    let fbankDuration: Duration
    let fbankWindowCount: Int
    let fbankBatchCallCount: Int
}

@available(macOS 14.0, iOS 17.0, *)
private struct PendingSplitSpeaker: Sendable {
    enum Resolution: Sendable {
        case cached([Float])
        case inFlightHit(poolIndex: Int)
        case poolMiss(poolIndex: Int)
    }

    let chunkIndex: Int
    let speakerIndex: Int
    let ownedMask: [Float]
    let maskSum: Float
    let firstActive: Int
    let lastActive: Int
    let startTime: Double
    let endTime: Double
    var resolution: Resolution
}

@available(macOS 14.0, iOS 17.0, *)
private struct InFlightSplitPool {
    var speakers: [PendingSplitSpeaker]
    let pendingBySpeaker: [Int: (mask: [Float], poolIndex: Int)]
    let poolTask: Task<[[Float]], Never>
}

@available(macOS 14.0, iOS 17.0, *)
private struct EmbeddingConsumerState {
    var embeddings: [TimedEmbedding]
    var pendingEmbeddings: [[Float]]
    var pendingMetadata: [OfflineEmbeddingPending]
    var embeddingCache: [Int: CachedSpeakerEmbedding]
    var carryOut: EmbeddingSkipCarry?
    var inFlightSplitPool: InFlightSplitPool?
    var splitWriteSlot: Int = 0
    var transposedScratch: [Float]
    var baseMaskScratch: [Float]
    var cleanMaskScratch: [Float]
    var overlapFramesScratch: [Bool]
    var processedMasks: Int = 0
    var fallbackMaskCount: Int = 0
    var emptyMaskCount: Int = 0
    var accumulatedMaskFrames: Double = 0
    var maskPreparationDuration: Duration = .zero
    var resampleDuration: Duration = .zero
    var embeddingDuration: Duration = .zero
    var pldaDuration: Duration = .zero
    var evaluatedMaskCount: Int = 0
    var pldaOutputCount: Int = 0
    var pldaBatchCallCount: Int = 0
    var skippedEmbeddingCount: Int = 0

    init(estimatedEmbeddingCapacity: Int, maxPLDABatch: Int) {
        self.embeddings = []
        self.embeddings.reserveCapacity(estimatedEmbeddingCapacity)
        self.pendingEmbeddings = []
        self.pendingEmbeddings.reserveCapacity(maxPLDABatch)
        self.pendingMetadata = []
        self.pendingMetadata.reserveCapacity(maxPLDABatch)
        self.embeddingCache = [:]
        self.carryOut = nil
        self.transposedScratch = []
        self.baseMaskScratch = []
        self.cleanMaskScratch = []
        self.overlapFramesScratch = []
    }
}

@available(macOS 14.0, iOS 17.0, *)
private struct EmbeddingConsumerResult: Sendable {
    let embeddings: [TimedEmbedding]
    let carryOut: EmbeddingSkipCarry?
    let processedMasks: Int
    let fallbackMaskCount: Int
    let emptyMaskCount: Int
    let accumulatedMaskFrames: Double
    let maskPreparationDuration: Duration
    let resampleDuration: Duration
    let embeddingDuration: Duration
    let pldaDuration: Duration
    let evaluatedMaskCount: Int
    let pldaOutputCount: Int
    let pldaBatchCallCount: Int
    let skippedEmbeddingCount: Int
    let splitBackboneCallCount: Int
}

@available(macOS 14.0, iOS 17.0, *)
private enum ExtractionTaskResult: Sendable {
    case producer(FbankProducerResult)
    case consumer(EmbeddingConsumerResult)
}

@available(macOS 14.0, iOS 17.0, *)
struct OfflineEmbeddingExtractor: @unchecked Sendable {
    private let fbankModel: MLModel
    private let embeddingBackend: EmbeddingBackend
    private let pldaTransform: PLDATransform
    private let config: OfflineDiarizerConfig
    private let logger = AppLogger(category: "OfflineEmbedding")
    private let memoryOptimizer = ANEMemoryOptimizer()
    private let fbankInputName: String
    private let fbankOutputName: String
    private let fbankFeatureName: String
    private let weightInputName: String
    private let fbankInputShape: [NSNumber]
    private let weightInputShape: [NSNumber]
    private let audioSampleCount: Int
    private let weightFrameCount: Int
    private let modelBatchLimit: Int
    private let embeddingOutputName: String
    private let embeddingOutputBacking: MLMultiArray?
    internal let outputBackingsPolicy = OutputBackingsPolicy()

    init(
        fbankModel: MLModel,
        embeddingModel: MLModel,
        pldaTransform: PLDATransform,
        config: OfflineDiarizerConfig
    ) {
        self.init(
            fbankModel: fbankModel,
            embeddingBackend: .monolithic(embeddingModel),
            pldaTransform: pldaTransform,
            config: config
        )
    }

    init(
        fbankModel: MLModel,
        embeddingBackend: EmbeddingBackend,
        pldaTransform: PLDATransform,
        config: OfflineDiarizerConfig
    ) {
        self.fbankModel = fbankModel
        self.embeddingBackend = embeddingBackend
        self.pldaTransform = pldaTransform
        self.config = config

        // Resolve FBANK input metadata
        let fbankDescription = fbankModel.modelDescription
        guard
            let audioInput = fbankDescription.inputDescriptionsByName["audio"],
            let audioConstraint = audioInput.multiArrayConstraint
        else {
            logger.error("FBANK model is missing `audio` multiarray input; required for offline pipeline")
            preconditionFailure("FBANK model must expose an `audio` MLMultiArray input")
        }
        self.fbankInputName = "audio"
        let resolvedAudioSamples = OfflineEmbeddingExtractor.resolveElementCount(
            from: audioConstraint,
            fallback: config.samplesPerWindow
        )
        self.audioSampleCount = max(1, min(config.samplesPerWindow, resolvedAudioSamples))
        let audioFallbackShape = OfflineEmbeddingExtractor.defaultShape(
            dimensionHint: OfflineEmbeddingExtractor.dimensionHint(for: audioConstraint),
            minimumCount: 3,
            lastDimension: self.audioSampleCount
        )
        self.fbankInputShape = OfflineEmbeddingExtractor.sanitizedShape(
            from: audioConstraint,
            fallback: audioFallbackShape
        )

        // Resolve FBANK output metadata
        guard
            let fbankOutput = fbankDescription.outputDescriptionsByName["fbank_features"],
            fbankOutput.type == .multiArray
        else {
            logger.error("FBANK model missing `fbank_features` multiarray output")
            preconditionFailure("FBANK model must expose `fbank_features` multiarray output")
        }
        self.fbankOutputName = "fbank_features"
        self.modelBatchLimit = max(1, min(config.embeddingBatchSize, 32))

        switch embeddingBackend {
        case .monolithic(let embeddingModel):
            // Resolve monolithic embedding model inputs
            let embeddingDescription = embeddingModel.modelDescription
            let embeddingInputs = embeddingDescription.inputDescriptionsByName
            guard
                let fbankFeatureInput = embeddingInputs["fbank_features"],
                fbankFeatureInput.type == .multiArray
            else {
                logger.error("Embedding model missing `fbank_features` multiarray input")
                preconditionFailure("Embedding model must expose `fbank_features` multiarray input")
            }
            self.fbankFeatureName = "fbank_features"

            guard
                let weightInput = embeddingInputs["weights"],
                let weightConstraint = weightInput.multiArrayConstraint
            else {
                logger.error("Embedding model missing `weights` multiarray input")
                preconditionFailure("Embedding model must expose `weights` MLMultiArray input")
            }
            self.weightInputName = "weights"
            let resolvedWeightFrames = OfflineEmbeddingExtractor.resolveElementCount(
                from: weightConstraint,
                fallback: 589
            )
            self.weightFrameCount = max(1, resolvedWeightFrames)
            let weightFallbackShape = OfflineEmbeddingExtractor.defaultShape(
                dimensionHint: OfflineEmbeddingExtractor.dimensionHint(for: weightConstraint),
                minimumCount: 2,
                lastDimension: self.weightFrameCount
            )
            self.weightInputShape = OfflineEmbeddingExtractor.sanitizedShape(
                from: weightConstraint,
                fallback: weightFallbackShape
            )

            let embeddingOutputs = embeddingDescription.outputDescriptionsByName
            guard let embeddingOutputDescription = embeddingOutputs["embedding"] else {
                logger.error("Embedding model missing `embedding` multiarray output")
                preconditionFailure("Embedding model must expose `embedding` multiarray output")
            }
            self.embeddingOutputName = "embedding"
            if embeddingOutputs.count == 1,
                embeddingOutputDescription.type == .multiArray,
                let embeddingConstraint = embeddingOutputDescription.multiArrayConstraint,
                embeddingConstraint.dataType == .float32,
                let staticShape = OfflineEmbeddingExtractor.staticOutputShape(from: embeddingConstraint)
            {
                self.embeddingOutputBacking = try? MLMultiArray(shape: staticShape, dataType: .float32)
            } else {
                self.embeddingOutputBacking = nil
            }

            let audioShapeString = fbankInputShape.map { "\($0.intValue)" }.joined(separator: "×")
            let weightShapeString = weightInputShape.map { "\($0.intValue)" }.joined(separator: "×")
            logger.debug(
                "Offline embedding configured (monolithic) with FBANK input \(fbankInputName)[\(audioShapeString)] → \(fbankOutputName); embedding consumes \(fbankFeatureName) + \(weightInputName)[\(weightShapeString)] (frames=\(weightFrameCount)), maxBatch=\(modelBatchLimit), output=\(embeddingOutputName)"
            )

        case .split:
            self.fbankFeatureName = SplitWeSpeakerExtractor.fbankInputName
            self.weightInputName = "weights"
            self.weightFrameCount = SplitWeSpeakerExtractor.maskFrameCount
            self.weightInputShape = [1, NSNumber(value: SplitWeSpeakerExtractor.maskFrameCount)]
            self.embeddingOutputName = SplitWeSpeakerExtractor.featuresOutputName
            self.embeddingOutputBacking = nil

            let audioShapeString = fbankInputShape.map { "\($0.intValue)" }.joined(separator: "×")
            logger.debug(
                "Offline embedding configured (split WeSpeaker b1) with FBANK input \(fbankInputName)[\(audioShapeString)] → \(fbankOutputName); host pooling frames=\(weightFrameCount), maxBatch=\(modelBatchLimit)"
            )
        }
    }

    func extractEmbeddings(
        audio: [Float],
        segmentation: SegmentationOutput
    ) async throws -> [TimedEmbedding] {
        try await extractEmbeddings(
            audioSource: ArrayAudioSampleSource(samples: audio),
            segmentation: segmentation
        )
    }

    func extractEmbeddings(
        audioSource: AudioSampleSource,
        segmentation: SegmentationOutput
    ) async throws -> [TimedEmbedding] {
        let sequence = SegmentationOutputChunkSequence(
            segmentation: segmentation,
            defaultWindowDuration: config.windowDuration
        )
        return try await extractEmbeddingsFromInfoStream(
            audioSource: audioSource,
            chunkStream: sequence,
            carryIn: nil,
            captureCarryAfterChunk: nil,
            warmup: true
        ).embeddings
    }

    /// Creates a reusable split WeSpeaker extractor for serial callers that invoke
    /// `embedSpan` repeatedly (e.g. zero-vote re-embedding). Returns `nil` when using the
    /// monolithic backend.
    ///
    /// - Important: `SplitWeSpeakerExtractor` owns mutable scratch buffers and must NEVER be
    ///   shared across concurrent tasks.
    func makeSplitExtractor() -> SplitWeSpeakerExtractor? {
        guard case .split(let splitModels) = embeddingBackend else {
            return nil
        }
        return SplitWeSpeakerExtractor(
            models: splitModels,
            outputBackingsPolicy: outputBackingsPolicy
        )
    }

    /// Extract a single raw 256-dim embedding over an exact time span of the audio.
    ///
    /// Used by span re-embedding post-passes (zero-vote re-embed; the fork's
    /// short-segment relabel): the span's samples are placed at the
    /// start of a zero-padded model window and an all-active weight mask covering only the
    /// span's frames is applied, so the embedding reflects the span's speaker exclusively
    /// (neighboring audio never leaks in through the mask).
    ///
    /// - Parameters:
    ///   - audioSource: Full-session audio source (same one used by the main pipeline).
    ///   - startSeconds: Span start, in seconds.
    ///   - endSeconds: Span end, in seconds. Spans longer than one model window are
    ///     truncated to the window duration.
    ///   - splitExtractor: Optional reusable split WeSpeaker extractor for serial callers so
    ///     repeated `embedSpan` calls avoid reallocating `~3.86 MB` of aligned scratch buffers
    ///     per call. Never share one instance across concurrent tasks.
    /// - Returns: Raw embedding vector (not L2-normalized).
    func embedSpan(
        audioSource: AudioSampleSource,
        startSeconds: Double,
        endSeconds: Double,
        splitExtractor reusableSplitExtractor: SplitWeSpeakerExtractor? = nil
    ) throws -> [Float] {
        let sampleRate = Double(config.sampleRate)
        let startSample = max(0, Int((startSeconds * sampleRate).rounded()))
        let endSample = min(audioSource.sampleCount, Int((endSeconds * sampleRate).rounded()))
        let spanLength = min(endSample - startSample, config.samplesPerWindow)
        guard spanLength > 0 else {
            throw OfflineDiarizationError.processingFailed(
                "embedSpan: empty span [\(startSeconds)s, \(endSeconds)s)"
            )
        }

        var buffer = [Float](repeating: 0, count: config.samplesPerWindow)
        try buffer.withUnsafeMutableBufferPointer { pointer in
            guard let baseAddress = pointer.baseAddress else {
                throw OfflineDiarizationError.processingFailed(
                    "embedSpan: failed to access span buffer"
                )
            }
            try audioSource.copySamples(
                into: baseAddress,
                offset: startSample,
                count: spanLength
            )
        }

        let fbankInput = try buffer.withUnsafeBufferPointer { pointer -> MLMultiArray in
            guard let baseAddress = pointer.baseAddress else {
                throw OfflineDiarizationError.processingFailed("embedSpan: failed to access span buffer")
            }
            return try prepareFbankInput(chunkPointer: baseAddress, length: spanLength)
        }
        let fbankFeatures = try runFbankModel(audioArray: fbankInput)

        // All-active mask over exactly the frames covering the span; zero elsewhere so the
        // zero-padded tail of the window contributes nothing to the pooled embedding.
        let spanFraction = Double(spanLength) / Double(config.samplesPerWindow)
        let activeFrames = max(
            1,
            min(weightFrameCount, Int((spanFraction * Double(weightFrameCount)).rounded()))
        )
        var weights = [Float](repeating: 0, count: weightFrameCount)
        for frame in 0..<activeFrames {
            weights[frame] = 1
        }

        switch embeddingBackend {
        case .monolithic:
            let weightsArray = try prepareWeightsInput(weights: weights)
            return try runEmbeddingModel(
                fbankFeatures: fbankFeatures,
                weightsArray: weightsArray
            )
        case .split(let splitModels):
            let splitExtractor =
                reusableSplitExtractor
                ?? SplitWeSpeakerExtractor(
                    models: splitModels,
                    outputBackingsPolicy: outputBackingsPolicy
                )
            guard
                let embedding = try splitExtractor.extractMasks(
                    fbank: fbankFeatures,
                    masks: [weights]
                ).first
            else {
                throw OfflineDiarizationError.processingFailed(
                    "embedSpan: split WeSpeaker extractor produced no embedding"
                )
            }
            return embedding
        }
    }

    func extractEmbeddings<S: AsyncSequence>(
        audioSource: AudioSampleSource,
        segmentationStream: S
    ) async throws -> [TimedEmbedding] where S.Element == SegmentationChunk {
        try await extractEmbeddings(
            audioSource: audioSource,
            segmentationStream: segmentationStream,
            carryIn: nil,
            captureCarryAfterChunk: nil,
            warmup: true
        ).embeddings
    }

    /// `carryIn` resumes a full pass mid-batch (see `EmbeddingSkipCarry`);
    /// `captureCarryAfterChunk` returns the skip state as it stood right after
    /// that (call-local) chunk index was processed. Both nil = the plain call.
    func extractEmbeddings<S: AsyncSequence>(
        audioSource: AudioSampleSource,
        segmentationStream: S,
        carryIn: EmbeddingSkipCarry?,
        captureCarryAfterChunk: Int?,
        warmup: Bool
    ) async throws -> (embeddings: [TimedEmbedding], carryOut: EmbeddingSkipCarry?)
    where S.Element == SegmentationChunk {
        try await extractEmbeddingsFromInfoStream(
            audioSource: audioSource,
            chunkStream: SegmentationChunkAdapterSequence(base: segmentationStream),
            carryIn: carryIn,
            captureCarryAfterChunk: captureCarryAfterChunk,
            warmup: warmup
        )
    }

    private func extractEmbeddingsFromInfoStream<S: AsyncSequence>(
        audioSource: AudioSampleSource,
        chunkStream: S,
        carryIn: EmbeddingSkipCarry?,
        captureCarryAfterChunk: Int?,
        warmup: Bool
    ) async throws -> (embeddings: [TimedEmbedding], carryOut: EmbeddingSkipCarry?)
    where S.Element == OfflineChunkBatchInfo {
        let maxPLDABatch = max(1, min(config.embeddingBatchSize, modelBatchLimit))
        let fbankBatchLimit = min(modelBatchLimit, 32)

        // Resume mid-batch: windows of the current batch already processed by a
        // previous call, and that call's cache. The first flush comes when the
        // GLOBAL batch completes, so later batch boundaries line up with a full pass.
        let initialBatchPhase: Int
        if let carryIn, carryIn.batchPhase > 0, carryIn.batchPhase < fbankBatchLimit {
            initialBatchPhase = carryIn.batchPhase
        } else {
            initialBatchPhase = 0
        }

        // Hoist threshold extraction outside the hot loop — config is immutable during extraction.
        let skipThreshold: Float?
        if case .maskSimilarity(let threshold) = config.embeddingSkipStrategy {
            skipThreshold = threshold
        } else {
            skipThreshold = nil
        }

        do {
            if warmup { try performEmbeddingWarmup() }
        } catch {
            logger.debug("Embedding warmup skipped due to error: \(error.localizedDescription)")
        }

        let fbankChannel = BoundedAsyncChannel<PreparedFbankBatch>(capacity: 1)
        let streamBox = UncheckedSendableBox(value: chunkStream)

        let (producerResult, consumerResult): (FbankProducerResult, EmbeddingConsumerResult) =
            try await withThrowingTaskGroup(of: ExtractionTaskResult.self) { group in
                group.addTask(priority: .userInitiated) {
                    do {
                        let result = try await self.runFbankProducer(
                            audioSource: audioSource,
                            chunkStream: streamBox.value,
                            initialBatchPhase: initialBatchPhase,
                            fbankBatchLimit: fbankBatchLimit,
                            fbankChannel: fbankChannel
                        )
                        fbankChannel.finish()
                        return .producer(result)
                    } catch {
                        fbankChannel.finish(throwing: error)
                        throw error
                    }
                }

                group.addTask(priority: .userInitiated) {
                    do {
                        let result = try await self.runEmbeddingConsumer(
                            fbankChannel: fbankChannel,
                            carryIn: carryIn,
                            captureCarryAfterChunk: captureCarryAfterChunk,
                            fbankBatchLimit: fbankBatchLimit,
                            maxPLDABatch: maxPLDABatch,
                            skipThreshold: skipThreshold
                        )
                        return .consumer(result)
                    } catch {
                        fbankChannel.finish(throwing: error)
                        throw error
                    }
                }

                var producerOutput: FbankProducerResult?
                var consumerOutput: EmbeddingConsumerResult?

                do {
                    for try await result in group {
                        switch result {
                        case .producer(let stats):
                            producerOutput = stats
                        case .consumer(let output):
                            consumerOutput = output
                        }
                    }
                } catch {
                    group.cancelAll()
                    fbankChannel.finish(throwing: error)
                    throw error
                }

                guard let producerOutput, let consumerOutput else {
                    throw OfflineDiarizationError.processingFailed(
                        "Embedding extraction task group finished without both producer and consumer outputs"
                    )
                }
                return (producerOutput, consumerOutput)
            }

        if consumerResult.processedMasks > 0 {
            let meanMaskFrames = consumerResult.accumulatedMaskFrames / Double(consumerResult.processedMasks)
            let meanString = String(format: "%.2f", meanMaskFrames)
            logger.debug(
                "Embedding masks generated: \(consumerResult.embeddings.count) (meanActiveFrames=\(meanString), fallbackMasks=\(consumerResult.fallbackMaskCount), emptyMasks=\(consumerResult.emptyMaskCount))"
            )
        } else {
            logger.debug("Embedding extractor produced no valid speaker masks")
        }

        if producerResult.fbankWindowCount > 0 || consumerResult.evaluatedMaskCount > 0
            || consumerResult.pldaOutputCount > 0
        {
            let fbankMs = Self.milliseconds(from: producerResult.fbankDuration)
            let maskPrepMs = Self.milliseconds(from: consumerResult.maskPreparationDuration)
            let resampleMs = Self.milliseconds(from: consumerResult.resampleDuration)
            let embeddingMs = Self.milliseconds(from: consumerResult.embeddingDuration)
            let pldaMs = Self.milliseconds(from: consumerResult.pldaDuration)

            let fbankPerWindow =
                producerResult.fbankWindowCount > 0 ? fbankMs / Double(producerResult.fbankWindowCount) : 0
            let maskPrepPerEval =
                consumerResult.evaluatedMaskCount > 0 ? maskPrepMs / Double(consumerResult.evaluatedMaskCount) : 0
            let resamplePerValid =
                consumerResult.processedMasks > 0 ? resampleMs / Double(consumerResult.processedMasks) : 0
            let embeddingPerValid =
                consumerResult.processedMasks > 0 ? embeddingMs / Double(consumerResult.processedMasks) : 0
            let pldaPerValid =
                consumerResult.processedMasks > 0 ? pldaMs / Double(consumerResult.processedMasks) : 0
            let splitTag: String
            switch embeddingBackend {
            case .split:
                splitTag = ", wespeakerSplit=on backboneCalls=\(consumerResult.splitBackboneCallCount)"
            case .monolithic:
                splitTag = ", wespeakerSplit=off"
            }
            let message =
                """
                Embedding timings: fbankTotal=\(String(format: "%.2f", fbankMs))ms (perWindow=\(String(format: "%.3f", fbankPerWindow))ms), \
                maskPrepTotal=\(String(format: "%.2f", maskPrepMs))ms (perEval=\(String(format: "%.3f", maskPrepPerEval))ms), \
                resampleTotal=\(String(format: "%.2f", resampleMs))ms (perValid=\(String(format: "%.3f", resamplePerValid))ms), \
                embeddingTotal=\(String(format: "%.2f", embeddingMs))ms (perValid=\(String(format: "%.3f", embeddingPerValid))ms), \
                pldaTotal=\(String(format: "%.2f", pldaMs))ms (perValid=\(String(format: "%.3f", pldaPerValid))ms), \
                batches(fbank=\(producerResult.fbankBatchCallCount), plda=\(consumerResult.pldaBatchCallCount))\(consumerResult.skippedEmbeddingCount > 0 ? ", skipped=\(consumerResult.skippedEmbeddingCount)/\(consumerResult.processedMasks)" : "")\(splitTag)
                """
            logger.debug(message)
            Self.emitProfileLog(message)
        }

        return (consumerResult.embeddings, consumerResult.carryOut)
    }

    private func performEmbeddingWarmup() throws {
        let warmupAudioArray = try memoryOptimizer.createAlignedArray(
            shape: fbankInputShape,
            dataType: .float32
        )
        let warmupAudioPointer = warmupAudioArray.dataPointer.assumingMemoryBound(to: Float.self)
        vDSP_vclr(warmupAudioPointer, 1, vDSP_Length(warmupAudioArray.count))

        let warmupFbankFeatures = try runFbankModel(audioArray: warmupAudioArray)
        switch embeddingBackend {
        case .monolithic:
            let zeroWeights = [Float](repeating: 0, count: weightFrameCount)
            let warmupWeightsArray = try prepareWeightsInput(weights: zeroWeights)
            _ = try runEmbeddingModel(
                fbankFeatures: warmupFbankFeatures,
                weightsArray: warmupWeightsArray
            )
        case .split(let splitModels):
            let splitExtractor = SplitWeSpeakerExtractor(
                models: splitModels,
                outputBackingsPolicy: outputBackingsPolicy
            )
            try splitExtractor.runWarmup()
        }
    }

    private func resolveFrameDuration(frameDuration: Double, numFrames: Int) -> Double {
        if frameDuration > 0 {
            return frameDuration
        }
        let frameCount = max(1, numFrames)
        return config.windowDuration / Double(frameCount)
    }

    private func requiredMinFrames(for frameDuration: Double) -> Int {
        guard frameDuration > 0 else {
            return 1
        }
        let count = Int(ceil(config.minSegmentDuration / frameDuration))
        return max(1, count)
    }

    private func runFbankProducer<S: AsyncSequence>(
        audioSource: AudioSampleSource,
        chunkStream: S,
        initialBatchPhase: Int,
        fbankBatchLimit: Int,
        fbankChannel: BoundedAsyncChannel<PreparedFbankBatch>
    ) async throws -> FbankProducerResult where S.Element == OfflineChunkBatchInfo {
        let chunkSize = config.samplesPerWindow
        let totalSamples = audioSource.sampleCount
        let clock = ContinuousClock()

        var batchAudioInputs: [MLMultiArray] = []
        var batchInfos: [OfflineChunkBatchInfo] = []
        batchAudioInputs.reserveCapacity(fbankBatchLimit)
        batchInfos.reserveCapacity(fbankBatchLimit)

        var batchPhase = initialBatchPhase
        var fbankDuration: Duration = .zero
        var fbankWindowCount = 0
        var fbankBatchCallCount = 0

        func flushFbankBatch() async throws -> Bool {
            guard !batchAudioInputs.isEmpty else { return true }

            let fbankStart = clock.now
            let fbankOutputs: [MLMultiArray?] = try runFbankBatch(audioArrays: batchAudioInputs).map(Optional.some)
            let batchDuration = fbankStart.duration(to: clock.now)
            fbankDuration += batchDuration
            fbankBatchCallCount += 1
            batchAudioInputs.removeAll(keepingCapacity: true)

            guard fbankOutputs.count == batchInfos.count else {
                batchInfos.removeAll(keepingCapacity: true)
                throw OfflineDiarizationError.processingFailed(
                    "FBANK batch produced mismatched output count (\(fbankOutputs.count) vs \(batchInfos.count))"
                )
            }

            let infos = batchInfos
            batchInfos.removeAll(keepingCapacity: true)
            let startingPhase = batchPhase
            batchPhase = 0

            let preparedBatch = PreparedFbankBatch(
                infos: infos,
                fbankOutputs: fbankOutputs,
                fbankDuration: batchDuration,
                batchPhase: startingPhase
            )
            return try await fbankChannel.send(preparedBatch)
        }

        for try await chunk in chunkStream {
            try Task.checkCancellation()

            guard !chunk.speakerWeights.isEmpty, chunk.numFrames > 0, chunk.numSpeakers > 0 else {
                continue
            }

            let frameDuration = resolveFrameDuration(
                frameDuration: chunk.frameDuration,
                numFrames: chunk.numFrames
            )
            let chunkOffsetSeconds =
                chunk.chunkOffsetSeconds.isFinite
                ? chunk.chunkOffsetSeconds
                : Double(chunk.chunkIndex) * config.windowDuration

            let estimatedStartSample = Int((chunkOffsetSeconds * Double(config.sampleRate)).rounded())
            let clampedStartSample = max(0, min(estimatedStartSample, totalSamples))
            let endSample = min(clampedStartSample + chunkSize, totalSamples)
            guard clampedStartSample < endSample else {
                continue
            }

            let chunkLength = endSample - clampedStartSample
            let fbankInput = try memoryOptimizer.getPooledBuffer(
                key: "offline_fbank_input_\(batchAudioInputs.count)",
                shape: fbankInputShape,
                dataType: .float32
            )
            let fbankPointer = fbankInput.dataPointer.assumingMemoryBound(to: Float.self)
            let copyCount = min(chunkLength, audioSampleCount, fbankInput.count)
            if copyCount > 0 {
                try audioSource.copySamples(
                    into: fbankPointer,
                    offset: clampedStartSample,
                    count: copyCount
                )
            }
            let remaining = fbankInput.count - copyCount
            if remaining > 0 {
                vDSP_vclr(fbankPointer.advanced(by: copyCount), 1, vDSP_Length(remaining))
            }

            fbankWindowCount += 1
            batchAudioInputs.append(fbankInput)
            batchInfos.append(
                OfflineChunkBatchInfo(
                    chunkIndex: chunk.chunkIndex,
                    chunkOffsetSeconds: chunkOffsetSeconds,
                    frameDuration: frameDuration,
                    speakerWeights: chunk.speakerWeights,
                    numFrames: chunk.numFrames,
                    numSpeakers: chunk.numSpeakers
                )
            )

            if batchPhase + batchAudioInputs.count == fbankBatchLimit {
                guard try await flushFbankBatch() else { break }
            }
        }

        _ = try await flushFbankBatch()

        return FbankProducerResult(
            fbankDuration: fbankDuration,
            fbankWindowCount: fbankWindowCount,
            fbankBatchCallCount: fbankBatchCallCount
        )
    }

    private func runEmbeddingConsumer(
        fbankChannel: BoundedAsyncChannel<PreparedFbankBatch>,
        carryIn: EmbeddingSkipCarry?,
        captureCarryAfterChunk: Int?,
        fbankBatchLimit: Int,
        maxPLDABatch: Int,
        skipThreshold: Float?
    ) async throws -> EmbeddingConsumerResult {
        let clock = ContinuousClock()
        var state = EmbeddingConsumerState(
            estimatedEmbeddingCapacity: config.embeddingBatchSize * 8,
            maxPLDABatch: maxPLDABatch
        )

        let splitExtractor: SplitWeSpeakerExtractor?
        switch embeddingBackend {
        case .split(let splitModels):
            splitExtractor = SplitWeSpeakerExtractor(
                models: splitModels,
                outputBackingsPolicy: outputBackingsPolicy,
                doubleBuffered: true
            )
        case .monolithic:
            splitExtractor = nil
        }

        // Cache for embedding skip strategy (maskSimilarity).
        // Keyed by local speaker index (0..2 within each powerset chunk).
        // Cleared between FBANK batches to prevent stale cross-batch hits,
        // since speaker indices are local to each powerset chunk, not global IDs.
        // Entries are invalidated when `carryIn.backendTag` mismatches the active backend.
        let expectedBackendTag = embeddingBackend.skipCarryBackendTag
        let validatedCarry = carryIn?.validated(forBackendTag: expectedBackendTag)
        if let validatedCarry, validatedCarry.batchPhase > 0, validatedCarry.batchPhase < fbankBatchLimit {
            for (slot, entry) in validatedCarry.entries {
                state.embeddingCache[slot] = CachedSpeakerEmbedding(
                    mask: entry.mask,
                    embedding: entry.embedding
                )
            }
        }

        do {
            for try await var batch in fbankChannel {
                for index in 0..<batch.infos.count {
                    try Task.checkCancellation()
                    if let fbankFeatures = batch.fbankOutputs[index] {
                        try await processChunk(
                            info: batch.infos[index],
                            fbankFeatures: fbankFeatures,
                            splitExtractor: splitExtractor,
                            maxPLDABatch: maxPLDABatch,
                            skipThreshold: skipThreshold,
                            clock: clock,
                            state: &state
                        )
                    }
                    batch.fbankOutputs[index] = nil
                    if let captureCarryAfterChunk, batch.infos[index].chunkIndex == captureCarryAfterChunk {
                        try await drainInFlightSplitPool(
                            clock: clock,
                            maxPLDABatch: maxPLDABatch,
                            skipThreshold: skipThreshold,
                            state: &state
                        )
                        let phase = batch.batchPhase + index + 1
                        state.carryOut =
                            phase >= fbankBatchLimit
                            ? EmbeddingSkipCarry(entries: [:], batchPhase: 0, backendTag: expectedBackendTag)
                            : EmbeddingSkipCarry(
                                entries: state.embeddingCache.mapValues {
                                    EmbeddingSkipCarry.Entry(mask: $0.mask, embedding: $0.embedding)
                                },
                                batchPhase: phase,
                                backendTag: expectedBackendTag)
                    }
                }

                // Drain overlapped split pooling before resetting the batch-local skip cache.
                try await drainInFlightSplitPool(
                    clock: clock,
                    maxPLDABatch: maxPLDABatch,
                    skipThreshold: skipThreshold,
                    state: &state
                )

                // Clear embedding skip cache AFTER processing this batch, before the next.
                // Speaker indices are LOCAL to each powerset chunk (0, 1, 2) — not global IDs.
                // Within a batch, consecutive overlapping windows share audio so speaker ordering
                // is stable and cache hits are valid. Across batch boundaries the audio region
                // shifts and speaker index assignments may change.
                if skipThreshold != nil {
                    state.embeddingCache.removeAll(keepingCapacity: true)
                }
            }

            try await drainInFlightSplitPool(
                clock: clock,
                maxPLDABatch: maxPLDABatch,
                skipThreshold: skipThreshold,
                state: &state
            )
            try await flushPending(clock: clock, state: &state)
        } catch {
            if let inFlight = state.inFlightSplitPool {
                state.inFlightSplitPool = nil
                inFlight.poolTask.cancel()
                _ = await inFlight.poolTask.value
            }
            throw error
        }

        return EmbeddingConsumerResult(
            embeddings: state.embeddings,
            carryOut: state.carryOut,
            processedMasks: state.processedMasks,
            fallbackMaskCount: state.fallbackMaskCount,
            emptyMaskCount: state.emptyMaskCount,
            accumulatedMaskFrames: state.accumulatedMaskFrames,
            maskPreparationDuration: state.maskPreparationDuration,
            resampleDuration: state.resampleDuration,
            embeddingDuration: state.embeddingDuration,
            pldaDuration: state.pldaDuration,
            evaluatedMaskCount: state.evaluatedMaskCount,
            pldaOutputCount: state.pldaOutputCount,
            pldaBatchCallCount: state.pldaBatchCallCount,
            skippedEmbeddingCount: state.skippedEmbeddingCount,
            splitBackboneCallCount: splitExtractor?.backboneCallCount ?? 0
        )
    }

    private func flushPending(
        clock: ContinuousClock,
        state: inout EmbeddingConsumerState
    ) async throws {
        guard !state.pendingEmbeddings.isEmpty else { return }
        let pldaStart = clock.now
        let rhoBatch = try await pldaTransform.transform(state.pendingEmbeddings, warmup: false)
        state.pldaDuration += pldaStart.duration(to: clock.now)
        state.pldaOutputCount += rhoBatch.count
        state.pldaBatchCallCount += 1
        guard rhoBatch.count == state.pendingMetadata.count else {
            throw OfflineDiarizationError.processingFailed(
                "PldaRho batch size mismatch (expected \(state.pendingMetadata.count), got \(rhoBatch.count))"
            )
        }

        for (info, rho) in zip(state.pendingMetadata, rhoBatch) {
            let timedEmbedding = TimedEmbedding(
                chunkIndex: info.chunkIndex,
                speakerIndex: info.speakerIndex,
                startFrame: info.startFrame,
                endFrame: info.endFrame,
                frameWeights: info.frameWeights,
                startTime: info.startTime,
                endTime: info.endTime,
                embedding256: info.embedding256,
                rho128: rho
            )
            state.embeddings.append(timedEmbedding)
        }

        state.pendingEmbeddings.removeAll(keepingCapacity: true)
        state.pendingMetadata.removeAll(keepingCapacity: true)
    }

    @discardableResult
    private func drainInFlightSplitPool(
        clock: ContinuousClock,
        maxPLDABatch: Int,
        skipThreshold: Float?,
        state: inout EmbeddingConsumerState
    ) async throws -> [[Float]] {
        guard let inFlight = state.inFlightSplitPool else {
            return []
        }
        state.inFlightSplitPool = nil
        let waitStart = clock.now
        let pooledEmbeddings = await inFlight.poolTask.value
        state.embeddingDuration += waitStart.duration(to: clock.now)

        for speaker in inFlight.speakers {
            let embedding256: [Float]
            switch speaker.resolution {
            case .cached(let cachedEmbedding):
                embedding256 = cachedEmbedding
            case .inFlightHit(let poolIndex):
                embedding256 = pooledEmbeddings[poolIndex]
            case .poolMiss(let poolIndex):
                let computed = pooledEmbeddings[poolIndex]
                embedding256 = computed
                if skipThreshold != nil {
                    state.embeddingCache[speaker.speakerIndex] = CachedSpeakerEmbedding(
                        mask: speaker.ownedMask,
                        embedding: computed
                    )
                }
            }
            try await appendCommittedSpeaker(
                chunkIndex: speaker.chunkIndex,
                speakerIndex: speaker.speakerIndex,
                ownedMask: speaker.ownedMask,
                maskSum: speaker.maskSum,
                firstActive: speaker.firstActive,
                lastActive: speaker.lastActive,
                startTime: speaker.startTime,
                endTime: speaker.endTime,
                embedding256: embedding256,
                maxPLDABatch: maxPLDABatch,
                clock: clock,
                state: &state
            )
        }
        return pooledEmbeddings
    }

    private func appendCommittedSpeaker(
        chunkIndex: Int,
        speakerIndex: Int,
        ownedMask: [Float],
        maskSum: Float,
        firstActive: Int,
        lastActive: Int,
        startTime: Double,
        endTime: Double,
        embedding256: [Float],
        maxPLDABatch: Int,
        clock: ContinuousClock,
        state: inout EmbeddingConsumerState
    ) async throws {
        state.processedMasks += 1
        state.accumulatedMaskFrames += Double(maskSum)
        state.pendingEmbeddings.append(embedding256)
        state.pendingMetadata.append(
            OfflineEmbeddingPending(
                chunkIndex: chunkIndex,
                speakerIndex: speakerIndex,
                startFrame: firstActive,
                endFrame: lastActive,
                frameWeights: ownedMask,
                startTime: startTime,
                endTime: endTime,
                embedding256: embedding256
            )
        )
        if state.pendingEmbeddings.count == maxPLDABatch {
            try await flushPending(clock: clock, state: &state)
        }
    }

    /// Allocates a uniquely-owned `[Float]` snapshot from a reusable scratch buffer so storing
    /// into `embeddingCache` or `OfflineEmbeddingPending` never triggers CoW aliasing.
    internal static func copyMask(_ source: [Float], count: Int) -> [Float] {
        [Float](unsafeUninitializedCapacity: count) { destination, initializedCount in
            source.withUnsafeBufferPointer { src in
                if let srcBase = src.baseAddress, let dstBase = destination.baseAddress, count > 0 {
                    dstBase.initialize(from: srcBase, count: count)
                }
            }
            initializedCount = count
        }
    }

    private func processChunk(
        info: OfflineChunkBatchInfo,
        fbankFeatures: MLMultiArray,
        splitExtractor: SplitWeSpeakerExtractor?,
        maxPLDABatch: Int,
        skipThreshold: Float?,
        clock: ContinuousClock,
        state: inout EmbeddingConsumerState
    ) async throws {
        let overlapThreshold: Float = 1e-3
        let flatWeights = info.speakerWeights
        let frameCount = info.numFrames
        let speakerCount = info.numSpeakers
        let totalWeightCount = frameCount * speakerCount
        guard frameCount > 0, speakerCount > 0, flatWeights.count >= totalWeightCount else { return }

        let minFramesForEmbedding = requiredMinFrames(for: info.frameDuration)

        if state.baseMaskScratch.count != frameCount {
            state.baseMaskScratch = [Float](repeating: 0, count: frameCount)
        }
        if config.embeddingExcludeOverlap {
            if state.cleanMaskScratch.count != frameCount {
                state.cleanMaskScratch = [Float](repeating: 0, count: frameCount)
            }
            if state.overlapFramesScratch.count != frameCount {
                state.overlapFramesScratch = [Bool](repeating: false, count: frameCount)
            } else {
                state.overlapFramesScratch.withUnsafeMutableBufferPointer { buffer in
                    buffer.initialize(repeating: false)
                }
            }
            let sliceStart = flatWeights.startIndex
            for frame in 0..<frameCount {
                let rowBase = sliceStart + frame * speakerCount
                var active = 0
                for speaker in 0..<speakerCount where flatWeights[rowBase + speaker] > overlapThreshold {
                    active += 1
                    if active > 1 {
                        state.overlapFramesScratch[frame] = true
                        break
                    }
                }
            }
        }

        if state.transposedScratch.count < totalWeightCount {
            state.transposedScratch = [Float](repeating: 0, count: totalWeightCount)
        }

        flatWeights.withUnsafeBufferPointer { rowMajorBuffer in
            state.transposedScratch.withUnsafeMutableBufferPointer { transposedBuffer in
                guard
                    let rowMajorPointer = rowMajorBuffer.baseAddress,
                    let transposedPointer = transposedBuffer.baseAddress
                else { return }

                // 2026-08-20 MimicScribe fork divergence — the THIRD #523 revert.
                // Upstream's (speakerCount, frameCount) is the correct transpose of a
                // frame-major [frameCount x speakerCount] buffer and yields true
                // per-slot masks. The pre-#523 argument order below does NOT: for
                // F=589, S=3 it makes slot k read three ~1.1 s time bands of the
                // window with all slots' weights interleaved — a speaker-agnostic
                // time-slice embedding. MimicScribe's SAS clusterer (chunk AHC +
                // VBx on these vectors) was tuned on that accident, and measured
                // against it the correct masks are LESS separable for our use:
                // within-speaker cohesion drops on every corpus file (mass-matched
                // sbrmv spk01 0.813 -> 0.664) and the ship gate loses 4-5 real
                // speakers in every arm (AHC cut, slot floor, VBx grid, hybrid).
                // Kept deliberately, as intentional time-band embedding, until a
                // replacement extraction is measured. See mimicscribe
                // docs/LOAD_BEARING.md (FluidAudio bump, 2026-08-20).
                vDSP_mtrans(
                    rowMajorPointer,
                    1,
                    transposedPointer,
                    1,
                    vDSP_Length(frameCount),
                    vDSP_Length(speakerCount)
                )
            }
        }

        var splitSpeakers: [PendingSplitSpeaker] = []
        var splitMissMasks: [[Float]] = []
        var splitPendingBySpeaker: [Int: (mask: [Float], poolIndex: Int)] = [:]
        if splitExtractor != nil {
            splitSpeakers.reserveCapacity(speakerCount)
            splitMissMasks.reserveCapacity(speakerCount)
        }

        for speakerIndex in 0..<speakerCount {
            state.evaluatedMaskCount += 1
            let maskStart = clock.now

            let columnOffset = speakerIndex * frameCount
            state.transposedScratch.withUnsafeBufferPointer { transposedBuffer in
                state.baseMaskScratch.withUnsafeMutableBufferPointer { pointer in
                    guard
                        let transposedBase = transposedBuffer.baseAddress,
                        let destBase = pointer.baseAddress
                    else { return }
                    let columnPointer = transposedBase.advanced(by: columnOffset)
                    destBase.update(from: columnPointer, count: frameCount)
                }
            }

            let baseSum = VDSPOperations.sum(state.baseMaskScratch)
            if baseSum <= 0 {
                state.maskPreparationDuration += maskStart.duration(to: clock.now)
                state.emptyMaskCount += 1
                continue
            }

            // 2026-08-07 MimicScribe fork divergence — #523's minActiveRatio filter +
            // binary-argmax masks delete ALL embeddings for sparse speakers (hard
            // ship-gate: 9 merge regressions, sparsest speaker lost in 6/57 files; both
            // changes needed reverting, ratio alone insufficient); transpose fix from the
            // same PR deliberately KEPT; revisit only with a sparse-speaker-preserving
            // alternative (e.g. per-speaker best-N-windows floor instead of a flat ratio).
            // let minActiveRatio: Float = 0.2
            // if cleanSum < Float(frameCount) * minActiveRatio {
            //     maskPreparationDuration += maskStart.duration(to: clock.now)
            //     emptyMaskCount += 1
            //     continue
            // }
            let useCleanMask: Bool
            let maskSum: Float
            if config.embeddingExcludeOverlap {
                state.baseMaskScratch.withUnsafeBufferPointer { srcBuffer in
                    state.cleanMaskScratch.withUnsafeMutableBufferPointer { dstBuffer in
                        guard
                            let srcBase = srcBuffer.baseAddress,
                            let dstBase = dstBuffer.baseAddress
                        else { return }
                        dstBase.update(from: srcBase, count: frameCount)
                    }
                }
                state.cleanMaskScratch.withUnsafeMutableBufferPointer { cleanBuffer in
                    state.overlapFramesScratch.withUnsafeBufferPointer { overlapBuffer in
                        guard
                            let cleanBase = cleanBuffer.baseAddress,
                            let overlapBase = overlapBuffer.baseAddress
                        else { return }
                        for frame in 0..<frameCount where overlapBase[frame] {
                            cleanBase[frame] = 0
                        }
                    }
                }

                let cleanSum = VDSPOperations.sum(state.cleanMaskScratch)
                if cleanSum >= Float(minFramesForEmbedding) {
                    useCleanMask = true
                    maskSum = cleanSum
                } else {
                    useCleanMask = false
                    maskSum = baseSum
                    state.fallbackMaskCount += 1
                }
            } else {
                useCleanMask = false
                maskSum = baseSum
                if baseSum < Float(minFramesForEmbedding) {
                    state.fallbackMaskCount += 1
                }
            }

            let maskPrepEnd = clock.now
            state.maskPreparationDuration += maskStart.duration(to: maskPrepEnd)

            if maskSum <= 0 {
                state.emptyMaskCount += 1
                continue
            }

            let resampleStart = maskPrepEnd
            let resampledMask = WeightInterpolation.resample(
                useCleanMask ? state.cleanMaskScratch : state.baseMaskScratch,
                to: weightFrameCount
            )
            let maskEnergy = VDSPOperations.sum(resampledMask)
            let resampleEnd = clock.now
            state.resampleDuration += resampleStart.duration(to: resampleEnd)
            if maskEnergy <= 0 {
                state.emptyMaskCount += 1
                continue
            }

            // Allocate one uniquely-owned mask snapshot so `state.baseMaskScratch` and
            // `state.cleanMaskScratch` remain unaliased across speaker/chunk iterations.
            let ownedMask = Self.copyMask(
                useCleanMask ? state.cleanMaskScratch : state.baseMaskScratch,
                count: frameCount
            )
            let firstActive = ownedMask.firstIndex(where: { $0 > overlapThreshold }) ?? 0
            let lastActive = ownedMask.lastIndex(where: { $0 > overlapThreshold }) ?? firstActive
            let startTime = info.chunkOffsetSeconds + Double(firstActive) * info.frameDuration
            let endTime = info.chunkOffsetSeconds + Double(lastActive + 1) * info.frameDuration

            if splitExtractor != nil {
                let resolution: PendingSplitSpeaker.Resolution
                if let threshold = skipThreshold,
                    let inFlightPending = state.inFlightSplitPool?.pendingBySpeaker[speakerIndex],
                    maskCosineSimilarity(ownedMask, inFlightPending.mask) >= threshold
                {
                    resolution = .inFlightHit(poolIndex: inFlightPending.poolIndex)
                    state.skippedEmbeddingCount += 1
                } else if let threshold = skipThreshold,
                    state.inFlightSplitPool?.pendingBySpeaker[speakerIndex] == nil,
                    let cached = state.embeddingCache[speakerIndex],
                    maskCosineSimilarity(ownedMask, cached.mask) >= threshold
                {
                    resolution = .cached(cached.embedding)
                    state.skippedEmbeddingCount += 1
                } else {
                    let poolIndex = splitMissMasks.count
                    splitMissMasks.append(resampledMask)
                    splitPendingBySpeaker[speakerIndex] = (mask: ownedMask, poolIndex: poolIndex)
                    resolution = .poolMiss(poolIndex: poolIndex)
                }
                splitSpeakers.append(
                    PendingSplitSpeaker(
                        chunkIndex: info.chunkIndex,
                        speakerIndex: speakerIndex,
                        ownedMask: ownedMask,
                        maskSum: maskSum,
                        firstActive: firstActive,
                        lastActive: lastActive,
                        startTime: startTime,
                        endTime: endTime,
                        resolution: resolution
                    )
                )
                continue
            }

            // Monolithic backend path: sequential per-speaker evaluation.
            // Check if we can reuse a cached embedding instead of running the model.
            // Compares against the mask that PRODUCED the cached embedding (not a rolling
            // previous mask) to prevent drift: M1→M2→M3 each differ by 5%, but M3 vs M1
            // could differ by 15%. Pinning to the generating mask detects cumulative drift.
            let embedding256: [Float]
            if let threshold = skipThreshold,
                let cached = state.embeddingCache[speakerIndex],
                maskCosineSimilarity(ownedMask, cached.mask) >= threshold
            {
                embedding256 = cached.embedding
                state.skippedEmbeddingCount += 1
            } else {
                let embeddingStart = resampleEnd
                let weightsArray = try prepareWeightsInput(weights: resampledMask)
                embedding256 = try runEmbeddingModel(
                    fbankFeatures: fbankFeatures,
                    weightsArray: weightsArray
                )
                let embeddingEnd = clock.now
                state.embeddingDuration += embeddingStart.duration(to: embeddingEnd)

                // Cache the pre-resample mask that generated this embedding. The model
                // actually receives the resampled version, but cosine similarity is
                // approximately preserved through WeightInterpolation.resample's
                // deterministic linear interpolation. The skip condition is conservative:
                // pre-resample similarity ≥ threshold implies post-resample similarity,
                // but not vice versa — so we may miss some valid skips, never reuse wrongly.
                if skipThreshold != nil {
                    state.embeddingCache[speakerIndex] = CachedSpeakerEmbedding(
                        mask: ownedMask, embedding: embedding256)
                }
            }

            try await appendCommittedSpeaker(
                chunkIndex: info.chunkIndex,
                speakerIndex: speakerIndex,
                ownedMask: ownedMask,
                maskSum: maskSum,
                firstActive: firstActive,
                lastActive: lastActive,
                startTime: startTime,
                endTime: endTime,
                embedding256: embedding256,
                maxPLDABatch: maxPLDABatch,
                clock: clock,
                state: &state
            )
        }

        guard let splitExtractor, !splitSpeakers.isEmpty else {
            return
        }

        if splitMissMasks.isEmpty {
            let previousPooled = try await drainInFlightSplitPool(
                clock: clock,
                maxPLDABatch: maxPLDABatch,
                skipThreshold: skipThreshold,
                state: &state
            )
            for speaker in splitSpeakers {
                let embedding256: [Float]
                switch speaker.resolution {
                case .cached(let cachedEmbedding):
                    embedding256 = cachedEmbedding
                case .inFlightHit(let poolIndex):
                    embedding256 = previousPooled[poolIndex]
                case .poolMiss:
                    preconditionFailure("Unexpected poolMiss when splitMissMasks is empty")
                }
                try await appendCommittedSpeaker(
                    chunkIndex: speaker.chunkIndex,
                    speakerIndex: speaker.speakerIndex,
                    ownedMask: speaker.ownedMask,
                    maskSum: speaker.maskSum,
                    firstActive: speaker.firstActive,
                    lastActive: speaker.lastActive,
                    startTime: speaker.startTime,
                    endTime: speaker.endTime,
                    embedding256: embedding256,
                    maxPLDABatch: maxPLDABatch,
                    clock: clock,
                    state: &state
                )
            }
            return
        }

        // Run ANE backbone for chunk N into `splitWriteSlot` while any previous chunk's
        // CPU host pooling runs concurrently on the opposite `packedH` slot.
        let backboneStart = clock.now
        try splitExtractor.runBackboneAndPack(fbankFeatures, slot: state.splitWriteSlot)
        state.embeddingDuration += backboneStart.duration(to: clock.now)

        let previousPooled = try await drainInFlightSplitPool(
            clock: clock,
            maxPLDABatch: maxPLDABatch,
            skipThreshold: skipThreshold,
            state: &state
        )

        var resolvedSpeakers = splitSpeakers
        for idx in resolvedSpeakers.indices {
            if case .inFlightHit(let poolIndex) = resolvedSpeakers[idx].resolution {
                resolvedSpeakers[idx].resolution = .cached(previousPooled[poolIndex])
            }
        }

        let pooler = splitExtractor.hostPooler(slot: state.splitWriteSlot)
        let masksToPool = splitMissMasks
        let poolTask = Task(priority: .userInitiated) {
            pooler.pool(masks: masksToPool)
        }
        state.inFlightSplitPool = InFlightSplitPool(
            speakers: resolvedSpeakers,
            pendingBySpeaker: splitPendingBySpeaker,
            poolTask: poolTask
        )
        state.splitWriteSlot = 1 - state.splitWriteSlot
    }

    private func runFbankModel(
        audioArray: MLMultiArray
    ) throws -> MLMultiArray {
        guard let result = try runFbankBatch(audioArrays: [audioArray]).first else {
            throw OfflineDiarizationError.processingFailed("FBANK model produced no output")
        }
        return result
    }

    private func runFbankBatch(
        audioArrays: [MLMultiArray]
    ) throws -> [MLMultiArray] {
        guard !audioArrays.isEmpty else { return [] }
        return try autoreleasepool {
            var providers: [MLFeatureProvider] = []
            providers.reserveCapacity(audioArrays.count)
            for array in audioArrays {
                providers.append(
                    ZeroCopyDiarizerFeatureProvider(
                        features: [
                            fbankInputName: MLFeatureValue(multiArray: array)
                        ]
                    )
                )
            }

            let options = MLPredictionOptions()
            let batchProvider = MLArrayBatchProvider(array: providers)
            let outputBatch = try fbankModel.predictions(from: batchProvider, options: options)
            guard outputBatch.count == audioArrays.count else {
                throw OfflineDiarizationError.processingFailed(
                    "FBANK batch produced \(outputBatch.count) outputs for \(audioArrays.count) inputs"
                )
            }

            var results: [MLMultiArray] = []
            results.reserveCapacity(outputBatch.count)
            for index in 0..<outputBatch.count {
                guard
                    let featureArray = outputBatch.features(at: index)
                        .featureValue(for: fbankOutputName)?.multiArrayValue
                else {
                    throw OfflineDiarizationError.processingFailed(
                        "FBANK model missing \(fbankOutputName) output at batch index \(index)"
                    )
                }
                recenterOnSignal(featureArray, audio: audioArrays[index])
                results.append(featureArray)
            }

            return results
        }
    }

    /// Applies `SilenceAwareFbank` to one `[1, 1, bands, frames]` FBANK output in place.
    private func recenterOnSignal(_ features: MLMultiArray, audio: MLMultiArray) {
        guard audio.dataType == .float32 else { return }
        let audioPointer = audio.dataPointer.assumingMemoryBound(to: Float.self)
        SilenceAwareFbank.recenterInPlace(features, audio: UnsafeBufferPointer(start: audioPointer, count: audio.count))
    }

    private func prepareFbankInput(
        chunkPointer: UnsafePointer<Float>,
        length: Int,
        slotIndex: Int = 0
    ) throws -> MLMultiArray {
        let array = try memoryOptimizer.getPooledBuffer(
            key: "offline_fbank_input_\(slotIndex)",
            shape: fbankInputShape,
            dataType: .float32
        )

        let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        let copyCount = max(0, min(length, audioSampleCount, array.count))
        if copyCount > 0 {
            vDSP_mmov(
                chunkPointer,
                pointer,
                vDSP_Length(copyCount),
                1,
                vDSP_Length(copyCount),
                1
            )
        }
        let remaining = array.count - copyCount
        if remaining > 0 {
            vDSP_vclr(pointer.advanced(by: copyCount), 1, vDSP_Length(remaining))
        }

        return array
    }

    /// Cosine similarity between two speaker masks via `VDSPOperations.dotProduct`.
    private func maskCosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        let dot = VDSPOperations.dotProduct(a, b)
        let normA = VDSPOperations.dotProduct(a, a)
        let normB = VDSPOperations.dotProduct(b, b)
        let denom = sqrt(normA) * sqrt(normB)
        return denom > 0 ? dot / denom : 0
    }

    private func prepareWeightsInput(
        weights: [Float]
    ) throws -> MLMultiArray {
        let array = try memoryOptimizer.getPooledBuffer(
            key: "offline_embedding_weights",
            shape: weightInputShape,
            dataType: .float32
        )

        let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        let copyCount = max(0, min(weights.count, weightFrameCount, array.count))
        if copyCount > 0 {
            weights.withUnsafeBufferPointer { buffer in
                guard let sourceBase = buffer.baseAddress else { return }
                vDSP_mmov(
                    sourceBase,
                    pointer,
                    vDSP_Length(copyCount),
                    1,
                    vDSP_Length(copyCount),
                    1
                )
            }
        }
        let remaining = array.count - copyCount
        if remaining > 0 {
            vDSP_vclr(pointer.advanced(by: copyCount), 1, vDSP_Length(remaining))
        }

        return array
    }

    private func runEmbeddingModel(
        fbankFeatures: MLMultiArray,
        weightsArray: MLMultiArray
    ) throws -> [Float] {
        guard case .monolithic(let embeddingModel) = embeddingBackend else {
            throw OfflineDiarizationError.processingFailed(
                "runEmbeddingModel called with non-monolithic embedding backend"
            )
        }
        return try autoreleasepool {
            let provider = ZeroCopyDiarizerFeatureProvider(
                features: [
                    fbankFeatureName: MLFeatureValue(multiArray: fbankFeatures),
                    weightInputName: MLFeatureValue(multiArray: weightsArray),
                ]
            )
            let runUnbacked: () throws -> MLMultiArray = {
                let retryOptions = MLPredictionOptions()
                let output = try embeddingModel.prediction(from: provider, options: retryOptions)
                guard let array = output.featureValue(for: embeddingOutputName)?.multiArrayValue else {
                    throw OfflineDiarizationError.processingFailed(
                        "Embedding model missing \(embeddingOutputName) output")
                }
                return array
            }

            let embeddingArray: MLMultiArray
            if let backing = embeddingOutputBacking {
                embeddingArray = try outputBackingsPolicy.attempt(
                    backed: {
                        let options = MLPredictionOptions()
                        options.outputBackings = [embeddingOutputName: backing]
                        let output = try embeddingModel.prediction(from: provider, options: options)
                        guard let array = output.featureValue(for: embeddingOutputName)?.multiArrayValue else {
                            throw OfflineDiarizationError.processingFailed(
                                "Embedding model missing \(embeddingOutputName) output")
                        }
                        return array
                    },
                    unbacked: runUnbacked,
                    onBackingFallback: { errorDescription, failures, disabled in
                        if disabled {
                            logger.warning(
                                "Embedding outputBackings permanently disabled after \(failures) consecutive failures; retried without outputBackings: \(errorDescription)"
                            )
                        } else {
                            logger.debug(
                                "Embedding outputBackings failure \(failures)/\(OutputBackingsPolicy.maxConsecutiveBackingFailures); retried without outputBackings: \(errorDescription)"
                            )
                        }
                    }
                )
            } else {
                embeddingArray = try runUnbacked()
            }

            let pointer = embeddingArray.dataPointer.assumingMemoryBound(to: Float.self)
            return Array(UnsafeBufferPointer(start: pointer, count: embeddingArray.count))
        }
    }

    private static func staticOutputShape(
        from constraint: MLMultiArrayConstraint
    ) -> [NSNumber]? {
        switch constraint.shapeConstraint.type {
        case .unspecified:
            let shape = constraint.shape
            guard !shape.isEmpty, shape.allSatisfy({ $0.intValue > 0 }) else { return nil }
            return shape
        case .enumerated:
            let shapes = constraint.shapeConstraint.enumeratedShapes
            guard
                shapes.count == 1,
                let shape = shapes.first,
                !shape.isEmpty,
                shape.allSatisfy({ $0.intValue > 0 })
            else { return nil }
            return shape
        case .range:
            let ranges = constraint.shapeConstraint.sizeRangeForDimension
            guard !ranges.isEmpty else { return nil }
            var shape: [NSNumber] = []
            shape.reserveCapacity(ranges.count)
            for rangeValue in ranges {
                let range = rangeValue.rangeValue
                guard range.location > 0, range.length == 1 else { return nil }
                shape.append(NSNumber(value: range.location))
            }
            return shape
        @unknown default:
            return nil
        }
    }

    private static func milliseconds(from duration: Duration) -> Double {
        let components = duration.components
        let secondsMs = Double(components.seconds) * 1_000
        let attosecondsMs = Double(components.attoseconds) / 1_000_000_000_000_000.0
        return secondsMs + attosecondsMs
    }

    private static let profilingLogger = AppLogger(category: "OfflineEmbedding")

    private static func emitProfileLog(_ message: String) {
        let line = "[Profiling] \(message)\n"
        if let data = line.data(using: .utf8) {
            do {
                try FileHandle.standardError.write(contentsOf: data)
            } catch {
                profilingLogger.warning("Failed to write profiling log: \(error.localizedDescription)")
            }
        }
    }

    private static func resolveElementCount(
        from constraint: MLMultiArrayConstraint?,
        fallback: Int
    ) -> Int {
        guard let shape = constraint?.shape, !shape.isEmpty else {
            return fallback
        }

        if let last = shape.last {
            let value = last.intValue
            if value > 0 {
                return value
            }
        }

        if let secondLast = shape.dropLast().last {
            let value = secondLast.intValue
            if value > 0 {
                return value
            }
        }

        return fallback
    }

    private static func sanitizedShape(
        from constraint: MLMultiArrayConstraint,
        fallback: [Int]
    ) -> [NSNumber] {
        if let enumerated = constraint.shapeConstraint.enumeratedShapes.first, !enumerated.isEmpty {
            return sanitizedShape(enumerated, fallback: fallback)
        }

        let explicitShape = constraint.shape
        if !explicitShape.isEmpty {
            return sanitizedShape(explicitShape, fallback: fallback)
        }

        let ranges = constraint.shapeConstraint.sizeRangeForDimension
        if !ranges.isEmpty {
            var sanitized: [NSNumber] = []
            sanitized.reserveCapacity(ranges.count)
            for (index, rangeValue) in ranges.enumerated() {
                let range = rangeValue.rangeValue
                let fallbackValue = fallbackValue(fallback, index: index)
                let candidate = range.location > 0 ? range.location : fallbackValue
                sanitized.append(NSNumber(value: max(1, candidate)))
            }
            return sanitized
        }

        return fallback.map { NSNumber(value: max(1, $0)) }
    }

    private static func sanitizedShape(
        _ shape: [NSNumber],
        fallback: [Int]
    ) -> [NSNumber] {
        guard !shape.isEmpty else {
            return fallback.map { NSNumber(value: max(1, $0)) }
        }

        var sanitized: [NSNumber] = []
        sanitized.reserveCapacity(shape.count)

        for (index, dimension) in shape.enumerated() {
            let value = dimension.intValue
            if value > 0 {
                sanitized.append(dimension)
            } else {
                let fallbackValue = fallbackValue(fallback, index: index)
                sanitized.append(NSNumber(value: max(1, fallbackValue)))
            }
        }

        return sanitized
    }

    private static func fallbackValue(
        _ fallback: [Int],
        index: Int
    ) -> Int {
        guard !fallback.isEmpty else {
            return 1
        }
        if index < fallback.count {
            return fallback[index]
        }
        return fallback.last ?? 1
    }

    private static func defaultShape(
        dimensionHint: Int,
        minimumCount: Int,
        lastDimension: Int
    ) -> [Int] {
        let count = max(max(dimensionHint, minimumCount), 1)
        var shape = Array(repeating: 1, count: count)
        shape[count - 1] = max(1, lastDimension)
        return shape
    }

    private static func dimensionHint(for constraint: MLMultiArrayConstraint) -> Int {
        if let enumerated = constraint.shapeConstraint.enumeratedShapes.first, !enumerated.isEmpty {
            return enumerated.count
        }
        let explicitCount = constraint.shape.count
        if explicitCount > 0 {
            return explicitCount
        }
        let rangeCount = constraint.shapeConstraint.sizeRangeForDimension.count
        if rangeCount > 0 {
            return rangeCount
        }
        return 0
    }
}
