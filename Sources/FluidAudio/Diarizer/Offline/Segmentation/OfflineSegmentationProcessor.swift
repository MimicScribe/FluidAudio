import Accelerate
@preconcurrency import CoreML
import Foundation
import OSLog
import os.signpost

public struct OfflineSegmentationProcessor {
    private let logger = AppLogger(category: "OfflineSegmentation")
    private let signposter = OSSignposter(
        subsystem: "com.fluidaudio.diarization",
        category: .pointsOfInterest
    )
    private let memoryOptimizer = ANEMemoryOptimizer()

    private static let powerset: [[Int]] = [
        [],
        [0],
        [1],
        [2],
        [0, 1],
        [0, 2],
        [1, 2],
        [0, 1, 2],
    ]

    private static let speakerCount = 3

    // 2026-08-07 MimicScribe fork divergence — #523's minActiveRatio filter +
    // binary-argmax masks delete ALL embeddings for sparse speakers (hard ship-gate:
    // 9 merge regressions, sparsest speaker lost in 6/57 files; both changes needed
    // reverting, ratio alone insufficient); transpose fix from the same PR
    // deliberately KEPT; revisit only with a sparse-speaker-preserving alternative
    // (e.g. per-speaker best-N-windows floor instead of a flat ratio).
    //
    // Marginalize pyannote 3-speaker powerset class probabilities into soft per-speaker
    // activations clamped to [0, 1] (3 scalar sums replacing a 3×8 cblas_sgemv).
    public static func marginalizePowersetProbabilities(
        _ probs: [Float],
        classes: Int
    ) -> (Float, Float, Float) {
        let count = min(classes, probs.count)
        let p1 = count > 1 ? probs[1] : 0
        let p2 = count > 2 ? probs[2] : 0
        let p3 = count > 3 ? probs[3] : 0
        let p4 = count > 4 ? probs[4] : 0
        let p5 = count > 5 ? probs[5] : 0
        let p6 = count > 6 ? probs[6] : 0
        let p7 = count > 7 ? probs[7] : 0
        return (
            min(max(p1 + p4 + p5 + p7, 0), 1),
            min(max(p2 + p4 + p6 + p7, 0), 1),
            min(max(p3 + p5 + p6 + p7, 0), 1)
        )
    }

    /// Compute softmax probabilities (and optional log-probabilities) plus the
    /// argmax class index for a single frame of raw segmentation logits.
    ///
    /// If the frame contains any NaN or yields a non-finite normalization sum
    /// (e.g. NaN, +Inf, or all -Inf logits), emits zero probabilities and
    /// `bestIndex = 0` rather than a uniform distribution (a uniform 1/8
    /// powerset distribution marginalizes to 0.5 per speaker and spawns 3
    /// phantom active speakers).
    @inline(__always)
    static func computeFrameSoftmax(
        logits framePtr: UnsafePointer<Float>,
        classes: Int,
        probabilities: inout [Float],
        logProbs: UnsafeMutablePointer<Float>? = nil
    ) -> (bestIndex: Int, isValid: Bool) {
        guard classes > 0 else {
            return (0, false)
        }

        if probabilities.count != classes {
            probabilities = [Float](repeating: 0, count: classes)
        }

        var bestIndex = 0
        var maxVal = framePtr[0]
        var hasNaN = maxVal.isNaN
        for cls in 1..<classes {
            let value = framePtr[cls]
            if value.isNaN {
                hasNaN = true
            }
            if value > maxVal {
                maxVal = value
                bestIndex = cls
            }
        }

        if hasNaN || !maxVal.isFinite {
            probabilities.withUnsafeMutableBufferPointer { probBuf in
                guard let probBase = probBuf.baseAddress else { return }
                vDSP_vclr(probBase, 1, vDSP_Length(classes))
            }
            if let logProbs {
                var negInf = -Float.infinity
                vDSP_vfill(&negInf, logProbs, 1, vDSP_Length(classes))
            }
            return (0, false)
        }

        var negMax = -maxVal
        var expSum: Float = 0
        probabilities.withUnsafeMutableBufferPointer { probBuf in
            guard let probBase = probBuf.baseAddress else { return }
            vDSP_vsadd(
                framePtr,
                1,
                &negMax,
                probBase,
                1,
                vDSP_Length(classes)
            )
            var count = Int32(classes)
            vvexpf(probBase, probBase, &count)
            vDSP_sve(probBase, 1, &expSum, vDSP_Length(classes))
            if expSum > 0 && expSum.isFinite {
                var invSum = 1.0 / expSum
                vDSP_vsmul(
                    probBase,
                    1,
                    &invSum,
                    probBase,
                    1,
                    vDSP_Length(classes)
                )
            } else {
                vDSP_vclr(probBase, 1, vDSP_Length(classes))
            }
        }

        let isValid = expSum > 0 && expSum.isFinite
        if !isValid {
            bestIndex = 0
        }

        if let logProbs {
            if isValid {
                var negLogSumExp = -(maxVal + log(expSum))
                vDSP_vsadd(
                    framePtr,
                    1,
                    &negLogSumExp,
                    logProbs,
                    1,
                    vDSP_Length(classes)
                )
            } else {
                var negInf = -Float.infinity
                vDSP_vfill(&negInf, logProbs, 1, vDSP_Length(classes))
            }
        }

        return (bestIndex, isValid)
    }

    func process(
        audioSamples: [Float],
        segmentationModel: MLModel,
        config: OfflineDiarizerConfig,
        chunkHandler: SegmentationChunkHandler? = nil,
        retainLogProbs: Bool = true,
        retainNestedSpeakerWeights: Bool = false
    ) async throws -> SegmentationOutput {
        guard !audioSamples.isEmpty else {
            throw OfflineDiarizationError.noSpeechDetected
        }

        return try await process(
            audioSource: ArrayAudioSampleSource(samples: audioSamples),
            segmentationModel: segmentationModel,
            config: config,
            chunkHandler: chunkHandler,
            retainLogProbs: retainLogProbs,
            retainNestedSpeakerWeights: retainNestedSpeakerWeights
        )
    }

    /// `maxChunks`: emit only the first N windows (a slice that commits N
    /// windows needs no trailing partial windows). nil = every window.
    func process(
        audioSource: AudioSampleSource,
        segmentationModel: MLModel,
        config: OfflineDiarizerConfig,
        chunkHandler: SegmentationChunkHandler? = nil,
        maxChunks: Int? = nil,
        warmup: Bool = true,
        retainLogProbs: Bool = true,
        retainNestedSpeakerWeights: Bool = false
    ) async throws -> SegmentationOutput {
        try await process(
            audioSource: audioSource,
            config: config,
            chunkHandler: chunkHandler,
            maxChunks: maxChunks,
            warmup: warmup,
            retainLogProbs: retainLogProbs,
            retainNestedSpeakerWeights: retainNestedSpeakerWeights,
            predict: { provider, options in
                try await segmentationModel.prediction(from: provider, options: options)
            }
        )
    }

    func process(
        audioSource: AudioSampleSource,
        config: OfflineDiarizerConfig,
        chunkHandler: SegmentationChunkHandler? = nil,
        maxChunks: Int? = nil,
        warmup: Bool = true,
        retainLogProbs: Bool = true,
        retainNestedSpeakerWeights: Bool = false,
        predict: (MLFeatureProvider, MLPredictionOptions) async throws -> MLFeatureProvider
    ) async throws -> SegmentationOutput {
        let totalSamples = audioSource.sampleCount
        guard totalSamples > 0 else {
            throw OfflineDiarizationError.noSpeechDetected
        }

        let chunkSize = config.samplesPerWindow
        let stepSize = config.samplesPerStep

        var logProbChunks: [[[Float]]] = []
        var logProbsArgmax: [Int32] = []
        var lastClasses = 0
        var speakerWeightsFlat: [Float] = []
        var nestedWeightChunks: [[[Float]]] = []
        var chunkOffsets: [Double] = []
        var frameDuration: Double = 0
        var numFrames = 0
        var processedChunkCount = 0
        var nonFiniteFrameCount = 0
        let speakerCount = Self.speakerCount
        let powersetCount = Self.powerset.count

        var classHistogram = Array(repeating: 0, count: powersetCount)
        var classProbabilitySums = Array(repeating: Float.zero, count: powersetCount)
        let chunkCallback = chunkHandler
        var chunkEmissionEnabled = chunkCallback != nil

        logger.debug(
            "Offline segmentation: chunkSize=\(chunkSize), stepSize=\(stepSize), totalSamples=\(totalSamples)"
        )

        var speechFrameCount = 0
        var winningProbabilitySum: Double = 0
        var winningProbabilityCount = 0
        var winningProbabilityMin: Float = 1
        var winningProbabilityMax: Float = 0
        var emptyClassProbabilitySum: Double = 0
        var emptyClassProbabilityCount = 0
        let probabilityThresholds: [Float] = [0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999]
        var probabilityThresholdCounts = Array(repeating: 0, count: probabilityThresholds.count)
        let emptyClassIndex = 0
        let onsetThreshold = config.speechOnsetThreshold

        let batchCapacity = max(1, min(config.segmentation.batchSize, 32))
        var globalChunkIndex = 0

        let clock = ContinuousClock()
        var prepareDuration: Duration = .zero
        var predictionDuration: Duration = .zero
        var preparedWindowCount = 0
        var slidingWindow = [Float](repeating: 0, count: chunkSize)
        var previousOffset: Int?
        let reuseEnabled = stepSize < chunkSize

        func performWarmup() async throws {
            let warmupShape: [NSNumber] = [1, 1, NSNumber(value: chunkSize)]
            let warmupKey = "offline_segmentation_warmup_\(chunkSize)"
            let warmupArray = try memoryOptimizer.getPooledBuffer(
                key: warmupKey,
                shape: warmupShape,
                dataType: .float32
            )
            let warmupPointer = warmupArray.dataPointer.assumingMemoryBound(to: Float.self)
            vDSP_vclr(warmupPointer, 1, vDSP_Length(chunkSize))

            let warmupProvider = ZeroCopyDiarizerFeatureProvider(
                features: ["audio": MLFeatureValue(multiArray: warmupArray)]
            )
            let warmupOptions = MLPredictionOptions()
            if #available(macOS 14.0, iOS 17.0, *) {
                warmupArray.prefetchToNeuralEngine()
            }
            _ = try await predict(warmupProvider, warmupOptions)
        }

        func populateWindow(
            destination: UnsafeMutablePointer<Float>,
            offset: Int
        ) throws {
            let availableForWindow = max(0, min(chunkSize, totalSamples - offset))

            if reuseEnabled,
                let lastOffset = previousOffset,
                offset == lastOffset + stepSize
            {
                try slidingWindow.withUnsafeMutableBufferPointer { pointer in
                    guard let base = pointer.baseAddress else { return }
                    let reuseCount = max(0, chunkSize - stepSize)
                    if reuseCount > 0 {
                        memmove(
                            base,
                            base.advanced(by: stepSize),
                            reuseCount * MemoryLayout<Float>.stride
                        )
                    }

                    let samplesNeeded = chunkSize - reuseCount
                    if samplesNeeded > 0 {
                        let tailOffset = offset + reuseCount
                        let available = max(
                            0,
                            min(samplesNeeded, totalSamples - tailOffset)
                        )
                        if available > 0 {
                            try audioSource.copySamples(
                                into: base.advanced(by: reuseCount),
                                offset: tailOffset,
                                count: available
                            )
                        }
                        if available < samplesNeeded {
                            vDSP_vclr(
                                base.advanced(by: reuseCount + available),
                                1,
                                vDSP_Length(samplesNeeded - available)
                            )
                        }
                    }
                }
            } else {
                try slidingWindow.withUnsafeMutableBufferPointer { pointer in
                    guard let base = pointer.baseAddress else { return }
                    if availableForWindow > 0 {
                        try audioSource.copySamples(
                            into: base,
                            offset: offset,
                            count: availableForWindow
                        )
                    }
                    if availableForWindow < chunkSize {
                        vDSP_vclr(
                            base.advanced(by: availableForWindow),
                            1,
                            vDSP_Length(chunkSize - availableForWindow)
                        )
                    }
                }
            }

            slidingWindow.withUnsafeBufferPointer { pointer in
                guard let base = pointer.baseAddress else { return }
                destination.update(from: base, count: chunkSize)
            }
            previousOffset = offset
        }

        var processedAnyBatch = false
        let offsetLimit = maxChunks.map { min(totalSamples, max(1, $0) * stepSize) } ?? totalSamples
        let estimatedChunks = max(1, (offsetLimit + stepSize - 1) / stepSize)
        var offsetIterator = stride(from: 0, to: offsetLimit, by: stepSize).makeIterator()
        var batchOffsets: [Int] = []
        batchOffsets.reserveCapacity(batchCapacity)

        // Hoisted per-frame scratch buffer reused across all batches, chunks, and frames.
        var probabilityBuffer: [Float] = []

        do {
            if warmup { try await performWarmup() }
        } catch {
            logger.debug("Segmentation warmup skipped due to error: \(error.localizedDescription)")
        }

        while true {
            try Task.checkCancellation()

            batchOffsets.removeAll(keepingCapacity: true)
            for _ in 0..<batchCapacity {
                guard let offset = offsetIterator.next() else { break }
                batchOffsets.append(offset)
            }

            if batchOffsets.isEmpty {
                break
            }

            processedAnyBatch = true
            let batchCount = batchOffsets.count
            let shape: [NSNumber] = [
                NSNumber(value: batchCount),
                1,
                NSNumber(value: chunkSize),
            ]
            let bufferKey = "offline_segmentation_audio_\(batchCount)_\(chunkSize)"
            let audioArray = try memoryOptimizer.getPooledBuffer(
                key: bufferKey,
                shape: shape,
                dataType: .float32
            )

            let ptr = audioArray.dataPointer.assumingMemoryBound(to: Float.self)

            let prepareStart = clock.now
            for (localIndex, offset) in batchOffsets.enumerated() {
                let destination = ptr.advanced(by: localIndex * chunkSize)
                try populateWindow(destination: destination, offset: offset)
            }
            prepareDuration += prepareStart.duration(to: clock.now)
            preparedWindowCount += batchOffsets.count

            let provider = ZeroCopyDiarizerFeatureProvider(
                features: ["audio": MLFeatureValue(multiArray: audioArray)]
            )

            let options = MLPredictionOptions()
            if #available(macOS 14.0, iOS 17.0, *) {
                audioArray.prefetchToNeuralEngine()
            }

            let predictionState = signposter.beginInterval("Segmentation Model Prediction")
            try Task.checkCancellation()
            let predictionStart = clock.now
            let output = try await predict(provider, options)
            predictionDuration += predictionStart.duration(to: clock.now)
            signposter.endInterval("Segmentation Model Prediction", predictionState)

            let logitsArray: MLMultiArray
            if let segments = output.featureValue(for: "segments")?.multiArrayValue {
                logitsArray = segments
            } else if let logProbs = output.featureValue(for: "log_probs")?.multiArrayValue {
                logitsArray = logProbs
            } else if let fallback = output.featureNames.compactMap({ name -> MLMultiArray? in
                output.featureValue(for: name)?.multiArrayValue
            }).first {
                logitsArray = fallback
            } else {
                let available = Array(output.featureNames)
                throw OfflineDiarizationError.processingFailed(
                    "Segmentation model missing expected multiarray output. Available: \(available)"
                )
            }

            let logitsShape = logitsArray.shape.map { $0.intValue }
            let (batchSize, frames, classes): (Int, Int, Int)
            switch logitsShape.count {
            case 3:
                batchSize = logitsShape[0]
                frames = logitsShape[1]
                classes = logitsShape[2]
            case 2:
                batchSize = 1
                frames = logitsShape[0]
                classes = logitsShape[1]
            default:
                throw OfflineDiarizationError.processingFailed(
                    "Unexpected segmentation output shape \(logitsShape)"
                )
            }

            frameDuration = config.windowDuration / Double(frames)
            numFrames = frames

            if classes > powersetCount {
                logger.error(
                    "Segmentation model returned \(classes) classes but only \(powersetCount) powerset entries available"
                )
            }

            if probabilityBuffer.count != classes {
                probabilityBuffer = [Float](repeating: 0, count: classes)
            }
            if logProbsArgmax.isEmpty, frames > 0 {
                logProbsArgmax.reserveCapacity(estimatedChunks * frames)
            }
            if speakerWeightsFlat.isEmpty, frames > 0 {
                speakerWeightsFlat.reserveCapacity(estimatedChunks * frames * speakerCount)
            }
            if retainNestedSpeakerWeights, nestedWeightChunks.isEmpty {
                nestedWeightChunks.reserveCapacity(estimatedChunks)
            }

            let logitsPointer = logitsArray.dataPointer.assumingMemoryBound(to: Float.self)

            for localIndex in 0..<batchCount {
                if localIndex >= batchSize {
                    break
                }

                lastClasses = classes
                let offset = batchOffsets[localIndex]
                chunkOffsets.append(Double(offset) / Double(config.sampleRate))

                var chunkLogProbs: [[Float]] =
                    retainLogProbs
                    ? Array(
                        repeating: Array(repeating: Float.zero, count: classes),
                        count: frames
                    )
                    : []

                var chunkSpeakerProbs: [[Float]] =
                    retainNestedSpeakerWeights
                    ? Array(
                        repeating: Array(repeating: Float.zero, count: speakerCount),
                        count: frames
                    )
                    : []

                let chunkFlatStart = speakerWeightsFlat.count
                let baseIndex = localIndex * frames * classes

                for frameIndex in 0..<frames {
                    let start = baseIndex + frameIndex * classes
                    let framePtr = logitsPointer.advanced(by: start)

                    var bestIndex = 0
                    var frameIsValid = false
                    if classes > 0 {
                        if retainLogProbs {
                            chunkLogProbs[frameIndex].withUnsafeMutableBufferPointer { destination in
                                let result = Self.computeFrameSoftmax(
                                    logits: framePtr,
                                    classes: classes,
                                    probabilities: &probabilityBuffer,
                                    logProbs: destination.baseAddress
                                )
                                bestIndex = result.bestIndex
                                frameIsValid = result.isValid
                            }
                        } else {
                            let result = Self.computeFrameSoftmax(
                                logits: framePtr,
                                classes: classes,
                                probabilities: &probabilityBuffer
                            )
                            bestIndex = result.bestIndex
                            frameIsValid = result.isValid
                        }
                    }
                    if !frameIsValid {
                        nonFiniteFrameCount += 1
                    }
                    logProbsArgmax.append(Int32(bestIndex))

                    for cls in 0..<min(classes, classProbabilitySums.count) {
                        classProbabilitySums[cls] += probabilityBuffer[cls]
                    }

                    if bestIndex < classHistogram.count {
                        classHistogram[bestIndex] += 1
                    }

                    let winningClass = min(bestIndex, powersetCount - 1)
                    let hasWinningSpeaker = Self.powerset[winningClass].contains { $0 < speakerCount }
                    let winningProbability =
                        winningClass < probabilityBuffer.count ? probabilityBuffer[winningClass] : 0
                    let emptyProbability =
                        emptyClassIndex < probabilityBuffer.count ? probabilityBuffer[emptyClassIndex] : 0

                    if hasWinningSpeaker {
                        winningProbabilitySum += Double(winningProbability)
                        winningProbabilityCount += 1
                        if winningProbability < winningProbabilityMin {
                            winningProbabilityMin = winningProbability
                        }
                        if winningProbability > winningProbabilityMax {
                            winningProbabilityMax = winningProbability
                        }
                        emptyClassProbabilitySum += Double(emptyProbability)
                        emptyClassProbabilityCount += 1

                        for (index, threshold) in probabilityThresholds.enumerated() {
                            if winningProbability >= threshold {
                                probabilityThresholdCounts[index] += 1
                            }
                        }
                    }

                    // 2026-08-07 MimicScribe fork divergence — #523's minActiveRatio filter +
                    // binary-argmax masks delete ALL embeddings for sparse speakers (hard
                    // ship-gate: 9 merge regressions, sparsest speaker lost in 6/57 files;
                    // both changes needed reverting, ratio alone insufficient); transpose fix
                    // from the same PR deliberately KEPT; revisit only with a
                    // sparse-speaker-preserving alternative (e.g. per-speaker best-N-windows
                    // floor instead of a flat ratio).
                    // Soft-probability powerset marginalization into per-speaker activities [0, 1].
                    let (s0, s1, s2) = Self.marginalizePowersetProbabilities(
                        probabilityBuffer,
                        classes: classes
                    )
                    speakerWeightsFlat.append(s0)
                    speakerWeightsFlat.append(s1)
                    speakerWeightsFlat.append(s2)
                    if retainNestedSpeakerWeights {
                        chunkSpeakerProbs[frameIndex][0] = s0
                        chunkSpeakerProbs[frameIndex][1] = s1
                        chunkSpeakerProbs[frameIndex][2] = s2
                    }

                    if frameIsValid {
                        let speechProbability = max(0, min(1, 1 - emptyProbability))
                        if speechProbability >= onsetThreshold {
                            speechFrameCount += 1
                        }
                    }
                }

                let chunkFlatEnd = speakerWeightsFlat.count

                // Pyannote community-1 powerset models provide powerset probabilities that we marginalize
                // into per-speaker activity weights for each frame (0...1).
                if retainLogProbs {
                    logProbChunks.append(chunkLogProbs)
                }
                if retainNestedSpeakerWeights {
                    nestedWeightChunks.append(chunkSpeakerProbs)
                }
                processedChunkCount += 1

                if chunkEmissionEnabled, let chunkCallback {
                    let chunkOffsetSeconds = chunkOffsets.last ?? Double(offset) / Double(config.sampleRate)
                    let chunk = SegmentationChunk(
                        chunkIndex: globalChunkIndex,
                        chunkOffsetSeconds: chunkOffsetSeconds,
                        frameDuration: frameDuration,
                        logProbs: retainLogProbs ? chunkLogProbs : [],
                        speakerWeightsFlat: Array(speakerWeightsFlat[chunkFlatStart..<chunkFlatEnd]),
                        numFrames: frames,
                        numSpeakers: speakerCount,
                        speakerWeights: retainNestedSpeakerWeights ? chunkSpeakerProbs : []
                    )
                    if try await chunkCallback(chunk) == .stop {
                        chunkEmissionEnabled = false
                    }
                }

                if globalChunkIndex == 0 {
                    var speakerCoverage = Array(repeating: 0, count: speakerCount)
                    for frameIndex in 0..<frames {
                        let frameBase = chunkFlatStart + frameIndex * speakerCount
                        for speakerIndex in 0..<speakerCount
                        where speakerWeightsFlat[frameBase + speakerIndex] >= onsetThreshold {
                            speakerCoverage[speakerIndex] += 1
                        }
                    }
                    logger.debug("Chunk 0 speaker frame counts: \(speakerCoverage)")
                }

                globalChunkIndex += 1
            }
        }

        guard processedAnyBatch else {
            throw OfflineDiarizationError.processingFailed("Segmentation produced no analysis windows")
        }

        let totalFrames = classHistogram.reduce(0, +)
        if totalFrames > 0 {
            let speechFrames = totalFrames - classHistogram[0]
            let speechRatio = Double(speechFrames) / Double(totalFrames)
            let nonSpeechProb =
                classProbabilitySums[0] / Float(totalFrames == 0 ? 1 : totalFrames)
            logger.debug(
                """
                Segmentation histogram: speechFrames=\(speechFrames) totalFrames=\(totalFrames) \
                speechRatio=\(String(format: "%.3f", speechRatio)) avgNonSpeechProb=\(String(format: "%.3f", nonSpeechProb))
                """
            )
        }

        let totalFramesWithSpeech = speechFrameCount
        let totalFramesOverall = numFrames * processedChunkCount
        if totalFramesOverall > 0 {
            let ratio = Double(totalFramesWithSpeech) / Double(totalFramesOverall)
            let ratioString = String(format: "%.3f", ratio)
            let predictedDuration = Double(totalFramesWithSpeech) * frameDuration
            let durationString = String(format: "%.1f", predictedDuration)
            logger.debug(
                "Segmentation mask speech frames = \(totalFramesWithSpeech) / \(totalFramesOverall) (ratio=\(ratioString), speechSeconds≈\(durationString)s)"
            )
        }
        if nonFiniteFrameCount > 0 {
            logger.warning(
                "Segmentation encountered \(nonFiniteFrameCount) frame(s) with NaN or non-finite logits"
            )
        }

        if winningProbabilityCount > 0 {
            let averageWinning = winningProbabilitySum / Double(winningProbabilityCount)
            logger.debug(
                """
                Winning speaker probability stats: count=\(winningProbabilityCount), \
                avg=\(String(format: "%.3f", averageWinning)), \
                min=\(String(format: "%.3f", winningProbabilityMin)), \
                max=\(String(format: "%.3f", winningProbabilityMax))
                """
            )

            var distribution: [String] = []
            for (index, threshold) in probabilityThresholds.enumerated() {
                let count = probabilityThresholdCounts[index]
                let thresholdString = String(format: "%.3f", threshold)
                distribution.append("≥\(thresholdString):\(count)")
            }
            let distributionString = distribution.joined(separator: ", ")
            logger.debug("Winning probability distribution \(distributionString)")
        }

        if emptyClassProbabilityCount > 0 {
            let averageEmpty = emptyClassProbabilitySum / Double(emptyClassProbabilityCount)
            let averageEmptyString = String(format: "%.3f", averageEmpty)
            logger.debug(
                "Empty-class probability on speech frames: avg=\(averageEmptyString)"
            )
        }

        if preparedWindowCount > 0 {
            let prepareMs = Self.milliseconds(from: prepareDuration)
            let predictionMs = Self.milliseconds(from: predictionDuration)
            let preparePerWindow = prepareMs / Double(preparedWindowCount)
            let predictionPerWindow = predictionMs / Double(preparedWindowCount)
            let prepareTotalString = String(format: "%.2f", prepareMs)
            let prepareWindowString = String(format: "%.4f", preparePerWindow)
            let predictionTotalString = String(format: "%.2f", predictionMs)
            let predictionWindowString = String(format: "%.4f", predictionPerWindow)
            let message =
                """
                Segmentation timings: windows=\(preparedWindowCount) \
                prepareTotal=\(prepareTotalString)ms (perWindow=\(prepareWindowString)ms) \
                predictionTotal=\(predictionTotalString)ms (perWindow=\(predictionWindowString)ms)
                """
            logger.debug(message)
            Self.emitProfileLog(message)
        }

        return SegmentationOutput(
            logProbs: logProbChunks,
            speakerWeights: nestedWeightChunks,
            speakerWeightsFlat: speakerWeightsFlat,
            numChunks: processedChunkCount,
            numFrames: numFrames,
            numSpeakers: speakerCount,
            chunkOffsets: chunkOffsets,
            frameDuration: frameDuration,
            logProbsArgmax: logProbsArgmax,
            logProbsClasses: lastClasses,
            nonFiniteFrameCount: nonFiniteFrameCount
        )
    }

}

extension OfflineSegmentationProcessor {
    fileprivate static func milliseconds(from duration: Duration) -> Double {
        let components = duration.components
        let secondsMs = Double(components.seconds) * 1_000
        let attosecondsMs = Double(components.attoseconds) / 1_000_000_000_000_000.0
        return secondsMs + attosecondsMs
    }

    private static let profilingLogger = AppLogger(category: "OfflineSegmentation")

    fileprivate static func emitProfileLog(_ message: String) {
        let line = "[Profiling] \(message)\n"
        if let data = line.data(using: .utf8) {
            do {
                try FileHandle.standardError.write(contentsOf: data)
            } catch {
                profilingLogger.warning("Failed to write profiling log: \(error.localizedDescription)")
            }
        }
    }
}
