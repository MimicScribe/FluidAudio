@preconcurrency import CoreML
import Accelerate
import XCTest
import os

@testable import FluidAudio

final class OfflineSegmentationProcessorTests: XCTestCase {

    private func sortedDeterministically(_ segments: [TimedSpeakerSegment]) -> [TimedSpeakerSegment] {
        segments.sorted {
            ($0.startTimeSeconds, $0.speakerId, $0.endTimeSeconds)
                < ($1.startTimeSeconds, $1.speakerId, $1.endTimeSeconds)
        }
    }

    private final class ScriptedSegmentationPredictor: Sendable {
        let framesPerChunk: Int
        let classes: Int
        /// Per-chunk logits `[chunk][frame * classes]`.
        let chunkLogits: [[Float]]
        private let nextChunk = OSAllocatedUnfairLock<Int>(initialState: 0)

        init(framesPerChunk: Int, classes: Int, chunkLogits: [[Float]]) {
            self.framesPerChunk = framesPerChunk
            self.classes = classes
            self.chunkLogits = chunkLogits
        }

        func predict(
            from input: MLFeatureProvider,
            options: MLPredictionOptions
        ) throws -> MLFeatureProvider {
            guard let audio = input.featureValue(for: "audio")?.multiArrayValue else {
                throw OfflineDiarizationError.processingFailed("Mock segmentation missing audio input")
            }
            let batchCount = audio.shape.first?.intValue ?? 1
            let shape: [NSNumber] = [
                NSNumber(value: batchCount),
                NSNumber(value: framesPerChunk),
                NSNumber(value: classes),
            ]
            let out = try MLMultiArray(shape: shape, dataType: .float32)
            let dst = out.dataPointer.assumingMemoryBound(to: Float.self)
            let chunkStride = framesPerChunk * classes
            for localIdx in 0..<batchCount {
                let chunkIndex = nextChunk.withLock { current -> Int in
                    let idx = current
                    current += 1
                    return idx
                }
                let source =
                    chunkIndex < chunkLogits.count
                    ? chunkLogits[chunkIndex]
                    : [Float](repeating: 0, count: chunkStride)
                source.withUnsafeBufferPointer { srcBuf in
                    guard let base = srcBuf.baseAddress else { return }
                    dst.advanced(by: localIdx * chunkStride).update(
                        from: base, count: min(chunkStride, source.count))
                }
            }
            return try MLDictionaryFeatureProvider(dictionary: [
                "segments": MLFeatureValue(multiArray: out)
            ])
        }
    }

    func testFlatSpeakerWeightsBitIdenticalToNestedAndCountsNonFiniteFrames() async throws {
        let frames = 6
        let classes = 8
        let chunk0: [[Float]] = [
            [-4.0, 5.0, -3.0, -3.0, -2.0, -3.0, -4.0, -5.0],  // finite, speaker 0
            [-3.0, -2.0, 4.5, -3.0, 1.0, -3.0, -2.0, -4.0],  // finite, speaker 1 + overlap
            [.nan, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  // non-finite #1 (NaN)
            [-.infinity, -.infinity, 2.0, -.infinity, -.infinity, -.infinity, -.infinity, -.infinity],  // valid masked
            [0.0, .infinity, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  // non-finite #2 (+Inf)
            [Float](repeating: -.infinity, count: classes),  // non-finite #3 (all -Inf)
        ]
        let chunk1: [[Float]] = [
            [-1.0, 0.5, 1.2, 0.8, 2.0, -0.5, 0.3, -1.5],  // finite mixed
            [0.0, 0.0, .nan, 0.0, 0.0, 0.0, 0.0, 0.0],  // non-finite #4 (mid NaN)
            [-5.0, -4.0, -4.0, 6.0, -4.0, -4.0, -4.0, -4.0],  // finite, speaker 2
            [3.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0],  // finite, silence
            [-2.0, -1.0, -1.0, -1.0, 3.0, 1.0, 2.0, 0.5],  // finite, multi-speaker overlap
            [Float](repeating: .nan, count: classes),  // non-finite #5 (all NaN)
        ]
        let flatLogits = [chunk0.flatMap { $0 }, chunk1.flatMap { $0 }]

        let config = OfflineDiarizerConfig(
            windowDuration: 1.0,
            sampleRate: 1_000,
            segmentationStepRatio: 0.5,
            segmentationBatchSize: 2
        )
        // 1_000 samples with step 500 -> exactly 2 chunks (offsets 0 and 500).
        let audio = [Float](repeating: 0.1, count: 1_000)

        let predictorFlatOnly = ScriptedSegmentationPredictor(
            framesPerChunk: frames, classes: classes, chunkLogits: flatLogits)
        let streamedFlatChunksLock = OSAllocatedUnfairLock<[SegmentationChunk]>(initialState: [])
        let flatOutput = try await OfflineSegmentationProcessor().process(
            audioSource: ArrayAudioSampleSource(samples: audio),
            config: config,
            chunkHandler: { chunk in
                streamedFlatChunksLock.withLock { $0.append(chunk) }
                return .continue
            },
            warmup: false,
            retainLogProbs: false,
            predict: { try predictorFlatOnly.predict(from: $0, options: $1) }
        )
        let streamedFlatChunks = streamedFlatChunksLock.withLock { $0 }

        let predictorWithNested = ScriptedSegmentationPredictor(
            framesPerChunk: frames, classes: classes, chunkLogits: flatLogits)
        let nestedOutput = try await OfflineSegmentationProcessor().process(
            audioSource: ArrayAudioSampleSource(samples: audio),
            config: config,
            warmup: false,
            retainLogProbs: false,
            retainNestedSpeakerWeights: true,
            predict: { try predictorWithNested.predict(from: $0, options: $1) }
        )

        // Default omits nested 3D storage while populating flat storage.
        XCTAssertTrue(flatOutput.speakerWeights.isEmpty)
        XCTAssertTrue(flatOutput.hasSpeakerWeights)
        XCTAssertEqual(flatOutput.numChunks, 2)
        XCTAssertEqual(flatOutput.numFrames, frames)
        XCTAssertEqual(flatOutput.numSpeakers, 3)
        XCTAssertEqual(flatOutput.effectiveSpeakerWeightChunkCount, 2)
        XCTAssertEqual(flatOutput.speakerWeightsFlat.count, 2 * frames * 3)
        XCTAssertEqual(flatOutput.nonFiniteFrameCount, 5)
        XCTAssertEqual(nestedOutput.nonFiniteFrameCount, 5)

        // Flat-only and nested-retained runs produce bit-identical flat weights & argmax.
        XCTAssertEqual(
            flatOutput.speakerWeightsFlat.map(\.bitPattern),
            nestedOutput.speakerWeightsFlat.map(\.bitPattern)
        )
        XCTAssertEqual(flatOutput.logProbsArgmax, nestedOutput.logProbsArgmax)

        // Every flat weight, zero-copy slice entry, and indexed lookup matches nested bit-for-bit.
        XCTAssertEqual(nestedOutput.speakerWeights.count, 2)
        for chunk in 0..<2 {
            let slice = flatOutput.speakerWeightsSlice(chunk: chunk)
            XCTAssertEqual(slice.count, frames * 3)
            let streamed = streamedFlatChunks[chunk]
            XCTAssertTrue(streamed.speakerWeights.isEmpty)
            XCTAssertEqual(streamed.numFrames, frames)
            XCTAssertEqual(streamed.numSpeakers, 3)
            XCTAssertEqual(
                streamed.speakerWeightsFlat.map(\.bitPattern),
                Array(slice).map(\.bitPattern)
            )
            for frame in 0..<frames {
                for speaker in 0..<3 {
                    let expected = nestedOutput.speakerWeights[chunk][frame][speaker]
                    let fromHelper = flatOutput.speakerWeight(chunk: chunk, frame: frame, speaker: speaker)
                    let fromSlice = slice[slice.startIndex + frame * 3 + speaker]
                    XCTAssertEqual(fromHelper.bitPattern, expected.bitPattern)
                    XCTAssertEqual(fromSlice.bitPattern, expected.bitPattern)
                }
            }
        }

        // Legacy nested-only initializer produces identical reconstruction output as flat-only.
        let legacyOutput = SegmentationOutput(
            logProbs: [],
            speakerWeights: nestedOutput.speakerWeights,
            numChunks: nestedOutput.numChunks,
            numFrames: nestedOutput.numFrames,
            numSpeakers: nestedOutput.numSpeakers,
            chunkOffsets: nestedOutput.chunkOffsets,
            frameDuration: nestedOutput.frameDuration
        )
        XCTAssertEqual(
            legacyOutput.speakerWeightsFlat.map(\.bitPattern),
            flatOutput.speakerWeightsFlat.map(\.bitPattern)
        )
        let reconstructionConfig = OfflineDiarizerConfig(
            minSegmentDuration: 0.0,
            minGapDuration: 0.0,
            segmentationMinDurationOn: 0.0,
            segmentationMinDurationOff: 0.0
        )
        let centroids: [[Double]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        let hardClusters = [[0, 1, 2], [0, 1, 2]]
        let reconstruction = OfflineReconstruction(config: reconstructionConfig)
        let flatResult = reconstruction.buildSegmentsCapturingFrameGrid(
            segmentation: flatOutput,
            hardClusters: hardClusters,
            centroids: centroids,
            captureFrameGrid: true
        )
        let legacyResult = reconstruction.buildSegmentsCapturingFrameGrid(
            segmentation: legacyOutput,
            hardClusters: hardClusters,
            centroids: centroids,
            captureFrameGrid: true
        )
        XCTAssertEqual(flatResult.segments.count, legacyResult.segments.count)
        for (lhs, rhs) in zip(
            sortedDeterministically(flatResult.segments),
            sortedDeterministically(legacyResult.segments)
        ) {
            XCTAssertEqual(lhs.speakerId, rhs.speakerId)
            XCTAssertEqual(lhs.startTimeSeconds.bitPattern, rhs.startTimeSeconds.bitPattern)
            XCTAssertEqual(lhs.endTimeSeconds.bitPattern, rhs.endTimeSeconds.bitPattern)
            XCTAssertEqual(lhs.qualityScore.bitPattern, rhs.qualityScore.bitPattern)
        }
        XCTAssertEqual(
            flatResult.frameGrid?.activationAverages.flatMap { $0 }.map(\.bitPattern),
            legacyResult.frameGrid?.activationAverages.flatMap { $0 }.map(\.bitPattern)
        )
    }

    /// Independent pre-Pin-2E HEAD reference implementation using nested `[[[Float]]]`
    /// powerset marginalization and `OfflineReconstruction` math. Verifies exact
    /// bit-for-bit (`.bitPattern`) parity against Pin 2E's flat `speakerWeightsFlat` path.
    func testGoldenFlatWeightsAndReconstructionBitIdenticalToReferenceNestedHeadMath() async throws {
        let frames = 8
        let classes = 8
        let numSpeakers = 3
        let rawChunks: [[[Float]]] = [
            // Chunk 0: single speaker, 2-speaker overlap, silence, masked -Inf, NaN
            [
                [-3.5, 4.2, -2.0, -3.0, -1.5, -2.5, -3.5, -4.5],
                [-2.0, -1.0, 3.8, -2.5, 2.2, -1.5, -2.0, -3.0],
                [-4.0, -3.0, -3.0, 5.1, -3.0, 1.4, 0.9, -2.0],
                [4.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0],
                [-.infinity, -.infinity, 1.75, -.infinity, -.infinity, -.infinity, -.infinity, -.infinity],
                [-1.0, 0.2, 0.5, 0.7, 1.8, 1.1, 0.9, 2.6],
                [.nan, 1.0, 2.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                [-2.5, 3.1, -1.2, -2.0, 0.8, -1.5, -2.5, -3.0],
            ],
            // Chunk 1: overlapping window with swapped speaker activity and +Inf / all -Inf
            [
                [-2.0, -1.5, 2.9, -1.0, 1.4, -2.0, 0.5, -2.5],
                [-3.0, 4.4, -2.0, -2.5, -1.0, 1.2, -2.0, -3.0],
                [0.0, .infinity, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [-1.5, 0.4, 1.1, 2.3, 0.7, 1.9, 1.5, 0.2],
                [-4.0, -3.0, -2.0, 4.8, -2.5, -1.5, 0.6, -2.0],
                [Float](repeating: -.infinity, count: classes),
                [-2.2, 2.7, 1.9, -1.5, 2.5, -1.0, -0.5, -1.8],
                [3.2, -1.5, -1.5, -1.5, -1.5, -1.5, -1.5, -1.5],
            ],
            // Chunk 2: trailing overlap with 3-speaker overlap and mixed activations
            [
                [-1.8, 1.6, 2.4, 0.3, 1.9, 0.8, 1.2, 0.4],
                [-3.2, -2.0, -2.0, 5.4, -2.0, -1.0, -1.0, -2.0],
                [-2.5, 3.9, -1.0, -2.0, 1.1, -0.8, -1.5, -2.2],
                [-1.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 3.5],
                [-4.5, -3.5, 4.9, -3.5, -2.0, -2.5, -1.5, -3.5],
                [2.8, -1.8, -1.8, -1.8, -1.8, -1.8, -1.8, -1.8],
                [-2.0, 2.1, -1.0, 2.2, -0.5, 2.6, -0.5, -1.2],
                [-3.0, 4.1, -2.5, -2.5, -1.5, -2.0, -2.5, -3.5],
            ],
        ]
        let flatLogits = rawChunks.map { $0.flatMap { $0 } }

        let config = OfflineDiarizerConfig(
            windowDuration: 1.0,
            sampleRate: 1_000,
            segmentationStepRatio: 0.5,
            segmentationBatchSize: 2,
            minSegmentDuration: 0.0,
            minGapDuration: 0.0,
            exclusiveSegments: false,
            segmentationMinDurationOn: 0.0,
            segmentationMinDurationOff: 0.0
        )
        // 1_500 samples with step 500 -> 3 overlapping chunks at offsets 0.0s, 0.5s, 1.0s.
        let audio = [Float](repeating: 0.1, count: 1_500)

        let predictor = ScriptedSegmentationPredictor(
            framesPerChunk: frames, classes: classes, chunkLogits: flatLogits)
        let flatOutput = try await OfflineSegmentationProcessor().process(
            audioSource: ArrayAudioSampleSource(samples: audio),
            config: config,
            warmup: false,
            retainLogProbs: false,
            retainNestedSpeakerWeights: false,
            predict: { try predictor.predict(from: $0, options: $1) }
        )

        XCTAssertTrue(flatOutput.speakerWeights.isEmpty, "flat-only path must not retain nested 3D storage")
        XCTAssertEqual(flatOutput.numChunks, 3)
        XCTAssertEqual(flatOutput.numFrames, frames)
        XCTAssertEqual(flatOutput.numSpeakers, numSpeakers)

        // Step 1: Independent pre-Pin-2E HEAD reference nested [[[Float]]] speaker weights.
        let powersetMembership: [[Int]] = [
            [], [0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2],
        ]
        let referenceNested: [[[Float]]] = rawChunks.map { chunk in
            chunk.map { frameLogits in
                var maxVal = frameLogits[0]
                var hasNaN = maxVal.isNaN
                for c in 1..<classes {
                    let v = frameLogits[c]
                    if v.isNaN { hasNaN = true }
                    if v > maxVal { maxVal = v }
                }
                guard !hasNaN, maxVal.isFinite else {
                    return [Float](repeating: 0, count: numSpeakers)
                }
                var shifted = [Float](repeating: 0, count: classes)
                var negMax = -maxVal
                frameLogits.withUnsafeBufferPointer { src in
                    shifted.withUnsafeMutableBufferPointer { dst in
                        guard let srcBase = src.baseAddress, let dstBase = dst.baseAddress else { return }
                        vDSP_vsadd(srcBase, 1, &negMax, dstBase, 1, vDSP_Length(classes))
                        var count = Int32(classes)
                        vvexpf(dstBase, dstBase, &count)
                        var expSum: Float = 0
                        vDSP_sve(dstBase, 1, &expSum, vDSP_Length(classes))
                        if expSum > 0 && expSum.isFinite {
                            var inv = 1.0 / expSum
                            vDSP_vsmul(dstBase, 1, &inv, dstBase, 1, vDSP_Length(classes))
                        } else {
                            vDSP_vclr(dstBase, 1, vDSP_Length(classes))
                        }
                    }
                }
                var sums = [Float](repeating: 0, count: numSpeakers)
                for (clsIdx, members) in powersetMembership.enumerated() {
                    let p = shifted[clsIdx]
                    for spk in members {
                        sums[spk] += p
                    }
                }
                return sums.map { min(max($0, 0), 1) }
            }
        }

        // Assert every flat weight and slice entry matches reference nested HEAD math bit-for-bit.
        for chunkIdx in 0..<3 {
            let slice = flatOutput.speakerWeightsSlice(chunk: chunkIdx)
            XCTAssertEqual(slice.count, frames * numSpeakers)
            for frameIdx in 0..<frames {
                for spkIdx in 0..<numSpeakers {
                    let expected = referenceNested[chunkIdx][frameIdx][spkIdx]
                    let flatVal = flatOutput.speakerWeightsFlat[
                        (chunkIdx * frames + frameIdx) * numSpeakers + spkIdx]
                    let sliceVal = slice[slice.startIndex + frameIdx * numSpeakers + spkIdx]
                    XCTAssertEqual(
                        flatVal.bitPattern, expected.bitPattern,
                        "flat weight mismatch at chunk=\(chunkIdx) frame=\(frameIdx) spk=\(spkIdx)")
                    XCTAssertEqual(
                        sliceVal.bitPattern, expected.bitPattern,
                        "slice weight mismatch at chunk=\(chunkIdx) frame=\(frameIdx) spk=\(spkIdx)")
                }
            }
        }

        // Step 2: Independent pre-Pin-2E HEAD reference nested reconstruction math.
        // Includes swapped cluster assignments across chunks and an unassigned (-2) slot.
        let centroids: [[Double]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        let hardClusters = [
            [0, 1, 2],
            [1, 0, -2],
            [2, 1, 0],
        ]
        let frameDuration = config.windowDuration / Double(frames)
        let chunkOffsets = [0.0, 0.5, 1.0]
        let clusterCount = centroids.count

        let maxTime = chunkOffsets.map { $0 + Double(frames) * frameDuration }.max() ?? 0.0
        let totalFrames = max(1, Int(ceil(maxTime / frameDuration)))
        var refActivationSums = Array(repeating: [Double](repeating: 0, count: clusterCount), count: totalFrames)
        var refActivationCounts = Array(repeating: [Double](repeating: 0, count: clusterCount), count: totalFrames)
        var refExpectedSums = [Double](repeating: 0, count: totalFrames)
        var refExpectedWeights = [Double](repeating: 0, count: totalFrames)

        for chunkIdx in 0..<referenceNested.count {
            let chunkOffset = chunkOffsets[chunkIdx]
            let assignments = hardClusters[chunkIdx]
            for frameIdx in 0..<referenceNested[chunkIdx].count {
                let frameStart = chunkOffset + Double(frameIdx) * frameDuration
                let globalFrame = min(max(Int((frameStart / frameDuration).rounded()), 0), totalFrames - 1)
                let weights = referenceNested[chunkIdx][frameIdx]
                var frameActivations = [Double](repeating: 0, count: clusterCount)
                for spkIdx in 0..<min(weights.count, assignments.count) {
                    let cluster = assignments[spkIdx]
                    guard cluster >= 0, cluster < clusterCount else { continue }
                    let val = Double(weights[spkIdx])
                    if val > frameActivations[cluster] {
                        frameActivations[cluster] = val
                    }
                }
                let expectedCount = weights.reduce(0.0) { $0 + Double($1) }
                refExpectedSums[globalFrame] += expectedCount
                refExpectedWeights[globalFrame] += 1
                for c in 0..<clusterCount where frameActivations[c] > 0 {
                    refActivationSums[globalFrame][c] += frameActivations[c]
                    refActivationCounts[globalFrame][c] += 1
                }
            }
        }

        var refActivationAverages = Array(
            repeating: [Double](repeating: 0, count: clusterCount), count: totalFrames)
        for frame in 0..<totalFrames {
            let sums = refActivationSums[frame]
            let counts = refActivationCounts[frame]
            var avgs = [Double](repeating: 0, count: clusterCount)
            sums.withUnsafeBufferPointer { sPtr in
                counts.withUnsafeBufferPointer { cPtr in
                    avgs.withUnsafeMutableBufferPointer { aPtr in
                        guard let sb = sPtr.baseAddress, let cb = cPtr.baseAddress, let ab = aPtr.baseAddress
                        else { return }
                        vDSP_vdivD(cb, 1, sb, 1, ab, 1, vDSP_Length(clusterCount))
                    }
                }
            }
            for c in 0..<clusterCount where counts[c] == 0 { avgs[c] = 0 }
            refActivationAverages[frame] = avgs
        }

        var refSpeakerCount = [Int](repeating: 0, count: totalFrames)
        let maxAllowed = min(clusterCount, numSpeakers)
        for frame in 0..<totalFrames where refExpectedWeights[frame] > 0 {
            let rounded = Int((refExpectedSums[frame] / refExpectedWeights[frame]).rounded(.toNearestOrEven))
            refSpeakerCount[frame] = min(max(rounded, 0), maxAllowed)
        }

        var refPerFrameClusters = [[Int]](repeating: [], count: totalFrames)
        for frame in 0..<totalFrames where refSpeakerCount[frame] > 0 {
            let ranked = refActivationSums[frame].enumerated().sorted { $0.element > $1.element }
            refPerFrameClusters[frame] = ranked.prefix(refSpeakerCount[frame]).map(\.offset)
        }

        struct RefAcc {
            var start: Double
            var end: Double
            var scoreSum: Double
            var frameCount: Int
        }
        var active: [Int: RefAcc] = [:]
        var refSegments: [TimedSpeakerSegment] = []
        func emit(_ cluster: Int, _ acc: RefAcc, _ endTime: Double) {
            guard endTime > acc.start else { return }
            let avg = acc.frameCount > 0 ? acc.scoreSum / Double(acc.frameCount) : acc.scoreSum
            refSegments.append(
                TimedSpeakerSegment(
                    speakerId: "S\(cluster + 1)",
                    embedding: centroids[cluster].map { Float($0) },
                    startTimeSeconds: Float(acc.start),
                    endTimeSeconds: Float(endTime),
                    qualityScore: Float(min(max(avg, 0), 1))
                )
            )
        }
        for frameIdx in 0..<totalFrames {
            let frameStart = Double(frameIdx) * frameDuration
            let frameEnd = frameStart + frameDuration
            let activeSet = Set(refPerFrameClusters[frameIdx])
            for (c, acc) in active where !activeSet.contains(c) {
                emit(c, acc, frameStart)
            }
            active = active.filter { activeSet.contains($0.key) }
            for c in activeSet {
                let score = refActivationAverages[frameIdx][c]
                if var existing = active[c] {
                    existing.end = frameEnd
                    existing.scoreSum += score
                    existing.frameCount += 1
                    active[c] = existing
                } else {
                    active[c] = RefAcc(start: frameStart, end: frameEnd, scoreSum: score, frameCount: 1)
                }
            }
        }
        for (c, acc) in active {
            emit(c, acc, acc.end)
        }
        let sortedRef = sortedDeterministically(refSegments)
        var expectedSegments: [TimedSpeakerSegment] = []
        if var current = sortedRef.first {
            for seg in sortedRef.dropFirst() {
                if seg.speakerId == current.speakerId,
                    Double(seg.startTimeSeconds) - Double(current.endTimeSeconds) <= 0.0
                {
                    let lhsDur = Double(current.durationSeconds)
                    let rhsDur = Double(seg.durationSeconds)
                    let totalDur = lhsDur + rhsDur
                    let blended: Float =
                        totalDur > 0
                        ? Float(
                            min(
                                max(
                                    (Double(current.qualityScore) * lhsDur + Double(seg.qualityScore) * rhsDur)
                                        / totalDur, 0), 1))
                        : min(max((current.qualityScore + seg.qualityScore) / 2, 0), 1)
                    current = TimedSpeakerSegment(
                        speakerId: current.speakerId,
                        embedding: current.embedding,
                        startTimeSeconds: current.startTimeSeconds,
                        endTimeSeconds: max(current.endTimeSeconds, seg.endTimeSeconds),
                        qualityScore: blended
                    )
                } else {
                    expectedSegments.append(current)
                    current = seg
                }
            }
            expectedSegments.append(current)
        }

        // Run Pin 2E's flat OfflineReconstruction and verify exact bit-for-bit parity.
        let reconstruction = OfflineReconstruction(config: config)
        let flatResult = reconstruction.buildSegmentsCapturingFrameGrid(
            segmentation: flatOutput,
            hardClusters: hardClusters,
            centroids: centroids,
            captureFrameGrid: true
        )

        let grid = try XCTUnwrap(flatResult.frameGrid)
        XCTAssertEqual(grid.totalFrames, totalFrames)
        XCTAssertEqual(grid.clusterCount, clusterCount)
        for frame in 0..<totalFrames {
            for c in 0..<clusterCount {
                let actual = grid.activationAverages[frame][c]
                let expected = Float(refActivationAverages[frame][c])
                XCTAssertEqual(
                    actual.bitPattern, expected.bitPattern,
                    "activationAverage mismatch at frame=\(frame) cluster=\(c)")
            }
        }

        XCTAssertFalse(expectedSegments.isEmpty)
        XCTAssertEqual(flatResult.segments.count, expectedSegments.count)
        for (actual, expected) in zip(
            sortedDeterministically(flatResult.segments),
            sortedDeterministically(expectedSegments)
        ) {
            XCTAssertEqual(actual.speakerId, expected.speakerId)
            XCTAssertEqual(actual.startTimeSeconds.bitPattern, expected.startTimeSeconds.bitPattern)
            XCTAssertEqual(actual.endTimeSeconds.bitPattern, expected.endTimeSeconds.bitPattern)
            XCTAssertEqual(actual.qualityScore.bitPattern, expected.qualityScore.bitPattern)
        }
    }

    func testNaNAndNonFiniteLogitsEmitZeroWeightsAndZeroActiveSpeakers() throws {
        let onsetThreshold = OfflineDiarizerConfig.default.speechOnsetThreshold
        let nonFiniteInputs: [(name: String, logits: [Float])] = [
            ("leading-NaN", [.nan, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0]),
            ("middle-NaN", [0.0, 2.5, .nan, -1.0, 0.0, 0.0, 0.0, 0.0]),
            ("all-NaN", [Float](repeating: .nan, count: 8)),
            ("positive-infinity", [0.0, .infinity, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ("all-negative-infinity", [Float](repeating: -.infinity, count: 8)),
        ]

        for testCase in nonFiniteInputs {
            var probs = [Float](repeating: 0.99, count: testCase.logits.count)
            var logProbs = [Float](repeating: 0.0, count: testCase.logits.count)

            let result = try testCase.logits.withUnsafeBufferPointer { logitsBuf in
                let logitsBase = try XCTUnwrap(logitsBuf.baseAddress)
                return logProbs.withUnsafeMutableBufferPointer { logProbsBuf in
                    OfflineSegmentationProcessor.computeFrameSoftmax(
                        logits: logitsBase,
                        classes: testCase.logits.count,
                        probabilities: &probs,
                        logProbs: logProbsBuf.baseAddress
                    )
                }
            }

            XCTAssertFalse(
                result.isValid,
                "\(testCase.name) logits must be flagged invalid")
            XCTAssertEqual(
                result.bestIndex, 0,
                "\(testCase.name) logits must fall back to non-speech class 0")
            XCTAssertEqual(
                probs, [Float](repeating: 0.0, count: testCase.logits.count),
                "\(testCase.name) logits must emit zero probabilities instead of uniform weights")
            XCTAssertTrue(
                logProbs.allSatisfy { $0 == -.infinity },
                "\(testCase.name) logits must emit -inf log-probabilities")

            let (s0, s1, s2) = OfflineSegmentationProcessor.marginalizePowersetProbabilities(
                probs, classes: testCase.logits.count)
            XCTAssertEqual(s0, 0.0, "\(testCase.name) speaker 0 weight must be 0")
            XCTAssertEqual(s1, 0.0, "\(testCase.name) speaker 1 weight must be 0")
            XCTAssertEqual(s2, 0.0, "\(testCase.name) speaker 2 weight must be 0")

            let activeSpeakers = [s0, s1, s2].filter { $0 >= onsetThreshold }.count
            XCTAssertEqual(
                activeSpeakers, 0,
                "\(testCase.name) logits must produce 0 active speakers (no phantom speakers)")
        }
    }

    func testFiniteAndMaskedNegInfLogitsComputeValidSoftmaxAndSpeakerWeights() throws {
        let logits: [Float] = [-4.0, 6.0, -4.0, -4.0, -4.0, -4.0, -4.0, -4.0]
        var probs = [Float](repeating: 0.0, count: logits.count)
        var logProbs = [Float](repeating: 0.0, count: logits.count)

        let result = try logits.withUnsafeBufferPointer { logitsBuf in
            let logitsBase = try XCTUnwrap(logitsBuf.baseAddress)
            return logProbs.withUnsafeMutableBufferPointer { logProbsBuf in
                OfflineSegmentationProcessor.computeFrameSoftmax(
                    logits: logitsBase,
                    classes: logits.count,
                    probabilities: &probs,
                    logProbs: logProbsBuf.baseAddress
                )
            }
        }

        XCTAssertTrue(result.isValid)
        XCTAssertEqual(result.bestIndex, 1)
        XCTAssertEqual(probs.reduce(0, +), 1.0, accuracy: 1e-5)
        for idx in 0..<logits.count {
            XCTAssertEqual(exp(logProbs[idx]), probs[idx], accuracy: 1e-5)
        }

        let (s0, s1, s2) = OfflineSegmentationProcessor.marginalizePowersetProbabilities(
            probs, classes: logits.count)
        XCTAssertGreaterThan(s0, 0.99)
        XCTAssertLessThan(s1, 0.01)
        XCTAssertLessThan(s2, 0.01)

        // Partially masked -Inf logits alongside a finite class remain valid.
        let masked: [Float] = [-.infinity, -.infinity, 2.0, -.infinity, -.infinity, -.infinity, -.infinity, -.infinity]
        let maskedResult = try masked.withUnsafeBufferPointer { logitsBuf in
            let logitsBase = try XCTUnwrap(logitsBuf.baseAddress)
            return OfflineSegmentationProcessor.computeFrameSoftmax(
                logits: logitsBase,
                classes: masked.count,
                probabilities: &probs
            )
        }
        XCTAssertTrue(maskedResult.isValid)
        XCTAssertEqual(maskedResult.bestIndex, 2)
        let (m0, m1, m2) = OfflineSegmentationProcessor.marginalizePowersetProbabilities(
            probs, classes: masked.count)
        XCTAssertEqual(m0, 0.0, accuracy: 1e-6)
        XCTAssertEqual(m1, 1.0, accuracy: 1e-6)
        XCTAssertEqual(m2, 0.0, accuracy: 1e-6)
    }

    func testOfflineReconstructionDeterministicTieBreaking() {
        let frames = 4
        let numSpeakers = 3
        let flatWeights: [Float] = [
            0.9, 0.8, 0.0,
            0.9, 0.0, 0.0,
            0.0, 0.8, 0.0,
            0.0, 0.8, 0.0,
        ]
        let segmentation = SegmentationOutput(
            logProbs: [],
            speakerWeightsFlat: flatWeights,
            numChunks: 1,
            numFrames: frames,
            numSpeakers: numSpeakers,
            chunkOffsets: [0.0],
            frameDuration: 0.25
        )
        let hardClusters = [[0, 1, 2]]
        let centroids: [[Double]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

        let mergeTieConfig = OfflineDiarizerConfig(
            minSegmentDuration: 0.0,
            minGapDuration: 0.30,
            exclusiveSegments: false,
            segmentationMinDurationOn: 0.0,
            segmentationMinDurationOff: 0.0
        )
        let mergeReconstruction = OfflineReconstruction(config: mergeTieConfig)
        let expectedMergeOrder = mergeReconstruction.buildSegments(
            segmentation: segmentation,
            hardClusters: hardClusters,
            centroids: centroids
        )
        XCTAssertEqual(expectedMergeOrder.map(\.speakerId), ["S1", "S2"])
        XCTAssertEqual(expectedMergeOrder.map(\.startTimeSeconds), [0.0, 0.0])
        XCTAssertEqual(expectedMergeOrder.map(\.endTimeSeconds), [0.5, 1.0])

        let exclusiveConfig = OfflineDiarizerConfig(
            minSegmentDuration: 0.0,
            minGapDuration: 0.0,
            exclusiveSegments: true,
            segmentationMinDurationOn: 0.0,
            segmentationMinDurationOff: 0.0
        )
        let exclusiveReconstruction = OfflineReconstruction(config: exclusiveConfig)
        let expectedExclusive = exclusiveReconstruction.buildSegments(
            segmentation: segmentation,
            hardClusters: hardClusters,
            centroids: centroids
        )
        XCTAssertEqual(expectedExclusive.map(\.speakerId), ["S1", "S2"])
        XCTAssertEqual(expectedExclusive.map(\.startTimeSeconds), [0.0, 0.5])
        XCTAssertEqual(expectedExclusive.map(\.endTimeSeconds), [0.5, 1.0])

        for _ in 0..<50 {
            let mergeRun = mergeReconstruction.buildSegments(
                segmentation: segmentation,
                hardClusters: hardClusters,
                centroids: centroids
            )
            XCTAssertEqual(mergeRun.map(\.speakerId), expectedMergeOrder.map(\.speakerId))
            XCTAssertEqual(
                mergeRun.map(\.startTimeSeconds.bitPattern),
                expectedMergeOrder.map(\.startTimeSeconds.bitPattern)
            )
            XCTAssertEqual(
                mergeRun.map(\.endTimeSeconds.bitPattern),
                expectedMergeOrder.map(\.endTimeSeconds.bitPattern)
            )

            let exclusiveRun = exclusiveReconstruction.buildSegments(
                segmentation: segmentation,
                hardClusters: hardClusters,
                centroids: centroids
            )
            XCTAssertEqual(exclusiveRun.map(\.speakerId), expectedExclusive.map(\.speakerId))
            XCTAssertEqual(
                exclusiveRun.map(\.startTimeSeconds.bitPattern),
                expectedExclusive.map(\.startTimeSeconds.bitPattern)
            )
            XCTAssertEqual(
                exclusiveRun.map(\.endTimeSeconds.bitPattern),
                expectedExclusive.map(\.endTimeSeconds.bitPattern)
            )
        }
    }
}
