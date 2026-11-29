import Foundation
import XCTest

@testable import FluidAudio

@available(macOS 14.0, iOS 17.0, *)
final class SplitWeSpeakerPoolerTests: XCTestCase {

    // MARK: - Deterministic Helpers

    /// Simple deterministic SplitMix64 PRNG so tests never depend on global RNG state.
    private struct DeterministicRNG {
        var state: UInt64

        mutating func nextUInt64() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }

        /// Uniform Float in `[-scale, +scale]`.
        mutating func nextFloat(scale: Float = 1.0) -> Float {
            let unit = Double(nextUInt64() >> 11) * (1.0 / Double(1 << 53))
            return Float((unit * 2.0 - 1.0) * Double(scale))
        }
    }

    private func makeTestWeights(
        seed: UInt64 = 0x5EED_1234
    ) throws -> (
        weights: SplitWeSpeakerWeights, rawW: [Float], rawB: [Float]
    ) {
        var rng = DeterministicRNG(state: seed)
        var rawW = [Float](repeating: 0, count: SplitWeSpeakerWeights.weightElementCount)
        for index in rawW.indices {
            rawW[index] = rng.nextFloat(scale: 0.05)
        }
        var rawB = [Float](repeating: 0, count: SplitWeSpeakerWeights.biasElementCount)
        for index in rawB.indices {
            rawB[index] = rng.nextFloat(scale: 0.1)
        }
        let weights = try SplitWeSpeakerWeights(weights: rawW, bias: rawB)
        return (weights, rawW, rawB)
    }

    private func makeTestFeatures(seed: UInt64 = 0xCAFE_BABE) -> [Float] {
        var rng = DeterministicRNG(state: seed)
        var features = [Float](repeating: 0, count: SplitWeSpeakerExtractor.featureElementCount)
        for index in features.indices {
            features[index] = rng.nextFloat(scale: 1.5)
        }
        return features
    }

    /// Independent scalar Double-precision reference implementation of §3.2 TSTP + seg_1 + L2 norm.
    private func scalarDoubleReference(
        features: [Float],
        mask589: [Float],
        rawW: [Float],
        rawB: [Float]
    ) -> [Double] {
        let channels = SplitWeSpeakerExtractor.featureChannels
        let frames = SplitWeSpeakerExtractor.featureFrames
        let statsDim = SplitWeSpeakerWeights.statsDimension
        let embDim = SplitWeSpeakerWeights.embeddingDimension

        // 1. 2-tap align_corners=True linear interpolation: 589 -> 125
        var w125 = [Double](repeating: 0, count: frames)
        for t in 0..<frames {
            let pos = Double(t) * 588.0 / 124.0
            let lo = Int(floor(pos))
            let hi = min(lo + 1, 588)
            let wr = pos - Double(lo)
            let wl = 1.0 - wr
            w125[t] = Double(mask589[lo]) * wl + Double(mask589[hi]) * wr
        }

        // 2. Denominators
        var v1Raw = 0.0
        var v2 = 0.0
        for t in 0..<frames {
            v1Raw += w125[t]
            v2 += w125[t] * w125[t]
        }
        let v1 = v1Raw + 1e-4
        let denom = (v1 - v2 / v1) + 1e-4

        // 3 & 4. Weighted mean & centered weighted std
        var stats = [Double](repeating: 0, count: statsDim)
        for c in 0..<channels {
            let rowBase = c * frames
            var meanAccum = 0.0
            for t in 0..<frames {
                meanAccum += Double(features[rowBase + t]) * w125[t]
            }
            let mean = meanAccum / v1
            stats[c] = mean

            var varAccum = 0.0
            for t in 0..<frames {
                let diff = Double(features[rowBase + t]) - mean
                varAccum += diff * diff * w125[t]
            }
            let variance = max(varAccum / denom, 1e-6)
            stats[channels + c] = sqrt(variance)
        }

        // 5. seg_1 linear projection
        var emb = [Double](repeating: 0, count: embDim)
        for row in 0..<embDim {
            var acc = Double(rawB[row])
            let wBase = row * statsDim
            for col in 0..<statsDim {
                acc += Double(rawW[wBase + col]) * stats[col]
            }
            emb[row] = acc
        }

        // 6. L2 norm with 1e-4 floor
        var sumSq = 0.0
        for value in emb {
            sumSq += value * value
        }
        let norm = max(sqrt(max(0.0, sumSq)), 1e-4)
        return emb.map { $0 / norm }
    }

    private func compareToReference(
        actual: [Float],
        reference: [Double]
    ) -> (maxAbsDiff: Double, cosine: Double) {
        XCTAssertEqual(actual.count, reference.count)
        var maxAbs = 0.0
        var dot = 0.0
        var normA = 0.0
        var normR = 0.0
        for (a, r) in zip(actual, reference) {
            let ad = Double(a)
            maxAbs = max(maxAbs, abs(ad - r))
            dot += ad * r
            normA += ad * ad
            normR += r * r
        }
        let denom = sqrt(normA) * sqrt(normR)
        let cosine = denom > 0 ? dot / denom : 1.0
        return (maxAbs, cosine)
    }

    // MARK: - Test 1: Scalar Double Reference Parity

    func testHostPoolerMatchesScalarDoubleReferenceAcrossMaskRegimes() throws {
        let (weights, rawW, rawB) = try makeTestWeights()
        let features = makeTestFeatures()

        // Regime 1: Full soft mask
        var fullSoft = [Float](repeating: 0, count: SplitWeSpeakerExtractor.maskFrameCount)
        for index in fullSoft.indices {
            let phase = Float(index) / Float(SplitWeSpeakerExtractor.maskFrameCount)
            fullSoft[index] = 0.15 + 0.8 * (0.5 + 0.5 * sin(phase * 11.0))
        }

        // Regime 2: Sparse mask (10 active frames in middle)
        var sparseMask = [Float](repeating: 0, count: SplitWeSpeakerExtractor.maskFrameCount)
        for index in 290..<300 {
            sparseMask[index] = 0.85
        }

        // Regime 3: Tiny mask (1e-5 weight sum regime — stresses v1_eps, denom_eps, var_clamp_min)
        var tinyMask = [Float](repeating: 0, count: SplitWeSpeakerExtractor.maskFrameCount)
        for index in 100..<105 {
            tinyMask[index] = 1e-5
        }

        // Regime 4: All-zero mask (stresses 1e-4 floor and zero-weight stability)
        let zeroMask = [Float](repeating: 0, count: SplitWeSpeakerExtractor.maskFrameCount)

        let regimes: [(name: String, mask: [Float])] = [
            ("full-soft", fullSoft),
            ("sparse", sparseMask),
            ("tiny-1e-5", tinyMask),
            ("zero", zeroMask),
        ]

        for regime in regimes {
            let actual: [Float] = features.withUnsafeBufferPointer { buffer in
                guard let baseAddress = buffer.baseAddress else {
                    XCTFail("Expected non-nil baseAddress for features buffer")
                    return []
                }
                return SplitWeSpeakerExtractor.poolFeaturesForTesting(
                    weights: weights,
                    features: baseAddress,
                    channelStride: SplitWeSpeakerExtractor.featureFrames,
                    frameStride: 1,
                    mask589: regime.mask
                )
            }
            let reference = scalarDoubleReference(
                features: features,
                mask589: regime.mask,
                rawW: rawW,
                rawB: rawB
            )
            let metrics = compareToReference(actual: actual, reference: reference)
            XCTAssertEqual(actual.count, SplitWeSpeakerExtractor.embeddingDimension)
            XCTAssertTrue(actual.allSatisfy(\.isFinite), "Regime \(regime.name) produced non-finite values")
            XCTAssertLessThan(
                metrics.maxAbsDiff,
                1e-5,
                "Regime \(regime.name) maxAbsDiff=\(metrics.maxAbsDiff) exceeded 1e-5"
            )
            XCTAssertGreaterThan(
                metrics.cosine,
                0.999999,
                "Regime \(regime.name) cosine=\(metrics.cosine) below 0.999999"
            )
        }
    }

    func testNonFiniteFeatureIsPassedThroughWithoutZeroing() throws {
        let (weights, _, _) = try makeTestWeights()
        var features = makeTestFeatures()
        features[42 * SplitWeSpeakerExtractor.featureFrames + 17] = Float.nan
        let mask = [Float](repeating: 1.0, count: SplitWeSpeakerExtractor.maskFrameCount)

        let actual: [Float] = features.withUnsafeBufferPointer { buffer in
            guard let baseAddress = buffer.baseAddress else {
                XCTFail("Expected non-nil baseAddress")
                return []
            }
            return SplitWeSpeakerExtractor.poolFeaturesForTesting(
                weights: weights,
                features: baseAddress,
                channelStride: SplitWeSpeakerExtractor.featureFrames,
                frameStride: 1,
                mask589: mask
            )
        }

        XCTAssertEqual(actual.count, SplitWeSpeakerExtractor.embeddingDimension)
        XCTAssertTrue(
            actual.contains { !$0.isFinite },
            "Non-finite backbone outputs must pass through so downstream filters drop the row (L2)"
        )
    }

    func testNon589MaskResamplesIdenticallyToPreResampledMask() throws {
        let (weights, _, _) = try makeTestWeights()
        let features = makeTestFeatures()
        let shortMask = (0..<295).map { idx -> Float in
            idx >= 50 && idx < 180 ? 0.75 : 0.05
        }
        let preResampled = WeightInterpolation.resample(
            shortMask,
            to: SplitWeSpeakerExtractor.maskFrameCount
        )

        let fromShort: [Float] = features.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return [] }
            return SplitWeSpeakerExtractor.poolFeaturesForTesting(
                weights: weights,
                features: base,
                channelStride: SplitWeSpeakerExtractor.featureFrames,
                frameStride: 1,
                mask589: shortMask
            )
        }
        let fromResampled: [Float] = features.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return [] }
            return SplitWeSpeakerExtractor.poolFeaturesForTesting(
                weights: weights,
                features: base,
                channelStride: SplitWeSpeakerExtractor.featureFrames,
                frameStride: 1,
                mask589: preResampled
            )
        }

        XCTAssertEqual(fromShort.map(\.bitPattern), fromResampled.map(\.bitPattern))
    }

    // MARK: - Test 2: Stride & Alignment Bit-Identity (M7)

    func testStrideAndAlignmentProduceBitIdenticalEmbeddings() throws {
        let (weights, _, _) = try makeTestWeights(seed: 0x1234_ABCD)
        let contiguous = makeTestFeatures(seed: 0xDEAD_BEEF)
        let channels = SplitWeSpeakerExtractor.featureChannels
        let frames = SplitWeSpeakerExtractor.featureFrames

        var mask = [Float](repeating: 0, count: SplitWeSpeakerExtractor.maskFrameCount)
        for index in 60..<420 {
            mask[index] = 0.25 + 0.7 * Float(index - 60) / 360.0
        }

        // Layout A: contiguous channelStride=125, frameStride=1
        let embStride125: [Float] = contiguous.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return [] }
            return SplitWeSpeakerExtractor.poolFeaturesForTesting(
                weights: weights,
                features: base,
                channelStride: 125,
                frameStride: 1,
                mask589: mask
            )
        }

        // Layout B: ANE padded channelStride=128, frameStride=1 (with NaN poison in padding cols 125..<128)
        let stride128 = 128
        var padded128 = [Float](repeating: Float.nan, count: channels * stride128)
        for c in 0..<channels {
            for t in 0..<frames {
                padded128[c * stride128 + t] = contiguous[c * frames + t]
            }
        }
        let embStride128: [Float] = padded128.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return [] }
            return SplitWeSpeakerExtractor.poolFeaturesForTesting(
                weights: weights,
                features: base,
                channelStride: stride128,
                frameStride: 1,
                mask589: mask
            )
        }

        // Layout C: non-contiguous frameStride=2, channelStride=260 (with NaN poison in unused slots)
        let frameStride2 = 2
        let channelStride260 = 260
        var strided2 = [Float](repeating: Float.nan, count: channels * channelStride260)
        for c in 0..<channels {
            for t in 0..<frames {
                strided2[c * channelStride260 + t * frameStride2] = contiguous[c * frames + t]
            }
        }
        let embFrameStride2: [Float] = strided2.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return [] }
            return SplitWeSpeakerExtractor.poolFeaturesForTesting(
                weights: weights,
                features: base,
                channelStride: channelStride260,
                frameStride: frameStride2,
                mask589: mask
            )
        }

        // Layout D: deliberately non-64-byte-aligned source pointer (offset by 3 floats = 12 bytes)
        let unalignedPrefix = 3
        var shifted = [Float](repeating: Float.nan, count: unalignedPrefix + contiguous.count)
        for index in contiguous.indices {
            shifted[unalignedPrefix + index] = contiguous[index]
        }
        let embUnaligned: [Float] = shifted.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return [] }
            let unalignedPtr = base.advanced(by: unalignedPrefix)
            XCTAssertNotEqual(
                Int(bitPattern: unalignedPtr) % 64,
                0,
                "Test source pointer should be non-64-byte-aligned"
            )
            return SplitWeSpeakerExtractor.poolFeaturesForTesting(
                weights: weights,
                features: unalignedPtr,
                channelStride: 125,
                frameStride: 1,
                mask589: mask
            )
        }

        let referenceBits = embStride125.map(\.bitPattern)
        XCTAssertEqual(referenceBits.count, SplitWeSpeakerExtractor.embeddingDimension)
        XCTAssertEqual(
            embStride128.map(\.bitPattern),
            referenceBits,
            "channelStride=128 must be bit-identical to channelStride=125"
        )
        XCTAssertEqual(
            embFrameStride2.map(\.bitPattern),
            referenceBits,
            "frameStride=2 must be bit-identical to contiguous layout"
        )
        XCTAssertEqual(
            embUnaligned.map(\.bitPattern),
            referenceBits,
            "Non-64-byte-aligned source must be bit-identical to aligned layout"
        )
    }

    // MARK: - Test 3: SplitWeSpeakerWeights mmap & Validation

    func testWeightsMmapRoundTripAndValidation() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("SplitWeSpeakerWeightsTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let (_, rawW, rawB) = try makeTestWeights(seed: 0x0102_0304)
        let weightURL = tempDir.appendingPathComponent(SplitWeSpeakerWeights.weightFileName)
        let biasURL = tempDir.appendingPathComponent(SplitWeSpeakerWeights.biasFileName)

        let weightData = rawW.withUnsafeBytes { Data($0) }
        let biasData = rawB.withUnsafeBytes { Data($0) }
        XCTAssertEqual(weightData.count, SplitWeSpeakerWeights.weightByteCount)
        XCTAssertEqual(biasData.count, SplitWeSpeakerWeights.biasByteCount)
        try weightData.write(to: weightURL)
        try biasData.write(to: biasURL)

        // Valid mmap load via directory convenience init
        let loaded = try SplitWeSpeakerWeights(directory: tempDir)
        XCTAssertTrue(loaded.isMemoryMapped, "Page-aligned temp files should stay memory-mapped")

        // Verify exact float round-trip through withPointers
        loaded.withPointers { wPtr, bPtr in
            for idx in [0, 1, 5_119, 5_120, SplitWeSpeakerWeights.weightElementCount - 1] {
                XCTAssertEqual(wPtr[idx].bitPattern, rawW[idx].bitPattern)
            }
            for idx in 0..<SplitWeSpeakerWeights.biasElementCount {
                XCTAssertEqual(bPtr[idx].bitPattern, rawB[idx].bitPattern)
            }
        }

        // Size validation: truncated weight file
        let badWeightURL = tempDir.appendingPathComponent("bad_weight.bin")
        try weightData.dropLast(4).write(to: badWeightURL)
        XCTAssertThrowsError(try SplitWeSpeakerWeights(weightURL: badWeightURL, biasURL: biasURL))

        // Size validation: oversized bias file
        let badBiasURL = tempDir.appendingPathComponent("bad_bias.bin")
        var oversizedBias = biasData
        oversizedBias.append(contentsOf: [0, 0, 0, 0])
        try oversizedBias.write(to: badBiasURL)
        XCTAssertThrowsError(try SplitWeSpeakerWeights(weightURL: weightURL, biasURL: badBiasURL))

        // Non-finite validation: NaN in mmap weight file
        var nanW = rawW
        nanW[123_456] = Float.nan
        let nanWeightURL = tempDir.appendingPathComponent("nan_weight.bin")
        try nanW.withUnsafeBytes { Data($0) }.write(to: nanWeightURL)
        XCTAssertThrowsError(try SplitWeSpeakerWeights(weightURL: nanWeightURL, biasURL: biasURL))

        // Non-finite validation: +Inf in mmap bias file
        var infB = rawB
        infB[12] = Float.infinity
        let infBiasURL = tempDir.appendingPathComponent("inf_bias.bin")
        try infB.withUnsafeBytes { Data($0) }.write(to: infBiasURL)
        XCTAssertThrowsError(try SplitWeSpeakerWeights(weightURL: weightURL, biasURL: infBiasURL))

        // In-memory validation rejects wrong counts and non-finite values
        XCTAssertThrowsError(try SplitWeSpeakerWeights(weights: Array(rawW.dropLast()), bias: rawB))
        XCTAssertThrowsError(try SplitWeSpeakerWeights(weights: rawW, bias: Array(rawB.dropLast())))
        XCTAssertThrowsError(try SplitWeSpeakerWeights(weights: nanW, bias: rawB))
        XCTAssertThrowsError(try SplitWeSpeakerWeights(weights: rawW, bias: infB))

        // Missing file throws
        let missingURL = tempDir.appendingPathComponent("does_not_exist.bin")
        XCTAssertThrowsError(try SplitWeSpeakerWeights(weightURL: missingURL, biasURL: biasURL))
    }

    // MARK: - Test 4: Skip-Hit Gating & OutputBackingsPolicy 3-Strike Fallback

    func testSkipHitGatingRunsBackboneAtMostOncePerChunkAndZeroTimesOnAllHits() throws {
        let cached0 = [Float](repeating: 0.1, count: 4)
        let cached1 = [Float](repeating: 0.2, count: 4)
        let cached2 = [Float](repeating: 0.3, count: 4)

        // Case 1: All 3 speakers hit cache -> 0 backbone calls, 0 pool calls
        var backboneCalls = 0
        var poolCalls = 0
        var computedSlots: [Int] = []
        let allHitResults = try SplitWeSpeakerExtractor.evaluateChunkWithLazyBackbone(
            masks: [0, 1, 2],
            cachedEmbedding: { slot, _ in
                [cached0, cached1, cached2][slot]
            },
            runBackbone: { backboneCalls += 1 },
            poolMask: { mask in
                poolCalls += 1
                return [Float(mask)]
            },
            onComputed: { slot, _, _ in computedSlots.append(slot) }
        )
        XCTAssertEqual(backboneCalls, 0, "All-hit chunk must execute 0 ANE backbone calls")
        XCTAssertEqual(poolCalls, 0)
        XCTAssertTrue(computedSlots.isEmpty)
        XCTAssertEqual(allHitResults, [cached0, cached1, cached2])

        // Case 2: All 3 speakers miss -> exactly 1 backbone call, 3 pool calls
        backboneCalls = 0
        poolCalls = 0
        computedSlots = []
        let allMissResults = try SplitWeSpeakerExtractor.evaluateChunkWithLazyBackbone(
            masks: [10, 20, 30],
            cachedEmbedding: { _, _ in nil },
            runBackbone: { backboneCalls += 1 },
            poolMask: { mask in
                poolCalls += 1
                return [Float(mask), Float(mask + 1)]
            },
            onComputed: { slot, _, _ in computedSlots.append(slot) }
        )
        XCTAssertEqual(backboneCalls, 1, "3-speaker miss chunk must run backbone exactly once")
        XCTAssertEqual(poolCalls, 3)
        XCTAssertEqual(computedSlots, [0, 1, 2])
        XCTAssertEqual(allMissResults, [[10, 11], [20, 21], [30, 31]])

        // Case 3: Mixed (slot 0 hit, slot 1 miss, slot 2 hit) -> 1 backbone call, 1 pool call
        backboneCalls = 0
        poolCalls = 0
        computedSlots = []
        let mixedResults = try SplitWeSpeakerExtractor.evaluateChunkWithLazyBackbone(
            masks: [100, 200, 300],
            cachedEmbedding: { slot, _ in
                slot == 1 ? nil : [cached0, cached1, cached2][slot]
            },
            runBackbone: { backboneCalls += 1 },
            poolMask: { mask in
                poolCalls += 1
                return [Float(mask)]
            },
            onComputed: { slot, _, _ in computedSlots.append(slot) }
        )
        XCTAssertEqual(backboneCalls, 1)
        XCTAssertEqual(poolCalls, 1)
        XCTAssertEqual(computedSlots, [1])
        XCTAssertEqual(mixedResults, [cached0, [200], cached2])
    }

    func testOutputBackingsPolicyThreeStrikeRecoveryAndDisable() throws {
        struct SimulatedBackingError: Error {}

        let policy = OutputBackingsPolicy()
        XCTAssertTrue(policy.shouldUseBackings)

        // Two transient failures followed by one backed success reset the streak to 0.
        for _ in 0..<2 {
            let value = try policy.attempt(
                backed: { throw SimulatedBackingError() },
                unbacked: { "unbacked" }
            )
            XCTAssertEqual(value, "unbacked")
            XCTAssertTrue(policy.shouldUseBackings)
        }
        XCTAssertEqual(policy.consecutiveFailures, 2)

        let recovered = try policy.attempt(
            backed: { "backed" },
            unbacked: { "unbacked" }
        )
        XCTAssertEqual(recovered, "backed")
        XCTAssertEqual(policy.consecutiveFailures, 0)
        XCTAssertTrue(policy.shouldUseBackings)

        // Three consecutive backing failures permanently disable outputBackings.
        for expectedFailures in 1...3 {
            let value = try policy.attempt(
                backed: { throw SimulatedBackingError() },
                unbacked: { "unbacked-\(expectedFailures)" }
            )
            XCTAssertEqual(value, "unbacked-\(expectedFailures)")
            XCTAssertEqual(policy.consecutiveFailures, expectedFailures)
        }
        XCTAssertFalse(policy.shouldUseBackings)
        XCTAssertTrue(policy.isPermanentlyDisabled)

        // Subsequent attempts bypass backed closure completely.
        var backedCalled = false
        let postDisable = try policy.attempt(
            backed: {
                backedCalled = true
                return "backed"
            },
            unbacked: { "unbacked-direct" }
        )
        XCTAssertEqual(postDisable, "unbacked-direct")
        XCTAssertFalse(backedCalled)
    }

    func testTotalBackboneCallCounterResetAndKillSwitchConstant() {
        SplitWeSpeakerExtractor.resetTotalBackboneCallCountForTesting()
        XCTAssertEqual(SplitWeSpeakerExtractor.totalBackboneCallCount, 0)
        // Unless MIMICSCRIBE_WESPEAKER_SPLIT=0 is explicitly set in the test environment, split defaults ON.
        let envValue = ProcessInfo.processInfo.environment["MIMICSCRIBE_WESPEAKER_SPLIT"]
        XCTAssertEqual(SplitWeSpeakerExtractor.isEnabled, envValue != "0")
    }
}
