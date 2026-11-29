import XCTest

@testable import FluidAudio

final class OfflineSegmentationProcessorTests: XCTestCase {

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
}
