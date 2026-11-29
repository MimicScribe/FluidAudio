import XCTest

@testable import FluidAudio

@available(macOS 14.0, iOS 17.0, *)
final class Pin2AUnitTests: XCTestCase {

    private struct SampleError: Error, Equatable {
        let code: Int
    }

    // MARK: - BoundedAsyncChannel

    func testBoundedAsyncChannelFIFOAndCleanFinishDrainsBufferedItems() async throws {
        let channel = BoundedAsyncChannel<Int>(capacity: 4)
        for i in 0..<4 {
            let sent = try await channel.send(i)
            XCTAssertTrue(sent)
        }
        channel.finish()

        let afterFinish = try await channel.send(99)
        XCTAssertFalse(afterFinish)

        var received: [Int] = []
        for try await value in channel {
            received.append(value)
        }
        XCTAssertEqual(received, [0, 1, 2, 3])
    }

    func testBoundedAsyncChannelBackpressureAndErrorUnblocksSuspendedProducer() async throws {
        let channel = BoundedAsyncChannel<Int>(capacity: 2)
        let s1 = try await channel.send(1)
        let s2 = try await channel.send(2)
        XCTAssertTrue(s1)
        XCTAssertTrue(s2)

        let producer = Task { () -> Result<Bool, Error> in
            do {
                let sent = try await channel.send(3)
                return .success(sent)
            } catch {
                return .failure(error)
            }
        }

        try await Task.sleep(nanoseconds: 25_000_000)

        let boom = SampleError(code: 42)
        channel.finish(throwing: boom)
        channel.finish()
        channel.finish(throwing: boom)

        let outcome = await producer.value
        switch outcome {
        case .success(let sent):
            XCTFail("Expected producer to receive SampleError(42), got success(\(sent))")
        case .failure(let error):
            XCTAssertEqual(error as? SampleError, boom)
        }

        do {
            _ = try await channel.next()
            XCTFail("Expected consumer to receive SampleError(42)")
        } catch {
            XCTAssertEqual(error as? SampleError, boom)
        }
    }

    func testBoundedAsyncChannelCancellationUnblocksParkedProducerWithoutBreakingChannel() async throws {
        let channel = BoundedAsyncChannel<Int>(capacity: 1)
        let s10 = try await channel.send(10)
        XCTAssertTrue(s10)

        let parkedProducer = Task {
            try await channel.send(20)
        }
        try await Task.sleep(nanoseconds: 25_000_000)
        parkedProducer.cancel()

        do {
            _ = try await parkedProducer.value
            XCTFail("Expected CancellationError")
        } catch is CancellationError {
            // Expected.
        }

        let first = try await channel.next()
        XCTAssertEqual(first, 10)
        let s30 = try await channel.send(30)
        XCTAssertTrue(s30)
        channel.finish()
        let second = try await channel.next()
        XCTAssertEqual(second, 30)
        let eof = try await channel.next()
        XCTAssertNil(eof)
    }

    // MARK: - VDSPOperations Zero-Alloc Overloads

    func testVDSPLogSumExpScratchMatchesLegacyBitForBit() {
        let inputs: [[Float]] = [
            [],
            [-5.25],
            [-12.5, -0.3, -1.7, -8.9, -0.01, -4.4, -2.2, -15.0],
            [100.0, 99.5, 98.0, 101.25],
            [-1000.0, -999.5, -1001.0],
        ]
        var scratch = [Float](repeating: 999.0, count: 16)
        for values in inputs {
            let legacy = VDSPOperations.logSumExp(values)
            let reused = VDSPOperations.logSumExp(values, scratch: &scratch)
            XCTAssertEqual(legacy.bitPattern, reused.bitPattern)
        }
    }

    func testVDSPFlatMatrixVectorMultiplyMatchesNestedBitForBit() {
        let matrix: [[Float]] = [
            [0, 1, 0, 0, 1, 1, 0, 1],
            [0, 0, 1, 0, 1, 0, 1, 1],
            [0, 0, 0, 1, 0, 1, 1, 1],
        ]
        let flat = matrix.flatMap { $0 }
        let vector: [Float] = [0.05, 0.22, 0.14, 0.09, 0.18, 0.11, 0.13, 0.08]
        let legacy = VDSPOperations.matrixVectorMultiply(matrix: matrix, vector: vector)
        var result = [Float](repeating: -1, count: 3)
        VDSPOperations.matrixVectorMultiply(
            flatMatrix: flat, rows: 3, columns: 8, vector: vector, result: &result
        )
        XCTAssertEqual(result.count, legacy.count)
        for i in 0..<legacy.count {
            XCTAssertEqual(result[i].bitPattern, legacy[i].bitPattern)
        }
    }

    // MARK: - VBxClustering Large-Grid Determinism

    func testVBxClusteringParallelPathIsBitDeterministic() throws {
        // 1,024 frames x 20 speakers = 20,480 >= 16,384 triggers DispatchQueue.concurrentPerform.
        let frameCount = 1_024
        let speakerCount = 20
        let dim = 16
        var features = [Double](repeating: 0.0, count: frameCount * dim)
        var initialGamma = [Double](repeating: 0.0, count: frameCount * speakerCount)
        for t in 0..<frameCount {
            let cluster = t % speakerCount
            initialGamma[t * speakerCount + cluster] = 1.0
            for d in 0..<dim {
                let angle = Double((t * 17 + d * 31 + cluster * 7) % 97) * 0.1
                features[t * dim + d] = sin(angle) + (d == (cluster % dim) ? 2.5 : 0.0)
            }
        }
        let phi = [Double](repeating: 0.25, count: dim)

        let run1 = try VBxClustering.runVBx(
            features: features,
            frameCount: frameCount,
            dimension: dim,
            phi: phi,
            initialGamma: initialGamma,
            speakerCount: speakerCount,
            maxIterations: 8,
            epsilon: 1e-4,
            Fa: 0.07,
            Fb: 0.8,
            initSmoothing: 7.0
        )
        let run2 = try VBxClustering.runVBx(
            features: features,
            frameCount: frameCount,
            dimension: dim,
            phi: phi,
            initialGamma: initialGamma,
            speakerCount: speakerCount,
            maxIterations: 8,
            epsilon: 1e-4,
            Fa: 0.07,
            Fb: 0.8,
            initSmoothing: 7.0
        )

        XCTAssertEqual(run1.elbos.map(\.bitPattern), run2.elbos.map(\.bitPattern))
        XCTAssertEqual(run1.pi.map(\.bitPattern), run2.pi.map(\.bitPattern))
        XCTAssertEqual(run1.gamma.map(\.bitPattern), run2.gamma.map(\.bitPattern))
    }
}
