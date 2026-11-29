import Accelerate
import CoreML
import Foundation
import OSLog
import os

@available(macOS 14.0, iOS 17.0, *)
private final class PLDABufferPool: @unchecked Sendable {
    private let lock = NSLock()
    let outputBackingsPolicy = OutputBackingsPolicy()
    private var inputPool: [Int: [MLMultiArray]] = [:]
    private var outputPool: [Int: [MLMultiArray]] = [:]

    func checkoutInput(
        batchSize: Int,
        embeddingDimension: Int,
        memoryOptimizer: ANEMemoryOptimizer
    ) throws -> MLMultiArray {
        lock.lock()
        let recycled = inputPool[batchSize]?.popLast()
        lock.unlock()
        if let recycled {
            return recycled
        }
        return try memoryOptimizer.createAlignedArray(
            shape: [NSNumber(value: batchSize), NSNumber(value: embeddingDimension)],
            dataType: .float32
        )
    }

    func returnInput(_ array: MLMultiArray, batchSize: Int) {
        lock.lock()
        var list = inputPool[batchSize] ?? []
        if list.count < 4 {
            list.append(array)
            inputPool[batchSize] = list
        }
        lock.unlock()
    }

    func checkoutOutputBacking(batchSize: Int, rhoDimension: Int) throws -> MLMultiArray? {
        guard outputBackingsPolicy.shouldUseBackings else {
            return nil
        }
        lock.lock()
        let existing = outputPool[batchSize]?.popLast()
        lock.unlock()
        if let existing {
            return existing
        }
        return try MLMultiArray(
            shape: [NSNumber(value: batchSize), NSNumber(value: rhoDimension)],
            dataType: .float32
        )
    }

    func returnOutputBacking(_ array: MLMultiArray, batchSize: Int) {
        guard outputBackingsPolicy.shouldUseBackings else { return }
        lock.lock()
        if outputBackingsPolicy.shouldUseBackings {
            var list = outputPool[batchSize] ?? []
            if list.count < 4 {
                list.append(array)
                outputPool[batchSize] = list
            }
        }
        lock.unlock()
    }

    func clearOutputPool() {
        lock.lock()
        outputPool.removeAll()
        lock.unlock()
    }
}

@available(macOS 14.0, iOS 17.0, *)
public struct PLDATransform {
    private let pldaRhoModel: MLModel
    private let psi: [Double]
    private let memoryOptimizer = ANEMemoryOptimizer()
    private let logger = AppLogger(category: "OfflinePLDA")
    private let bufferPool = PLDABufferPool()
    private let supportsRhoOutputBacking: Bool

    private let embeddingDimension = 256
    private let rhoDimension = 128
    private let maxBatchSize = 32

    public init(pldaRhoModel: MLModel, psi: [Double]) {
        self.pldaRhoModel = pldaRhoModel
        self.psi = psi
        let outputs = pldaRhoModel.modelDescription.outputDescriptionsByName
        if outputs.count == 1,
            let rhoDescription = outputs["rho"],
            rhoDescription.type == .multiArray,
            rhoDescription.multiArrayConstraint?.dataType == .float32
        {
            self.supportsRhoOutputBacking = true
        } else {
            self.supportsRhoOutputBacking = false
        }
    }

    public var phiParameters: [Double] { psi }

    internal var outputBackingsPolicy: OutputBackingsPolicy { bufferPool.outputBackingsPolicy }

    /// Transform a sequence of 256-dimensional embeddings into 128-dimensional
    /// PLDA-space rho features using the Core ML model exported from Pyannote.
    public func transform(_ embeddings: [[Float]], warmup: Bool = false) async throws -> [[Double]] {
        guard !embeddings.isEmpty else { return [] }

        for embedding in embeddings {
            guard embedding.count == embeddingDimension else {
                throw OfflineDiarizationError.invalidConfiguration(
                    "Expected \(embeddingDimension)-dim embeddings, got \(embedding.count)"
                )
            }
        }

        var results: [[Double]] = []
        results.reserveCapacity(embeddings.count)

        if warmup {
            do {
                try await performWarmup()
            } catch {
                logger.debug("PLDA warmup skipped due to error: \(error.localizedDescription)")
            }
        }

        var startIndex = 0
        while startIndex < embeddings.count {
            try Task.checkCancellation()
            let endIndex = min(startIndex + maxBatchSize, embeddings.count)
            let batch = embeddings[startIndex..<endIndex]
            let batchResults = try await transformBatch(batch)
            results.append(contentsOf: batchResults)
            startIndex = endIndex
        }

        return results
    }

    /// Convenience wrapper for single-embedding transform.
    public func transform(_ embedding: [Float]) async throws -> [Double] {
        guard embedding.count == embeddingDimension else {
            throw OfflineDiarizationError.invalidConfiguration(
                "Expected \(embeddingDimension)-dim embedding, got \(embedding.count)"
            )
        }
        let transformed = try await transform([embedding], warmup: false)
        return transformed.first ?? []
    }

    /// Decision-relevant two-covariance PLDA log-likelihood-ratio score
    /// between a query and a candidate, both in PLDA-projected rho space.
    ///
    /// Returns the terms of the LLR that vary with the *candidate* given
    /// a fixed query: the bilinear "psi-weighted dot product" minus the
    /// candidate's PLDA-weighted self-energy. The query's own self-energy
    /// and the log-determinant constant drop out of argmax-over-candidates
    /// comparisons, so this score gives the correct ranking when picking
    /// the most-likely cluster for a query.
    ///
    /// Score formula (in the eigendecomposed basis where Σ_w = I and
    /// Σ_b = diag(psi)):
    ///
    ///   score(q, c) = Σ_k [ psi_k / (1 + 2·psi_k) ] · q_k · c_k
    ///              − Σ_k [ psi_k² / (2·(1+psi_k)·(1+2·psi_k)) ] · c_k²
    ///
    /// Reference: Brummer & van Leeuwen (2010), "The speaker partitioning
    /// problem" — standard two-covariance PLDA scoring formulation.
    /// Distinct from `score(_:_:)` which is plain cosine on rho.
    public func llrScore(_ query: [Double], _ candidate: [Double]) -> Double {
        guard query.count == rhoDimension, candidate.count == rhoDimension,
            psi.count == rhoDimension
        else { return 0 }
        var bilinear: Double = 0
        var candidateSelfEnergy: Double = 0
        for k in 0..<rhoDimension {
            let p = psi[k]
            let onePlusPsi = 1.0 + p
            let onePlusTwoPsi = 1.0 + 2.0 * p
            let a = p / onePlusTwoPsi
            let b = (p * p) / (2.0 * onePlusPsi * onePlusTwoPsi)
            bilinear += a * query[k] * candidate[k]
            candidateSelfEnergy += b * candidate[k] * candidate[k]
        }
        return bilinear - candidateSelfEnergy
    }

    /// Cosine similarity score between two rho vectors.
    public func score(_ lhs: [Double], _ rhs: [Double]) -> Double {
        guard lhs.count == rhoDimension, rhs.count == rhoDimension else {
            return 0
        }

        var dot: Double = 0
        var normLhs: Double = 0
        var normRhs: Double = 0

        lhs.withUnsafeBufferPointer { lhsPointer in
            rhs.withUnsafeBufferPointer { rhsPointer in
                vDSP_dotprD(
                    lhsPointer.baseAddress!,
                    1,
                    rhsPointer.baseAddress!,
                    1,
                    &dot,
                    vDSP_Length(rhoDimension)
                )
                vDSP_dotprD(
                    lhsPointer.baseAddress!,
                    1,
                    lhsPointer.baseAddress!,
                    1,
                    &normLhs,
                    vDSP_Length(rhoDimension)
                )
                vDSP_dotprD(
                    rhsPointer.baseAddress!,
                    1,
                    rhsPointer.baseAddress!,
                    1,
                    &normRhs,
                    vDSP_Length(rhoDimension)
                )
            }
        }

        let magnitude = sqrt(normLhs) * sqrt(normRhs)
        if magnitude <= 0 {
            return 0
        }

        return dot / magnitude
    }

    private func transformBatch(_ embeddings: ArraySlice<[Float]>) async throws -> [[Double]] {
        guard !embeddings.isEmpty else { return [] }
        guard embeddings.count <= maxBatchSize else {
            throw OfflineDiarizationError.invalidBatchSize(
                "PldaRho batch size must be <= \(maxBatchSize), got \(embeddings.count)"
            )
        }

        let batchSize = embeddings.count
        let inputArray = try bufferPool.checkoutInput(
            batchSize: batchSize,
            embeddingDimension: embeddingDimension,
            memoryOptimizer: memoryOptimizer
        )
        defer { bufferPool.returnInput(inputArray, batchSize: batchSize) }

        let pointer = inputArray.dataPointer.assumingMemoryBound(to: Float.self)

        for (batchIndex, embedding) in embeddings.enumerated() {
            let base = batchIndex * embeddingDimension
            embedding.withUnsafeBufferPointer { buffer in
                guard let sourceBase = buffer.baseAddress else { return }
                vDSP_mmov(
                    sourceBase,
                    pointer.advanced(by: base),
                    vDSP_Length(embeddingDimension),
                    1,
                    vDSP_Length(embeddingDimension),
                    1
                )
            }
        }

        let leasedOutputBacking: MLMultiArray? =
            supportsRhoOutputBacking
            ? try bufferPool.checkoutOutputBacking(batchSize: batchSize, rhoDimension: rhoDimension)
            : nil
        defer {
            if let leasedOutputBacking {
                bufferPool.returnOutputBacking(leasedOutputBacking, batchSize: batchSize)
            }
        }

        let provider = autoreleasepool {
            ZeroCopyDiarizerFeatureProvider(
                features: ["embeddings": MLFeatureValue(multiArray: inputArray)]
            )
        }

        let runUnbacked: () async throws -> MLMultiArray = {
            let retryOptions = autoreleasepool { MLPredictionOptions() }
            let output = try await pldaRhoModel.prediction(from: provider, options: retryOptions)
            return try autoreleasepool {
                guard let array = output.featureValue(for: "rho")?.multiArrayValue else {
                    throw OfflineDiarizationError.processingFailed("PldaRho model did not produce rho output")
                }
                return array
            }
        }

        let rhoArray: MLMultiArray
        if let leasedOutputBacking {
            rhoArray = try await bufferPool.outputBackingsPolicy.attempt(
                backed: {
                    let options = autoreleasepool {
                        let opts = MLPredictionOptions()
                        opts.outputBackings = ["rho": leasedOutputBacking]
                        return opts
                    }
                    let output = try await pldaRhoModel.prediction(from: provider, options: options)
                    return try autoreleasepool {
                        guard let array = output.featureValue(for: "rho")?.multiArrayValue else {
                            throw OfflineDiarizationError.processingFailed("PldaRho model did not produce rho output")
                        }
                        return array
                    }
                },
                unbacked: runUnbacked,
                onBackingFallback: { errorDescription, failures, disabled in
                    if disabled {
                        bufferPool.clearOutputPool()
                        logger.warning(
                            "PLDA rho outputBackings permanently disabled after \(failures) consecutive failures; retried without outputBackings: \(errorDescription)"
                        )
                    } else {
                        logger.debug(
                            "PLDA rho outputBackings failure \(failures)/\(OutputBackingsPolicy.maxConsecutiveBackingFailures); retried without outputBackings: \(errorDescription)"
                        )
                    }
                }
            )
        } else {
            rhoArray = try await runUnbacked()
        }

        return autoreleasepool {
            let rhoPointer = rhoArray.dataPointer.assumingMemoryBound(to: Float.self)
            var results: [[Double]] = []
            results.reserveCapacity(embeddings.count)

            let totalRhoCount = embeddings.count * rhoDimension
            var rhoScratch = [Double](repeating: 0, count: totalRhoCount)

            let floatPointer = UnsafePointer<Float>(rhoPointer)
            let sourceBuffer = UnsafeBufferPointer(start: floatPointer, count: totalRhoCount)
            rhoScratch.withUnsafeMutableBufferPointer { dest in
                guard let destBase = dest.baseAddress else { return }
                var destinationBuffer = UnsafeMutableBufferPointer(start: destBase, count: totalRhoCount)
                vDSP.convertElements(of: sourceBuffer, to: &destinationBuffer)
            }

            for batchIndex in 0..<embeddings.count {
                let start = batchIndex * rhoDimension
                let end = start + rhoDimension
                let rhoSlice = Array(rhoScratch[start..<end])
                results.append(rhoSlice)
            }

            return results
        }
    }

    private func performWarmup() async throws {
        let warmupArray = try bufferPool.checkoutInput(
            batchSize: 1,
            embeddingDimension: embeddingDimension,
            memoryOptimizer: memoryOptimizer
        )
        defer { bufferPool.returnInput(warmupArray, batchSize: 1) }
        let pointer = warmupArray.dataPointer.assumingMemoryBound(to: Float.self)
        vDSP_vclr(pointer, 1, vDSP_Length(warmupArray.count))

        let (provider, options): (ZeroCopyDiarizerFeatureProvider, MLPredictionOptions) = autoreleasepool {
            let provider = ZeroCopyDiarizerFeatureProvider(
                features: ["embeddings": MLFeatureValue(multiArray: warmupArray)]
            )
            return (provider, MLPredictionOptions())
        }
        _ = try await pldaRhoModel.prediction(from: provider, options: options)
    }
}
