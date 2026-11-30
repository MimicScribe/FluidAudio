import Accelerate
import Foundation
import OSLog
import os.signpost

/// Variational Bayes clustering (VBx) for speaker diarization.
///
/// This implementation is based on the VBx algorithm from BUT Speech@FIT
/// (Brno University of Technology Speech@FIT group).
///
/// Reference:
///   - Original paper: "Improved Speaker Diarization Using a Deep Learning-based Approach"
///   - GitHub repository: https://github.com/BUTSpeechFIT/VBx
///   - License: Apache License 2.0
///   - Copyright 2021-2024 BUT Speech@FIT
///
/// The algorithm uses variational inference to cluster speaker embeddings with:
/// - Probabilistic Linear Discriminant Analysis (PLDA) transformation
/// - Expectation-Maximization (EM) iterations with convergence monitoring
/// - Evidence Lower Bound (ELBO) tracking for convergence
/// - Speaker mixture weight estimation (pi parameters)
///
/// The implementation includes warm-start initialization from initial hard cluster
/// assignments and supports PLDA whitening transformation of input features.
@available(macOS 14.0, iOS 17.0, *)
public struct VBxClustering {
    private let config: OfflineDiarizerConfig
    private let pldaTransform: PLDATransform
    private let logger = AppLogger(category: "OfflineVBx")
    private let signposter = OSSignposter(
        subsystem: "com.fluidaudio.diarization",
        category: .pointsOfInterest
    )

    public init(config: OfflineDiarizerConfig, pldaTransform: PLDATransform) {
        self.config = config
        self.pldaTransform = pldaTransform
    }

    // MARK: - VBx Clustering Algorithm
    public func refine(
        rhoFeatures: [[Double]],
        initialClusters: [Int]
    ) -> VBxOutput {
        guard !rhoFeatures.isEmpty else {
            return VBxOutput(
                gamma: [],
                pi: [],
                hardClusters: [],
                centroids: [],
                numClusters: 0,
                elbos: []
            )
        }

        let frameCount = rhoFeatures.count
        guard let dimension = rhoFeatures.first?.count, dimension > 0 else {
            logger.error("VBx received empty feature vectors")
            return VBxOutput(
                gamma: [],
                pi: [],
                hardClusters: [],
                centroids: [],
                numClusters: 0,
                elbos: []
            )
        }

        let vbxState = signposter.beginInterval("VBx Clustering Algorithm")

        var phi = pldaTransform.phiParameters
        if phi.count != dimension {
            logger.warning(
                "PLDA psi dimension (\(phi.count)) mismatches rho dimension (\(dimension)); falling back to identity")
            phi = Array(repeating: 1.0, count: dimension)
        }

        let speakerCount = max(1, Set(initialClusters).count)
        let histogram = initialClusters.reduce(into: [:]) { partialResult, value in
            partialResult[value, default: 0] += 1
        }
        logger.debug("VBx warm start clusters: \(speakerCount) histogram: \(histogram)")

        var featureBuffer = [Double](repeating: 0, count: frameCount * dimension)
        featureBuffer.withUnsafeMutableBufferPointer { bufferPtr in
            guard let baseAddress = bufferPtr.baseAddress else { return }
            for (index, frame) in rhoFeatures.enumerated() {
                let destination = baseAddress.advanced(by: index * dimension)
                frame.withUnsafeBufferPointer { source in
                    guard let sourceBase = source.baseAddress else { return }
                    memcpy(
                        destination,
                        sourceBase,
                        dimension * MemoryLayout<Double>.size
                    )
                }
            }
        }

        var initialGamma = [Double](repeating: 0, count: frameCount * speakerCount)
        if !initialClusters.isEmpty {
            for (index, cluster) in initialClusters.enumerated() {
                let speaker = max(0, min(cluster, speakerCount - 1))
                initialGamma[index * speakerCount + speaker] = 1.0
            }
        } else {
            let uniform = 1.0 / Double(speakerCount)
            for index in 0..<frameCount {
                for speaker in 0..<speakerCount {
                    initialGamma[index * speakerCount + speaker] = uniform
                }
            }
        }

        let gammaSource: [Double]
        let piSource: [Double]
        let elboHistory: [Double]

        do {
            let result = try Self.runVBx(
                features: featureBuffer,
                frameCount: frameCount,
                dimension: dimension,
                phi: phi,
                initialGamma: initialGamma,
                speakerCount: speakerCount,
                maxIterations: config.vbx.maxIterations,
                epsilon: config.vbx.convergenceTolerance,
                Fa: config.clustering.warmStartFa,
                Fb: config.clustering.warmStartFb,
                initSmoothing: 7.0
            )
            gammaSource = result.gamma
            piSource = result.pi
            elboHistory = result.elbos
        } catch {
            logger.error("VBx failed to prepare BLAS arguments: \(error.localizedDescription)")
            gammaSource = initialGamma
            piSource = Array(repeating: 1.0 / Double(speakerCount), count: speakerCount)
            elboHistory = []
        }

        let gammaMatrix = reshapeGamma(gammaSource, frameCount: frameCount, speakerCount: speakerCount)
        let hardAssignments = gammaMatrix.map { row -> Int in
            row.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0
        }

        if let maxPi = piSource.max(), let minPi = piSource.min() {
            logger.debug("VBx mixture weights – min: \(minPi), max: \(maxPi), count: \(piSource.count)")
        } else {
            logger.debug("VBx mixture weights unavailable")
        }

        let output = VBxOutput(
            gamma: gammaMatrix,
            pi: piSource,
            hardClusters: [hardAssignments],
            centroids: [],
            numClusters: speakerCount,
            elbos: elboHistory
        )

        signposter.endInterval("VBx Clustering Algorithm", vbxState)
        return output
    }

    /// Memory- and CPU-compact VBx refinement returning only surviving active clusters in a
    /// single flat `frameCount × activeSpeakerCount` posterior buffer (`VBxCompactOutput`).
    ///
    /// Numerically equivalent to `refine(rhoFeatures:initialClusters:)` (within ~1e-12):
    /// - Builds `rho` and `G` directly from `rhoFeatures` without an intermediate `featureBuffer`.
    /// - Computes iteration-0 `gammaSum` and `gamma^T · rho` from the exact 2-value closed-form
    ///   softmax of one-hot `initialClusters` (eliminating `initialGamma`, its CoW copy, the
    ///   `T × K_0` `vvexp` pass, and the iter-0 `T × K_0 × D` GEMM).
    /// - Allocates `gamma` once for iter 0's `rho · alpha^T` output, keeps dead-cluster pruning,
    ///   and returns compact active columns without `fullGamma` scatter or `reshapeGamma`.
    public func refineCompact(
        rhoFeatures: [[Double]],
        initialClusters: [Int]
    ) -> VBxCompactOutput {
        guard !rhoFeatures.isEmpty else {
            return VBxCompactOutput(
                gammaFlat: [], activeIndices: [], pi: [], hardClusters: [],
                frameCount: 0, originalSpeakerCount: 0, elbos: []
            )
        }

        let frameCount = rhoFeatures.count
        guard let dimension = rhoFeatures.first?.count, dimension > 0 else {
            logger.error("VBx received empty feature vectors")
            return VBxCompactOutput(
                gammaFlat: [], activeIndices: [], pi: [], hardClusters: [],
                frameCount: 0, originalSpeakerCount: 0, elbos: []
            )
        }

        let vbxState = signposter.beginInterval("VBx Clustering Algorithm (Compact)")

        var phi = pldaTransform.phiParameters
        if phi.count != dimension {
            logger.warning(
                "PLDA psi dimension (\(phi.count)) mismatches rho dimension (\(dimension)); falling back to identity")
            phi = Array(repeating: 1.0, count: dimension)
        }

        let speakerCount = max(1, Set(initialClusters).count)

        do {
            let result = try Self.runVBxCompact(
                rhoFeatures: rhoFeatures,
                frameCount: frameCount,
                dimension: dimension,
                phi: phi,
                initialClusters: initialClusters,
                speakerCount: speakerCount,
                maxIterations: config.vbx.maxIterations,
                epsilon: config.vbx.convergenceTolerance,
                Fa: config.clustering.warmStartFa,
                Fb: config.clustering.warmStartFb,
                initSmoothing: 7.0
            )
            let activeCount = result.activeIndices.count
            var hardAssignments = [Int](repeating: 0, count: frameCount)
            if activeCount > 0, result.gammaFlat.count >= frameCount * activeCount {
                result.gammaFlat.withUnsafeBufferPointer { gammaPtr in
                    guard let base = gammaPtr.baseAddress else { return }
                    for t in 0..<frameCount {
                        let row = base.advanced(by: t * activeCount)
                        var bestLocal = 0
                        var bestVal = row[0]
                        if activeCount > 1 {
                            for s in 1..<activeCount {
                                let v = row[s]
                                if v > bestVal {
                                    bestVal = v
                                    bestLocal = s
                                }
                            }
                        }
                        hardAssignments[t] = result.activeIndices[bestLocal]
                    }
                }
            } else if !initialClusters.isEmpty {
                for t in 0..<min(frameCount, initialClusters.count) {
                    hardAssignments[t] = max(0, min(initialClusters[t], speakerCount - 1))
                }
            }
            let output = VBxCompactOutput(
                gammaFlat: result.gammaFlat,
                activeIndices: result.activeIndices,
                pi: result.pi,
                hardClusters: hardAssignments,
                frameCount: frameCount,
                originalSpeakerCount: speakerCount,
                elbos: result.elbos
            )
            signposter.endInterval("VBx Clustering Algorithm (Compact)", vbxState)
            return output
        } catch {
            logger.error("VBx compact failed to prepare BLAS arguments: \(error.localizedDescription)")
            let fallbackClusters: [Int]
            if !initialClusters.isEmpty {
                fallbackClusters = (0..<frameCount).map { idx in
                    idx < initialClusters.count ? max(0, min(initialClusters[idx], speakerCount - 1)) : 0
                }
            } else {
                fallbackClusters = [Int](repeating: 0, count: frameCount)
            }
            var fallbackGamma = [Double](repeating: 0, count: frameCount * speakerCount)
            if !initialClusters.isEmpty {
                for t in 0..<min(frameCount, initialClusters.count) {
                    let s = max(0, min(initialClusters[t], speakerCount - 1))
                    fallbackGamma[t * speakerCount + s] = 1.0
                }
            } else {
                let uniform = 1.0 / Double(speakerCount)
                fallbackGamma = [Double](repeating: uniform, count: frameCount * speakerCount)
            }
            signposter.endInterval("VBx Clustering Algorithm (Compact)", vbxState)
            return VBxCompactOutput(
                gammaFlat: fallbackGamma,
                activeIndices: Array(0..<speakerCount),
                pi: Array(repeating: 1.0 / Double(speakerCount), count: speakerCount),
                hardClusters: fallbackClusters,
                frameCount: frameCount,
                originalSpeakerCount: speakerCount,
                elbos: []
            )
        }
    }

    static func runVBxCompact(
        rhoFeatures: [[Double]],
        frameCount: Int,
        dimension: Int,
        phi: [Double],
        initialClusters: [Int],
        speakerCount: Int,
        maxIterations: Int,
        epsilon: Double,
        Fa: Double,
        Fb: Double,
        initSmoothing: Double,
        deadClusterPiThreshold: Double = 1e-12
    ) throws -> (gammaFlat: [Double], activeIndices: [Int], pi: [Double], elbos: [Double]) {
        let frameCountBlas = try makeBlasIndex(frameCount, label: "VBx frame count")
        let speakerCountBlas = try makeBlasIndex(speakerCount, label: "VBx speaker count")
        let dimensionBlas = try makeBlasIndex(dimension, label: "VBx feature dimension")

        let speakerLength = vDSP_Length(speakerCount)
        let dimensionLength = vDSP_Length(dimension)
        let onesFrame = [Double](repeating: 1.0, count: frameCount)

        let phiClamped = phi.map { max($0, 1e-12) }
        let sqrtPhi = phiClamped.map { sqrt($0) }

        // Build `rho` (frameCount × dimension) and `G` (frameCount) directly from `rhoFeatures`
        // without allocating an intermediate `featureBuffer`.
        var rho = [Double](repeating: 0, count: frameCount * dimension)
        var G = [Double](repeating: 0, count: frameCount)
        let logConstant = Double(dimension) * log(2.0 * Double.pi)
        rho.withUnsafeMutableBufferPointer { rhoPtr in
            sqrtPhi.withUnsafeBufferPointer { sqrtPtr in
                guard let rhoBase = rhoPtr.baseAddress, let sqrtBase = sqrtPtr.baseAddress else { return }
                for t in 0..<frameCount {
                    let frame = rhoFeatures[t]
                    let copyCount = min(frame.count, dimension)
                    guard copyCount > 0 else {
                        G[t] = -0.5 * logConstant
                        continue
                    }
                    let copyLen = vDSP_Length(copyCount)
                    frame.withUnsafeBufferPointer { srcPtr in
                        guard let srcBase = srcPtr.baseAddress else { return }
                        var sumSq: Double = 0
                        vDSP_svesqD(srcBase, 1, &sumSq, copyLen)
                        G[t] = -0.5 * (sumSq + logConstant)
                        vDSP_vmulD(srcBase, 1, sqrtBase, 1, rhoBase.advanced(by: t * dimension), 1, copyLen)
                    }
                }
            }
        }

        var pi = [Double](repeating: 1.0 / Double(speakerCount), count: speakerCount)
        let ratio = Fa / Fb
        var invL = [Double](repeating: 0, count: speakerCount * dimension)
        var alpha = [Double](repeating: 0, count: speakerCount * dimension)
        var temp = [Double](repeating: 0, count: speakerCount * dimension)
        var phiTerms = [Double](repeating: 0, count: speakerCount)
        var gammaSum = [Double](repeating: 0, count: speakerCount)
        var phiScratch = [Double](repeating: 0, count: dimension)
        var phiOffset = [Double](repeating: 0, count: speakerCount)
        var logPi = [Double](repeating: 0, count: speakerCount)
        var frameLogLikelihoods = [Double](repeating: 0, count: frameCount)
        var logInv = [Double](repeating: 0, count: speakerCount * dimension)
        var elbos = [Double](repeating: 0, count: max(maxIterations, 1))
        var currentSpeakerCount = speakerCount
        var currentSpeakerCountBlas = speakerCountBlas
        var currentSpeakerLength = speakerLength
        var activeToOriginal = Array(0..<speakerCount)

        // Allocated once on demand for iter 0's `rho · alpha^T` (never pre-filled with `initialGamma`).
        var gamma: [Double] = []
        var previousElbo = -Double.greatestFiniteMagnitude
        var iterations = 0

        for iteration in 0..<maxIterations {
            iterations = iteration + 1
            let activeSpeakerCount = currentSpeakerCount
            let activeSpeakerCountBlas = currentSpeakerCountBlas
            let activeSpeakerLength = currentSpeakerLength
            let activeAlphaCount = activeSpeakerCount * dimension
            let activeInvLCount = activeAlphaCount

            if iteration == 0 {
                // Exact closed-form iter-0 `gammaSum` and `temp = gamma^T · rho` from one-hot
                // `initialClusters` + softmax(`initSmoothing`), avoiding `initialGamma` and
                // an O(T × K_0 × D) GEMM.
                let seededCount = min(frameCount, initialClusters.count)
                let uniformVal = 1.0 / Double(speakerCount)
                let hi: Double
                let lo: Double
                if !initialClusters.isEmpty && initSmoothing >= 0.0 {
                    let expNegS = exp(-initSmoothing)
                    let sumExp = 1.0 + Double(speakerCount - 1) * expNegS
                    hi = 1.0 / sumExp
                    lo = expNegS / sumExp
                } else if !initialClusters.isEmpty {
                    hi = 1.0
                    lo = 0.0
                } else {
                    hi = uniformVal
                    lo = uniformVal
                }
                let diff = hi - lo
                let unseededCount = frameCount - seededCount

                var counts = [Int](repeating: 0, count: speakerCount)
                if seededCount > 0 {
                    for t in 0..<seededCount {
                        let s = max(0, min(initialClusters[t], speakerCount - 1))
                        counts[s] += 1
                    }
                }
                for s in 0..<speakerCount {
                    gammaSum[s] =
                        Double(counts[s]) * diff
                        + Double(seededCount) * lo
                        + Double(unseededCount) * uniformVal
                }

                // Compute `temp = gamma^T · rho` in O(T × D):
                //   temp[s] = diff * sum_{t in s} rho[t] + lo * seededTotal + uniform * unseededTotal
                var seededRhoTotal = [Double](repeating: 0, count: dimension)
                var unseededRhoTotal = [Double](repeating: 0, count: dimension)
                rho.withUnsafeBufferPointer { rhoPtr in
                    temp.withUnsafeMutableBufferPointer { tempPtr in
                        seededRhoTotal.withUnsafeMutableBufferPointer { seededPtr in
                            unseededRhoTotal.withUnsafeMutableBufferPointer { unseededPtr in
                                guard
                                    let rhoBase = rhoPtr.baseAddress,
                                    let tempBase = tempPtr.baseAddress,
                                    let seededBase = seededPtr.baseAddress,
                                    let unseededBase = unseededPtr.baseAddress
                                else { return }
                                if seededCount > 0 {
                                    for t in 0..<seededCount {
                                        let r = rhoBase.advanced(by: t * dimension)
                                        let s = max(0, min(initialClusters[t], speakerCount - 1))
                                        let dst = tempBase.advanced(by: s * dimension)
                                        vDSP_vaddD(dst, 1, r, 1, dst, 1, dimensionLength)
                                        vDSP_vaddD(seededBase, 1, r, 1, seededBase, 1, dimensionLength)
                                    }
                                }
                                if unseededCount > 0 {
                                    for t in seededCount..<frameCount {
                                        let r = rhoBase.advanced(by: t * dimension)
                                        vDSP_vaddD(unseededBase, 1, r, 1, unseededBase, 1, dimensionLength)
                                    }
                                }
                                // Combine `baseTerm = lo * seededRhoTotal + uniformVal * unseededRhoTotal`.
                                var baseTerm = [Double](repeating: 0, count: dimension)
                                baseTerm.withUnsafeMutableBufferPointer { btPtr in
                                    guard let btBase = btPtr.baseAddress else { return }
                                    if seededCount > 0 && lo != 0.0 {
                                        var loScalar = lo
                                        vDSP_vsmulD(seededBase, 1, &loScalar, btBase, 1, dimensionLength)
                                    }
                                    if unseededCount > 0 {
                                        var uScalar = uniformVal
                                        vDSP_vsmaD(unseededBase, 1, &uScalar, btBase, 1, btBase, 1, dimensionLength)
                                    }
                                    var diffScalar = diff
                                    for s in 0..<speakerCount {
                                        let dst = tempBase.advanced(by: s * dimension)
                                        vDSP_vsmaD(dst, 1, &diffScalar, btBase, 1, dst, 1, dimensionLength)
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for s in 0..<activeSpeakerCount {
                let weight = ratio * gammaSum[s]
                for d in 0..<dimension {
                    let idx = s * dimension + d
                    let denom = 1.0 + weight * phiClamped[d]
                    invL[idx] = 1.0 / max(denom, 1e-12)
                }
            }

            if iteration > 0 {
                gamma.withUnsafeBufferPointer { gammaPtr in
                    rho.withUnsafeBufferPointer { rhoPtr in
                        temp.withUnsafeMutableBufferPointer { tempPtr in
                            guard
                                let gammaBase = gammaPtr.baseAddress,
                                let rhoBase = rhoPtr.baseAddress,
                                let tempBase = tempPtr.baseAddress
                            else { return }
                            cblas_dgemm(
                                CblasRowMajor,
                                CblasTrans,
                                CblasNoTrans,
                                activeSpeakerCountBlas,
                                dimensionBlas,
                                frameCountBlas,
                                1.0,
                                gammaBase,
                                activeSpeakerCountBlas,
                                rhoBase,
                                dimensionBlas,
                                0.0,
                                tempBase,
                                dimensionBlas
                            )
                        }
                    }
                }
            }

            alpha.withUnsafeMutableBufferPointer { alphaPtr in
                invL.withUnsafeBufferPointer { invPtr in
                    temp.withUnsafeBufferPointer { tempPtr in
                        guard
                            let alphaBase = alphaPtr.baseAddress,
                            let invBase = invPtr.baseAddress,
                            let tempBase = tempPtr.baseAddress
                        else { return }
                        vDSP_vmulD(
                            tempBase, 1, invBase, 1, alphaBase, 1, vDSP_Length(activeAlphaCount)
                        )
                        var ratioScalar = ratio
                        vDSP_vsmulD(
                            alphaBase, 1, &ratioScalar, alphaBase, 1, vDSP_Length(activeAlphaCount)
                        )
                    }
                }
            }

            alpha.withUnsafeBufferPointer { alphaPtr in
                invL.withUnsafeBufferPointer { invPtr in
                    phiClamped.withUnsafeBufferPointer { phiPtr in
                        phiScratch.withUnsafeMutableBufferPointer { scratchPtr in
                            guard
                                let alphaBase = alphaPtr.baseAddress,
                                let invBase = invPtr.baseAddress,
                                let phiBase = phiPtr.baseAddress,
                                let scratchBase = scratchPtr.baseAddress
                            else { return }
                            for s in 0..<activeSpeakerCount {
                                let offset = s * dimension
                                vDSP_vsqD(alphaBase.advanced(by: offset), 1, scratchBase, 1, dimensionLength)
                                vDSP_vaddD(scratchBase, 1, invBase.advanced(by: offset), 1, scratchBase, 1, dimensionLength)
                                vDSP_vmulD(scratchBase, 1, phiBase, 1, scratchBase, 1, dimensionLength)
                                var sum: Double = 0
                                vDSP_sveD(scratchBase, 1, &sum, dimensionLength)
                                phiTerms[s] = sum
                            }
                        }
                    }
                }
            }

            if gamma.isEmpty {
                gamma = [Double](repeating: 0, count: frameCount * activeSpeakerCount)
            }

            rho.withUnsafeBufferPointer { rhoPtr in
                alpha.withUnsafeBufferPointer { alphaPtr in
                    gamma.withUnsafeMutableBufferPointer { gammaPtr in
                        guard
                            let rhoBase = rhoPtr.baseAddress,
                            let alphaBase = alphaPtr.baseAddress,
                            let gammaBase = gammaPtr.baseAddress
                        else { return }
                        cblas_dgemm(
                            CblasRowMajor,
                            CblasNoTrans,
                            CblasTrans,
                            frameCountBlas,
                            activeSpeakerCountBlas,
                            dimensionBlas,
                            1.0,
                            rhoBase,
                            dimensionBlas,
                            alphaBase,
                            dimensionBlas,
                            0.0,
                            gammaBase,
                            activeSpeakerCountBlas
                        )
                    }
                }
            }

            phiTerms.withUnsafeBufferPointer { phiPtr in
                phiOffset.withUnsafeMutableBufferPointer { offsetPtr in
                    guard let phiBase = phiPtr.baseAddress, let offsetBase = offsetPtr.baseAddress else { return }
                    var negativeHalf: Double = -0.5
                    vDSP_vsmulD(phiBase, 1, &negativeHalf, offsetBase, 1, activeSpeakerLength)
                }
            }

            pi.withUnsafeBufferPointer { piPtr in
                logPi.withUnsafeMutableBufferPointer { logPtr in
                    guard let piBase = piPtr.baseAddress, let logBase = logPtr.baseAddress else { return }
                    var threshold = 1e-8
                    vDSP_vthrD(piBase, 1, &threshold, logBase, 1, activeSpeakerLength)
                    var count = Int32(activeSpeakerCount)
                    vvlog(logBase, logBase, &count)
                }
            }

            gamma.withUnsafeMutableBufferPointer { gammaPtr in
                phiOffset.withUnsafeBufferPointer { offsetPtr in
                    G.withUnsafeBufferPointer { gPtr in
                        logPi.withUnsafeBufferPointer { logPiPtr in
                            frameLogLikelihoods.withUnsafeMutableBufferPointer { llPtr in
                                guard
                                    let gammaBase = gammaPtr.baseAddress,
                                    let offsetBase = offsetPtr.baseAddress,
                                    let gBase = gPtr.baseAddress,
                                    let logPiBase = logPiPtr.baseAddress,
                                    let llBase = llPtr.baseAddress
                                else { return }

                                let buffers = VBxRowUpdateBuffers(
                                    gammaBase: gammaBase,
                                    offsetBase: offsetBase,
                                    gBase: gBase,
                                    logPiBase: logPiBase,
                                    llBase: llBase
                                )

                                if frameCount * activeSpeakerCount >= 16_384 && frameCount >= 64 {
                                    let workerCount = max(
                                        1,
                                        min(ProcessInfo.processInfo.activeProcessorCount, frameCount / 16)
                                    )
                                    let rowsPerBlock = (frameCount + workerCount - 1) / workerCount
                                    let blockCount = (frameCount + rowsPerBlock - 1) / rowsPerBlock
                                    DispatchQueue.concurrentPerform(iterations: blockCount) { blockIndex in
                                        let startFrame = blockIndex * rowsPerBlock
                                        let endFrame = min(startFrame + rowsPerBlock, frameCount)
                                        guard startFrame < endFrame else { return }
                                        Self.processRowRange(
                                            startFrame: startFrame,
                                            endFrame: endFrame,
                                            buffers: buffers,
                                            speakerCount: activeSpeakerCount,
                                            speakerLength: activeSpeakerLength,
                                            fa: Fa
                                        )
                                    }
                                } else {
                                    Self.processRowRange(
                                        startFrame: 0,
                                        endFrame: frameCount,
                                        buffers: buffers,
                                        speakerCount: activeSpeakerCount,
                                        speakerLength: activeSpeakerLength,
                                        fa: Fa
                                    )
                                }
                            }
                        }
                    }
                }
            }

            var logLikelihood = 0.0
            for t in 0..<frameCount {
                logLikelihood += frameLogLikelihoods[t]
            }

            gamma.withUnsafeBufferPointer { gammaPtr in
                onesFrame.withUnsafeBufferPointer { onesPtr in
                    gammaSum.withUnsafeMutableBufferPointer { sumPtr in
                        guard
                            let gammaBase = gammaPtr.baseAddress,
                            let onesBase = onesPtr.baseAddress,
                            let sumBase = sumPtr.baseAddress
                        else { return }
                        cblas_dgemv(
                            CblasRowMajor,
                            CblasTrans,
                            frameCountBlas,
                            activeSpeakerCountBlas,
                            1.0,
                            gammaBase,
                            activeSpeakerCountBlas,
                            onesBase,
                            1,
                            0.0,
                            sumBase,
                            1
                        )
                    }
                }
            }

            gammaSum.withUnsafeBufferPointer { sumPtr in
                pi.withUnsafeMutableBufferPointer { piPtr in
                    guard let sumBase = sumPtr.baseAddress, let piBase = piPtr.baseAddress else { return }
                    piBase.update(from: sumBase, count: activeSpeakerCount)
                }
            }

            var piSum = 0.0
            pi.withUnsafeBufferPointer { piPtr in
                guard let piBase = piPtr.baseAddress else { return }
                vDSP_sveD(piBase, 1, &piSum, activeSpeakerLength)
            }
            if piSum > 0.0 && piSum.isFinite {
                var inv = 1.0 / piSum
                pi.withUnsafeMutableBufferPointer { piPtr in
                    guard let piBase = piPtr.baseAddress else { return }
                    vDSP_vsmulD(piBase, 1, &inv, piBase, 1, activeSpeakerLength)
                }
            } else {
                var uniform = 1.0 / Double(activeSpeakerCount)
                pi.withUnsafeMutableBufferPointer { piPtr in
                    guard let piBase = piPtr.baseAddress else { return }
                    vDSP_vfillD(&uniform, piBase, 1, activeSpeakerLength)
                }
            }

            var sumLogInv = 0.0
            var sumInv = 0.0
            var sumAlphaSq = 0.0

            invL.withUnsafeBufferPointer { invPtr in
                logInv.withUnsafeMutableBufferPointer { logPtr in
                    guard let invBase = invPtr.baseAddress, let logBase = logPtr.baseAddress else { return }
                    logBase.update(from: invBase, count: activeInvLCount)
                    var count = Int32(activeInvLCount)
                    vvlog(logBase, logBase, &count)
                    vDSP_sveD(logBase, 1, &sumLogInv, vDSP_Length(activeInvLCount))
                    vDSP_sveD(invBase, 1, &sumInv, vDSP_Length(activeInvLCount))
                }
            }

            alpha.withUnsafeBufferPointer { alphaPtr in
                guard let alphaBase = alphaPtr.baseAddress else { return }
                vDSP_svesqD(alphaBase, 1, &sumAlphaSq, vDSP_Length(activeAlphaCount))
            }

            var elbo = logLikelihood
            elbo += Fb * 0.5 * (sumLogInv - sumInv - sumAlphaSq + Double(activeInvLCount))

            if iteration < elbos.count {
                elbos[iteration] = elbo
            }

            if iteration > 0 {
                let improvement = elbo - previousElbo
                if abs(improvement) < epsilon {
                    previousElbo = elbo
                    break
                }
            }
            previousElbo = elbo

            if iteration >= 2, iteration + 1 < maxIterations {
                var hasDeadCluster = false
                for s in 0..<currentSpeakerCount where pi[s] < deadClusterPiThreshold {
                    hasDeadCluster = true
                    break
                }
                if hasDeadCluster {
                    var activeIndices: [Int] = []
                    activeIndices.reserveCapacity(currentSpeakerCount)
                    for s in 0..<currentSpeakerCount where pi[s] >= deadClusterPiThreshold {
                        activeIndices.append(s)
                    }
                    if !activeIndices.isEmpty && activeIndices.count < currentSpeakerCount {
                        let newSpeakerCount = activeIndices.count
                        let oldSpeakerCount = currentSpeakerCount
                        gamma.withUnsafeMutableBufferPointer { gammaPtr in
                            guard let base = gammaPtr.baseAddress else { return }
                            for t in 0..<frameCount {
                                let srcRow = base.advanced(by: t * oldSpeakerCount)
                                let dstRow = base.advanced(by: t * newSpeakerCount)
                                for newIdx in 0..<newSpeakerCount {
                                    dstRow[newIdx] = srcRow[activeIndices[newIdx]]
                                }
                            }
                        }
                        for newIdx in 0..<newSpeakerCount {
                            let oldIdx = activeIndices[newIdx]
                            pi[newIdx] = pi[oldIdx]
                            logPi[newIdx] = logPi[oldIdx]
                            gammaSum[newIdx] = gammaSum[oldIdx]
                            activeToOriginal[newIdx] = activeToOriginal[oldIdx]
                        }
                        currentSpeakerCount = newSpeakerCount
                        currentSpeakerCountBlas = try makeBlasIndex(
                            newSpeakerCount,
                            label: "VBx active speaker count"
                        )
                        currentSpeakerLength = vDSP_Length(newSpeakerCount)
                    }
                }
            }
        }

        let compactCount = frameCount * currentSpeakerCount
        let compactGamma: [Double]
        if gamma.isEmpty {
            compactGamma = []
        } else if gamma.count == compactCount {
            compactGamma = gamma
        } else {
            compactGamma = Array(gamma.prefix(compactCount))
        }
        return (
            gammaFlat: compactGamma,
            activeIndices: Array(activeToOriginal.prefix(currentSpeakerCount)),
            pi: Array(pi.prefix(currentSpeakerCount)),
            elbos: Array(elbos.prefix(iterations))
        )
    }

    static func runVBx(
        features: [Double],
        frameCount: Int,
        dimension: Int,
        phi: [Double],
        initialGamma: [Double],
        speakerCount: Int,
        maxIterations: Int,
        epsilon: Double,
        Fa: Double,
        Fb: Double,
        initSmoothing: Double,
        deadClusterPiThreshold: Double = 1e-12
    ) throws -> (gamma: [Double], pi: [Double], elbos: [Double]) {
        var gamma = initialGamma
        let frameCountBlas = try makeBlasIndex(frameCount, label: "VBx frame count")
        let speakerCountBlas = try makeBlasIndex(speakerCount, label: "VBx speaker count")
        let dimensionBlas = try makeBlasIndex(dimension, label: "VBx feature dimension")

        let speakerLength = vDSP_Length(speakerCount)
        let dimensionLength = vDSP_Length(dimension)
        let onesFrame = [Double](repeating: 1.0, count: frameCount)
        var rowBuffer = [Double](repeating: 0, count: speakerCount)

        if initSmoothing >= 0.0 {
            gamma.withUnsafeMutableBufferPointer { gammaPtr in
                rowBuffer.withUnsafeMutableBufferPointer { bufferPtr in
                    guard
                        let gammaBase = gammaPtr.baseAddress,
                        let scratch = bufferPtr.baseAddress
                    else { return }
                    for t in 0..<frameCount {
                        let row = gammaBase.advanced(by: t * speakerCount)
                        var multiplier = initSmoothing
                        vDSP_vsmulD(row, 1, &multiplier, scratch, 1, speakerLength)
                        var maxValue = -Double.greatestFiniteMagnitude
                        vDSP_maxvD(scratch, 1, &maxValue, speakerLength)
                        var shift = -maxValue
                        vDSP_vsaddD(scratch, 1, &shift, scratch, 1, speakerLength)
                        var count = Int32(speakerCount)
                        vvexp(scratch, scratch, &count)
                        var sumExp = 0.0
                        vDSP_sveD(scratch, 1, &sumExp, speakerLength)
                        if sumExp <= 0.0 || !sumExp.isFinite {
                            var uniform = 1.0 / Double(speakerCount)
                            vDSP_vfillD(&uniform, row, 1, speakerLength)
                        } else {
                            var invSum = 1.0 / sumExp
                            vDSP_vsmulD(scratch, 1, &invSum, row, 1, speakerLength)
                        }
                    }
                }
            }
        }

        gamma.withUnsafeMutableBufferPointer { gammaPtr in
            guard let gammaBase = gammaPtr.baseAddress else { return }
            for t in 0..<frameCount {
                let row = gammaBase.advanced(by: t * speakerCount)
                var sum = 0.0
                vDSP_sveD(row, 1, &sum, speakerLength)
                if sum <= 0.0 || !sum.isFinite {
                    var uniform = 1.0 / Double(speakerCount)
                    vDSP_vfillD(&uniform, row, 1, speakerLength)
                } else {
                    var inv = 1.0 / sum
                    vDSP_vsmulD(row, 1, &inv, row, 1, speakerLength)
                }
            }
        }

        var pi = [Double](repeating: 1.0 / Double(speakerCount), count: speakerCount)

        let phiClamped = phi.map { max($0, 1e-12) }
        let sqrtPhi = phiClamped.map { sqrt($0) }

        var rho = [Double](repeating: 0, count: features.count)
        features.withUnsafeBufferPointer { featurePtr in
            rho.withUnsafeMutableBufferPointer { rhoPtr in
                sqrtPhi.withUnsafeBufferPointer { sqrtPtr in
                    guard
                        let featureBase = featurePtr.baseAddress,
                        let rhoBase = rhoPtr.baseAddress,
                        let sqrtBase = sqrtPtr.baseAddress
                    else { return }
                    for t in 0..<frameCount {
                        let offset = t * dimension
                        vDSP_vmulD(
                            featureBase.advanced(by: offset),
                            1,
                            sqrtBase,
                            1,
                            rhoBase.advanced(by: offset),
                            1,
                            dimensionLength
                        )
                    }
                }
            }
        }

        var G = [Double](repeating: 0, count: frameCount)
        let logConstant = Double(dimension) * log(2.0 * Double.pi)
        features.withUnsafeBufferPointer { featurePtr in
            guard let featureBase = featurePtr.baseAddress else { return }
            for t in 0..<frameCount {
                let offset = t * dimension
                var sumSq: Double = 0
                vDSP_svesqD(
                    featureBase.advanced(by: offset),
                    1,
                    &sumSq,
                    dimensionLength
                )
                G[t] = -0.5 * (sumSq + logConstant)
            }
        }

        let ratio = Fa / Fb
        var invL = [Double](repeating: 0, count: speakerCount * dimension)
        var alpha = [Double](repeating: 0, count: speakerCount * dimension)
        var temp = [Double](repeating: 0, count: speakerCount * dimension)
        var phiTerms = [Double](repeating: 0, count: speakerCount)
        var gammaSum = [Double](repeating: 0, count: speakerCount)
        var phiScratch = [Double](repeating: 0, count: dimension)
        var phiOffset = [Double](repeating: 0, count: speakerCount)
        var logPi = [Double](repeating: 0, count: speakerCount)
        var frameLogLikelihoods = [Double](repeating: 0, count: frameCount)
        var logInv = [Double](repeating: 0, count: speakerCount * dimension)
        var elbos = [Double](repeating: 0, count: max(maxIterations, 1))
        var currentSpeakerCount = speakerCount
        var currentSpeakerCountBlas = speakerCountBlas
        var currentSpeakerLength = speakerLength
        var activeToOriginal = Array(0..<speakerCount)

        var previousElbo = -Double.greatestFiniteMagnitude
        var iterations = 0

        for iteration in 0..<maxIterations {
            iterations = iteration + 1
            let activeSpeakerCount = currentSpeakerCount
            let activeSpeakerCountBlas = currentSpeakerCountBlas
            let activeSpeakerLength = currentSpeakerLength
            let activeAlphaCount = activeSpeakerCount * dimension
            let activeInvLCount = activeAlphaCount

            if iteration == 0 {
                gamma.withUnsafeBufferPointer { gammaPtr in
                    onesFrame.withUnsafeBufferPointer { onesPtr in
                        gammaSum.withUnsafeMutableBufferPointer { sumPtr in
                            guard
                                let gammaBase = gammaPtr.baseAddress,
                                let onesBase = onesPtr.baseAddress,
                                let sumBase = sumPtr.baseAddress
                            else { return }
                            cblas_dgemv(
                                CblasRowMajor,
                                CblasTrans,
                                frameCountBlas,
                                activeSpeakerCountBlas,
                                1.0,
                                gammaBase,
                                activeSpeakerCountBlas,
                                onesBase,
                                1,
                                0.0,
                                sumBase,
                                1
                            )
                        }
                    }
                }
            }

            for s in 0..<activeSpeakerCount {
                let weight = ratio * gammaSum[s]
                for d in 0..<dimension {
                    let idx = s * dimension + d
                    let denom = 1.0 + weight * phiClamped[d]
                    invL[idx] = 1.0 / max(denom, 1e-12)
                }
            }

            gamma.withUnsafeBufferPointer { gammaPtr in
                rho.withUnsafeBufferPointer { rhoPtr in
                    temp.withUnsafeMutableBufferPointer { tempPtr in
                        guard
                            let gammaBase = gammaPtr.baseAddress,
                            let rhoBase = rhoPtr.baseAddress,
                            let tempBase = tempPtr.baseAddress
                        else { return }
                        cblas_dgemm(
                            CblasRowMajor,
                            CblasTrans,
                            CblasNoTrans,
                            activeSpeakerCountBlas,
                            dimensionBlas,
                            frameCountBlas,
                            1.0,
                            gammaBase,
                            activeSpeakerCountBlas,
                            rhoBase,
                            dimensionBlas,
                            0.0,
                            tempBase,
                            dimensionBlas
                        )
                    }
                }
            }

            alpha.withUnsafeMutableBufferPointer { alphaPtr in
                invL.withUnsafeBufferPointer { invPtr in
                    temp.withUnsafeBufferPointer { tempPtr in
                        guard
                            let alphaBase = alphaPtr.baseAddress,
                            let invBase = invPtr.baseAddress,
                            let tempBase = tempPtr.baseAddress
                        else { return }
                        vDSP_vmulD(
                            tempBase,
                            1,
                            invBase,
                            1,
                            alphaBase,
                            1,
                            vDSP_Length(activeAlphaCount)
                        )
                        var ratioScalar = ratio
                        vDSP_vsmulD(
                            alphaBase,
                            1,
                            &ratioScalar,
                            alphaBase,
                            1,
                            vDSP_Length(activeAlphaCount)
                        )
                    }
                }
            }

            alpha.withUnsafeBufferPointer { alphaPtr in
                invL.withUnsafeBufferPointer { invPtr in
                    phiClamped.withUnsafeBufferPointer { phiPtr in
                        phiScratch.withUnsafeMutableBufferPointer { scratchPtr in
                            guard
                                let alphaBase = alphaPtr.baseAddress,
                                let invBase = invPtr.baseAddress,
                                let phiBase = phiPtr.baseAddress,
                                let scratchBase = scratchPtr.baseAddress
                            else { return }
                            for s in 0..<activeSpeakerCount {
                                let offset = s * dimension
                                vDSP_vsqD(
                                    alphaBase.advanced(by: offset),
                                    1,
                                    scratchBase,
                                    1,
                                    dimensionLength
                                )
                                vDSP_vaddD(
                                    scratchBase,
                                    1,
                                    invBase.advanced(by: offset),
                                    1,
                                    scratchBase,
                                    1,
                                    dimensionLength
                                )
                                vDSP_vmulD(
                                    scratchBase,
                                    1,
                                    phiBase,
                                    1,
                                    scratchBase,
                                    1,
                                    dimensionLength
                                )
                                var sum: Double = 0
                                vDSP_sveD(scratchBase, 1, &sum, dimensionLength)
                                phiTerms[s] = sum
                            }
                        }
                    }
                }
            }

            rho.withUnsafeBufferPointer { rhoPtr in
                alpha.withUnsafeBufferPointer { alphaPtr in
                    gamma.withUnsafeMutableBufferPointer { gammaPtr in
                        guard
                            let rhoBase = rhoPtr.baseAddress,
                            let alphaBase = alphaPtr.baseAddress,
                            let gammaBase = gammaPtr.baseAddress
                        else { return }
                        cblas_dgemm(
                            CblasRowMajor,
                            CblasNoTrans,
                            CblasTrans,
                            frameCountBlas,
                            activeSpeakerCountBlas,
                            dimensionBlas,
                            1.0,
                            rhoBase,
                            dimensionBlas,
                            alphaBase,
                            dimensionBlas,
                            0.0,
                            gammaBase,
                            activeSpeakerCountBlas
                        )
                    }
                }
            }

            phiTerms.withUnsafeBufferPointer { phiPtr in
                phiOffset.withUnsafeMutableBufferPointer { offsetPtr in
                    guard
                        let phiBase = phiPtr.baseAddress,
                        let offsetBase = offsetPtr.baseAddress
                    else { return }
                    var negativeHalf: Double = -0.5
                    vDSP_vsmulD(
                        phiBase,
                        1,
                        &negativeHalf,
                        offsetBase,
                        1,
                        activeSpeakerLength
                    )
                }
            }

            pi.withUnsafeBufferPointer { piPtr in
                logPi.withUnsafeMutableBufferPointer { logPtr in
                    guard
                        let piBase = piPtr.baseAddress,
                        let logBase = logPtr.baseAddress
                    else { return }
                    var threshold = 1e-8
                    vDSP_vthrD(
                        piBase,
                        1,
                        &threshold,
                        logBase,
                        1,
                        activeSpeakerLength
                    )
                    var count = Int32(activeSpeakerCount)
                    vvlog(logBase, logBase, &count)
                }
            }

            gamma.withUnsafeMutableBufferPointer { gammaPtr in
                phiOffset.withUnsafeBufferPointer { offsetPtr in
                    G.withUnsafeBufferPointer { gPtr in
                        logPi.withUnsafeBufferPointer { logPiPtr in
                            frameLogLikelihoods.withUnsafeMutableBufferPointer { llPtr in
                                guard
                                    let gammaBase = gammaPtr.baseAddress,
                                    let offsetBase = offsetPtr.baseAddress,
                                    let gBase = gPtr.baseAddress,
                                    let logPiBase = logPiPtr.baseAddress,
                                    let llBase = llPtr.baseAddress
                                else { return }

                                let buffers = VBxRowUpdateBuffers(
                                    gammaBase: gammaBase,
                                    offsetBase: offsetBase,
                                    gBase: gBase,
                                    logPiBase: logPiBase,
                                    llBase: llBase
                                )

                                if frameCount * activeSpeakerCount >= 16_384 && frameCount >= 64 {
                                    let workerCount = max(
                                        1,
                                        min(ProcessInfo.processInfo.activeProcessorCount, frameCount / 16)
                                    )
                                    let rowsPerBlock = (frameCount + workerCount - 1) / workerCount
                                    let blockCount = (frameCount + rowsPerBlock - 1) / rowsPerBlock
                                    DispatchQueue.concurrentPerform(iterations: blockCount) { blockIndex in
                                        let startFrame = blockIndex * rowsPerBlock
                                        let endFrame = min(startFrame + rowsPerBlock, frameCount)
                                        guard startFrame < endFrame else { return }
                                        Self.processRowRange(
                                            startFrame: startFrame,
                                            endFrame: endFrame,
                                            buffers: buffers,
                                            speakerCount: activeSpeakerCount,
                                            speakerLength: activeSpeakerLength,
                                            fa: Fa
                                        )
                                    }
                                } else {
                                    Self.processRowRange(
                                        startFrame: 0,
                                        endFrame: frameCount,
                                        buffers: buffers,
                                        speakerCount: activeSpeakerCount,
                                        speakerLength: activeSpeakerLength,
                                        fa: Fa
                                    )
                                }
                            }
                        }
                    }
                }
            }

            var logLikelihood = 0.0
            for t in 0..<frameCount {
                logLikelihood += frameLogLikelihoods[t]
            }

            gamma.withUnsafeBufferPointer { gammaPtr in
                onesFrame.withUnsafeBufferPointer { onesPtr in
                    gammaSum.withUnsafeMutableBufferPointer { sumPtr in
                        guard
                            let gammaBase = gammaPtr.baseAddress,
                            let onesBase = onesPtr.baseAddress,
                            let sumBase = sumPtr.baseAddress
                        else { return }
                        cblas_dgemv(
                            CblasRowMajor,
                            CblasTrans,
                            frameCountBlas,
                            activeSpeakerCountBlas,
                            1.0,
                            gammaBase,
                            activeSpeakerCountBlas,
                            onesBase,
                            1,
                            0.0,
                            sumBase,
                            1
                        )
                    }
                }
            }

            gammaSum.withUnsafeBufferPointer { sumPtr in
                pi.withUnsafeMutableBufferPointer { piPtr in
                    guard
                        let sumBase = sumPtr.baseAddress,
                        let piBase = piPtr.baseAddress
                    else { return }
                    piBase.update(from: sumBase, count: activeSpeakerCount)
                }
            }

            var piSum = 0.0
            pi.withUnsafeBufferPointer { piPtr in
                guard let piBase = piPtr.baseAddress else { return }
                vDSP_sveD(piBase, 1, &piSum, activeSpeakerLength)
            }
            if piSum > 0.0 && piSum.isFinite {
                var inv = 1.0 / piSum
                pi.withUnsafeMutableBufferPointer { piPtr in
                    guard let piBase = piPtr.baseAddress else { return }
                    vDSP_vsmulD(piBase, 1, &inv, piBase, 1, activeSpeakerLength)
                }
            } else {
                var uniform = 1.0 / Double(activeSpeakerCount)
                pi.withUnsafeMutableBufferPointer { piPtr in
                    guard let piBase = piPtr.baseAddress else { return }
                    vDSP_vfillD(&uniform, piBase, 1, activeSpeakerLength)
                }
            }

            var sumLogInv = 0.0
            var sumInv = 0.0
            var sumAlphaSq = 0.0

            invL.withUnsafeBufferPointer { invPtr in
                logInv.withUnsafeMutableBufferPointer { logPtr in
                    guard
                        let invBase = invPtr.baseAddress,
                        let logBase = logPtr.baseAddress
                    else { return }
                    logBase.update(from: invBase, count: activeInvLCount)
                    var count = Int32(activeInvLCount)
                    vvlog(logBase, logBase, &count)
                    vDSP_sveD(logBase, 1, &sumLogInv, vDSP_Length(activeInvLCount))
                    vDSP_sveD(invBase, 1, &sumInv, vDSP_Length(activeInvLCount))
                }
            }

            alpha.withUnsafeBufferPointer { alphaPtr in
                guard let alphaBase = alphaPtr.baseAddress else { return }
                vDSP_svesqD(alphaBase, 1, &sumAlphaSq, vDSP_Length(activeAlphaCount))
            }

            var elbo = logLikelihood
            elbo += Fb * 0.5 * (sumLogInv - sumInv - sumAlphaSq + Double(activeInvLCount))

            if iteration < elbos.count {
                elbos[iteration] = elbo
            }

            if iteration > 0 {
                let improvement = elbo - previousElbo
                if abs(improvement) < epsilon {
                    previousElbo = elbo
                    break
                }
            }
            previousElbo = elbo

            if iteration >= 2, iteration + 1 < maxIterations {
                var hasDeadCluster = false
                for s in 0..<currentSpeakerCount where pi[s] < deadClusterPiThreshold {
                    hasDeadCluster = true
                    break
                }
                if hasDeadCluster {
                    var activeIndices: [Int] = []
                    activeIndices.reserveCapacity(currentSpeakerCount)
                    for s in 0..<currentSpeakerCount where pi[s] >= deadClusterPiThreshold {
                        activeIndices.append(s)
                    }
                    if !activeIndices.isEmpty && activeIndices.count < currentSpeakerCount {
                        let newSpeakerCount = activeIndices.count
                        let oldSpeakerCount = currentSpeakerCount
                        gamma.withUnsafeMutableBufferPointer { gammaPtr in
                            guard let base = gammaPtr.baseAddress else { return }
                            for t in 0..<frameCount {
                                let srcRow = base.advanced(by: t * oldSpeakerCount)
                                let dstRow = base.advanced(by: t * newSpeakerCount)
                                for newIdx in 0..<newSpeakerCount {
                                    dstRow[newIdx] = srcRow[activeIndices[newIdx]]
                                }
                            }
                        }
                        for newIdx in 0..<newSpeakerCount {
                            let oldIdx = activeIndices[newIdx]
                            pi[newIdx] = pi[oldIdx]
                            logPi[newIdx] = logPi[oldIdx]
                            gammaSum[newIdx] = gammaSum[oldIdx]
                            activeToOriginal[newIdx] = activeToOriginal[oldIdx]
                        }
                        currentSpeakerCount = newSpeakerCount
                        currentSpeakerCountBlas = try makeBlasIndex(
                            newSpeakerCount,
                            label: "VBx active speaker count"
                        )
                        currentSpeakerLength = vDSP_Length(newSpeakerCount)
                    }
                }
            }
        }

        if currentSpeakerCount == speakerCount {
            return (gamma, pi, Array(elbos.prefix(iterations)))
        }

        var fullGamma = [Double](repeating: 0.0, count: frameCount * speakerCount)
        var fullPi = [Double](repeating: 0.0, count: speakerCount)
        for activeIdx in 0..<currentSpeakerCount {
            fullPi[activeToOriginal[activeIdx]] = pi[activeIdx]
        }
        gamma.withUnsafeBufferPointer { srcPtr in
            fullGamma.withUnsafeMutableBufferPointer { dstPtr in
                guard
                    let srcBase = srcPtr.baseAddress,
                    let dstBase = dstPtr.baseAddress
                else { return }
                for t in 0..<frameCount {
                    let srcRow = srcBase.advanced(by: t * currentSpeakerCount)
                    let dstRow = dstBase.advanced(by: t * speakerCount)
                    for activeIdx in 0..<currentSpeakerCount {
                        dstRow[activeToOriginal[activeIdx]] = srcRow[activeIdx]
                    }
                }
            }
        }

        return (fullGamma, fullPi, Array(elbos.prefix(iterations)))
    }

    private struct VBxRowUpdateBuffers: @unchecked Sendable {
        let gammaBase: UnsafeMutablePointer<Double>
        let offsetBase: UnsafePointer<Double>
        let gBase: UnsafePointer<Double>
        let logPiBase: UnsafePointer<Double>
        let llBase: UnsafeMutablePointer<Double>
    }

    private static func processRowRange(
        startFrame: Int,
        endFrame: Int,
        buffers: VBxRowUpdateBuffers,
        speakerCount: Int,
        speakerLength: vDSP_Length,
        fa: Double
    ) {
        var count = Int32(speakerCount)
        var faScale = fa
        let uniformValue = 1.0 / Double(speakerCount)
        for t in startFrame..<endFrame {
            let row = buffers.gammaBase.advanced(by: t * speakerCount)
            vDSP_vaddD(row, 1, buffers.offsetBase, 1, row, 1, speakerLength)
            var g = buffers.gBase[t]
            vDSP_vsaddD(row, 1, &g, row, 1, speakerLength)
            vDSP_vsmulD(row, 1, &faScale, row, 1, speakerLength)
            vDSP_vaddD(row, 1, buffers.logPiBase, 1, row, 1, speakerLength)

            var rowMax = -Double.greatestFiniteMagnitude
            vDSP_maxvD(row, 1, &rowMax, speakerLength)
            var shift = -rowMax
            vDSP_vsaddD(row, 1, &shift, row, 1, speakerLength)
            vvexp(row, row, &count)
            var sumExp = 0.0
            vDSP_sveD(row, 1, &sumExp, speakerLength)
            if sumExp <= 0.0 || !sumExp.isFinite {
                var uniform = uniformValue
                vDSP_vfillD(&uniform, row, 1, speakerLength)
                buffers.llBase[t] = rowMax
            } else {
                var invSum = 1.0 / sumExp
                vDSP_vsmulD(row, 1, &invSum, row, 1, speakerLength)
                buffers.llBase[t] = rowMax + log(sumExp)
            }
        }
    }

    private func reshapeGamma(_ buffer: [Double], frameCount: Int, speakerCount: Int) -> [[Double]] {
        var result: [[Double]] = []
        result.reserveCapacity(frameCount)
        for frame in 0..<frameCount {
            let start = frame * speakerCount
            let row = Array(buffer[start..<(start + speakerCount)])
            result.append(row)
        }
        return result
    }

    /// Refines clusters with optional speaker count constraints.
    ///
    /// - Parameters:
    ///   - rhoFeatures: PLDA-transformed features.
    ///   - trainingEmbeddings: Original embeddings for K-Means re-clustering.
    ///   - initialClusters: Initial cluster assignments from AHC.
    ///   - constraints: Optional speaker count constraints.
    /// - Returns: VBx output with potentially adjusted speaker count.
    func refineWithConstraints(
        rhoFeatures: [[Double]],
        trainingEmbeddings: [[Double]],
        initialClusters: [Int],
        constraints: SpeakerCountConstraints?
    ) -> VBxOutput {
        let output = refine(rhoFeatures: rhoFeatures, initialClusters: initialClusters)

        guard let constraints = constraints else {
            return output
        }

        // Compare against the clusters embeddings actually land in, not the AHC
        // warm-start count (re-clusters even when VBx already agrees, #801) and
        // not the pi > epsilon census: a cluster can keep trace mixture weight
        // while winning no embedding's argmax, so it vanishes from the output.
        // Gating on the pi census then silently ignores a numSpeakers request
        // that matches it while the caller sees fewer speakers (#802 review).
        let detectedCount = output.assignedClusterCount
        guard constraints.needsAdjustment(detectedCount: detectedCount) else {
            return output
        }

        let targetCount = constraints.targetCount(detectedCount: detectedCount)
        logger.info(
            "Speaker count \(detectedCount) outside bounds [\(constraints.minSpeakers), \(constraints.maxSpeakers)]; re-clustering to \(targetCount)"
        )

        // 2026-08-07 MimicScribe gate evidence — nInit=10 best-of-inertia absorbed sparse
        // minority speakers (merge_regressions 9/0 hard limit, 6 real speakers lost on the
        // 57-file corpus); single-restart restored deliberately; revisit only with a
        // small-cluster-preserving tie-break, not raw inertia.
        //
        // nInit: 1 makes clusterWithCentroidsNInit short-circuit to a single deterministic
        // clusterWithCentroids(seed: baseSeed) call — i.e. one restart, no lowest-inertia
        // selection across restarts. This is NOT byte-identical to the pre-#735 call (which
        // passed no seed at all and fell through to a UInt64.random seed inside
        // clusterWithCentroids, making that single restart non-deterministic run-to-run);
        // this fork keeps the #735 determinism fix (nil seed defaults to 0) since a random
        // seed would make our own ship-gate corpus runs irreproducible. The only piece of
        // #735 being reverted here is the best-of-10-by-inertia multi-restart selection,
        // which is the mechanism that reproducibly merges away sparse speakers.
        let (kmeansClusters, centroids) = KMeansClustering.clusterWithCentroidsNInit(
            embeddings: trainingEmbeddings,
            numClusters: targetCount,
            maxIterations: 100,
            nInit: 1,
            baseSeed: 0
        )

        return VBxOutput(
            gamma: output.gamma,
            pi: output.pi,
            hardClusters: [kmeansClusters],
            centroids: centroids,
            numClusters: targetCount,
            elbos: output.elbos,
            wasAdjusted: true,
            originalClusterCount: detectedCount
        )
    }
}
