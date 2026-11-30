import Foundation
import XCTest

@testable import FluidAudio

@available(macOS 14.0, iOS 17.0, *)
final class VBxClusteringPruningTests: XCTestCase {

    /// Deterministic dataset with 3 well-separated active clusters at non-contiguous
    /// original indices `{1, 4, 6}` and 5 dead clusters at `{0, 2, 3, 5, 7}` whose
    /// mixture weights collapse below `1e-12` before iteration 2.
    func testDeadClusterPruningMatchesUnprunedOnActiveClusters() throws {
        let speakerCount = 8
        let activeOriginals = [1, 4, 6]
        let deadOriginals = [0, 2, 3, 5, 7]
        let framesPerActive = 40
        let frameCount = activeOriginals.count * framesPerActive
        let dim = 16

        var features = [Double](repeating: 0.0, count: frameCount * dim)
        var initialGamma = [Double](repeating: 0.0, count: frameCount * speakerCount)

        for (groupIdx, originalCluster) in activeOriginals.enumerated() {
            for local in 0..<framesPerActive {
                let frame = groupIdx * framesPerActive + local
                initialGamma[frame * speakerCount + originalCluster] = 1.0
                for d in 0..<dim {
                    let wobble = 0.05 * sin(Double((frame * 13 + d * 7) % 31))
                    let signal: Double
                    switch groupIdx {
                    case 0:
                        signal = (d < 5) ? 6.0 : -0.5
                    case 1:
                        signal = (d >= 5 && d < 10) ? 6.0 : -0.5
                    default:
                        signal = (d >= 10) ? 6.0 : -0.5
                    }
                    features[frame * dim + d] = signal + wobble
                }
            }
        }

        let phi = [Double](repeating: 1.0, count: dim)

        let pruned = try VBxClustering.runVBx(
            features: features,
            frameCount: frameCount,
            dimension: dim,
            phi: phi,
            initialGamma: initialGamma,
            speakerCount: speakerCount,
            maxIterations: 10,
            epsilon: 0.0,
            Fa: 1.0,
            Fb: 1.0,
            initSmoothing: 7.0,
            deadClusterPiThreshold: 1e-12
        )

        let unpruned = try VBxClustering.runVBx(
            features: features,
            frameCount: frameCount,
            dimension: dim,
            phi: phi,
            initialGamma: initialGamma,
            speakerCount: speakerCount,
            maxIterations: 10,
            epsilon: 0.0,
            Fa: 1.0,
            Fb: 1.0,
            initSmoothing: 7.0,
            deadClusterPiThreshold: 0.0
        )

        XCTAssertEqual(pruned.pi.count, speakerCount)
        XCTAssertEqual(pruned.gamma.count, frameCount * speakerCount)
        XCTAssertGreaterThanOrEqual(pruned.elbos.count, 4, "must run past iteration 2 so pruning executes")

        // Confirm the dead clusters actually collapsed below 1e-12 in the unpruned baseline,
        // proving the pruning branch fired in `pruned`.
        for dead in deadOriginals {
            XCTAssertLessThan(
                unpruned.pi[dead], 1e-12,
                "fixture must drive dead cluster \(dead) below 1e-12 so pruning fires"
            )
            XCTAssertEqual(
                pruned.pi[dead], 0.0,
                "pruned dead cluster \(dead) must scatter back as exact 0.0 in pi"
            )
        }

        // Active cluster weights match the unpruned reference closely.
        for active in activeOriginals {
            XCTAssertGreaterThan(pruned.pi[active], 0.25)
            XCTAssertEqual(pruned.pi[active], unpruned.pi[active], accuracy: 1e-9)
        }
        XCTAssertEqual(pruned.pi.reduce(0.0, +), 1.0, accuracy: 1e-12)

        // Per-frame posteriors and hard argmax assignments match on every frame.
        for t in 0..<frameCount {
            let rowBase = t * speakerCount
            var rowSum = 0.0
            for s in 0..<speakerCount {
                let pVal = pruned.gamma[rowBase + s]
                let uVal = unpruned.gamma[rowBase + s]
                rowSum += pVal
                if deadOriginals.contains(s) {
                    XCTAssertEqual(pVal, 0.0)
                } else {
                    XCTAssertEqual(pVal, uVal, accuracy: 1e-9)
                }
            }
            XCTAssertEqual(rowSum, 1.0, accuracy: 1e-12)

            let prunedBest = (0..<speakerCount).max(by: {
                pruned.gamma[rowBase + $0] < pruned.gamma[rowBase + $1]
            })
            let unprunedBest = (0..<speakerCount).max(by: {
                unpruned.gamma[rowBase + $0] < unpruned.gamma[rowBase + $1]
            })
            XCTAssertEqual(prunedBest, unprunedBest)
        }

        // ELBOs remain finite and closely aligned with the unpruned run.
        let sharedElbos = min(pruned.elbos.count, unpruned.elbos.count)
        for i in 0..<sharedElbos {
            XCTAssertTrue(pruned.elbos[i].isFinite)
            XCTAssertEqual(pruned.elbos[i], unpruned.elbos[i], accuracy: 1e-6)
        }
    }

    /// Edge case where 11 of 12 initial clusters die and only a single non-zero
    /// original cluster index (`7`) survives — verifies compaction & scatter-back
    /// never collapse all clusters or mis-index the sole survivor.
    func testDeadClusterPruningEdgeCaseNearlyAllClustersDead() throws {
        let speakerCount = 12
        let survivor = 7
        let frameCount = 48
        let dim = 12

        var features = [Double](repeating: 0.0, count: frameCount * dim)
        var initialGamma = [Double](repeating: 0.0, count: frameCount * speakerCount)
        for t in 0..<frameCount {
            initialGamma[t * speakerCount + survivor] = 1.0
            for d in 0..<dim {
                features[t * dim + d] = 5.0 + 0.03 * cos(Double((t * 11 + d * 5) % 29))
            }
        }
        let phi = [Double](repeating: 1.0, count: dim)

        let pruned = try VBxClustering.runVBx(
            features: features,
            frameCount: frameCount,
            dimension: dim,
            phi: phi,
            initialGamma: initialGamma,
            speakerCount: speakerCount,
            maxIterations: 8,
            epsilon: 0.0,
            Fa: 1.0,
            Fb: 1.0,
            initSmoothing: 7.0,
            deadClusterPiThreshold: 1e-12
        )

        XCTAssertEqual(pruned.elbos.count, 8, "must run past iteration 2 so pruning executes")
        XCTAssertEqual(pruned.pi.count, speakerCount)
        XCTAssertEqual(pruned.gamma.count, frameCount * speakerCount)
        XCTAssertTrue(pruned.elbos.allSatisfy(\.isFinite))

        for s in 0..<speakerCount {
            if s == survivor {
                XCTAssertEqual(pruned.pi[s], 1.0, accuracy: 1e-12)
            } else {
                XCTAssertEqual(pruned.pi[s], 0.0)
            }
        }

        for t in 0..<frameCount {
            let rowBase = t * speakerCount
            for s in 0..<speakerCount {
                if s == survivor {
                    XCTAssertEqual(pruned.gamma[rowBase + s], 1.0, accuracy: 1e-12)
                } else {
                    XCTAssertEqual(pruned.gamma[rowBase + s], 0.0)
                }
            }
        }
    }

    /// `runVBxCompact` (closed-form iter-0 + no `featureBuffer`/`initialGamma`/`fullGamma`)
    /// must match `runVBx` to machine precision across active clusters, ELBOs, and hard assignments.
    func testRunVBxCompactMatchesRunVBxWithPruningAndNonContiguousSurvivors() throws {
        let speakerCount = 12
        let activeOriginals = [1, 4, 7, 10]
        let framesPerActive = 35
        let frameCount = activeOriginals.count * framesPerActive
        let dim = 16

        var rhoFeatures: [[Double]] = []
        var flatFeatures = [Double](repeating: 0.0, count: frameCount * dim)
        var initialClusters = [Int](repeating: 0, count: frameCount)
        var initialGamma = [Double](repeating: 0.0, count: frameCount * speakerCount)

        for (groupIdx, originalCluster) in activeOriginals.enumerated() {
            for local in 0..<framesPerActive {
                let frame = groupIdx * framesPerActive + local
                initialClusters[frame] = originalCluster
                initialGamma[frame * speakerCount + originalCluster] = 1.0
                var row = [Double](repeating: 0.0, count: dim)
                for d in 0..<dim {
                    let wobble = 0.05 * sin(Double((frame * 17 + d * 11) % 37))
                    let signal = (d / 4 == groupIdx) ? 6.0 : -0.4
                    row[d] = signal + wobble
                    flatFeatures[frame * dim + d] = row[d]
                }
                rhoFeatures.append(row)
            }
        }

        let phi = (0..<dim).map { 0.5 + 0.1 * Double($0 % 5) }

        let reference = try VBxClustering.runVBx(
            features: flatFeatures,
            frameCount: frameCount,
            dimension: dim,
            phi: phi,
            initialGamma: initialGamma,
            speakerCount: speakerCount,
            maxIterations: 10,
            epsilon: 0.0,
            Fa: 0.8,
            Fb: 1.2,
            initSmoothing: 7.0,
            deadClusterPiThreshold: 1e-12
        )

        let compact = try VBxClustering.runVBxCompact(
            rhoFeatures: rhoFeatures,
            frameCount: frameCount,
            dimension: dim,
            phi: phi,
            initialClusters: initialClusters,
            speakerCount: speakerCount,
            maxIterations: 10,
            epsilon: 0.0,
            Fa: 0.8,
            Fb: 1.2,
            initSmoothing: 7.0,
            deadClusterPiThreshold: 1e-12
        )

        XCTAssertEqual(compact.activeIndices, activeOriginals)
        XCTAssertEqual(compact.pi.count, activeOriginals.count)
        XCTAssertEqual(compact.gammaFlat.count, frameCount * activeOriginals.count)
        XCTAssertEqual(compact.elbos.count, reference.elbos.count)

        for i in 0..<reference.elbos.count {
            XCTAssertEqual(compact.elbos[i], reference.elbos[i], accuracy: 1e-9)
        }
        for (localIdx, origIdx) in compact.activeIndices.enumerated() {
            XCTAssertEqual(compact.pi[localIdx], reference.pi[origIdx], accuracy: 1e-12)
        }
        for t in 0..<frameCount {
            let refRow = t * speakerCount
            let cmpRow = t * compact.activeIndices.count
            for (localIdx, origIdx) in compact.activeIndices.enumerated() {
                XCTAssertEqual(
                    compact.gammaFlat[cmpRow + localIdx],
                    reference.gamma[refRow + origIdx],
                    accuracy: 1e-12
                )
            }
        }
    }

    func testRunVBxCompactEdgeCasesPartialSeedSingleSpeakerSmoothingAndZeroIter() throws {
        let dim = 8
        let frameCount = 20
        var rhoFeatures: [[Double]] = []
        var flatFeatures = [Double](repeating: 0.0, count: frameCount * dim)
        for t in 0..<frameCount {
            var row = [Double](repeating: 0.0, count: dim)
            for d in 0..<dim {
                let v = (d < 4 ? (t < 10 ? 3.0 : -1.0) : (t < 10 ? -1.0 : 3.0)) + 0.05 * Double((t + d) % 5)
                row[d] = v
                flatFeatures[t * dim + d] = v
            }
            rhoFeatures.append(row)
        }
        let phi = [Double](repeating: 1.0, count: dim)

        // 1. Partial seeding + smoothing == 0 and smoothing < 0 + K == 1.
        let configs: [(speakerCount: Int, seedCount: Int, smoothing: Double)] = [
            (speakerCount: 1, seedCount: frameCount, smoothing: 7.0),
            (speakerCount: 3, seedCount: 12, smoothing: 7.0),
            (speakerCount: 3, seedCount: frameCount, smoothing: 0.0),
            (speakerCount: 3, seedCount: frameCount, smoothing: -1.0),
            (speakerCount: 3, seedCount: 0, smoothing: 7.0),
        ]
        for cfg in configs {
            let initialClusters = (0..<cfg.seedCount).map { $0 % cfg.speakerCount }
            var initialGamma = [Double](repeating: 0.0, count: frameCount * cfg.speakerCount)
            if !initialClusters.isEmpty {
                for (idx, c) in initialClusters.enumerated() {
                    initialGamma[idx * cfg.speakerCount + c] = 1.0
                }
            } else {
                let u = 1.0 / Double(cfg.speakerCount)
                initialGamma = [Double](repeating: u, count: frameCount * cfg.speakerCount)
            }
            let ref = try VBxClustering.runVBx(
                features: flatFeatures, frameCount: frameCount, dimension: dim, phi: phi,
                initialGamma: initialGamma, speakerCount: cfg.speakerCount, maxIterations: 6,
                epsilon: 1e-6, Fa: 1.0, Fb: 1.0, initSmoothing: cfg.smoothing
            )
            let cmp = try VBxClustering.runVBxCompact(
                rhoFeatures: rhoFeatures, frameCount: frameCount, dimension: dim, phi: phi,
                initialClusters: initialClusters, speakerCount: cfg.speakerCount, maxIterations: 6,
                epsilon: 1e-6, Fa: 1.0, Fb: 1.0, initSmoothing: cfg.smoothing
            )
            XCTAssertEqual(cmp.elbos.count, ref.elbos.count)
            for i in 0..<ref.elbos.count {
                XCTAssertEqual(cmp.elbos[i], ref.elbos[i], accuracy: 1e-9)
            }
            for (localIdx, origIdx) in cmp.activeIndices.enumerated() {
                XCTAssertEqual(cmp.pi[localIdx], ref.pi[origIdx], accuracy: 1e-12)
            }
        }

        // 2. maxIterations == 0 must not crash or read out of bounds.
        let zeroIter = try VBxClustering.runVBxCompact(
            rhoFeatures: rhoFeatures, frameCount: frameCount, dimension: dim, phi: phi,
            initialClusters: Array(repeating: 0, count: frameCount), speakerCount: 2,
            maxIterations: 0, epsilon: 1e-6, Fa: 1.0, Fb: 1.0, initSmoothing: 7.0
        )
        XCTAssertTrue(zeroIter.gammaFlat.isEmpty)
        XCTAssertTrue(zeroIter.elbos.isEmpty)
    }
}
