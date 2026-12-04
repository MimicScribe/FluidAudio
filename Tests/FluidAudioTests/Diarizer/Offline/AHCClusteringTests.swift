import Foundation
import XCTest

#if canImport(FastClusterWrapper)
import FastClusterWrapper
#elseif canImport(FluidAudio_FastClusterWrapper)
import FluidAudio_FastClusterWrapper
#endif

@testable import FluidAudio

final class AHCClusteringTests: XCTestCase {

    private let clustering = AHCClustering()

    // MARK: - Weighted points (incremental savepoints)

    /// Deterministic unit rows jittered around `centers` (LCG; no audio involved).
    private func jitteredRows(centers: [[Double]], perCenter: Int, jitter: Double) -> [[Double]] {
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        func next() -> Double {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Double(state >> 11) / Double(1 << 53) - 0.5
        }
        var rows: [[Double]] = []
        for index in 0..<(centers.count * perCenter) {
            let center = centers[index % centers.count]
            let row = center.map { $0 + jitter * next() }
            let norm = sqrt(row.reduce(0) { $0 + $1 * $1 })
            rows.append(row.map { $0 / norm })
        }
        return rows
    }

    private func samePartition(_ a: [Int], _ b: [Int]) -> Bool {
        guard a.count == b.count else { return false }
        var forward: [Int: Int] = [:]
        var backward: [Int: Int] = [:]
        for (x, y) in zip(a, b) {
            if forward[x, default: y] != y || backward[y, default: x] != x { return false }
            forward[x] = y
            backward[y] = x
        }
        return true
    }

    func testWeightedPointMatchesItsCopies() {
        let rows = jitteredRows(centers: [[1, 0, 0, 0], [0, 1, 0, 0]], perCenter: 6, jitter: 0.3)
        // Row 0 three times vs row 0 once with weight 3.
        let copies = [rows[0], rows[0]] + rows
        let full = clustering.cluster(embeddingFeatures: copies, threshold: 0.6, collapseExactDuplicates: false)
        let weighted = clustering.clusterWeightedPoints(
            points: rows, weights: [3] + [Int32](repeating: 1, count: rows.count - 1), threshold: 0.6,
            savepointThreshold: 0.6)
        XCTAssertTrue(samePartition(Array(full.dropFirst(2)), weighted.labels))
    }

    func testSavepointRunMatchesAFullRunOnSeparatedVoices() {
        let centers: [[Double]] = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0]]
        let rows = jitteredRows(centers: centers, perCenter: 20, jitter: 0.4)
        let threshold = 0.6325
        let full = clustering.cluster(embeddingFeatures: rows, threshold: threshold)

        // First half: rows as weight-1 points; keep the tight groups as the savepoint.
        let firstHalf = Array(rows.prefix(30))
        let first = clustering.clusterWeightedPoints(
            points: firstHalf, weights: [Int32](repeating: 1, count: 30), threshold: threshold,
            savepointThreshold: 0.7 * threshold)
        let groupIds = Array(Set(first.savepointLabels)).sorted()
        var centroids: [[Double]] = []
        var counts: [Int32] = []
        for id in groupIds {
            let members = firstHalf.indices.filter { first.savepointLabels[$0] == id }.map { firstHalf[$0] }
            centroids.append((0..<5).map { d in members.reduce(0) { $0 + $1[d] } / Double(members.count) })
            counts.append(Int32(members.count))
        }
        XCTAssertLessThan(centroids.count, 30, "the savepoint must hold fewer points than its rows")

        // Second run: the groups (true centroids, weighted) plus the new rows.
        let second = clustering.clusterWeightedPoints(
            points: centroids + Array(rows.suffix(30)), weights: counts + [Int32](repeating: 1, count: 30),
            threshold: threshold, savepointThreshold: 0.7 * threshold)
        let groupOfRow = first.savepointLabels.map { groupIds.firstIndex(of: $0) ?? 0 }
        let incremental = groupOfRow.map { second.labels[$0] } + Array(second.labels.suffix(30))
        XCTAssertTrue(samePartition(full, incremental))
    }

    // MARK: - Empty & Single

    func testEmptyEmbeddingsReturnsEmptyAssignments() {
        let result = clustering.cluster(embeddingFeatures: [], threshold: 0.7)
        XCTAssertTrue(result.isEmpty)
    }

    func testSingleEmbeddingReturnsSingleCluster() {
        let result = clustering.cluster(embeddingFeatures: [[1.0, 0.0, 0.0]], threshold: 0.7)
        XCTAssertEqual(result.count, 1)
        XCTAssertEqual(result[0], 0)
    }

    // MARK: - Identical Embeddings

    func testIdenticalEmbeddingsClusterTogether() {
        let embedding = [1.0, 2.0, 3.0]
        let embeddings = Array(repeating: embedding, count: 5)

        let result = clustering.cluster(embeddingFeatures: embeddings, threshold: 0.7)
        XCTAssertEqual(result.count, 5)

        // All should be in the same cluster
        let uniqueClusters = Set(result)
        XCTAssertEqual(uniqueClusters.count, 1, "Identical embeddings should all be in one cluster")
    }

    // MARK: - Orthogonal Embeddings

    func testOrthogonalGroupsSeparateWhenThresholdBelowGroupDistance() {
        // Two groups: pointing in very different directions. Unit-normalized,
        // the inter-group Euclidean distance is ~sqrt(2) ≈ 1.414, so a cut at
        // 0.8 merges within groups but not across them.
        let group1: [[Double]] = [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.95, 0.05, 0.0],
        ]
        let group2: [[Double]] = [
            [0.0, 1.0, 0.0],
            [0.0, 0.9, 0.1],
            [0.0, 0.95, 0.05],
        ]

        let embeddings = group1 + group2
        let result = clustering.cluster(embeddingFeatures: embeddings, threshold: 0.8)
        XCTAssertEqual(result.count, 6)

        // Group 1 should share a cluster, group 2 should share a different cluster
        let group1Clusters = Set(result[0..<3])
        let group2Clusters = Set(result[3..<6])

        XCTAssertEqual(group1Clusters.count, 1, "Group 1 should be in one cluster")
        XCTAssertEqual(group2Clusters.count, 1, "Group 2 should be in one cluster")
        XCTAssertNotEqual(
            group1Clusters.first, group2Clusters.first,
            "Groups should be in different clusters"
        )
    }

    func testLargerThresholdMergesMore() {
        // pyannote semantics: the threshold is the dendrogram cut distance,
        // so raising it can only reduce the number of clusters.
        let embeddings: [[Double]] = [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.9, 0.1],
        ]

        let tight = Set(clustering.cluster(embeddingFeatures: embeddings, threshold: 0.5)).count
        let loose = Set(clustering.cluster(embeddingFeatures: embeddings, threshold: 1.5)).count

        XCTAssertEqual(tight, 2, "Cut below the inter-group distance should keep two clusters")
        XCTAssertEqual(loose, 1, "Cut above the inter-group distance should merge everything")
        XCTAssertLessThanOrEqual(loose, tight)
    }

    // MARK: - Cluster ID Properties

    func testClusterIdsAreContiguousFromZero() {
        let embeddings: [[Double]] = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]

        let result = clustering.cluster(embeddingFeatures: embeddings, threshold: 0.5)
        XCTAssertEqual(result.count, 3)

        let uniqueIds = Set(result).sorted()
        // IDs should be contiguous starting from 0
        for (i, id) in uniqueIds.enumerated() {
            XCTAssertEqual(id, i, "Cluster IDs should be contiguous from 0")
        }
    }

    // MARK: - Threshold Extremes

    func testMaxThresholdMergesAll() {
        // 2.0 is the largest possible distance between unit vectors, so
        // everything should merge into one cluster.
        let embeddings: [[Double]] = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]

        let result = clustering.cluster(embeddingFeatures: embeddings, threshold: 2.0)
        let uniqueClusters = Set(result)
        XCTAssertEqual(uniqueClusters.count, 1, "Maximum threshold should merge all into one cluster")
    }

    func testZeroThresholdKeepsDistinctEmbeddingsApart() {
        let embeddings: [[Double]] = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]

        let result = clustering.cluster(embeddingFeatures: embeddings, threshold: 0.0)
        let uniqueClusters = Set(result)
        XCTAssertEqual(uniqueClusters.count, 3, "Zero threshold should not merge distinct embeddings")
    }

    // MARK: - Zero Vector

    func testZeroDimensionEmbeddings() {
        // Zero-dimension vectors should all get cluster 0
        let embeddings: [[Double]] = [[], [], []]
        let result = clustering.cluster(embeddingFeatures: embeddings, threshold: 0.7)
        XCTAssertEqual(result.count, 3)
        for id in result {
            XCTAssertEqual(id, 0)
        }
    }

    // MARK: - Parallel Scans, Tail Dimensions & Parallel NaN

    func testParallelThresholdDeterministicAndTailDimensions() {
        // High-N test crossing both kParallelMinInitialRows (1024) and kParallelMinItems (1024).
        let count = 1500
        let dim = 256
        var e0 = [Double](repeating: 0, count: dim)
        e0[0] = 1
        var e1 = [Double](repeating: 0, count: dim)
        e1[1] = 1
        var e2 = [Double](repeating: 0, count: dim)
        e2[2] = 1
        let rows = jitteredRows(centers: [e0, e1, e2], perCenter: count / 3, jitter: 0.15)
        let flat = rows.flatMap { $0 }
        let outLen = (rows.count - 1) * 4

        var dendroA = [Double](repeating: 0, count: outLen)
        var dendroB = [Double](repeating: 0, count: outLen)
        let statusA = flat.withUnsafeBufferPointer { inPtr in
            dendroA.withUnsafeMutableBufferPointer { outPtr in
                fastcluster_compute_centroid_linkage(inPtr.baseAddress, rows.count, dim, outPtr.baseAddress, outLen)
            }
        }
        let statusB = flat.withUnsafeBufferPointer { inPtr in
            dendroB.withUnsafeMutableBufferPointer { outPtr in
                fastcluster_compute_centroid_linkage(inPtr.baseAddress, rows.count, dim, outPtr.baseAddress, outLen)
            }
        }
        XCTAssertEqual(statusA, FASTCLUSTER_WRAPPER_SUCCESS)
        XCTAssertEqual(statusB, FASTCLUSTER_WRAPPER_SUCCESS)
        let bytesIdentical = dendroA.withUnsafeBytes { bytesA in
            dendroB.withUnsafeBytes { bytesB in bytesA.elementsEqual(bytesB) }
        }
        XCTAssertTrue(bytesIdentical, "Parallel centroid linkage must be byte-for-byte deterministic")

        let labelsA = clustering.cluster(embeddingFeatures: rows, threshold: 0.65)
        let labelsB = clustering.cluster(embeddingFeatures: rows, threshold: 0.65)
        XCTAssertEqual(labelsA, labelsB)
        XCTAssertEqual(Set(labelsA).count, 3)

        // Non-multiple-of-8 dimensions exercise both the 8-wide scalar block and < 8 tail loop.
        for tailDim in [1, 3, 7, 8, 9, 17, 255, 256] {
            var cA = [Double](repeating: 0, count: tailDim)
            var cB = [Double](repeating: 0, count: tailDim)
            cA[0] = 1.0
            cB[tailDim == 1 ? 0 : tailDim - 1] = tailDim == 1 ? -1.0 : 1.0
            let tailRows = Array(repeating: cA, count: 20) + Array(repeating: cB, count: 20)
            let tailLabels = clustering.cluster(
                embeddingFeatures: tailRows, threshold: 0.5, collapseExactDuplicates: false)
            XCTAssertEqual(Set(tailLabels).sorted(), [0, 1], "dim=\(tailDim)")
            XCTAssertEqual(Set(tailLabels.prefix(20)).count, 1, "dim=\(tailDim)")
            XCTAssertEqual(Set(tailLabels.suffix(20)).count, 1, "dim=\(tailDim)")
            XCTAssertNotEqual(tailLabels[0], tailLabels[20], "dim=\(tailDim)")
        }
    }

    func testDendrogramBytesMatchSerialReference() {
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        func nextUInt64() -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return state
        }
        func nextUnit() -> Double {
            Double(nextUInt64() >> 11) / Double(1 << 53) - 0.5
        }
        func makeFlatData(kind: Int, n: Int, dim: Int) -> [Double] {
            var data = [Double](repeating: 0, count: n * dim)
            switch kind {
            case 0:  // Jittered unit rows
                let centers = max(2, min(5, n))
                var basis = [Double](repeating: 0, count: centers * dim)
                for c in 0..<centers {
                    basis[c * dim + (c % dim)] = 1.0
                }
                for i in 0..<n {
                    let c = i % centers
                    var normSq = 0.0
                    for k in 0..<dim {
                        let v = basis[c * dim + k] + 0.25 * nextUnit()
                        data[i * dim + k] = v
                        normSq += v * v
                    }
                    let inv = normSq > 0 ? 1.0 / sqrt(normSq) : 0.0
                    for k in 0..<dim {
                        data[i * dim + k] *= inv
                    }
                }
            case 1:  // Small integer grid (many exact ties)
                for idx in 0..<data.count {
                    data[idx] = Double(nextUInt64() % 3)
                }
            default:  // Clustered rows with exact duplicates
                let centers = 1 + Int(nextUInt64() % 4)
                var centerVecs = [Double](repeating: 0, count: centers * dim)
                for idx in 0..<centerVecs.count { centerVecs[idx] = nextUnit() }
                for i in 0..<n {
                    if i > 0 && (nextUInt64() % 4) == 0 {
                        let src = Int(nextUInt64() % UInt64(i))
                        for k in 0..<dim { data[i * dim + k] = data[src * dim + k] }
                    } else {
                        let c = Int(nextUInt64() % UInt64(centers))
                        for k in 0..<dim { data[i * dim + k] = centerVecs[c * dim + k] + 0.1 * nextUnit() }
                    }
                }
            }
            return data
        }
        func assertMatchesReference(kind: Int, n: Int, dim: Int) {
            let flat = makeFlatData(kind: kind, n: n, dim: dim)
            let outLen = (n - 1) * 4
            var weights = [Int32](repeating: 1, count: n)
            for i in 0..<n { weights[i] = 1 + Int32(nextUInt64() % 5) }

            for weighted in [false, true] {
                var par = [Double](repeating: -7.0, count: outLen)
                var ref = [Double](repeating: -7.0, count: outLen)
                let stPar = flat.withUnsafeBufferPointer { inPtr in
                    par.withUnsafeMutableBufferPointer { outPtr in
                        if weighted {
                            return weights.withUnsafeBufferPointer { wPtr in
                                fastcluster_compute_centroid_linkage_weighted(
                                    inPtr.baseAddress, n, dim, wPtr.baseAddress, outPtr.baseAddress, outLen)
                            }
                        } else {
                            return fastcluster_compute_centroid_linkage(
                                inPtr.baseAddress, n, dim, outPtr.baseAddress, outLen)
                        }
                    }
                }
                let stRef = flat.withUnsafeBufferPointer { inPtr in
                    ref.withUnsafeMutableBufferPointer { outPtr in
                        if weighted {
                            return weights.withUnsafeBufferPointer { wPtr in
                                fastcluster_compute_centroid_linkage_reference(
                                    inPtr.baseAddress, n, dim, wPtr.baseAddress, outPtr.baseAddress, outLen)
                            }
                        } else {
                            return fastcluster_compute_centroid_linkage_reference(
                                inPtr.baseAddress, n, dim, nil, outPtr.baseAddress, outLen)
                        }
                    }
                }
                XCTAssertEqual(stPar, stRef, "kind=\(kind) n=\(n) dim=\(dim) weighted=\(weighted)")
                XCTAssertEqual(stPar, FASTCLUSTER_WRAPPER_SUCCESS)
                let equalBytes = par.withUnsafeBytes { pb in
                    ref.withUnsafeBytes { rb in pb.elementsEqual(rb) }
                }
                XCTAssertTrue(
                    equalBytes, "Byte mismatch vs serial reference: kind=\(kind) n=\(n) dim=\(dim) weighted=\(weighted)"
                )
            }
        }

        for dim in [1, 3, 7, 8, 9, 17, 255, 256, 257] {
            for n in [2, 3, 4, 5, 6, 9, 33] {
                assertMatchesReference(kind: 0, n: n, dim: dim)
                assertMatchesReference(kind: 2, n: n, dim: dim)
            }
        }
        for dim in [9, 17] {
            for n in [511, 512, 513, 1023, 1024, 1025, 1029, 2049] {
                assertMatchesReference(kind: 0, n: n, dim: dim)
            }
        }
        for n in [513, 514, 515, 1023, 1024, 1025, 1027, 1029] {
            assertMatchesReference(kind: 0, n: n, dim: 256)
        }
        for n in [2049, 2050] {
            assertMatchesReference(kind: 0, n: n, dim: 64)
        }
        assertMatchesReference(kind: 2, n: 1029, dim: 257)
        assertMatchesReference(kind: 1, n: 4097, dim: 9)
        assertMatchesReference(kind: 1, n: 4097, dim: 64)
    }

    func testParallelNaNReturnsRuntimeError() {
        let dim = 16
        for (count, nanRow) in [(600, 10), (1100, 1050)] {
            var flat = [Double](repeating: 0, count: count * dim)
            for i in 0..<count {
                flat[i * dim] = 1.0
            }
            flat[nanRow * dim + 3] = Double.nan
            let outLen = (count - 1) * 4
            var dendro = [Double](repeating: 0, count: outLen)
            let status = flat.withUnsafeBufferPointer { inPtr in
                dendro.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_centroid_linkage(inPtr.baseAddress, count, dim, outPtr.baseAddress, outLen)
                }
            }
            XCTAssertEqual(status, FASTCLUSTER_WRAPPER_RUNTIME_ERROR, "count=\(count)")
        }
    }

    func testNaNAppearingInMergeLoopReturnsRuntimeError() {
        // Recipe: 0 NaNs among all first-pass pairs; identical extreme pairs (0,1) and
        // (2,3) merge first, each overflowing coordinate 0 to +inf so the second
        // centroid's scan meets the first and computes (+inf - +inf) = NaN.
        // Run at dim = 16 (Fable recipe) and dim = 256 (crosses teamMinItems & fallbackMinItems).
        let n = 1100
        for dim in [16, 256] {
            var flat = [Double](repeating: 0, count: n * dim)
            for r in [0, 1] {
                flat[r * dim + 0] = 1.7e308
                flat[r * dim + 1] = 1.0
            }
            for r in [2, 3] {
                flat[r * dim + 0] = 1.7e308
                flat[r * dim + 2] = 1.0
            }
            for i in 4..<n {
                flat[i * dim + (3 + (i % 13))] = 1.0 + Double(i) / 1000.0
            }
            let outLen = (n - 1) * 4
            var dendro = [Double](repeating: 0, count: outLen)
            let status = flat.withUnsafeBufferPointer { inPtr in
                dendro.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_centroid_linkage(inPtr.baseAddress, n, dim, outPtr.baseAddress, outLen)
                }
            }
            XCTAssertEqual(status, FASTCLUSTER_WRAPPER_RUNTIME_ERROR, "dim=\(dim)")
        }
    }

    #if arch(arm64)
    func testArm64DendrogramMatchesPinnedBaseDigests() {
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        func nextU64() -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return state
        }
        func nextUnit() -> Double {
            Double(nextU64() >> 11) / Double(1 << 53) - 0.5
        }
        func fnv1a(_ values: [Double]) -> UInt64 {
            var h: UInt64 = 1_469_598_103_934_665_603
            values.withUnsafeBytes { bytes in
                for b in bytes {
                    h = (h ^ UInt64(b)) &* 1_099_511_628_211
                }
            }
            return h
        }

        // Case 1: N = 517, dim = 257 weighted jittered rows (pinned from base f161487f).
        state = 0x9E37_79B9_7F4A_7C15
        do {
            let n = 517
            let dim = 257
            let centers = 5
            var data = [Double](repeating: 0, count: n * dim)
            for i in 0..<n {
                let c = i % centers
                var normSq = 0.0
                for k in 0..<dim {
                    let baseValue = (k == (c % dim) ? 1.0 : 0.0)
                    let v = baseValue.addingProduct(0.25, nextUnit())
                    data[i * dim + k] = v
                    normSq = normSq.addingProduct(v, v)
                }
                let inv = 1.0 / sqrt(normSq)
                for k in 0..<dim {
                    data[i * dim + k] *= inv
                }
            }
            var weights = [Int32](repeating: 1, count: n)
            for i in 0..<n {
                weights[i] = 1 + Int32(nextU64() % 5)
            }
            var out = [Double](repeating: 0, count: (n - 1) * 4)
            let status = data.withUnsafeBufferPointer { inPtr in
                weights.withUnsafeBufferPointer { wPtr in
                    out.withUnsafeMutableBufferPointer { outPtr in
                        fastcluster_compute_centroid_linkage_weighted(
                            inPtr.baseAddress, n, dim, wPtr.baseAddress, outPtr.baseAddress, outPtr.count)
                    }
                }
            }
            XCTAssertEqual(status, FASTCLUSTER_WRAPPER_SUCCESS)
            XCTAssertEqual(fnv1a(out), 0x8be5_4aab_f9a6_319d)
        }

        // Case 2: N = 1,029, dim = 256 integer grid (pinned from base f161487f).
        state = 0x9E37_79B9_7F4A_7C15
        do {
            let n = 1029
            let dim = 256
            var data = [Double](repeating: 0, count: n * dim)
            for idx in 0..<data.count {
                data[idx] = Double(nextU64() % 3)
            }
            var out = [Double](repeating: 0, count: (n - 1) * 4)
            let status = data.withUnsafeBufferPointer { inPtr in
                out.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_centroid_linkage(
                        inPtr.baseAddress, n, dim, outPtr.baseAddress, outPtr.count)
                }
            }
            XCTAssertEqual(status, FASTCLUSTER_WRAPPER_SUCCESS)
            XCTAssertEqual(fnv1a(out), 0x1f85_d1e2_75a2_f087)
        }
    }
    #endif

    func testWrapperSafetyGuardsAndBoundarySizes() {
        let dummyIn = [1.0, 0.0]
        var dummyOut = [0.0, 0.0, 0.0, 0.0]
        XCTAssertEqual(
            dummyOut.withUnsafeMutableBufferPointer {
                fastcluster_compute_centroid_linkage(nil, 2, 1, $0.baseAddress, 4)
            },
            FASTCLUSTER_WRAPPER_INVALID_ARGUMENT)
        XCTAssertEqual(
            dummyIn.withUnsafeBufferPointer {
                fastcluster_compute_centroid_linkage($0.baseAddress, 2, 1, nil, 4)
            },
            FASTCLUSTER_WRAPPER_INVALID_ARGUMENT)
        XCTAssertEqual(
            dummyIn.withUnsafeBufferPointer { inPtr in
                dummyOut.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_centroid_linkage(inPtr.baseAddress, 0, 1, outPtr.baseAddress, 0)
                }
            },
            FASTCLUSTER_WRAPPER_SUCCESS)
        XCTAssertEqual(
            dummyIn.withUnsafeBufferPointer { inPtr in
                dummyOut.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_centroid_linkage(inPtr.baseAddress, 1, 1, outPtr.baseAddress, 0)
                }
            },
            FASTCLUSTER_WRAPPER_SUCCESS)
        XCTAssertEqual(
            dummyIn.withUnsafeBufferPointer { inPtr in
                dummyOut.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_centroid_linkage(inPtr.baseAddress, 2, 0, outPtr.baseAddress, 4)
                }
            },
            FASTCLUSTER_WRAPPER_INVALID_ARGUMENT)
        XCTAssertEqual(
            dummyIn.withUnsafeBufferPointer { inPtr in
                dummyOut.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_centroid_linkage(inPtr.baseAddress, 2, 1, outPtr.baseAddress, 3)
                }
            },
            FASTCLUSTER_WRAPPER_OUTPUT_TOO_SMALL)

        // Signed 2*N-1 / 4*N cap (`MAX_INDEX / 4`) & Int32 dimension cap must reject before allocating.
        let quarterMaxPlusOne = Int(Int32.max / 4) + 1
        let maxDimPlusOne = Int(Int32.max) + 1
        XCTAssertEqual(
            dummyIn.withUnsafeBufferPointer { inPtr in
                dummyOut.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_centroid_linkage(
                        inPtr.baseAddress, quarterMaxPlusOne, 1, outPtr.baseAddress, 4)
                }
            },
            FASTCLUSTER_WRAPPER_INDEX_OVERFLOW)
        XCTAssertEqual(
            dummyIn.withUnsafeBufferPointer { inPtr in
                dummyOut.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_centroid_linkage(
                        inPtr.baseAddress, 2, maxDimPlusOne, outPtr.baseAddress, 4)
                }
            },
            FASTCLUSTER_WRAPPER_INDEX_OVERFLOW)

        // Average-linkage entry safety guards & signed 4*N cap (`MAX_INDEX / 4`).
        var avgDistDummy = [1.0]
        XCTAssertEqual(
            dummyOut.withUnsafeMutableBufferPointer {
                fastcluster_compute_average_linkage_from_distances(nil, 2, $0.baseAddress, 4)
            },
            FASTCLUSTER_WRAPPER_INVALID_ARGUMENT)
        XCTAssertEqual(
            avgDistDummy.withUnsafeMutableBufferPointer {
                fastcluster_compute_average_linkage_from_distances($0.baseAddress, 2, nil, 4)
            },
            FASTCLUSTER_WRAPPER_INVALID_ARGUMENT)
        XCTAssertEqual(
            avgDistDummy.withUnsafeMutableBufferPointer { distPtr in
                dummyOut.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_average_linkage_from_distances(
                        distPtr.baseAddress, 0, outPtr.baseAddress, 0)
                }
            },
            FASTCLUSTER_WRAPPER_SUCCESS)
        XCTAssertEqual(
            avgDistDummy.withUnsafeMutableBufferPointer { distPtr in
                dummyOut.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_average_linkage_from_distances(
                        distPtr.baseAddress, 1, outPtr.baseAddress, 0)
                }
            },
            FASTCLUSTER_WRAPPER_SUCCESS)
        XCTAssertEqual(
            avgDistDummy.withUnsafeMutableBufferPointer { distPtr in
                dummyOut.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_average_linkage_from_distances(
                        distPtr.baseAddress, 2, outPtr.baseAddress, 3)
                }
            },
            FASTCLUSTER_WRAPPER_OUTPUT_TOO_SMALL)
        XCTAssertEqual(
            avgDistDummy.withUnsafeMutableBufferPointer { distPtr in
                dummyOut.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_average_linkage_from_distances(
                        distPtr.baseAddress, quarterMaxPlusOne, outPtr.baseAddress, 4)
                }
            },
            FASTCLUSTER_WRAPPER_INDEX_OVERFLOW)

        // Reference entry point guards & weighted pointCount == 1 validation.
        XCTAssertEqual(
            dummyOut.withUnsafeMutableBufferPointer {
                fastcluster_compute_centroid_linkage_reference(nil, 2, 1, nil, $0.baseAddress, 4)
            },
            FASTCLUSTER_WRAPPER_INVALID_ARGUMENT)
        XCTAssertEqual(
            dummyIn.withUnsafeBufferPointer {
                fastcluster_compute_centroid_linkage_reference($0.baseAddress, 2, 1, nil, nil, 4)
            },
            FASTCLUSTER_WRAPPER_INVALID_ARGUMENT)
        let badSingleWeight: [Int32] = [0]
        XCTAssertEqual(
            dummyIn.withUnsafeBufferPointer { inPtr in
                badSingleWeight.withUnsafeBufferPointer { wPtr in
                    dummyOut.withUnsafeMutableBufferPointer { outPtr in
                        fastcluster_compute_centroid_linkage_weighted(
                            inPtr.baseAddress, 1, 1, wPtr.baseAddress, outPtr.baseAddress, 0)
                    }
                }
            },
            FASTCLUSTER_WRAPPER_INVALID_ARGUMENT)

        // Exact Int32.max weight sum must succeed (right below overflow).
        let exactMaxWeights: [Int32] = [Int32.max - 1, 1]
        XCTAssertEqual(
            dummyIn.withUnsafeBufferPointer { inPtr in
                exactMaxWeights.withUnsafeBufferPointer { wPtr in
                    dummyOut.withUnsafeMutableBufferPointer { outPtr in
                        fastcluster_compute_centroid_linkage_weighted(
                            inPtr.baseAddress, 2, 1, wPtr.baseAddress, outPtr.baseAddress, 4)
                    }
                }
            },
            FASTCLUSTER_WRAPPER_SUCCESS)

        // Weighted guards: non-positive weight and Int32 sum overflow.
        for badWeight in [Int32(0), Int32(-1)] {
            let w: [Int32] = [1, badWeight]
            XCTAssertEqual(
                dummyIn.withUnsafeBufferPointer { inPtr in
                    w.withUnsafeBufferPointer { wPtr in
                        dummyOut.withUnsafeMutableBufferPointer { outPtr in
                            fastcluster_compute_centroid_linkage_weighted(
                                inPtr.baseAddress, 2, 1, wPtr.baseAddress, outPtr.baseAddress, 4)
                        }
                    }
                },
                FASTCLUSTER_WRAPPER_INVALID_ARGUMENT)
        }
        let overflowWeights: [Int32] = [Int32.max, 1]
        XCTAssertEqual(
            dummyIn.withUnsafeBufferPointer { inPtr in
                overflowWeights.withUnsafeBufferPointer { wPtr in
                    dummyOut.withUnsafeMutableBufferPointer { outPtr in
                        fastcluster_compute_centroid_linkage_weighted(
                            inPtr.baseAddress, 2, 1, wPtr.baseAddress, outPtr.baseAddress, 4)
                    }
                }
            },
            FASTCLUSTER_WRAPPER_INDEX_OVERFLOW)

        // Parallel threshold boundary sizes at dim = 256 cross team (512) and fallback (1024).
        let dim = 256
        var centers: [[Double]] = []
        for c in 0..<4 {
            var v = [Double](repeating: 0, count: dim)
            v[c] = 1.0
            centers.append(v)
        }
        for n in [513, 514, 515, 1023, 1024, 1025, 1027] {
            let rows = jitteredRows(centers: centers, perCenter: (n + 3) / 4, jitter: 0.2).prefix(n)
            let flat = rows.flatMap { $0 }
            let outLen = (n - 1) * 4
            var a = [Double](repeating: 0, count: outLen)
            var b = [Double](repeating: 0, count: outLen)
            let stA = flat.withUnsafeBufferPointer { inPtr in
                a.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_centroid_linkage(inPtr.baseAddress, n, dim, outPtr.baseAddress, outLen)
                }
            }
            let stB = flat.withUnsafeBufferPointer { inPtr in
                b.withUnsafeMutableBufferPointer { outPtr in
                    fastcluster_compute_centroid_linkage(inPtr.baseAddress, n, dim, outPtr.baseAddress, outLen)
                }
            }
            XCTAssertEqual(stA, FASTCLUSTER_WRAPPER_SUCCESS, "n=\(n)")
            XCTAssertEqual(stB, FASTCLUSTER_WRAPPER_SUCCESS, "n=\(n)")
            XCTAssertTrue(a.withUnsafeBytes { ab in b.withUnsafeBytes { bb in ab.elementsEqual(bb) } }, "n=\(n)")
        }
    }

    func testFloatEmbeddingsMatchesDoubleEmbeddingsAndHandlesRaggedInput() {
        let dim = 256
        var e0 = [Double](repeating: 0, count: dim)
        e0[0] = 1
        var e1 = [Double](repeating: 0, count: dim)
        e1[1] = 1
        var e2 = [Double](repeating: 0, count: dim)
        e2[2] = 1
        let baseRows = jitteredRows(centers: [e0, e1, e2], perCenter: 200, jitter: 0.2)
        // Duplicate every row once (N = 1,200) to test Float bit-pattern deduplication & vDSP widening.
        let floatRows: [[Float]] = (baseRows + baseRows).map { $0.map(Float.init) }
        let doubleRows: [[Double]] = floatRows.map { $0.map(Double.init) }

        for collapse in [true, false] {
            let fromFloat = clustering.cluster(
                floatEmbeddings: floatRows, threshold: 0.65, collapseExactDuplicates: collapse)
            let fromDouble = clustering.cluster(
                embeddingFeatures: doubleRows, threshold: 0.65, collapseExactDuplicates: collapse)
            XCTAssertEqual(fromFloat, fromDouble, "collapse=\(collapse)")
        }

        // Edge cases and non-multiple-of-4 dimensions for Float path parity.
        XCTAssertEqual(clustering.cluster(floatEmbeddings: [], threshold: 0.5), [])
        XCTAssertEqual(clustering.cluster(floatEmbeddings: [[], []], threshold: 0.5), [0, 0])
        XCTAssertEqual(clustering.cluster(floatEmbeddings: [[1.0, 2.0]], threshold: 0.5), [0])
        XCTAssertEqual(
            clustering.cluster(floatEmbeddings: [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], threshold: 0.5), [0, 0, 0])
        XCTAssertEqual(clustering.cluster(floatEmbeddings: [[0.0, 1.0], [-0.0, 1.0]], threshold: 0.5), [0, 0])
        XCTAssertEqual(clustering.cluster(floatEmbeddings: [[Float.nan, 1.0], [0.0, 1.0]], threshold: 0.5), [0, 1])
        XCTAssertEqual(
            clustering.cluster(floatEmbeddings: [[Float.infinity, 0.0], [1.0, 0.0]], threshold: 2.0), [0, 1])
        XCTAssertEqual(
            clustering.cluster(floatEmbeddings: [[-Float.infinity, 0.0], [1.0, 0.0]], threshold: 2.0), [0, 1])

        for smallDim in [1, 3, 7] {
            var c0 = [Double](repeating: 0, count: smallDim)
            c0[0] = 1.0
            var c1 = [Double](repeating: 0, count: smallDim)
            c1[smallDim - 1] = smallDim == 1 ? -1.0 : 1.0
            let smallDouble = jitteredRows(centers: [c0, c1], perCenter: 6, jitter: 0.2)
            let smallFloat = smallDouble.map { $0.map(Float.init) }
            XCTAssertEqual(
                clustering.cluster(floatEmbeddings: smallFloat, threshold: 0.6),
                clustering.cluster(embeddingFeatures: smallFloat.map { $0.map(Double.init) }, threshold: 0.6),
                "smallDim=\(smallDim)")
        }

        // Large finite orthogonal Double vectors must rescale rather than overflowing norm to +inf -> [0, 0].
        let hugeOrthogonal = clustering.cluster(
            embeddingFeatures: [[1.0e200, 0.0], [0.0, 1.0e200]],
            threshold: 0.5,
            collapseExactDuplicates: false)
        XCTAssertEqual(hugeOrthogonal, [0, 1])
        XCTAssertEqual(
            clustering.cluster(embeddingFeatures: [[Double.nan, 1.0], [0.0, 1.0]], threshold: 0.5), [0, 1])
        XCTAssertEqual(
            clustering.cluster(embeddingFeatures: [[Double.infinity, 0.0], [1.0, 0.0]], threshold: 2.0), [0, 1])
        XCTAssertEqual(
            clustering.cluster(embeddingFeatures: [[-Double.infinity, 0.0], [1.0, 0.0]], threshold: 2.0), [0, 1])

        // Ragged inputs (including empty-first-row) and invalid weights must log and fall back cleanly.
        XCTAssertEqual(clustering.cluster(embeddingFeatures: [[], [1.0, 2.0]], threshold: 0.5), [0, 1])
        XCTAssertEqual(clustering.cluster(floatEmbeddings: [[], [Float(1.0), Float(2.0)]], threshold: 0.5), [0, 1])
        XCTAssertEqual(clustering.cluster(embeddingFeatures: [[1.0, 0.0], [0.0]], threshold: 0.5), [0, 1])
        XCTAssertEqual(clustering.cluster(floatEmbeddings: [[1.0, 0.0], [0.0]], threshold: 0.5), [0, 1])
        let weightedEmptyFirst = clustering.clusterWeightedPoints(
            points: [[], [1.0]], weights: [1, 1], threshold: 0.5, savepointThreshold: 0.5)
        XCTAssertEqual(weightedEmptyFirst.labels, [0, 1])
        let weightedRagged = clustering.clusterWeightedPoints(
            points: [[1.0, 0.0], [0.0]], weights: [1, 1], threshold: 0.5, savepointThreshold: 0.5)
        XCTAssertEqual(weightedRagged.labels, [0, 1])
        XCTAssertEqual(weightedRagged.savepointLabels, [0, 1])
        for badWeights in [[0, 1], [-1, 1], [Int32.max, 1]] as [[Int32]] {
            let res = clustering.clusterWeightedPoints(
                points: [[1.0, 0.0], [0.0, 1.0]], weights: badWeights, threshold: 0.5, savepointThreshold: 0.5)
            XCTAssertEqual(res.labels, [0, 1])
        }
    }

    func testClusterFromCondensedDistancesAndSafetyGuards() {
        // Two well-separated clusters: {0, 1} (d = 0.1) and {2, 3} (d = 0.2), inter-cluster >= 2.0.
        var condensed = [0.1, 2.0, 2.1, 2.0, 2.1, 0.2]
        let labels = clustering.clusterFromCondensedDistances(
            condensedDistances: &condensed, pointCount: 4, distanceThreshold: 0.5)
        XCTAssertEqual(labels, [0, 0, 1, 1])

        // NaN threshold disables merging.
        var nanThreshCondensed = [0.1, 2.0, 2.0]
        XCTAssertEqual(
            clustering.clusterFromCondensedDistances(
                condensedDistances: &nanThreshCondensed, pointCount: 3, distanceThreshold: .nan),
            [0, 1, 2])

        // Boundary point counts.
        var empty: [Double] = []
        XCTAssertEqual(
            clustering.clusterFromCondensedDistances(condensedDistances: &empty, pointCount: 0, distanceThreshold: 0.5),
            [])
        XCTAssertEqual(
            clustering.clusterFromCondensedDistances(
                condensedDistances: &empty, pointCount: -1, distanceThreshold: 0.5), [])
        XCTAssertEqual(
            clustering.clusterFromCondensedDistances(condensedDistances: &empty, pointCount: 1, distanceThreshold: 0.5),
            [0])

        // Length mismatch & NaN distance safety.
        var badLen = [1.0]
        XCTAssertEqual(
            clustering.clusterFromCondensedDistances(
                condensedDistances: &badLen, pointCount: 3, distanceThreshold: 0.5), [0, 1, 2])
        var nanDist = [Double.nan, 0.5, 0.5]
        XCTAssertEqual(
            clustering.clusterFromCondensedDistances(
                condensedDistances: &nanDist, pointCount: 3, distanceThreshold: 1.0), [0, 1, 2])

        // Overflow and oversized pointCount must return [] immediately without OOM.
        let quarterMaxPlusOne = Int(Int32.max / 4) + 1
        XCTAssertEqual(
            clustering.clusterFromCondensedDistances(
                condensedDistances: &badLen, pointCount: Int.max, distanceThreshold: 0.5), [])
        XCTAssertEqual(
            clustering.clusterFromCondensedDistances(
                condensedDistances: &badLen, pointCount: quarterMaxPlusOne, distanceThreshold: 0.5), [])
        XCTAssertEqual(
            clustering.clusterFromCondensedDistances(
                condensedDistances: &badLen, pointCount: 1_000_000, distanceThreshold: 0.5), [])
    }
}
