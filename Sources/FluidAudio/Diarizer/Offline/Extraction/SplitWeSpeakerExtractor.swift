import Accelerate
@preconcurrency import CoreML
import Darwin
import Foundation
import os

/// Read-only `seg_1` linear head weights (`[256, 5120]` row-major FP32) and bias (`[256]` FP32)
/// for the split WeSpeaker ResNet34-LM embedding backbone.
///
/// Backed by POSIX read-only `mmap(..., PROT_READ, MAP_PRIVATE, fd, 0)` so weights contribute
/// `0.00 MiB` of dirty `phys_footprint` and can be shared process-wide across concurrent
/// extraction instances. `isMemoryMapped` is `true` only when `mmap` actually succeeded for both
/// tensors, and `false` on any heap fallback or in-memory test initializer.
@available(macOS 14.0, iOS 17.0, *)
public final class SplitWeSpeakerWeights: Sendable {
    public static let embeddingDimension = 256
    public static let statsDimension = 5_120
    public static let weightElementCount = embeddingDimension * statsDimension
    public static let weightByteCount = weightElementCount * MemoryLayout<Float>.stride
    public static let biasElementCount = embeddingDimension
    public static let biasByteCount = biasElementCount * MemoryLayout<Float>.stride
    public static let weightFileName = "seg_1_weight.bin"
    public static let biasFileName = "seg_1_bias.bin"

    /// Owns a POSIX `mmap(..., PROT_READ, MAP_PRIVATE, ...)` mapping and releases it via `munmap`
    /// in `deinit`. Stores the raw address as `UInt` so `Sendable` holds without `@unchecked`.
    private final class MappedRegion: Sendable {
        private let addressValue: UInt
        let byteCount: Int

        init?(url: URL, expectedBytes: Int) {
            guard expectedBytes > 0 else { return nil }
            let fd = open(url.path, O_RDONLY)
            guard fd >= 0 else { return nil }
            defer { close(fd) }

            var fileStat = stat()
            guard fstat(fd, &fileStat) == 0 else { return nil }
            guard (fileStat.st_mode & S_IFMT) == S_IFREG else { return nil }
            guard Int64(fileStat.st_size) == Int64(expectedBytes) else { return nil }

            let mapped = mmap(nil, expectedBytes, PROT_READ, MAP_PRIVATE, fd, 0)
            guard mapped != MAP_FAILED, let mappedAddress = mapped else {
                return nil
            }
            guard Int(bitPattern: mappedAddress) % MemoryLayout<Float>.alignment == 0 else {
                munmap(mappedAddress, expectedBytes)
                return nil
            }

            self.addressValue = UInt(bitPattern: mappedAddress)
            self.byteCount = expectedBytes
        }

        deinit {
            if let ptr = UnsafeMutableRawPointer(bitPattern: addressValue) {
                munmap(ptr, byteCount)
            }
        }

        func withFloatPointer<R>(
            count: Int,
            _ body: (UnsafePointer<Float>) throws -> R
        ) rethrows -> R {
            guard let rawPtr = UnsafeRawPointer(bitPattern: addressValue) else {
                preconditionFailure("SplitWeSpeakerWeights mapped region has nil baseAddress")
            }
            let typedPtr = rawPtr.assumingMemoryBound(to: Float.self)
            return try body(typedPtr)
        }
    }

    private enum Storage: Sendable {
        case mapped(MappedRegion, count: Int)
        case aligned([Float])

        var isMapped: Bool {
            if case .mapped = self {
                return true
            }
            return false
        }

        func withFloatPointer<R>(_ body: (UnsafePointer<Float>) throws -> R) rethrows -> R {
            switch self {
            case .mapped(let region, let count):
                return try region.withFloatPointer(count: count, body)
            case .aligned(let values):
                return try values.withUnsafeBufferPointer { buffer in
                    guard let baseAddress = buffer.baseAddress else {
                        preconditionFailure("SplitWeSpeakerWeights aligned buffer has nil baseAddress")
                    }
                    return try body(baseAddress)
                }
            }
        }
    }

    private let weightStorage: Storage
    private let biasStorage: Storage

    /// Whether both weight and bias tensors are backed directly by read-only POSIX `mmap` regions
    /// without a heap copy fallback.
    public var isMemoryMapped: Bool {
        weightStorage.isMapped && biasStorage.isMapped
    }

    /// Loads `seg_1_weight.bin` and `seg_1_bias.bin` using POSIX read-only `mmap` (with heap
    /// fallback if `mmap` is unavailable on the underlying filesystem), validating exact byte
    /// counts, 4-byte alignment, and finiteness of every float element.
    public convenience init(weightURL: URL, biasURL: URL) throws {
        try self.init(weightURL: weightURL, biasURL: biasURL, allowMmap: true)
    }

    internal init(weightURL: URL, biasURL: URL, allowMmap: Bool) throws {
        self.weightStorage = try Self.makeStorage(
            from: weightURL,
            expectedCount: Self.weightElementCount,
            label: Self.weightFileName,
            allowMmap: allowMmap
        )
        self.biasStorage = try Self.makeStorage(
            from: biasURL,
            expectedCount: Self.biasElementCount,
            label: Self.biasFileName,
            allowMmap: allowMmap
        )
    }

    /// Convenience loader for a split WeSpeaker bundle directory containing
    /// `seg_1_weight.bin` and `seg_1_bias.bin`.
    public convenience init(directory: URL) throws {
        try self.init(
            weightURL: directory.appendingPathComponent(Self.weightFileName, isDirectory: false),
            biasURL: directory.appendingPathComponent(Self.biasFileName, isDirectory: false)
        )
    }

    /// Deterministic in-memory initializer for unit testing without disk files.
    public init(weights: [Float], bias: [Float]) throws {
        guard weights.count == Self.weightElementCount else {
            throw OfflineDiarizationError.processingFailed(
                "SplitWeSpeakerWeights expected \(Self.weightElementCount) weight floats, got \(weights.count)"
            )
        }
        guard bias.count == Self.biasElementCount else {
            throw OfflineDiarizationError.processingFailed(
                "SplitWeSpeakerWeights expected \(Self.biasElementCount) bias floats, got \(bias.count)"
            )
        }
        try Self.validateFinite(weights, label: Self.weightFileName)
        try Self.validateFinite(bias, label: Self.biasFileName)
        self.weightStorage = .aligned(weights)
        self.biasStorage = .aligned(bias)
    }

    /// Provides scoped read-only pointers `(weightPtr, biasPtr)` while keeping backing
    /// `mmap` / `[Float]` storage alive for the entire duration of `body`.
    public func withPointers<R>(
        _ body: (UnsafePointer<Float>, UnsafePointer<Float>) throws -> R
    ) rethrows -> R {
        try weightStorage.withFloatPointer { weightPtr in
            try biasStorage.withFloatPointer { biasPtr in
                try body(weightPtr, biasPtr)
            }
        }
    }

    private static func makeStorage(
        from url: URL,
        expectedCount: Int,
        label: String,
        allowMmap: Bool
    ) throws -> Storage {
        let expectedBytes = expectedCount * MemoryLayout<Float>.stride

        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else {
            let reason = String(cString: strerror(errno))
            throw OfflineDiarizationError.processingFailed(
                "Failed to load split WeSpeaker \(label) at \(url.path): \(reason)"
            )
        }
        var fileStat = stat()
        let statOK = fstat(fd, &fileStat) == 0
        let statError = statOK ? "" : String(cString: strerror(errno))
        close(fd)

        guard statOK else {
            throw OfflineDiarizationError.processingFailed(
                "Failed to stat split WeSpeaker \(label) at \(url.path): \(statError)"
            )
        }
        guard (fileStat.st_mode & S_IFMT) == S_IFREG else {
            throw OfflineDiarizationError.processingFailed(
                "Split WeSpeakerWeights \(label) at \(url.path) is not a regular file"
            )
        }
        guard Int64(fileStat.st_size) == Int64(expectedBytes) else {
            throw OfflineDiarizationError.processingFailed(
                "SplitWeSpeakerWeights \(label) size mismatch: expected \(expectedBytes) bytes, got \(fileStat.st_size)"
            )
        }

        if allowMmap, let region = MappedRegion(url: url, expectedBytes: expectedBytes) {
            try region.withFloatPointer(count: expectedCount) { typed in
                for index in 0..<expectedCount {
                    guard typed[index].isFinite else {
                        throw OfflineDiarizationError.processingFailed(
                            "SplitWeSpeakerWeights \(label) contains non-finite float at index \(index)"
                        )
                    }
                }
            }
            return .mapped(region, count: expectedCount)
        }

        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw OfflineDiarizationError.processingFailed(
                "Failed to load split WeSpeaker \(label) at \(url.path): \(error.localizedDescription)"
            )
        }
        guard data.count == expectedBytes else {
            throw OfflineDiarizationError.processingFailed(
                "SplitWeSpeakerWeights \(label) size mismatch: expected \(expectedBytes) bytes, got \(data.count)"
            )
        }

        var aligned = [Float](repeating: 0, count: expectedCount)
        let copiedBytes = aligned.withUnsafeMutableBytes { destination in
            data.copyBytes(to: destination)
        }
        guard copiedBytes == expectedBytes else {
            throw OfflineDiarizationError.processingFailed(
                "SplitWeSpeakerWeights \(label) aligned copy incomplete: copied \(copiedBytes) of \(expectedBytes) bytes"
            )
        }
        try validateFinite(aligned, label: label)
        return .aligned(aligned)
    }

    private static func validateFinite(_ values: [Float], label: String) throws {
        for index in values.indices {
            guard values[index].isFinite else {
                throw OfflineDiarizationError.processingFailed(
                    "SplitWeSpeakerWeights \(label) contains non-finite float at index \(index)"
                )
            }
        }
    }
}

/// Immutable, shareable bundle of the single-function `b1` WeSpeaker CNN backbone and
/// read-only `mmap`'d `seg_1` projection head weights.
///
/// Holds zero mutable scratch state so multiple `SplitWeSpeakerExtractor` instances can share
/// one loaded bundle concurrently.
@available(macOS 14.0, iOS 17.0, *)
public struct SplitWeSpeakerModels: Sendable {
    public let backboneB1: MLModel
    public let weights: SplitWeSpeakerWeights
    public let manifestDigest: String

    public init(
        backboneB1: MLModel,
        weights: SplitWeSpeakerWeights,
        manifestDigest: String
    ) {
        self.backboneB1 = backboneB1
        self.weights = weights
        self.manifestDigest = manifestDigest
    }
}

/// 64-byte-aligned contiguous float scratch buffer freed deterministically on `deinit`.
/// Stores the base address as `UInt` so `Sendable` holds without `@unchecked`.
private final class AlignedFloatBuffer: Sendable {
    private let addressValue: UInt
    let count: Int

    var pointer: UnsafeMutablePointer<Float> {
        guard let raw = UnsafeMutableRawPointer(bitPattern: addressValue) else {
            preconditionFailure("AlignedFloatBuffer has nil pointer")
        }
        return raw.assumingMemoryBound(to: Float.self)
    }

    init(count: Int, alignment: Int = 64) {
        precondition(count > 0, "AlignedFloatBuffer count must be positive")
        precondition(
            alignment >= MemoryLayout<Float>.alignment && (alignment & (alignment - 1)) == 0,
            "AlignedFloatBuffer alignment must be a power of two >= Float alignment"
        )
        var rawPtr: UnsafeMutableRawPointer?
        let byteCount = count * MemoryLayout<Float>.stride
        let status = posix_memalign(&rawPtr, alignment, byteCount)
        guard status == 0, let allocated = rawPtr else {
            preconditionFailure(
                "posix_memalign(alignment: \(alignment), bytes: \(byteCount)) failed with status \(status)"
            )
        }
        let typed = allocated.bindMemory(to: Float.self, capacity: count)
        typed.initialize(repeating: 0, count: count)
        self.addressValue = UInt(bitPattern: allocated)
        self.count = count
    }

    deinit {
        if let raw = UnsafeMutableRawPointer(bitPattern: addressValue) {
            let typed = raw.assumingMemoryBound(to: Float.self)
            typed.deinitialize(count: count)
            free(raw)
        }
    }
}

/// Sendable CPU host-pooling workspace bound to a single `packedH` slot so CPU pooling
/// for chunk `N` can overlap ANE `b1` backbone prediction into the opposite `packedH` slot for `N+1`.
@available(macOS 14.0, iOS 17.0, *)
internal struct SplitWeSpeakerHostPooler: Sendable {
    private let weights: SplitWeSpeakerWeights
    private let packedH: AlignedFloatBuffer
    private let diffSq: AlignedFloatBuffer
    private let w125: AlignedFloatBuffer
    private let stats: AlignedFloatBuffer
    private let emb: AlignedFloatBuffer

    fileprivate init(
        weights: SplitWeSpeakerWeights,
        packedH: AlignedFloatBuffer,
        diffSq: AlignedFloatBuffer,
        w125: AlignedFloatBuffer,
        stats: AlignedFloatBuffer,
        emb: AlignedFloatBuffer
    ) {
        self.weights = weights
        self.packedH = packedH
        self.diffSq = diffSq
        self.w125 = w125
        self.stats = stats
        self.emb = emb
    }

    internal static func makeDoubleBufferedPairForTesting(
        weights: SplitWeSpeakerWeights
    ) -> (SplitWeSpeakerHostPooler, SplitWeSpeakerHostPooler) {
        let diffSq = AlignedFloatBuffer(count: SplitWeSpeakerExtractor.featureElementCount)
        let w125 = AlignedFloatBuffer(count: SplitWeSpeakerExtractor.featureFrames)
        let stats = AlignedFloatBuffer(count: SplitWeSpeakerWeights.statsDimension)
        let emb = AlignedFloatBuffer(count: SplitWeSpeakerExtractor.embeddingDimension)
        let slot0 = SplitWeSpeakerHostPooler(
            weights: weights,
            packedH: AlignedFloatBuffer(count: SplitWeSpeakerExtractor.featureElementCount),
            diffSq: diffSq,
            w125: w125,
            stats: stats,
            emb: emb
        )
        let slot1 = SplitWeSpeakerHostPooler(
            weights: weights,
            packedH: AlignedFloatBuffer(count: SplitWeSpeakerExtractor.featureElementCount),
            diffSq: diffSq,
            w125: w125,
            stats: stats,
            emb: emb
        )
        return (slot0, slot1)
    }

    internal func packFeatures(
        from features: UnsafePointer<Float>,
        channelStride: Int,
        frameStride: Int
    ) {
        SplitWeSpeakerExtractor.packFeatures(
            from: features,
            channelStride: channelStride,
            frameStride: frameStride,
            into: packedH.pointer
        )
    }

    func pool(masks: [[Float]]) -> [[Float]] {
        var results: [[Float]] = []
        results.reserveCapacity(masks.count)
        for mask in masks {
            results.append(pool(mask: mask))
        }
        return results
    }

    func pool(mask: [Float]) -> [Float] {
        let normalized = SplitWeSpeakerExtractor.normalizeMaskTo589(mask)
        return normalized.withUnsafeBufferPointer { buffer in
            guard let maskBase = buffer.baseAddress else {
                return [Float](repeating: 0, count: SplitWeSpeakerExtractor.embeddingDimension)
            }
            return SplitWeSpeakerExtractor.poolPackedFeatures(
                packedH: packedH.pointer,
                mask589: maskBase,
                weights: weights,
                w125: w125.pointer,
                diffSq: diffSq.pointer,
                stats: stats.pointer,
                emb: emb.pointer
            )
        }
    }
}

/// Precomputed `align_corners=True` 2-tap linear interpolation table (`589 → 125`),
/// matching shipped `Embedding.mlmodelc`'s `const_0` MIL interpolation weights exactly.
private struct AlignCorners589To125Table: Sendable {
    static let shared = AlignCorners589To125Table()

    let lo: [Int]
    let hi: [Int]
    let wl: [Float]
    let wr: [Float]

    private init() {
        var lo = [Int](repeating: 0, count: 125)
        var hi = [Int](repeating: 0, count: 125)
        var wl = [Float](repeating: 0, count: 125)
        var wr = [Float](repeating: 0, count: 125)
        for t in 0..<125 {
            let pos = Double(t) * 588.0 / 124.0
            let left = Int(floor(pos))
            let right = min(left + 1, 588)
            let frac = pos - Double(left)
            lo[t] = left
            hi[t] = right
            wr[t] = Float(frac)
            wl[t] = Float(1.0 - frac)
        }
        self.lo = lo
        self.hi = hi
        self.wl = wl
        self.wr = wr
    }
}

/// Per-pass / serial-queue executor for the single-function `b1`-only WeSpeaker split backbone
/// (`[1, 1, 80, 998] → [1, 2560, 125]`) plus centered FP32 Accelerate TSTP pooling and `seg_1` head.
///
/// Reuses pass-local 64-byte-aligned scratch buffers (`~3.86 MB` transient total) and frees them
/// when the extractor is released.
@available(macOS 14.0, iOS 17.0, *)
public final class SplitWeSpeakerExtractor {
    public static let fbankInputName = "fbank_features"
    public static let featuresOutputName = "features"
    public static let expectedFbankShape = [1, 1, 80, 998]
    public static let expectedFeaturesShape = [1, 2_560, 125]
    public static let featureChannels = 2_560
    public static let featureFrames = 125
    public static let featureElementCount = featureChannels * featureFrames
    public static let maskFrameCount = 589
    public static let embeddingDimension = SplitWeSpeakerWeights.embeddingDimension

    /// Runtime kill switch (`MIMICSCRIBE_WESPEAKER_SPLIT=0` reverts to monolithic `Embedding.mlmodelc`).
    public static let isEnabled: Bool =
        ProcessInfo.processInfo.environment["MIMICSCRIBE_WESPEAKER_SPLIT"] != "0"

    private static let totalBackboneCallsLock = OSAllocatedUnfairLock<Int>(initialState: 0)

    /// Process-wide count of `runBackboneAndPack(_:)` invocations across all extractors.
    public static var totalBackboneCallCount: Int {
        totalBackboneCallsLock.withLock { $0 }
    }

    /// Resets the process-wide backbone call counter for deterministic unit testing.
    public static func resetTotalBackboneCallCountForTesting() {
        totalBackboneCallsLock.withLock { $0 = 0 }
    }

    public let models: SplitWeSpeakerModels
    public let outputBackingsPolicy: OutputBackingsPolicy
    public private(set) var backboneCallCount: Int = 0

    private let logger = AppLogger(category: "SplitWeSpeaker")
    private let outputBackingB1: MLMultiArray?
    private let packedHSlots: [AlignedFloatBuffer]
    private let diffSq: AlignedFloatBuffer
    private let w125: AlignedFloatBuffer
    private let stats: AlignedFloatBuffer
    private let emb: AlignedFloatBuffer

    private var packedH: AlignedFloatBuffer {
        packedHSlots[0]
    }

    internal var isDoubleBuffered: Bool {
        packedHSlots.count == 2
    }

    public convenience init(
        models: SplitWeSpeakerModels,
        outputBackingsPolicy: OutputBackingsPolicy = OutputBackingsPolicy()
    ) {
        self.init(
            models: models,
            outputBackingsPolicy: outputBackingsPolicy,
            doubleBuffered: false
        )
    }

    internal init(
        models: SplitWeSpeakerModels,
        outputBackingsPolicy: OutputBackingsPolicy = OutputBackingsPolicy(),
        doubleBuffered: Bool
    ) {
        self.models = models
        self.outputBackingsPolicy = outputBackingsPolicy
        self.outputBackingB1 = try? MLMultiArray(
            shape: Self.expectedFeaturesShape.map { NSNumber(value: $0) },
            dataType: .float32
        )
        if doubleBuffered {
            self.packedHSlots = [
                AlignedFloatBuffer(count: Self.featureElementCount),
                AlignedFloatBuffer(count: Self.featureElementCount),
            ]
        } else {
            self.packedHSlots = [AlignedFloatBuffer(count: Self.featureElementCount)]
        }
        self.diffSq = AlignedFloatBuffer(count: Self.featureElementCount)
        self.w125 = AlignedFloatBuffer(count: Self.featureFrames)
        self.stats = AlignedFloatBuffer(count: SplitWeSpeakerWeights.statsDimension)
        self.emb = AlignedFloatBuffer(count: Self.embeddingDimension)
    }

    /// Validates that a loaded `MLModel` exposes the expected single-function `b1` WeSpeaker
    /// input (`fbank_features [1, 1, 80, 998]`) and output (`features [1, 2560, 125]` Float32).
    public static func validateBackboneModel(_ model: MLModel) throws {
        let description = model.modelDescription
        guard
            let fbankInput = description.inputDescriptionsByName[fbankInputName],
            fbankInput.type == .multiArray,
            let inputConstraint = fbankInput.multiArrayConstraint
        else {
            throw OfflineDiarizationError.processingFailed(
                "Split WeSpeaker backbone missing `\(fbankInputName)` multiarray input"
            )
        }
        let inputShape = inputConstraint.shape.map(\.intValue)
        guard inputShape == expectedFbankShape else {
            throw OfflineDiarizationError.processingFailed(
                "Split WeSpeaker backbone input shape mismatch: expected \(expectedFbankShape), got \(inputShape)"
            )
        }

        guard
            let featuresOutput = description.outputDescriptionsByName[featuresOutputName],
            featuresOutput.type == .multiArray,
            let outputConstraint = featuresOutput.multiArrayConstraint
        else {
            throw OfflineDiarizationError.processingFailed(
                "Split WeSpeaker backbone missing `\(featuresOutputName)` multiarray output"
            )
        }
        guard outputConstraint.dataType == .float32 else {
            throw OfflineDiarizationError.processingFailed(
                "Split WeSpeaker backbone output dataType mismatch: expected float32, got \(outputConstraint.dataType.rawValue)"
            )
        }
        let outputShape = outputConstraint.shape.map(\.intValue)
        guard outputShape == expectedFeaturesShape else {
            throw OfflineDiarizationError.processingFailed(
                "Split WeSpeaker backbone output shape mismatch: expected \(expectedFeaturesShape), got \(outputShape)"
            )
        }
    }

    /// Runs the `b1` CNN backbone once for `fbank` (wrapped in `autoreleasepool` with 3-strike
    /// recoverable `outputBackings` fallback) and packs the returned `[1, 2560, 125]` Float32
    /// `MLMultiArray` once into the 64-byte-aligned contiguous `packedH` scratch buffer.
    public func runBackboneAndPack(_ fbank: MLMultiArray) throws {
        try autoreleasepool {
            let returnedFeatures = try runBackbonePrediction(fbank)
            try Self.packFeatures(from: returnedFeatures, into: packedH.pointer)
        }
        backboneCallCount += 1
        Self.totalBackboneCallsLock.withLock { $0 += 1 }
    }

    /// Double-buffered internal variant packing `b1` output into `slot` (`0` or `1`) so CPU
    /// host pooling on the opposite slot can overlap ANE execution.
    internal func runBackboneAndPack(_ fbank: MLMultiArray, slot: Int) throws {
        precondition(
            slot >= 0 && slot < packedHSlots.count,
            "SplitWeSpeakerExtractor slot \(slot) out of bounds (count=\(packedHSlots.count))"
        )
        try autoreleasepool {
            let returnedFeatures = try runBackbonePrediction(fbank)
            try Self.packFeatures(from: returnedFeatures, into: packedHSlots[slot].pointer)
        }
        backboneCallCount += 1
        Self.totalBackboneCallsLock.withLock { $0 += 1 }
    }

    /// Returns a `Sendable` CPU host pooler bound to `slot` (`0` or `1`).
    /// Caller must ensure only one host pooler uses `(diffSq, w125, stats, emb)` at a time.
    internal func hostPooler(slot: Int) -> SplitWeSpeakerHostPooler {
        precondition(
            slot >= 0 && slot < packedHSlots.count,
            "SplitWeSpeakerExtractor slot \(slot) out of bounds (count=\(packedHSlots.count))"
        )
        return SplitWeSpeakerHostPooler(
            weights: models.weights,
            packedH: packedHSlots[slot],
            diffSq: diffSq,
            w125: w125,
            stats: stats,
            emb: emb
        )
    }

    /// Deterministic test hook packing host feature tensors directly into `slot` without CoreML.
    internal func packFeaturesForTesting(
        features: UnsafePointer<Float>,
        channelStride: Int,
        frameStride: Int,
        slot: Int = 0
    ) {
        precondition(
            slot >= 0 && slot < packedHSlots.count,
            "SplitWeSpeakerExtractor slot \(slot) out of bounds (count=\(packedHSlots.count))"
        )
        Self.packFeatures(
            from: features,
            channelStride: channelStride,
            frameStride: frameStride,
            into: packedHSlots[slot].pointer
        )
    }

    /// Pools the currently packed chunk features using a 589-frame soft speaker mask and returns
    /// the L2-normalized (`1e-4` floor) 256-dim embedding.
    ///
    /// Non-finite vectors are passed through unmodified so downstream filters
    /// (`selectTrainingEmbeddings` / `sanitizeNormalizedEmbedding`) handle them consistently with
    /// monolithic `Embedding.mlmodelc`.
    public func poolPacked(mask589: UnsafeBufferPointer<Float>) -> [Float] {
        if mask589.count == Self.maskFrameCount, let maskBase = mask589.baseAddress {
            return Self.poolPackedFeatures(
                packedH: packedH.pointer,
                mask589: maskBase,
                weights: models.weights,
                w125: w125.pointer,
                diffSq: diffSq.pointer,
                stats: stats.pointer,
                emb: emb.pointer
            )
        }
        let resampled = Self.normalizeMaskTo589(Array(mask589))
        return resampled.withUnsafeBufferPointer { buffer in
            guard let maskBase = buffer.baseAddress else {
                return [Float](repeating: 0, count: Self.embeddingDimension)
            }
            return Self.poolPackedFeatures(
                packedH: packedH.pointer,
                mask589: maskBase,
                weights: models.weights,
                w125: w125.pointer,
                diffSq: diffSq.pointer,
                stats: stats.pointer,
                emb: emb.pointer
            )
        }
    }

    /// Pools the currently packed chunk features using `mask` (resampling via
    /// `WeightInterpolation.resample` first if `mask.count != 589`).
    public func poolPacked(mask: [Float]) -> [Float] {
        if mask.count == Self.maskFrameCount {
            return mask.withUnsafeBufferPointer { poolPacked(mask589: $0) }
        }
        let resampled = Self.normalizeMaskTo589(mask)
        return resampled.withUnsafeBufferPointer { poolPacked(mask589: $0) }
    }

    /// Runs the `b1` backbone once for `fbank` and pools every mask in `masks`.
    /// Returns `[]` without invoking CoreML when `masks` is empty.
    public func extractMasks(fbank: MLMultiArray, masks: [[Float]]) throws -> [[Float]] {
        guard !masks.isEmpty else { return [] }
        try runBackboneAndPack(fbank)
        var embeddings: [[Float]] = []
        embeddings.reserveCapacity(masks.count)
        for mask in masks {
            embeddings.append(poolPacked(mask: mask))
        }
        return embeddings
    }

    /// Runs paired single-mask `(fbank, mask)` windows sequentially through the `b1` backbone and
    /// host pooler (used by `OrphanReabsorption.runEmbeddingBatch` / masked & own-audio paths).
    public func extractSingleMaskBatch(
        fbanks: [MLMultiArray],
        masks: [MLMultiArray]
    ) throws -> [[Float]] {
        guard fbanks.count == masks.count else {
            throw OfflineDiarizationError.processingFailed(
                "SplitWeSpeakerExtractor batch size mismatch: \(fbanks.count) fbanks vs \(masks.count) masks"
            )
        }
        guard !fbanks.isEmpty else { return [] }

        var embeddings: [[Float]] = []
        embeddings.reserveCapacity(fbanks.count)
        for (fbank, maskArray) in zip(fbanks, masks) {
            let maskValues = try Self.extractMaskValues(from: maskArray)
            try runBackboneAndPack(fbank)
            embeddings.append(poolPacked(mask: maskValues))
        }
        return embeddings
    }

    /// Executes 1× zero-filled `[1, 1, 80, 998]` warmup prediction on `backboneB1` without
    /// incrementing `backboneCallCount` or `totalBackboneCallCount`.
    public func runWarmup() throws {
        try autoreleasepool {
            let zeroFbank = try MLMultiArray(
                shape: Self.expectedFbankShape.map { NSNumber(value: $0) },
                dataType: .float32
            )
            let pointer = zeroFbank.dataPointer.assumingMemoryBound(to: Float.self)
            vDSP_vclr(pointer, 1, vDSP_Length(zeroFbank.count))
            _ = try runBackbonePrediction(zeroFbank)
        }
    }

    /// Pure deterministic test hook exercising the exact single-copy strided packing and centered
    /// FP32 Accelerate host pooling pipeline without requiring a compiled `MLModel`.
    public static func poolFeaturesForTesting(
        weights: SplitWeSpeakerWeights,
        features: UnsafePointer<Float>,
        channelStride: Int,
        frameStride: Int,
        mask589: [Float]
    ) -> [Float] {
        let packedH = AlignedFloatBuffer(count: featureElementCount)
        let diffSq = AlignedFloatBuffer(count: featureElementCount)
        let w125 = AlignedFloatBuffer(count: featureFrames)
        let stats = AlignedFloatBuffer(count: SplitWeSpeakerWeights.statsDimension)
        let emb = AlignedFloatBuffer(count: embeddingDimension)

        packFeatures(
            from: features,
            channelStride: channelStride,
            frameStride: frameStride,
            into: packedH.pointer
        )

        let normalizedMask = normalizeMaskTo589(mask589)
        return normalizedMask.withUnsafeBufferPointer { buffer in
            guard let maskBase = buffer.baseAddress else {
                return [Float](repeating: 0, count: embeddingDimension)
            }
            return poolPackedFeatures(
                packedH: packedH.pointer,
                mask589: maskBase,
                weights: weights,
                w125: w125.pointer,
                diffSq: diffSq.pointer,
                stats: stats.pointer,
                emb: emb.pointer
            )
        }
    }

    // MARK: - Internal Helpers

    /// Lazy-once-per-chunk evaluation helper verifying skip-hit gating: invokes `runBackbone`
    /// at most once per chunk and ONLY when at least one speaker misses the cache.
    internal static func evaluateChunkWithLazyBackbone<Mask>(
        masks: [Mask],
        cachedEmbedding: (Int, Mask) -> [Float]?,
        runBackbone: () throws -> Void,
        poolMask: (Mask) -> [Float],
        onComputed: (Int, Mask, [Float]) -> Void
    ) throws -> [[Float]] {
        var chunkBackbonePacked = false
        var results: [[Float]] = []
        results.reserveCapacity(masks.count)

        for (speakerIndex, mask) in masks.enumerated() {
            if let cached = cachedEmbedding(speakerIndex, mask) {
                results.append(cached)
                continue
            }
            if !chunkBackbonePacked {
                try runBackbone()
                chunkBackbonePacked = true
            }
            let embedding = poolMask(mask)
            onComputed(speakerIndex, mask, embedding)
            results.append(embedding)
        }
        return results
    }

    // MARK: - Private CoreML Prediction & Feature Packing

    private func runBackbonePrediction(_ fbank: MLMultiArray) throws -> MLMultiArray {
        let provider = ZeroCopyDiarizerFeatureProvider(
            features: [
                Self.fbankInputName: MLFeatureValue(multiArray: fbank)
            ]
        )
        let runUnbacked: () throws -> MLMultiArray = {
            let options = MLPredictionOptions()
            let output = try self.models.backboneB1.prediction(from: provider, options: options)
            guard let features = output.featureValue(for: Self.featuresOutputName)?.multiArrayValue else {
                throw OfflineDiarizationError.processingFailed(
                    "Split WeSpeaker backbone missing `\(Self.featuresOutputName)` output"
                )
            }
            return features
        }

        if let backing = outputBackingB1 {
            return try outputBackingsPolicy.attempt(
                backed: {
                    let options = MLPredictionOptions()
                    options.outputBackings = [Self.featuresOutputName: backing]
                    let output = try self.models.backboneB1.prediction(from: provider, options: options)
                    guard let features = output.featureValue(for: Self.featuresOutputName)?.multiArrayValue else {
                        throw OfflineDiarizationError.processingFailed(
                            "Split WeSpeaker backbone missing `\(Self.featuresOutputName)` output"
                        )
                    }
                    return features
                },
                unbacked: runUnbacked,
                onBackingFallback: { errorDescription, failures, disabled in
                    if disabled {
                        self.logger.warning(
                            "Split WeSpeaker outputBackings permanently disabled after \(failures) consecutive failures; retried without outputBackings: \(errorDescription)"
                        )
                    } else {
                        self.logger.debug(
                            "Split WeSpeaker outputBackings failure \(failures)/\(OutputBackingsPolicy.maxConsecutiveBackingFailures); retried without outputBackings: \(errorDescription)"
                        )
                    }
                }
            )
        }
        return try runUnbacked()
    }

    private static func packFeatures(
        from array: MLMultiArray,
        into destination: UnsafeMutablePointer<Float>
    ) throws {
        guard array.dataType == .float32 else {
            throw OfflineDiarizationError.processingFailed(
                "Split WeSpeaker features dataType mismatch: expected float32, got \(array.dataType.rawValue)"
            )
        }
        let shape = array.shape.map(\.intValue)
        guard shape == expectedFeaturesShape else {
            throw OfflineDiarizationError.processingFailed(
                "Split WeSpeaker features shape mismatch: expected \(expectedFeaturesShape), got \(shape)"
            )
        }
        guard array.strides.count == 3 else {
            throw OfflineDiarizationError.processingFailed(
                "Split WeSpeaker features strides rank mismatch: expected 3, got \(array.strides.count)"
            )
        }
        let channelStride = array.strides[1].intValue
        let frameStride = array.strides[2].intValue
        guard channelStride > 0, frameStride > 0 else {
            throw OfflineDiarizationError.processingFailed(
                "Split WeSpeaker features non-positive strides: channelStride=\(channelStride), frameStride=\(frameStride)"
            )
        }

        let source = array.dataPointer.assumingMemoryBound(to: Float.self)
        packFeatures(
            from: source,
            channelStride: channelStride,
            frameStride: frameStride,
            into: destination
        )
    }

    fileprivate static func packFeatures(
        from source: UnsafePointer<Float>,
        channelStride: Int,
        frameStride: Int,
        into destination: UnsafeMutablePointer<Float>
    ) {
        if channelStride == featureFrames && frameStride == 1 {
            memcpy(destination, source, featureElementCount * MemoryLayout<Float>.stride)
            return
        }

        if channelStride > featureFrames && frameStride == 1 {
            let rowBytes = featureFrames * MemoryLayout<Float>.stride
            for channel in 0..<featureChannels {
                memcpy(
                    destination.advanced(by: channel * featureFrames),
                    source.advanced(by: channel * channelStride),
                    rowBytes
                )
            }
            return
        }

        for channel in 0..<featureChannels {
            let srcRow = source.advanced(by: channel * channelStride)
            let dstRow = destination.advanced(by: channel * featureFrames)
            for frame in 0..<featureFrames {
                dstRow[frame] = srcRow[frame * frameStride]
            }
        }
    }

    fileprivate static func normalizeMaskTo589(_ mask: [Float]) -> [Float] {
        if mask.count == maskFrameCount {
            return mask
        }
        guard !mask.isEmpty else {
            return [Float](repeating: 0, count: maskFrameCount)
        }
        let resampled = WeightInterpolation.resample(mask, to: maskFrameCount)
        if resampled.count == maskFrameCount {
            return resampled
        }
        return [Float](repeating: 0, count: maskFrameCount)
    }

    private static func extractMaskValues(from maskArray: MLMultiArray) throws -> [Float] {
        guard maskArray.dataType == .float32 else {
            throw OfflineDiarizationError.processingFailed(
                "SplitWeSpeakerExtractor mask dataType mismatch: expected float32, got \(maskArray.dataType.rawValue)"
            )
        }
        let count = maskArray.count
        guard count > 0 else {
            return []
        }

        let source = maskArray.dataPointer.assumingMemoryBound(to: Float.self)
        let lastStride = maskArray.strides.last?.intValue ?? 1
        let leadingDimsAreSingleton = maskArray.shape.dropLast().allSatisfy { $0.intValue == 1 }

        if leadingDimsAreSingleton && lastStride == 1 {
            return Array(UnsafeBufferPointer(start: source, count: count))
        }

        if leadingDimsAreSingleton && lastStride > 0 {
            var values = [Float](repeating: 0, count: count)
            for index in 0..<count {
                values[index] = source[index * lastStride]
            }
            return values
        }

        var values = [Float](repeating: 0, count: count)
        for index in 0..<count {
            values[index] = maskArray[index].floatValue
        }
        return values
    }

    // MARK: - Centered FP32 Accelerate TSTP + seg_1 + L2 Norm

    fileprivate static func poolPackedFeatures(
        packedH: UnsafePointer<Float>,
        mask589: UnsafePointer<Float>,
        weights: SplitWeSpeakerWeights,
        w125: UnsafeMutablePointer<Float>,
        diffSq: UnsafeMutablePointer<Float>,
        stats: UnsafeMutablePointer<Float>,
        emb: UnsafeMutablePointer<Float>
    ) -> [Float] {
        let table = AlignCorners589To125Table.shared

        // 1. 2-tap align_corners=True linear interpolation: 589 -> 125
        for t in 0..<featureFrames {
            w125[t] = mask589[table.lo[t]] * table.wl[t] + mask589[table.hi[t]] * table.wr[t]
        }

        // 2. Bessel-corrected weight denominators
        var v1Raw: Float = 0
        var v2: Float = 0
        vDSP_sve(w125, 1, &v1Raw, vDSP_Length(featureFrames))
        vDSP_svesq(w125, 1, &v2, vDSP_Length(featureFrames))
        let v1: Float = v1Raw + 1e-4
        let denom: Float = (v1 - v2 / v1) + 1e-4

        // 3. Weighted mean into stats[0..<2560]
        cblas_sgemv(
            CblasRowMajor,
            CblasNoTrans,
            Int32(featureChannels),
            Int32(featureFrames),
            1.0 / v1,
            packedH,
            Int32(featureFrames),
            w125,
            1,
            0.0,
            stats,
            1
        )

        // 4. Centered weighted standard deviation into stats[2560..<5120]
        let framesLength = vDSP_Length(featureFrames)
        for channel in 0..<featureChannels {
            var negMean = -stats[channel]
            let offset = channel * featureFrames
            vDSP_vsadd(
                packedH.advanced(by: offset),
                1,
                &negMean,
                diffSq.advanced(by: offset),
                1,
                framesLength
            )
        }
        vDSP_vsq(diffSq, 1, diffSq, 1, vDSP_Length(featureElementCount))

        let stdPtr = stats.advanced(by: featureChannels)
        cblas_sgemv(
            CblasRowMajor,
            CblasNoTrans,
            Int32(featureChannels),
            Int32(featureFrames),
            1.0 / denom,
            diffSq,
            Int32(featureFrames),
            w125,
            1,
            0.0,
            stdPtr,
            1
        )

        var epsVar: Float = 1e-6
        vDSP_vthr(stdPtr, 1, &epsVar, stdPtr, 1, vDSP_Length(featureChannels))
        var nChannels = Int32(featureChannels)
        vvsqrtf(stdPtr, stdPtr, &nChannels)

        // 5. seg_1 linear projection: emb = bias + W * stats
        weights.withPointers { weightPtr, biasPtr in
            memcpy(emb, biasPtr, SplitWeSpeakerWeights.biasByteCount)
            cblas_sgemv(
                CblasRowMajor,
                CblasNoTrans,
                Int32(SplitWeSpeakerWeights.embeddingDimension),
                Int32(SplitWeSpeakerWeights.statsDimension),
                1.0,
                weightPtr,
                Int32(SplitWeSpeakerWeights.statsDimension),
                stats,
                1,
                1.0,
                emb,
                1
            )
        }

        // 6. L2 normalization with 1e-4 floor.
        // - Normal finite vectors use fast vDSP_svesq + vDSP_vsmul.
        // - If `sumSq` overflows Float to +Inf on an all-finite large vector, normalize in Double
        //   (64-bit exponent prevents overflow for any finite Float vector) so we NEVER emit an
        //   un-normalized finite vector.
        // - Non-finite vectors (containing NaN or Inf) pass through unmodified so downstream
        //   filters (`selectTrainingEmbeddings`) drop the corrupted row.
        var sumSq: Float = 0
        vDSP_svesq(emb, 1, &sumSq, vDSP_Length(embeddingDimension))
        if sumSq.isFinite {
            var invNorm: Float = 1.0 / max(sqrtf(max(0, sumSq)), 1e-4)
            vDSP_vsmul(emb, 1, &invNorm, emb, 1, vDSP_Length(embeddingDimension))
        } else if (0..<embeddingDimension).allSatisfy({ emb[$0].isFinite }) {
            var sumSqDouble: Double = 0
            for index in 0..<embeddingDimension {
                let value = Double(emb[index])
                sumSqDouble += value * value
            }
            let normDouble = max(sqrt(sumSqDouble), 1e-4)
            if normDouble.isFinite && normDouble > 0 {
                for index in 0..<embeddingDimension {
                    emb[index] = Float(Double(emb[index]) / normDouble)
                }
            } else {
                vDSP_vclr(emb, 1, vDSP_Length(embeddingDimension))
            }
        }

        return Array(UnsafeBufferPointer(start: emb, count: embeddingDimension))
    }
}
