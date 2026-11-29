@preconcurrency import AVFoundation
import Accelerate
import CoreMedia
import Foundation
import OSLog
import os

/// Converts audio buffers to the format required by ASR (16kHz, mono, Float32).
///
/// Implementation notes:
/// - Uses `AVAudioConverter` for all sample-rate, sample-format, and channel-count conversions.
/// - Avoids any manual resampling; only raw sample extraction occurs after conversion.
/// - Pools `AVAudioConverter` instances by format pair (reset on check-in) so serial callers
///   reuse converters while concurrent callers never share mutable converter state.
final public class AudioConverter: Sendable {
    private struct ChannelDescriptionSignature: Hashable, Sendable {
        let label: AudioChannelLabel
        let flagsRawValue: UInt32
        let coord0: UInt32
        let coord1: UInt32
        let coord2: UInt32
    }

    private struct ChannelLayoutDescriptor: Hashable, Sendable {
        let layoutTag: AudioChannelLayoutTag
        let channelBitmap: UInt32
        let descriptions: [ChannelDescriptionSignature]

        init(_ channelLayout: AVAudioChannelLayout) {
            let layoutPtr = channelLayout.layout
            let layout = layoutPtr.pointee
            self.layoutTag = layout.mChannelLayoutTag
            self.channelBitmap = layout.mChannelBitmap.rawValue
            let count = Int(layout.mNumberChannelDescriptions)
            if layout.mChannelLayoutTag == kAudioChannelLayoutTag_UseChannelDescriptions, count > 0 {
                let descOffset = MemoryLayout<AudioChannelLayout>.offset(of: \.mChannelDescriptions) ?? 12
                let descPtr = UnsafeRawPointer(layoutPtr)
                    .advanced(by: descOffset)
                    .assumingMemoryBound(to: AudioChannelDescription.self)
                var items: [ChannelDescriptionSignature] = []
                items.reserveCapacity(count)
                for index in 0..<count {
                    let desc = descPtr[index]
                    items.append(
                        ChannelDescriptionSignature(
                            label: desc.mChannelLabel,
                            flagsRawValue: desc.mChannelFlags.rawValue,
                            coord0: desc.mCoordinates.0.bitPattern,
                            coord1: desc.mCoordinates.1.bitPattern,
                            coord2: desc.mCoordinates.2.bitPattern
                        )
                    )
                }
                self.descriptions = items
            } else {
                self.descriptions = []
            }
        }
    }

    internal struct FormatDescriptor: Hashable, Sendable {
        let sampleRate: Double
        let channelCount: AVAudioChannelCount
        let commonFormatRawValue: UInt
        let isInterleaved: Bool
        private let channelLayout: ChannelLayoutDescriptor?

        init(_ format: AVAudioFormat) {
            self.sampleRate = format.sampleRate
            self.channelCount = format.channelCount
            self.commonFormatRawValue = format.commonFormat.rawValue
            self.isInterleaved = format.isInterleaved
            if format.channelCount > 2, let layout = format.channelLayout {
                self.channelLayout = ChannelLayoutDescriptor(layout)
            } else {
                self.channelLayout = nil
            }
        }
    }

    internal struct ConverterKey: Hashable, Sendable {
        let input: FormatDescriptor
        let output: FormatDescriptor
    }

    /// Two formats match for converter pooling when sample rate, channel count,
    /// sample format, interleaving, and — for multichannel (`> 2` channels) —
    /// `channelLayout` are equal.
    internal static func formatsMatchForPooling(_ lhs: AVAudioFormat, _ rhs: AVAudioFormat) -> Bool {
        lhs.sampleRate == rhs.sampleRate
            && lhs.channelCount == rhs.channelCount
            && lhs.commonFormat == rhs.commonFormat
            && lhs.isInterleaved == rhs.isInterleaved
            && (lhs.channelCount <= 2 || lhs.channelLayout == rhs.channelLayout)
    }

    internal final class ConverterPool: @unchecked Sendable {
        private let lock = NSLock()
        private var pool: [ConverterKey: [AVAudioConverter]] = [:]
        private let maxPerKey = 8
        private let maxKeys = 16

        func checkout(
            from inputFormat: AVAudioFormat,
            to outputFormat: AVAudioFormat,
            configure: (AVAudioConverter) -> Void
        ) throws -> AVAudioConverter {
            let canPool =
                inputFormat.commonFormat != .otherFormat
                && outputFormat.commonFormat != .otherFormat
            if canPool {
                let key = ConverterKey(
                    input: FormatDescriptor(inputFormat),
                    output: FormatDescriptor(outputFormat)
                )
                lock.lock()
                var cached: AVAudioConverter?
                if var list = pool[key] {
                    if let matchIndex = list.lastIndex(where: { candidate in
                        AudioConverter.formatsMatchForPooling(candidate.inputFormat, inputFormat)
                            && AudioConverter.formatsMatchForPooling(candidate.outputFormat, outputFormat)
                    }) {
                        cached = list.remove(at: matchIndex)
                    }
                    if list.isEmpty {
                        pool.removeValue(forKey: key)
                    } else {
                        pool[key] = list
                    }
                }
                lock.unlock()
                if let converter = cached {
                    return converter
                }
            }

            guard let converter = AVAudioConverter(from: inputFormat, to: outputFormat) else {
                throw AudioConverterError.failedToCreateConverter
            }
            configure(converter)
            return converter
        }

        func returnConverter(
            _ converter: AVAudioConverter,
            from inputFormat: AVAudioFormat,
            to outputFormat: AVAudioFormat
        ) {
            guard
                inputFormat.commonFormat != .otherFormat,
                outputFormat.commonFormat != .otherFormat
            else {
                return
            }
            converter.reset()
            let key = ConverterKey(
                input: FormatDescriptor(inputFormat),
                output: FormatDescriptor(outputFormat)
            )
            lock.lock()
            defer { lock.unlock() }
            if pool[key] == nil, pool.count >= maxKeys, let evictKey = pool.keys.first {
                pool.removeValue(forKey: evictKey)
            }
            if (pool[key]?.count ?? 0) < maxPerKey {
                pool[key, default: []].append(converter)
            }
        }
    }

    private struct FileReadState: Sendable {
        var reachedEOF = false
        var readAnything = false
        var readError: Error?
    }

    private let logger = AppLogger(category: "AudioConverter")
    private let targetFormat: AVAudioFormat
    private let debug: Bool
    private let converterPool = ConverterPool()

    /// Public initializer so external modules (e.g. CLI) can construct the converter
    /// - Parameters:
    ///   - targetFormat: Target audio format
    ///   - debug: Whether to log debug messages
    public init(targetFormat: AVAudioFormat? = nil, debug: Bool = false) {
        self.debug = debug
        if let format = targetFormat {
            self.targetFormat = format
        } else {
            /// Most audio models expect this format.
            /// Target format for ASR, Speaker diarization model: 16kHz, mono
            self.targetFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: 16000,
                channels: 1,
                interleaved: false
            )!
        }
    }

    /// Public initializer so external modules (e.g. CLI) can construct the converter
    /// - Parameters:
    ///   - sampleRate: Target audio sample rate
    ///   - debug: Whether to log debug messages
    public init(sampleRate: Double, debug: Bool = false) {
        self.debug = debug
        self.targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: 1,
            interleaved: false
        )!
    }

    // MARK: - Public Resampling Methods

    /// Resample a float array from one sample rate to the target sample rate.
    /// - Parameters:
    ///   - samples: Input audio samples (mono Float32)
    ///   - inputRate: Input sample rate (e.g., 48000)
    /// - Returns: Float array resampled to target sample rate
    public func resample(_ samples: [Float], from inputRate: Double) throws -> [Float] {
        guard !samples.isEmpty else { return [] }

        let outputRate = targetFormat.sampleRate

        // If already at target rate, return as-is
        if inputRate == outputRate {
            return samples
        }

        return try resampleWithAVAudio(samples, from: inputRate, to: outputRate)
    }

    /// Convert a standalone buffer to the target format.
    /// - Parameters:
    ///   - buffer: Input audio buffer (any format)
    /// - Returns: Float array at target sample rate (default 16kHz) mono
    public func resampleBuffer(_ buffer: AVAudioPCMBuffer) throws -> [Float] {
        let inputFormat = buffer.format

        // Fast path: if already in target format, just extract samples
        if isTargetFormat(inputFormat) {
            return extractFloatArray(from: buffer)
        }
        return try convertBuffer(buffer, to: targetFormat)
    }

    /// Convert an audio file to target sample rate (default 16kHz) mono Float32 samples.
    /// - Parameters:
    ///   - url: URL of the audio file to read
    /// - Returns: Float array at target sample rate mono
    public func resampleAudioFile(_ url: URL) throws -> [Float] {
        let audioFile = try AVAudioFile(forReading: url)
        let format = audioFile.processingFormat
        guard audioFile.length > 0 else { return [] }

        let chunkSize = max(4096, Int(format.sampleRate))

        if format.sampleRate == targetFormat.sampleRate {
            return try readAudioFileSameSampleRate(audioFile, format: format, chunkSize: chunkSize)
        }

        return try streamResampleAudioFile(audioFile, format: format, chunkSize: chunkSize)
    }

    /// Convert an audio file path to target sample rate mono Float32 samples.
    /// - Parameters:
    ///   - path: File path of the audio file to read
    /// - Returns: Float array at target sample rate mono
    public func resampleAudioFile(path: String) throws -> [Float] {
        let url = URL(fileURLWithPath: path)
        return try resampleAudioFile(url)
    }

    // MARK: - Private Helpers

    /// Fast path for `resampleAudioFile` when the file already matches `targetFormat.sampleRate`.
    /// Reuses a single read buffer (and, when multi-channel or non-Float32, a single mono converter
    /// and mono output buffer) across all chunks.
    private func readAudioFileSameSampleRate(
        _ audioFile: AVAudioFile,
        format: AVAudioFormat,
        chunkSize: Int
    ) throws -> [Float] {
        let inputChunkFrames = AVAudioFrameCount(min(Int64(chunkSize), audioFile.length))
        guard let readBuffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: inputChunkFrames) else {
            throw AudioConverterError.failedToCreateBuffer
        }

        var monoSamples: [Float] = []
        monoSamples.reserveCapacity(Int(audioFile.length))

        let isMonoFloat32 =
            format.channelCount == 1
            && format.commonFormat == .pcmFormatFloat32
            && !format.isInterleaved

        if isMonoFloat32 {
            while audioFile.framePosition < audioFile.length {
                let remaining = audioFile.length - audioFile.framePosition
                let framesToRead = AVAudioFrameCount(min(Int64(inputChunkFrames), remaining))
                readBuffer.frameLength = 0
                do {
                    try audioFile.read(into: readBuffer, frameCount: framesToRead)
                } catch {
                    // AVAudioFile.length is an ESTIMATE for packetized formats
                    // (MP3/AAC): encoder delay/padding accounting can overshoot the
                    // decodable stream by a few hundred frames, and reading the
                    // phantom tail throws a contract-breaking nilError
                    // (Foundation._GenericObjCError 0) instead of returning an
                    // empty buffer. Everything decodable is already in hand —
                    // treat a failed read after real audio as EOF rather than
                    // failing the whole file. A throw on the FIRST read is a
                    // genuinely unreadable file and still propagates.
                    if monoSamples.isEmpty {
                        throw error
                    }
                    break
                }
                if readBuffer.frameLength == 0 {
                    break
                }
                appendFloatSamples(from: readBuffer, to: &monoSamples)
            }
            return monoSamples
        }

        guard
            let monoFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: format.sampleRate,
                channels: 1,
                interleaved: false
            )
        else {
            throw AudioConverterError.failedToCreateSourceFormat
        }

        guard let monoOutputBuffer = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: inputChunkFrames) else {
            throw AudioConverterError.failedToCreateBuffer
        }

        let monoConverter: AVAudioConverter?
        var shouldReturnConverter = false
        if format.channelCount <= 2 {
            monoConverter = try converterPool.checkout(
                from: format,
                to: monoFormat,
                configure: configure(converter:)
            )
            shouldReturnConverter = true
        } else {
            // Match `streamResampleAudioFile` and `convertBuffer`: route >2ch directly to `mixChannelsToMono`.
            monoConverter = nil
        }
        defer {
            if shouldReturnConverter, let converter = monoConverter {
                converterPool.returnConverter(converter, from: format, to: monoFormat)
            }
        }

        var hasConvertedChunk = false
        while audioFile.framePosition < audioFile.length {
            let remaining = audioFile.length - audioFile.framePosition
            let framesToRead = AVAudioFrameCount(min(Int64(inputChunkFrames), remaining))
            readBuffer.frameLength = 0
            do {
                try audioFile.read(into: readBuffer, frameCount: framesToRead)
            } catch {
                // Same packetized phantom-tail EOF contract as above.
                if monoSamples.isEmpty {
                    throw error
                }
                break
            }
            if readBuffer.frameLength == 0 {
                break
            }

            if let converter = monoConverter {
                if hasConvertedChunk {
                    converter.reset()
                }
                hasConvertedChunk = true

                let provided = OSAllocatedUnfairLock(initialState: false)
                let inputBlock: AVAudioConverterInputBlock = { _, status in
                    let wasProvided = provided.withLock { state -> Bool in
                        if state { return true }
                        state = true
                        return false
                    }
                    if !wasProvided {
                        status.pointee = .haveData
                        return readBuffer
                    } else {
                        status.pointee = .endOfStream
                        return nil
                    }
                }

                var error: NSError?
                while true {
                    monoOutputBuffer.frameLength = 0
                    let status = converter.convert(
                        to: monoOutputBuffer,
                        error: &error,
                        withInputFrom: inputBlock
                    )
                    guard status != .error else {
                        shouldReturnConverter = false
                        throw AudioConverterError.conversionFailed(error)
                    }
                    appendFloatSamples(from: monoOutputBuffer, to: &monoSamples)
                    if status == .endOfStream || status == .inputRanDry {
                        break
                    }
                }
            } else {
                Self.mixChannelsToMono(from: readBuffer, into: monoOutputBuffer)
                appendFloatSamples(from: monoOutputBuffer, to: &monoSamples)
            }
        }

        return monoSamples
    }

    /// Streaming resample path for `resampleAudioFile` when the file sample rate differs from
    /// `targetFormat.sampleRate`. Streams chunks from `AVAudioFile` through ONE continuous
    /// `AVAudioConverter` using a single reusable input buffer and a single reusable output buffer.
    private func streamResampleAudioFile(
        _ audioFile: AVAudioFile,
        format: AVAudioFormat,
        chunkSize: Int
    ) throws -> [Float] {
        let outputFormat: AVAudioFormat
        if targetFormat.channelCount == 1
            && targetFormat.commonFormat == .pcmFormatFloat32
            && !targetFormat.isInterleaved
        {
            outputFormat = targetFormat
        } else {
            guard
                let monoTarget = AVAudioFormat(
                    commonFormat: .pcmFormatFloat32,
                    sampleRate: targetFormat.sampleRate,
                    channels: 1,
                    interleaved: false
                )
            else {
                throw AudioConverterError.failedToCreateSourceFormat
            }
            outputFormat = monoTarget
        }

        let inputChunkFrames = AVAudioFrameCount(min(Int64(chunkSize), audioFile.length))
        guard let readBuffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: inputChunkFrames) else {
            throw AudioConverterError.failedToCreateBuffer
        }

        // For >2 channels, mix down each chunk to mono Float32 before resampling since
        // AVAudioConverter has limitations with >2 channels.
        let converterInputFormat: AVAudioFormat
        let monoInputBuffer: AVAudioPCMBuffer?
        if format.channelCount > 2 {
            guard
                let monoFormat = AVAudioFormat(
                    commonFormat: .pcmFormatFloat32,
                    sampleRate: format.sampleRate,
                    channels: 1,
                    interleaved: false
                ),
                let monoBuf = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: inputChunkFrames)
            else {
                throw AudioConverterError.failedToCreateBuffer
            }
            converterInputFormat = monoFormat
            monoInputBuffer = monoBuf
        } else {
            converterInputFormat = format
            monoInputBuffer = nil
        }

        let converter = try converterPool.checkout(
            from: converterInputFormat,
            to: outputFormat,
            configure: configure(converter:)
        )
        var shouldReturnConverter = false
        defer {
            if shouldReturnConverter {
                converterPool.returnConverter(converter, from: converterInputFormat, to: outputFormat)
            }
        }

        let sampleRateRatio = outputFormat.sampleRate / format.sampleRate
        let estimatedTotalOutput = Int((Double(audioFile.length) * sampleRateRatio).rounded(.up))
        let maxOutputChunk = max(4096, Int(outputFormat.sampleRate))
        let estimatedChunkOutput = Int((Double(inputChunkFrames) * sampleRateRatio).rounded(.up)) + 1024
        let outputChunkFrames = AVAudioFrameCount(min(maxOutputChunk, max(4096, estimatedChunkOutput)))
        guard let outputBuffer = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: outputChunkFrames) else {
            throw AudioConverterError.failedToCreateBuffer
        }

        var outputSamples: [Float] = []
        if estimatedTotalOutput > 0 {
            outputSamples.reserveCapacity(estimatedTotalOutput)
        }

        let readState = OSAllocatedUnfairLock(initialState: FileReadState())
        let inputBlock: AVAudioConverterInputBlock = { _, status in
            let alreadyEOF = readState.withLock { $0.reachedEOF }
            if alreadyEOF || audioFile.framePosition >= audioFile.length {
                readState.withLock { $0.reachedEOF = true }
                status.pointee = .endOfStream
                return nil
            }

            let remaining = audioFile.length - audioFile.framePosition
            let framesToRead = AVAudioFrameCount(min(Int64(inputChunkFrames), remaining))
            readBuffer.frameLength = 0
            do {
                try audioFile.read(into: readBuffer, frameCount: framesToRead)
            } catch {
                // AVAudioFile.length is an ESTIMATE for packetized formats
                // (MP3/AAC): encoder delay/padding accounting can overshoot the
                // decodable stream by a few hundred frames, and reading the
                // phantom tail throws a contract-breaking nilError
                // (Foundation._GenericObjCError 0) instead of returning an
                // empty buffer. Everything decodable is already in hand —
                // treat a failed read after real audio as EOF rather than
                // failing the whole file. A throw on the FIRST read is a
                // genuinely unreadable file and still propagates.
                readState.withLock { state in
                    if !state.readAnything {
                        state.readError = error
                    }
                    state.reachedEOF = true
                }
                status.pointee = .endOfStream
                return nil
            }

            if readBuffer.frameLength == 0 {
                readState.withLock { $0.reachedEOF = true }
                status.pointee = .endOfStream
                return nil
            }

            readState.withLock { $0.readAnything = true }

            if let monoBuf = monoInputBuffer {
                Self.mixChannelsToMono(from: readBuffer, into: monoBuf)
                status.pointee = .haveData
                return monoBuf
            }

            status.pointee = .haveData
            return readBuffer
        }

        var conversionError: NSError?
        while true {
            outputBuffer.frameLength = 0
            let status = converter.convert(
                to: outputBuffer,
                error: &conversionError,
                withInputFrom: inputBlock
            )

            if let readError = readState.withLock({ $0.readError }) {
                throw readError
            }
            guard status != .error else {
                throw AudioConverterError.conversionFailed(conversionError)
            }

            appendFloatSamples(from: outputBuffer, to: &outputSamples)

            if status == .endOfStream {
                break
            }
            if status == .inputRanDry && readState.withLock({ $0.reachedEOF }) {
                break
            }
        }

        shouldReturnConverter = true
        return outputSamples
    }

    /// Resample using AVAudioConverter with raw float arrays, chunking large inputs through
    /// ONE continuous converter so multi-hour arrays never overflow `AVAudioFrameCount`.
    private func resampleWithAVAudio(
        _ samples: [Float], from inputRate: Double, to outputRate: Double
    ) throws -> [Float] {
        guard !samples.isEmpty else { return [] }

        guard
            let inputFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: inputRate,
                channels: 1,
                interleaved: false
            ),
            let outputFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: outputRate,
                channels: 1,
                interleaved: false
            )
        else {
            throw AudioConverterError.failedToCreateSourceFormat
        }

        let converter = try converterPool.checkout(
            from: inputFormat,
            to: outputFormat,
            configure: configure(converter:)
        )
        var shouldReturnConverter = false
        defer {
            if shouldReturnConverter {
                converterPool.returnConverter(converter, from: inputFormat, to: outputFormat)
            }
        }

        let maxChunkFrames = 65_536
        let inputChunkFrames = min(samples.count, maxChunkFrames)
        guard
            let inputBuffer = AVAudioPCMBuffer(
                pcmFormat: inputFormat,
                frameCapacity: AVAudioFrameCount(inputChunkFrames)
            ),
            inputBuffer.floatChannelData != nil
        else {
            throw AudioConverterError.failedToCreateBuffer
        }

        let sampleRateRatio = outputRate / inputRate
        let estimatedTotalOutput = Int((Double(samples.count) * sampleRateRatio).rounded(.up))
        let estimatedChunkOutput = Int((Double(inputChunkFrames) * sampleRateRatio).rounded(.up)) + 1024
        let outputChunkFrames = AVAudioFrameCount(min(maxChunkFrames, max(4096, estimatedChunkOutput)))
        guard
            let outputBuffer = AVAudioPCMBuffer(
                pcmFormat: outputFormat,
                frameCapacity: outputChunkFrames
            )
        else {
            throw AudioConverterError.failedToCreateBuffer
        }

        var outputSamples: [Float] = []
        if estimatedTotalOutput > 0 {
            outputSamples.reserveCapacity(estimatedTotalOutput)
        }

        let totalCount = samples.count
        let cursor = OSAllocatedUnfairLock(initialState: 0)
        let inputBlock: AVAudioConverterInputBlock = { _, status in
            let slice: (start: Int, count: Int) = cursor.withLock { offset in
                guard offset < totalCount else {
                    return (totalCount, 0)
                }
                let count = min(inputChunkFrames, totalCount - offset)
                let start = offset
                offset += count
                return (start, count)
            }
            guard slice.count > 0 else {
                status.pointee = .endOfStream
                return nil
            }
            samples.withUnsafeBufferPointer { src in
                guard let base = src.baseAddress, let dst = inputBuffer.floatChannelData else {
                    return
                }
                memcpy(
                    dst[0],
                    base.advanced(by: slice.start),
                    slice.count * MemoryLayout<Float>.stride
                )
            }
            inputBuffer.frameLength = AVAudioFrameCount(slice.count)
            status.pointee = .haveData
            return inputBuffer
        }

        var error: NSError?
        while true {
            outputBuffer.frameLength = 0
            let status = converter.convert(to: outputBuffer, error: &error, withInputFrom: inputBlock)
            guard status != .error else {
                throw AudioConverterError.conversionFailed(error)
            }
            appendFloatSamples(from: outputBuffer, to: &outputSamples)
            if status == .endOfStream || status == .inputRanDry {
                break
            }
        }

        shouldReturnConverter = true
        return outputSamples
    }

    /// Convert a CMSampleBuffer to the target format
    /// - Parameter sampleBuffer: Input CMSampleBuffer containing PCM data
    /// - Returns: Float array at 16kHz mono
    /// - Throws: `AudioConverterError.sampleBufferFormatMissing` (most likely caused by the sample buffer belonging
    ///  to a video frame)
    public func resampleSampleBuffer(_ sampleBuffer: CMSampleBuffer) throws -> [Float] {
        let buffer = try extractAVAudioPCMBuffer(from: sampleBuffer)
        return try convertBuffer(buffer, to: targetFormat)
    }

    /// Extract the `AVAudioPCMBuffer` from a `CMSampleBuffer`
    /// - Parameter sampleBuffer: Input CMSampleBuffer containing PCM data
    /// - Returns: An `AVAudioPCMBuffer`
    /// - Throws: `AudioConverterError.sampleBufferFormatMissing` (most likely caused by the sample buffer belonging
    ///  to a video frame)
    public func extractAVAudioPCMBuffer(from sampleBuffer: CMSampleBuffer) throws -> AVAudioPCMBuffer {
        guard let formatDescription = CMSampleBufferGetFormatDescription(sampleBuffer),
            let streamDescription = CMAudioFormatDescriptionGetStreamBasicDescription(formatDescription)
        else {
            throw AudioConverterError.sampleBufferFormatMissing
        }

        guard let sourceFormat = AVAudioFormat(streamDescription: streamDescription) else {
            throw AudioConverterError.failedToCreateSourceFormat
        }

        let frameCount = AVAudioFrameCount(CMSampleBufferGetNumSamples(sampleBuffer))

        guard let buffer = AVAudioPCMBuffer(pcmFormat: sourceFormat, frameCapacity: frameCount) else {
            throw AudioConverterError.failedToCreateBuffer
        }
        buffer.frameLength = frameCount

        guard frameCount > 0 else {
            return buffer
        }

        let status = CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sampleBuffer,
            at: 0,
            frameCount: Int32(frameCount),
            into: buffer.mutableAudioBufferList
        )

        guard status == noErr else {
            throw AudioConverterError.sampleBufferCopyFailed(status)
        }

        return buffer
    }

    /// Convert a buffer to the target format.
    private func convertBuffer(_ buffer: AVAudioPCMBuffer, to format: AVAudioFormat) throws -> [Float] {
        guard buffer.frameLength > 0 else { return [] }

        let inputFormat = buffer.format

        // For >2 channels, use manual linear resampling since AVAudioConverter has limitations
        if inputFormat.channelCount > 2 {
            return try linearResample(buffer, to: format)
        }

        let converter = try converterPool.checkout(
            from: inputFormat,
            to: format,
            configure: configure(converter:)
        )
        var shouldReturnConverter = false
        defer {
            if shouldReturnConverter {
                converterPool.returnConverter(converter, from: inputFormat, to: format)
            }
        }

        // Estimate output capacity and allocate a single reusable output buffer
        let sampleRateRatio = format.sampleRate / inputFormat.sampleRate
        let estimatedOutputCount = Int((Double(buffer.frameLength) * sampleRateRatio).rounded(.up))
        let maxOutChunkFrames = 65_536
        let outCapacity = AVAudioFrameCount(min(maxOutChunkFrames, max(4096, estimatedOutputCount)))

        guard let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: outCapacity) else {
            throw AudioConverterError.failedToCreateBuffer
        }

        var aggregated: [Float] = []
        if estimatedOutputCount > 0 {
            aggregated.reserveCapacity(estimatedOutputCount)
        }

        // AVAudioConverter consumes this input block synchronously within convert(...),
        // but Swift 6 rejects mutation of captured vars in this callback.
        let provided = OSAllocatedUnfairLock(initialState: false)
        let inputBlock: AVAudioConverterInputBlock = { _, status in
            let wasProvided = provided.withLock { state -> Bool in
                if state { return true }
                state = true
                return false
            }
            if !wasProvided {
                status.pointee = .haveData
                return buffer
            } else {
                status.pointee = .endOfStream
                return nil
            }
        }

        var error: NSError?
        let inputSampleCount = Int(buffer.frameLength)

        // Drain converted frames until EOS reusing a single output buffer
        while true {
            out.frameLength = 0
            let status = converter.convert(to: out, error: &error, withInputFrom: inputBlock)
            guard status != .error else { throw AudioConverterError.conversionFailed(error) }
            appendFloatSamples(from: out, to: &aggregated)
            if status == .endOfStream || status == .inputRanDry { break }
        }

        shouldReturnConverter = true
        let outputSampleCount = aggregated.count
        if debug {
            let ratio = inputSampleCount > 0 ? Double(outputSampleCount) / Double(inputSampleCount) : 0
            logger.debug(
                "Audio conversion: \(inputSampleCount) samples → \(outputSampleCount) samples, ratio: \(ratio)"
            )
        }

        return aggregated
    }

    private func configure(converter: AVAudioConverter) {
        converter.sampleRateConverterAlgorithm = AVSampleRateConverterAlgorithm_Mastering
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
    }

    /// Check if a format already matches the target output format.
    private func isTargetFormat(_ format: AVAudioFormat) -> Bool {
        return Self.formatsMatchForPooling(format, targetFormat)
    }

    /// Resample high channel count audio (>2 channels) using linear interpolation
    /// AVAudioConverter has limitations with >2 channels, so we handle it via a linear resample. Accuracy may not be as good as AVAudioConverter.
    /// But this is needed for applications like Safari on speaker mode, or for particular hardware devices.
    private func linearResample(_ buffer: AVAudioPCMBuffer, to format: AVAudioFormat) throws -> [Float] {
        let inputFormat = buffer.format
        guard let channelData = buffer.floatChannelData else {
            throw AudioConverterError.failedToCreateBuffer
        }

        let inputFrameCount = Int(buffer.frameLength)
        let channelCount = Int(inputFormat.channelCount)
        if inputFrameCount == 0 { return [] }
        guard channelCount > 0 else {
            throw AudioConverterError.failedToCreateBuffer
        }

        // Step 1: Mix down to mono
        let monoSamples = [Float](unsafeUninitializedCapacity: inputFrameCount) { dest, initializedCount in
            guard let dstBase = dest.baseAddress else {
                initializedCount = 0
                return
            }
            Self.mixNonInterleavedFloatChannelsToMono(
                from: channelData,
                channelCount: channelCount,
                frameCount: inputFrameCount,
                into: dstBase
            )
            initializedCount = inputFrameCount
        }

        // Step 2: Resample if needed
        let inputSampleRate = inputFormat.sampleRate
        let targetSampleRate = format.sampleRate

        if inputSampleRate == targetSampleRate {
            return monoSamples
        }

        // Linear interpolation resampling
        let resampleRatio = inputSampleRate / targetSampleRate
        let outputFrameCount = Int(Double(inputFrameCount) / resampleRatio)
        var outputSamples = [Float](repeating: 0, count: outputFrameCount)

        for i in 0..<outputFrameCount {
            let sourceIndex = Double(i) * resampleRatio
            let index = Int(sourceIndex)
            let fraction = Float(sourceIndex - Double(index))

            if index < inputFrameCount - 1 {
                // Linear interpolation between samples
                outputSamples[i] = monoSamples[index] * (1.0 - fraction) + monoSamples[index + 1] * fraction
            } else if index < inputFrameCount {
                outputSamples[i] = monoSamples[index]
            }
        }

        if debug {
            logger.debug(
                "Manual resampling: \(channelCount) channels → mono, \(inputSampleRate)Hz → \(targetSampleRate)Hz"
            )
        }

        return outputSamples
    }

    /// Extract Float array from PCM buffer
    private func extractFloatArray(from buffer: AVAudioPCMBuffer) -> [Float] {
        // This function assumes mono, non-interleaved Float32 buffers.
        // All multi-channel or interleaved inputs should be converted via AVAudioConverter first.
        guard let channelData = buffer.floatChannelData else { return [] }

        let frameCount = Int(buffer.frameLength)
        if frameCount == 0 { return [] }

        // Enforce mono; converter guarantees this in normal flow.
        assert(buffer.format.channelCount == 1, "extractFloatArray expects mono buffers")

        // Fast copy using vDSP (equivalent to memcpy for contiguous Float32)
        let out = [Float](unsafeUninitializedCapacity: frameCount) { dest, initialized in
            vDSP_mmov(
                channelData[0],
                dest.baseAddress!,
                vDSP_Length(frameCount),
                1,
                1,
                1
            )
            initialized = frameCount
        }
        return out
    }

    /// Append mono Float32 samples directly from a PCM buffer into an existing array without
    /// allocating an intermediate `[Float]`.
    private func appendFloatSamples(from buffer: AVAudioPCMBuffer, to destination: inout [Float]) {
        guard let channelData = buffer.floatChannelData else { return }
        let frameCount = Int(buffer.frameLength)
        guard frameCount > 0 else { return }
        assert(buffer.format.channelCount == 1, "appendFloatSamples expects mono buffers")
        destination.append(contentsOf: UnsafeBufferPointer(start: channelData[0], count: frameCount))
    }

    /// Mix down a multi-channel non-interleaved Float32 buffer to mono by averaging channels.
    private static func mixChannelsToMono(
        from source: AVAudioPCMBuffer,
        into destination: AVAudioPCMBuffer
    ) {
        let frameCount = Int(source.frameLength)
        let channelCount = Int(source.format.channelCount)
        guard
            frameCount > 0,
            channelCount > 0,
            let srcData = source.floatChannelData,
            let dstData = destination.floatChannelData
        else {
            destination.frameLength = 0
            return
        }
        mixNonInterleavedFloatChannelsToMono(
            from: srcData,
            channelCount: channelCount,
            frameCount: frameCount,
            into: dstData[0]
        )
        destination.frameLength = source.frameLength
    }

    /// Vectorized channel-averaging downmix matching left-to-right float accumulation + single final
    /// `1 / Float(channelCount)` scale so multichannel pooling remains bit-identical to scalar sums.
    private static func mixNonInterleavedFloatChannelsToMono(
        from srcData: UnsafePointer<UnsafeMutablePointer<Float>>,
        channelCount: Int,
        frameCount: Int,
        into dst: UnsafeMutablePointer<Float>
    ) {
        let length = vDSP_Length(frameCount)
        if channelCount == 1 {
            memcpy(dst, srcData[0], frameCount * MemoryLayout<Float>.stride)
            return
        }
        vDSP_vadd(srcData[0], 1, srcData[1], 1, dst, 1, length)
        for channel in 2..<channelCount {
            vDSP_vadd(dst, 1, srcData[channel], 1, dst, 1, length)
        }
        var weight = 1.0 / Float(channelCount)
        vDSP_vsmul(dst, 1, &weight, dst, 1, length)
    }

}

// MARK: - WAV Utilities (shared by TTS/ASR)
public enum AudioWAV {
    /// Convert float samples to 16-bit PCM mono WAV at the given sample rate.
    ///
    /// - Parameter normalize: when `true` (default) the samples are peak-scaled
    ///   to ±1.0 before quantization (consistent loudness). Pass `false` to
    ///   write the samples at their native level — used by backends whose
    ///   model output is already correctly leveled (e.g. KokoroAne, which
    ///   matches the PyTorch reference level) so the output isn't slammed to
    ///   0 dBFS. Out-of-range samples are still clamped to [-1, 1].
    public static func data(
        from samples: [Float], sampleRate: Double, normalize: Bool = true
    ) throws -> Data {
        let maxVal = samples.map { abs($0) }.max() ?? 1.0
        let norm = (normalize && maxVal > 0) ? samples.map { $0 / maxVal } : samples

        // Convert to 16-bit PCM
        var pcm = Data()
        pcm.reserveCapacity(norm.count * MemoryLayout<Int16>.size)
        for s in norm {
            let clipped = max(-1.0, min(1.0, s))
            let v = Int16(clipped * 32767)
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { pcm.append(contentsOf: $0) }
        }

        // Build WAV header
        var wav = Data()
        // RIFF header
        wav.append(contentsOf: "RIFF".data(using: .ascii)!)
        var fileSize = UInt32(36 + pcm.count).littleEndian
        withUnsafeBytes(of: &fileSize) { wav.append(contentsOf: $0) }
        wav.append(contentsOf: "WAVE".data(using: .ascii)!)

        // fmt chunk
        wav.append(contentsOf: "fmt ".data(using: .ascii)!)
        var subchunk1Size = UInt32(16).littleEndian  // PCM
        withUnsafeBytes(of: &subchunk1Size) { wav.append(contentsOf: $0) }
        var audioFormat = UInt16(1).littleEndian  // PCM
        withUnsafeBytes(of: &audioFormat) { wav.append(contentsOf: $0) }
        var numChannels = UInt16(1).littleEndian
        withUnsafeBytes(of: &numChannels) { wav.append(contentsOf: $0) }
        var sr = UInt32(sampleRate).littleEndian
        withUnsafeBytes(of: &sr) { wav.append(contentsOf: $0) }
        var byteRate = UInt32(sampleRate * 2).littleEndian  // 16-bit mono
        withUnsafeBytes(of: &byteRate) { wav.append(contentsOf: $0) }
        var blockAlign = UInt16(2).littleEndian
        withUnsafeBytes(of: &blockAlign) { wav.append(contentsOf: $0) }
        var bitsPerSample = UInt16(16).littleEndian
        withUnsafeBytes(of: &bitsPerSample) { wav.append(contentsOf: $0) }

        // data chunk
        wav.append(contentsOf: "data".data(using: .ascii)!)
        var dataSize = UInt32(pcm.count).littleEndian
        withUnsafeBytes(of: &dataSize) { wav.append(contentsOf: $0) }
        wav.append(pcm)

        return wav
    }
}

/// Errors that can occur during audio conversion
public enum AudioConverterError: LocalizedError {
    case failedToCreateConverter
    case failedToCreateBuffer
    case conversionFailed(Error?)
    case sampleBufferFormatMissing
    case failedToCreateSourceFormat
    case sampleBufferCopyFailed(OSStatus)

    public var errorDescription: String? {
        switch self {
        case .failedToCreateConverter:
            return "Failed to create audio converter"
        case .failedToCreateBuffer:
            return "Failed to create conversion buffer"
        case .conversionFailed(let error):
            return "Audio conversion failed: \(error?.localizedDescription ?? "Unknown error")"
        case .sampleBufferFormatMissing:
            return "Sample buffer is missing a valid audio format description."
        case .failedToCreateSourceFormat:
            // This edge case usually arises when a video sample is provided instead of an audio sample
            return "Failed to create a source audio format description for CMSampleBuffer."
        case .sampleBufferCopyFailed(let status):
            return "Failed to copy samples from CMSampleBuffer (status: \(status))"
        }
    }
}
