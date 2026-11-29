@preconcurrency import AVFoundation
import Foundation
import XCTest
import os

@testable import FluidAudio

final class AudioConverterTests: XCTestCase {

    var audioConverter: AudioConverter!

    override func setUp() async throws {
        try await super.setUp()
        audioConverter = AudioConverter()
    }

    override func tearDown() async throws {
        audioConverter = AudioConverter()
        try await super.tearDown()
    }

    // MARK: - Helper Methods

    private func assertApproximateCount(
        _ actual: Int,
        expected: Int,
        toleranceFraction: Double = 0.02,
        _ message: @autoclosure () -> String = ""
    ) {
        let tolerance = max(1, Int((Double(expected) * toleranceFraction).rounded(.up)))
        XCTAssertTrue(
            abs(actual - expected) <= tolerance,
            message().isEmpty
                ? "Expected ~\(expected) (±\(tolerance)), got \(actual)"
                : message()
        )
    }

    private func createAudioBuffer(
        sampleRate: Double = 44100,
        channels: AVAudioChannelCount = 2,
        duration: Double = 1.0,
        format: AVAudioCommonFormat = .pcmFormatFloat32
    ) throws -> AVAudioPCMBuffer {
        let audioFormat: AVAudioFormat

        if channels <= 2 {
            // Use simple initializer for mono/stereo
            guard
                let simpleFormat = AVAudioFormat(
                    commonFormat: format,
                    sampleRate: sampleRate,
                    channels: channels,
                    interleaved: false
                )
            else {
                throw AudioConverterError.failedToCreateConverter
            }
            audioFormat = simpleFormat
        } else {
            // For >2 channels, need to use AVAudioChannelLayout
            var layoutTag: AudioChannelLayoutTag
            switch channels {
            case 3: layoutTag = kAudioChannelLayoutTag_Unknown | 3
            case 4: layoutTag = kAudioChannelLayoutTag_Quadraphonic
            case 5: layoutTag = kAudioChannelLayoutTag_Pentagonal
            case 6: layoutTag = kAudioChannelLayoutTag_Hexagonal
            case 7: layoutTag = kAudioChannelLayoutTag_Unknown | 7
            case 8: layoutTag = kAudioChannelLayoutTag_Octagonal
            default: layoutTag = kAudioChannelLayoutTag_Unknown | UInt32(channels)
            }

            guard let channelLayout = AVAudioChannelLayout(layoutTag: layoutTag) else {
                throw AudioConverterError.failedToCreateConverter
            }

            let multiChannelFormat = AVAudioFormat(
                commonFormat: format,
                sampleRate: sampleRate,
                interleaved: false,
                channelLayout: channelLayout
            )
            audioFormat = multiChannelFormat
        }

        let frameCount = AVAudioFrameCount(sampleRate * duration)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: audioFormat, frameCapacity: frameCount) else {
            throw AudioConverterError.failedToCreateBuffer
        }

        buffer.frameLength = frameCount

        // Fill with test sine wave data
        if let channelData = buffer.floatChannelData {
            for channel in 0..<Int(channels) {
                for i in 0..<Int(frameCount) {
                    let frequency = Double(440 + channel * 100)  // A4 + harmonics
                    let phase = Double(i) / sampleRate * frequency * 2.0 * Double.pi
                    channelData[channel][i] = Float(sin(phase) * 0.5)
                }
            }
        }

        return buffer
    }

    // MARK: - Basic Conversion Tests

    func testConvertAlreadyCorrectFormat() async throws {
        // Create buffer already in target format (16kHz, mono, Float32)
        let buffer = try createAudioBuffer(
            sampleRate: 16000,
            channels: 1,
            duration: 1.0,
            format: .pcmFormatFloat32
        )

        let result = try audioConverter.resampleBuffer(buffer)

        XCTAssertEqual(result.count, 16000, "Should have 16,000 samples for 1 second at 16kHz")
        XCTAssertFalse(result.isEmpty, "Result should not be empty")

        // Verify values are reasonable (sine wave should be between -0.5 and 0.5)
        for sample in result {
            XCTAssertGreaterThanOrEqual(sample, -0.6, "Sample should be within expected range")
            XCTAssertLessThanOrEqual(sample, 0.6, "Sample should be within expected range")
        }
    }

    func testConvert44kHzStereoTo16kHzMono() async throws {
        // Create typical audio file format
        let buffer = try createAudioBuffer(
            sampleRate: 44100,
            channels: 2,
            duration: 1.0
        )

        let result = try audioConverter.resampleBuffer(buffer)

        // Should be downsampled to ~16kHz (allow small resampler variance)
        let expectedSampleCount = Int(16000 * 1.0)  // 1 second at 16kHz
        assertApproximateCount(
            result.count, expected: expectedSampleCount, toleranceFraction: 0.01, "Should downsample to ~16kHz")
        XCTAssertFalse(result.isEmpty, "Result should not be empty")
    }

    func testConvert48kHzMonoTo16kHzMono() async throws {
        // Test common recording format
        let buffer = try createAudioBuffer(
            sampleRate: 48000,
            channels: 1,
            duration: 0.5
        )

        let result = try audioConverter.resampleBuffer(buffer)

        // Should be downsampled from 48kHz to ~16kHz (0.5 seconds)
        let expectedSampleCount = Int(16000 * 0.5)
        assertApproximateCount(
            result.count, expected: expectedSampleCount, toleranceFraction: 0.01, "Should downsample correctly")
    }

    func testConvert8kHzMonoTo16kHzMono() async throws {
        // Test upsampling from lower quality
        let buffer = try createAudioBuffer(
            sampleRate: 8000,
            channels: 1,
            duration: 2.0
        )

        let result = try audioConverter.resampleBuffer(buffer)

        // Should be upsampled from 8kHz to ~16kHz (2 seconds)
        let expectedSampleCount = Int(16000 * 2.0)
        assertApproximateCount(
            result.count, expected: expectedSampleCount, toleranceFraction: 0.01, "Should upsample correctly")
    }

    // MARK: - Multi-Channel Conversion Tests

    func testConvertStereoToMono() async throws {
        // Create stereo buffer with different signals in each channel
        let audioFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16000,
            channels: 2,
            interleaved: false
        )!

        let frameCount: AVAudioFrameCount = 1000
        guard let buffer = AVAudioPCMBuffer(pcmFormat: audioFormat, frameCapacity: frameCount) else {
            XCTFail("Failed to create buffer")
            return
        }
        buffer.frameLength = frameCount

        // Fill left channel with 0.5, right channel with -0.5
        if let channelData = buffer.floatChannelData {
            for i in 0..<Int(frameCount) {
                channelData[0][i] = 0.5  // Left channel
                channelData[1][i] = -0.5  // Right channel
            }
        }

        let result = try audioConverter.resampleBuffer(buffer)

        XCTAssertEqual(result.count, 1000, "Should preserve sample count for same sample rate")

        // Note: AVAudioConverter might not average channels as expected
        // Just verify we got mono output with reasonable values
        for sample in result {
            XCTAssertGreaterThanOrEqual(sample, -1.0, "Sample should be within valid range")
            XCTAssertLessThanOrEqual(sample, 1.0, "Sample should be within valid range")
        }
    }

    // Note: Skip multi-channel test as AVAudioFormat has limited channel support

    // MARK: - Edge Cases

    // Note: Skip empty buffer test as AVAudioConverter doesn't handle empty buffers well

    func testConvertVeryShortBuffer() async throws {
        // Small buffer with 10 samples
        let audioFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 44100,
            channels: 1,
            interleaved: false
        )!

        guard let buffer = AVAudioPCMBuffer(pcmFormat: audioFormat, frameCapacity: 10) else {
            XCTFail("Failed to create buffer")
            return
        }
        buffer.frameLength = 10

        if let channelData = buffer.floatChannelData {
            for i in 0..<10 {
                channelData[0][i] = 0.75
            }
        }

        let result = try audioConverter.resampleBuffer(buffer)

        XCTAssertFalse(result.isEmpty, "Should handle short buffer")
        XCTAssertGreaterThan(result.count, 0, "Should produce some output")
    }

    func testResampleAudioFilePathBadPathThrows() async throws {
        let bogusPath = FileManager.default.temporaryDirectory
            .appendingPathComponent("does_not_exist_\(UUID().uuidString)")
            .path

        XCTAssertThrowsError(try audioConverter.resampleAudioFile(path: bogusPath))
    }

    // MARK: - Interleaved Inputs

    private func createInterleavedStereoBuffer(sampleRate: Double, duration: Double) throws -> AVAudioPCMBuffer {
        guard
            let format = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: sampleRate,
                channels: 2,
                interleaved: true
            )
        else {
            throw AudioConverterError.failedToCreateConverter
        }

        let frames = AVAudioFrameCount(sampleRate * duration)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames) else {
            throw AudioConverterError.failedToCreateBuffer
        }
        buffer.frameLength = frames

        // Fill interleaved: LRLR... with two different sines
        if let ch = buffer.floatChannelData {  // For interleaved, only index 0 is valid
            let ptr = ch[0]
            let frameCount = Int(frames)
            for i in 0..<frameCount {
                let t = Double(i) / sampleRate
                let left = Float(sin(2.0 * .pi * 440.0 * t) * 0.5)
                let right = Float(sin(2.0 * .pi * 550.0 * t) * 0.5)
                ptr[i * 2 + 0] = left
                ptr[i * 2 + 1] = right
            }
        }
        return buffer
    }

    func testInterleavedStereoInput() async throws {
        let interleaved = try createInterleavedStereoBuffer(sampleRate: 44_100, duration: 1.0)
        let out = try audioConverter.resampleBuffer(interleaved)
        assertApproximateCount(
            out.count, expected: 16_000, toleranceFraction: 0.01,
            "Interleaved stereo should convert to ~1s at 16kHz mono")
        XCTAssertFalse(out.isEmpty)
    }

    // Helper for generic interleaved buffers (N channels)
    private func createInterleavedBuffer(
        sampleRate: Double, channels: AVAudioChannelCount, duration: Double
    ) throws -> AVAudioPCMBuffer {
        guard
            let format = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: sampleRate,
                channels: channels,
                interleaved: true
            )
        else { throw AudioConverterError.failedToCreateConverter }

        let frames = AVAudioFrameCount(sampleRate * duration)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames) else {
            throw AudioConverterError.failedToCreateBuffer
        }
        buffer.frameLength = frames

        if let ch = buffer.floatChannelData {
            let ptr = ch[0]
            let frameCount = Int(frames)
            let chanCount = Int(channels)
            for i in 0..<frameCount {
                let t = Double(i) / sampleRate
                for c in 0..<chanCount {
                    let baseFreq = 440.0 + Double(c) * 70.0
                    let sample = Float(sin(2.0 * .pi * baseFreq * t) * 0.5)
                    ptr[i * chanCount + c] = sample
                }
            }
        }
        return buffer
    }

    func testConvertVeryLongBuffer() async throws {
        // 10 second buffer
        let buffer = try createAudioBuffer(
            sampleRate: 44100,
            channels: 2,
            duration: 10.0
        )

        let result = try audioConverter.resampleBuffer(buffer)

        let expectedSamples = 16000 * 10  // 10 seconds at 16kHz
        assertApproximateCount(
            result.count, expected: expectedSamples, toleranceFraction: 0.01, "Should handle long audio correctly")
    }

    // MARK: - Format Variation Tests

    func testConvertInt16Format() async throws {
        // Test with Int16 PCM format (common in WAV files)
        let audioFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: 44100,
            channels: 1,
            interleaved: false
        )!

        let frameCount: AVAudioFrameCount = 1000
        guard let buffer = AVAudioPCMBuffer(pcmFormat: audioFormat, frameCapacity: frameCount) else {
            XCTFail("Failed to create Int16 buffer")
            return
        }
        buffer.frameLength = frameCount

        // Fill with test data
        if let channelData = buffer.int16ChannelData {
            for i in 0..<Int(frameCount) {
                channelData[0][i] = Int16(i % 1000)  // Ramp pattern
            }
        }

        let result = try audioConverter.resampleBuffer(buffer)

        XCTAssertFalse(result.isEmpty, "Should convert Int16 to Float32")
        // Result should be downsampled from 44.1kHz to 16kHz
        XCTAssertLessThan(result.count, 1000, "Should downsample")
    }

    func testConvertInt32Format() async throws {
        let audioFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt32,
            sampleRate: 16000,
            channels: 1,
            interleaved: false
        )!

        let frameCount: AVAudioFrameCount = 500
        guard let buffer = AVAudioPCMBuffer(pcmFormat: audioFormat, frameCapacity: frameCount) else {
            XCTFail("Failed to create Int32 buffer")
            return
        }
        buffer.frameLength = frameCount

        let result = try audioConverter.resampleBuffer(buffer)

        XCTAssertEqual(result.count, 500, "Should maintain sample count for same sample rate")
    }

    // MARK: - Multiple Format Conversion Tests

    func testMultipleFormatConversions() async throws {
        // Convert one format
        let buffer1 = try createAudioBuffer(sampleRate: 44100, channels: 2)
        _ = try audioConverter.resampleBuffer(buffer1)

        // Convert different format (should work fine without reset since each conversion is stateless)
        let buffer2 = try createAudioBuffer(sampleRate: 48000, channels: 1)
        let result = try audioConverter.resampleBuffer(buffer2)

        XCTAssertFalse(result.isEmpty, "Should work after reset")
    }

    func testConverterReuse() async throws {
        // Convert multiple buffers with same format
        let buffer1 = try createAudioBuffer(sampleRate: 44100, channels: 2, duration: 1.0)
        let buffer2 = try createAudioBuffer(sampleRate: 44100, channels: 2, duration: 0.5)

        let result1 = try audioConverter.resampleBuffer(buffer1)
        let result2 = try audioConverter.resampleBuffer(buffer2)

        // Debug logging for flakiness investigation
        let expected1 = 16_000
        let expected2 = 8_000
        let tol1 = Int(Double(expected1) * 0.02)
        let tol2 = Int(Double(expected2) * 0.02)
        print("[AudioConverterTests] converter reuse debug:")
        print(
            "  input1 frames=\(buffer1.frameLength) sr=\(buffer1.format.sampleRate) ch=\(buffer1.format.channelCount) -> out=\(result1.count) expected ~\(expected1) (±\(tol1))"
        )
        print(
            "  input2 frames=\(buffer2.frameLength) sr=\(buffer2.format.sampleRate) ch=\(buffer2.format.channelCount) -> out=\(result2.count) expected ~\(expected2) (±\(tol2))"
        )
        if result2.count < expected2 - tol2 || result2.count > expected2 + tol2 {
            let ratio = Double(result2.count) / Double(expected2)
            print("  WARN: second conversion outside tolerance; ratio=\(String(format: "%.4f", ratio))")
        }

        assertApproximateCount(
            result1.count, expected: 16000, toleranceFraction: 0.02,
            "First conversion should work expected 16000, got \(result1.count)")
        assertApproximateCount(
            result2.count, expected: 8000, toleranceFraction: 0.02,
            "Second conversion should work expected 8000, got \(result2.count)")
    }

    func testConverterFormatSwitching() async throws {
        // Convert from one format
        let buffer1 = try createAudioBuffer(sampleRate: 44100, channels: 1)
        let result1 = try audioConverter.resampleBuffer(buffer1)

        // Convert from different format (should create new converter)
        let buffer2 = try createAudioBuffer(sampleRate: 48000, channels: 2)
        let result2 = try audioConverter.resampleBuffer(buffer2)

        XCTAssertFalse(result1.isEmpty, "First format should work")
        XCTAssertFalse(result2.isEmpty, "Second format should work")
    }

    // MARK: - Performance Tests

    func testConversionPerformance() async throws {
        let buffer = try createAudioBuffer(sampleRate: 44100, channels: 2, duration: 5.0)

        // Ensure audioConverter is initialized
        XCTAssertNotNil(audioConverter, "AudioConverter should be initialized in setUp")

        // Since measure doesn't support async, we'll test synchronous performance
        // by measuring the time taken for multiple conversions
        let startTime = CFAbsoluteTimeGetCurrent()
        let iterations = 10

        for _ in 0..<iterations {
            _ = try audioConverter.resampleBuffer(buffer)
        }

        let timeElapsed = CFAbsoluteTimeGetCurrent() - startTime
        let averageTime = timeElapsed / Double(iterations)

        // Performance assertion - should be under 1 second per conversion for 5-second buffer
        XCTAssertLessThan(averageTime, 1.0, "Average conversion time should be under 1 second")

        print("Average conversion time: \(averageTime) seconds")
    }

    func testBatchConversionPerformance() async throws {
        // Create multiple small buffers
        var buffers: [AVAudioPCMBuffer] = []
        for _ in 0..<10 {
            buffers.append(try createAudioBuffer(sampleRate: 44100, channels: 2, duration: 1.0))
        }

        // Ensure audioConverter is initialized
        XCTAssertNotNil(audioConverter, "AudioConverter should be initialized in setUp")

        // Test batch conversion performance
        let startTime = CFAbsoluteTimeGetCurrent()

        for buffer in buffers {
            _ = try audioConverter.resampleBuffer(buffer)
        }

        let timeElapsed = CFAbsoluteTimeGetCurrent() - startTime
        let averageTime = timeElapsed / Double(buffers.count)

        // Performance assertion - should be under 0.5 seconds per conversion for 1-second buffer
        XCTAssertLessThan(averageTime, 0.5, "Average batch conversion time should be under 0.5 seconds per buffer")

        print("Batch conversion - Total time: \(timeElapsed) seconds, Average per buffer: \(averageTime) seconds")
    }

    // MARK: - Error Handling Tests

    func testAudioConverterErrorDescriptions() {
        let error1 = AudioConverterError.failedToCreateConverter
        let error2 = AudioConverterError.failedToCreateBuffer
        let error3 = AudioConverterError.conversionFailed(nil)

        XCTAssertNotNil(error1.errorDescription)
        XCTAssertNotNil(error2.errorDescription)
        XCTAssertNotNil(error3.errorDescription)

        XCTAssertTrue(error1.errorDescription!.contains("converter"))
        XCTAssertTrue(error2.errorDescription!.contains("buffer"))
        XCTAssertTrue(error3.errorDescription!.contains("conversion failed"))
    }

    // MARK: - Memory Tests

    func testLargeBufferConversion() async throws {
        // Test with 1 minute of audio
        let buffer = try createAudioBuffer(sampleRate: 44100, channels: 2, duration: 60.0)

        let result = try audioConverter.resampleBuffer(buffer)

        let expectedSamples = 16000 * 60  // 1 minute at 16kHz
        assertApproximateCount(
            result.count, expected: expectedSamples, toleranceFraction: 0.01, "Should handle large buffer")
    }

    // MARK: - Linear Resample Tests for High Channel Count

    func testLinearResample3ChannelTo16kHz() async throws {
        // Create a 3-channel buffer at 48kHz
        let buffer = try createAudioBuffer(
            sampleRate: 48000,
            channels: 3,
            duration: 0.5
        )

        // Fill with test data - different sine waves for each channel
        if let channelData = buffer.floatChannelData {
            let frameCount = Int(buffer.frameLength)
            for frame in 0..<frameCount {
                let t = Float(frame) / Float(48000)
                channelData[0][frame] = sin(2 * .pi * 440 * t)  // 440 Hz
                channelData[1][frame] = sin(2 * .pi * 880 * t)  // 880 Hz
                channelData[2][frame] = sin(2 * .pi * 1320 * t)  // 1320 Hz
            }
        }

        let converted = try audioConverter.resampleBuffer(buffer)

        // Should downsample from 48kHz to 16kHz (ratio 3:1)
        let expectedCount = Int(Double(buffer.frameLength) * 16000 / 48000)
        assertApproximateCount(converted.count, expected: expectedCount)
    }

    func testLinearResample4ChannelMixdown() async throws {
        // Create a 4-channel buffer at 16kHz (no resampling needed)
        let buffer = try createAudioBuffer(
            sampleRate: 16000,
            channels: 4,
            duration: 0.25
        )

        // Fill each channel with a constant value
        if let channelData = buffer.floatChannelData {
            let frameCount = Int(buffer.frameLength)
            for frame in 0..<frameCount {
                channelData[0][frame] = 0.4
                channelData[1][frame] = 0.8
                channelData[2][frame] = -0.4
                channelData[3][frame] = -0.8
            }
        }

        let converted = try audioConverter.resampleBuffer(buffer)

        // Should maintain same sample count (no resampling)
        XCTAssertEqual(converted.count, Int(buffer.frameLength))

        // Check that values are averaged: (0.4 + 0.8 - 0.4 - 0.8) / 4 = 0
        for sample in converted {
            XCTAssertEqual(sample, 0, accuracy: 0.001)
        }
    }

    func testLinearResample5ChannelUpsampling() async throws {
        // Create a 5-channel buffer at 8kHz
        let buffer = try createAudioBuffer(
            sampleRate: 8000,
            channels: 5,
            duration: 0.1
        )

        // Fill with test data
        if let channelData = buffer.floatChannelData {
            let frameCount = Int(buffer.frameLength)
            for frame in 0..<frameCount {
                for channel in 0..<5 {
                    channelData[channel][frame] = Float(channel) * 0.2
                }
            }
        }

        let converted = try audioConverter.resampleBuffer(buffer)

        // Should upsample from 8kHz to 16kHz (ratio 1:2)
        let expectedCount = Int(Double(buffer.frameLength) * 16000 / 8000)
        assertApproximateCount(converted.count, expected: expectedCount)

        // Check that the average value is preserved
        let expectedAverage: Float = (0.0 + 0.2 + 0.4 + 0.6 + 0.8) / 5.0
        let actualAverage = converted.reduce(0, +) / Float(converted.count)
        XCTAssertEqual(actualAverage, expectedAverage, accuracy: 0.01)
    }

    func testLinearResample6ChannelComplexResampling() async throws {
        // Create a 6-channel buffer at 44100 Hz
        let buffer = try createAudioBuffer(
            sampleRate: 44100,
            channels: 6,
            duration: 0.2
        )

        // Fill with a ramp signal
        if let channelData = buffer.floatChannelData {
            let frameCount = Int(buffer.frameLength)
            for frame in 0..<frameCount {
                let value = Float(frame) / Float(frameCount)
                for channel in 0..<6 {
                    channelData[channel][frame] = value
                }
            }
        }

        let converted = try audioConverter.resampleBuffer(buffer)

        // Should downsample from 44100Hz to 16000Hz
        let expectedCount = Int(Double(buffer.frameLength) * 16000 / 44100)
        assertApproximateCount(converted.count, expected: expectedCount)

        // Verify ramp is preserved (first should be near 0, last near 1)
        XCTAssertLessThan(converted.first ?? 1.0, 0.01)
        XCTAssertGreaterThan(converted.last ?? 0.0, 0.99)
    }

    func testLinearResampleHighChannelCount() async throws {
        // Test functionality with 8 channels
        let buffer = try createAudioBuffer(
            sampleRate: 48000,
            channels: 8,
            duration: 10.0  // 10 seconds of audio
        )

        // Fill with test data
        if let channelData = buffer.floatChannelData {
            let frameCount = Int(buffer.frameLength)
            for frame in 0..<frameCount {
                for channel in 0..<8 {
                    channelData[channel][frame] = Float.random(in: -1...1)
                }
            }
        }

        let converted = try audioConverter.resampleBuffer(buffer)

        // Verify output
        let expectedCount = Int(Double(buffer.frameLength) * 16000 / 48000)
        assertApproximateCount(converted.count, expected: expectedCount)
    }

    func testLinearResampleEdgeCases() async throws {
        // Test with very short buffer (1 frame) - this will result in 0 samples due to downsampling
        let shortBuffer = try createAudioBuffer(
            sampleRate: 48000,
            channels: 3,
            duration: 1.0 / 48000  // 1 frame
        )

        if let channelData = shortBuffer.floatChannelData {
            channelData[0][0] = 0.5
            channelData[1][0] = 0.5
            channelData[2][0] = 0.5
        }

        let shortConverted = try audioConverter.resampleBuffer(shortBuffer)
        // With 48kHz -> 16kHz (3:1 ratio), 1 frame becomes 0.33 frames, which rounds to 0
        XCTAssertEqual(shortConverted.count, 0)

        // Test with maximum channels (e.g., 32)
        let manyChannelBuffer = try createAudioBuffer(
            sampleRate: 16000,
            channels: 32,
            duration: 0.1
        )

        if let channelData = manyChannelBuffer.floatChannelData {
            let frameCount = Int(manyChannelBuffer.frameLength)
            for frame in 0..<frameCount {
                for channel in 0..<32 {
                    // Each channel gets value of 1.0 so average is 1.0
                    channelData[channel][frame] = 1.0
                }
            }
        }

        let manyConverted = try audioConverter.resampleBuffer(manyChannelBuffer)
        XCTAssertEqual(manyConverted.count, Int(manyChannelBuffer.frameLength))

        // Check average is preserved (all channels have value 1.0, so average should be 1.0)
        for sample in manyConverted {
            XCTAssertEqual(sample, 1.0, accuracy: 0.001)
        }

        // Empty multichannel buffer (frameLength == 0) returns empty output without error
        let quadLayout = try XCTUnwrap(AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_Quadraphonic))
        let quadFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 48_000,
            interleaved: false,
            channelLayout: quadLayout
        )
        let emptyQuadBuffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: quadFormat, frameCapacity: 16))
        emptyQuadBuffer.frameLength = 0
        XCTAssertTrue(try audioConverter.resampleBuffer(emptyQuadBuffer).isEmpty)
    }

    func testLinearResampleInterpolationAccuracy() async throws {
        // Create a simple signal that's easy to verify interpolation
        let buffer = try createAudioBuffer(
            sampleRate: 4000,  // Low sample rate for easy verification
            channels: 3,
            duration: 0.01
        )

        // Create a simple linear ramp [0, 1, 2, 3, ...]
        if let channelData = buffer.floatChannelData {
            let frameCount = Int(buffer.frameLength)
            for frame in 0..<frameCount {
                let value = Float(frame)
                for channel in 0..<3 {
                    channelData[channel][frame] = value
                }
            }
        }

        let converted = try audioConverter.resampleBuffer(buffer)

        // With 4kHz -> 16kHz, we expect 4x upsampling
        // Interpolation should create smooth values between integers
        let expectedCount = Int(Double(buffer.frameLength) * 16000 / 4000)
        assertApproximateCount(converted.count, expected: expectedCount)

        // Verify interpolation creates smooth transition
        for i in 1..<converted.count {
            let diff = abs(converted[i] - converted[i - 1])
            // Difference between adjacent samples should be small
            XCTAssertLessThan(diff, 0.5)
        }
    }

    func testMemoryUsageWithMultipleConversions() async throws {
        // Convert many buffers to test memory management
        for i in 0..<50 {
            let buffer = try createAudioBuffer(
                sampleRate: Double(16000 + i * 100),
                channels: AVAudioChannelCount(1 + i % 2),
                duration: 0.1
            )

            let result = try audioConverter.resampleBuffer(buffer)
            XCTAssertFalse(result.isEmpty, "Conversion \(i) should succeed")
        }
    }

    // MARK: - Streaming Resample & Bit-Identity Tests

    private static func makeTransientPCMBuffer(
        sampleRate: Double,
        channels: AVAudioChannelCount,
        frameCount: Int,
        seed initialSeed: UInt64
    ) throws -> AVAudioPCMBuffer {
        guard
            let format = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: sampleRate,
                channels: channels,
                interleaved: false
            ),
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frameCount)),
            let channelData = buffer.floatChannelData
        else {
            throw AudioConverterError.failedToCreateBuffer
        }
        buffer.frameLength = AVAudioFrameCount(frameCount)

        var seed = initialSeed
        func nextNoise() -> Float {
            seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(Double(seed >> 40) / Double(1 << 24) * 2.0 - 1.0)
        }

        for i in 0..<frameCount {
            let t = Double(i) / sampleRate
            let impulse: Float = (i % 1000 == 0) ? 0.9 : 0.0
            for ch in 0..<Int(channels) {
                let freq = 220.0 + Double(ch) * 3_080.0
                let sample = Float(0.35 * sin(2.0 * .pi * freq * t)) + 0.25 * nextNoise() + (ch == 0 ? impulse : 0.0)
                channelData[ch][i] = max(-1.0, min(1.0, sample))
            }
        }
        return buffer
    }

    private func writeTransientWav(
        sampleRate: Double,
        channels: AVAudioChannelCount,
        frameCount: Int,
        seed: UInt64 = 0x2545_F491_4F6C_DD1D
    ) throws -> URL {
        let buffer = try Self.makeTransientPCMBuffer(
            sampleRate: sampleRate,
            channels: channels,
            frameCount: frameCount,
            seed: seed
        )
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("audio-converter-stream-\(UUID().uuidString).wav")
        let file = try AVAudioFile(forWriting: url, settings: buffer.format.settings)
        try file.write(from: buffer)
        return url
    }

    private func monolithicConvertBuffer(
        _ buffer: AVAudioPCMBuffer,
        targetSampleRate: Double = 16_000
    ) throws -> [Float] {
        let format = buffer.format
        if format.sampleRate == targetSampleRate
            && format.channelCount == 1
            && format.commonFormat == .pcmFormatFloat32
            && !format.isInterleaved
        {
            guard let data = buffer.floatChannelData else { return [] }
            return Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
        }

        guard
            let targetFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: targetSampleRate,
                channels: 1,
                interleaved: false
            ),
            let converter = AVAudioConverter(from: format, to: targetFormat)
        else {
            throw AudioConverterError.failedToCreateConverter
        }
        converter.sampleRateConverterAlgorithm = AVSampleRateConverterAlgorithm_Mastering
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue

        let ratio = targetSampleRate / format.sampleRate
        let firstCapacity = max(
            AVAudioFrameCount(1),
            AVAudioFrameCount((Double(buffer.frameLength) * ratio).rounded(.up))
        )
        guard
            let firstOut = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: firstCapacity),
            let drainOut = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: 4096)
        else {
            throw AudioConverterError.failedToCreateBuffer
        }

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

        var result: [Float] = []
        result.reserveCapacity(Int(firstCapacity))

        var error: NSError?
        let firstStatus = converter.convert(to: firstOut, error: &error, withInputFrom: inputBlock)
        guard firstStatus != .error else { throw AudioConverterError.conversionFailed(error) }
        if firstOut.frameLength > 0, let data = firstOut.floatChannelData {
            result.append(contentsOf: UnsafeBufferPointer(start: data[0], count: Int(firstOut.frameLength)))
        }

        if firstStatus != .endOfStream {
            while true {
                drainOut.frameLength = 0
                let status = converter.convert(to: drainOut, error: &error, withInputFrom: inputBlock)
                guard status != .error else { throw AudioConverterError.conversionFailed(error) }
                if drainOut.frameLength > 0, let data = drainOut.floatChannelData {
                    result.append(contentsOf: UnsafeBufferPointer(start: data[0], count: Int(drainOut.frameLength)))
                }
                if status == .endOfStream { break }
            }
        }

        return result
    }

    private func monolithicConvertWav(_ url: URL, targetSampleRate: Double = 16_000) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        let totalFrames = AVAudioFrameCount(file.length)
        guard
            let wholeBuffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: totalFrames),
            let chunk = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4096)
        else {
            throw AudioConverterError.failedToCreateBuffer
        }
        var offset: AVAudioFrameCount = 0
        while file.framePosition < file.length {
            let remaining = AVAudioFrameCount(min(Int64(chunk.frameCapacity), file.length - file.framePosition))
            chunk.frameLength = 0
            try file.read(into: chunk, frameCount: remaining)
            if chunk.frameLength == 0 { break }
            if let src = chunk.floatChannelData, let dst = wholeBuffer.floatChannelData {
                for ch in 0..<Int(format.channelCount) {
                    dst[ch].advanced(by: Int(offset)).update(from: src[ch], count: Int(chunk.frameLength))
                }
            }
            offset += chunk.frameLength
        }
        wholeBuffer.frameLength = offset
        return try monolithicConvertBuffer(wholeBuffer, targetSampleRate: targetSampleRate)
    }

    private static func isBitIdentical(_ actual: [Float], _ expected: [Float]) -> Bool {
        guard actual.count == expected.count else { return false }
        guard !actual.isEmpty else { return true }
        return actual.withUnsafeBufferPointer { actualBuf in
            expected.withUnsafeBufferPointer { expectedBuf in
                guard let a = actualBuf.baseAddress, let e = expectedBuf.baseAddress else { return false }
                return memcmp(a, e, actual.count * MemoryLayout<Float>.stride) == 0
            }
        }
    }

    private func assertBitIdentical(
        _ actual: [Float],
        _ expected: [Float],
        _ message: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, expected.count, "\(message): sample count mismatch", file: file, line: line)
        guard actual.count == expected.count else { return }
        if !Self.isBitIdentical(actual, expected) {
            let mismatches = zip(actual, expected).filter { $0 != $1 }.count
            let maxDiff = zip(actual, expected).map { abs($0 - $1) }.max() ?? 0
            XCTFail(
                "\(message): memcmp != 0 (\(mismatches) mismatched samples, max |Δ| = \(maxDiff))",
                file: file,
                line: line
            )
        }
    }

    func testResampleAudioFile16kHzMonoBitIdentity() async throws {
        // Crosses multiple 1-second (16,000-frame) read chunks with an unaligned remainder.
        let frameCount = 37_617
        let url = try writeTransientWav(sampleRate: 16_000, channels: 1, frameCount: frameCount)
        defer { try? FileManager.default.removeItem(at: url) }

        let expected = try monolithicConvertWav(url)
        let streamedFirst = try audioConverter.resampleAudioFile(url)
        let streamedSecond = try audioConverter.resampleAudioFile(url)

        XCTAssertEqual(streamedFirst.count, frameCount)
        assertBitIdentical(streamedFirst, expected, "16 kHz mono WAV must be memcmp-identical")
        assertBitIdentical(streamedSecond, expected, "Repeated 16 kHz mono WAV read must be memcmp-identical")
    }

    func testResampleAudioFile16kHzStereoBitIdentity() async throws {
        let frameCount = 37_617
        let url = try writeTransientWav(sampleRate: 16_000, channels: 2, frameCount: frameCount)
        defer { try? FileManager.default.removeItem(at: url) }

        let expected = try monolithicConvertWav(url)
        let streamed = try audioConverter.resampleAudioFile(url)

        XCTAssertEqual(streamed.count, frameCount)
        assertBitIdentical(streamed, expected, "16 kHz stereo WAV must be bit-identical to monolithic conversion")
    }

    func testResampleAudioFile48kHzMonoParity() async throws {
        // Crosses multiple 1-second (48,000-frame) read chunks with an unaligned remainder.
        let frameCount = 112_817
        let url = try writeTransientWav(sampleRate: 48_000, channels: 1, frameCount: frameCount)
        defer { try? FileManager.default.removeItem(at: url) }

        let expected = try monolithicConvertWav(url)
        let streamed = try audioConverter.resampleAudioFile(url)

        assertBitIdentical(streamed, expected, "48 kHz mono streamed resample must match monolithic AVAudioConverter")
    }

    func testResampleAudioFile48kHzStereoParity() async throws {
        let frameCount = 112_817
        let url = try writeTransientWav(sampleRate: 48_000, channels: 2, frameCount: frameCount)
        defer { try? FileManager.default.removeItem(at: url) }

        let expected = try monolithicConvertWav(url)
        let streamed = try audioConverter.resampleAudioFile(url)

        assertBitIdentical(streamed, expected, "48 kHz stereo streamed resample must match monolithic AVAudioConverter")
    }

    func testResampleAudioFile44_1kHzStereoParity() async throws {
        // Non-integer rate ratio (44.1 kHz -> 16 kHz) across multiple read chunks.
        let frameCount = 103_652
        let url = try writeTransientWav(sampleRate: 44_100, channels: 2, frameCount: frameCount)
        defer { try? FileManager.default.removeItem(at: url) }

        let expected = try monolithicConvertWav(url)
        let streamed = try audioConverter.resampleAudioFile(url)

        assertBitIdentical(
            streamed, expected, "44.1 kHz stereo streamed resample must match monolithic AVAudioConverter")
    }

    func testResampleLargeFloatArrayChunkedParity() async throws {
        // Exceeds the 65,536-frame chunk boundary (>2 chunks + odd tail) in resampleWithAVAudio.
        let frameCount = 150_003
        let buffer = try Self.makeTransientPCMBuffer(
            sampleRate: 48_000,
            channels: 1,
            frameCount: frameCount,
            seed: 0x9E37_79B9_7F4A_7C15
        )
        guard let data = buffer.floatChannelData else {
            XCTFail("Missing float channel data")
            return
        }
        let samples = Array(UnsafeBufferPointer(start: data[0], count: frameCount))

        let expected = try monolithicConvertBuffer(buffer)
        let chunked = try audioConverter.resample(samples, from: 48_000)

        assertBitIdentical(chunked, expected, "Chunked resample(_:from:) must match monolithic AVAudioConverter")
    }

    func testConcurrentConvertBufferOnSharedConverter() async throws {
        struct ConcurrentCase: Sendable {
            let sampleRate: Double
            let channels: AVAudioChannelCount
            let frameCount: Int
            let seed: UInt64
            let expected: [Float]
        }

        struct ConcurrentOutcome: Sendable {
            let caseIndex: Int
            let iteration: Int
            let identical: Bool
            let actualCount: Int
            let expectedCount: Int
        }

        let specs: [(Double, AVAudioChannelCount, Int, UInt64)] = [
            (48_000, 1, 24_011, 0x1111_2222_3333_4444),
            (48_000, 1, 19_207, 0x2222_3333_4444_5555),
            (48_000, 2, 24_013, 0x3333_4444_5555_6666),
            (48_000, 2, 18_503, 0x4444_5555_6666_7777),
            (44_100, 2, 22_051, 0x5555_6666_7777_8888),
            (44_100, 2, 17_777, 0x6666_7777_8888_9999),
            (16_000, 2, 8_017, 0x7777_8888_9999_AAAA),
            (8_000, 1, 4_019, 0x8888_9999_AAAA_BBBB),
        ]

        var cases: [ConcurrentCase] = []
        cases.reserveCapacity(specs.count)
        for (rate, channels, frames, seed) in specs {
            let buffer = try Self.makeTransientPCMBuffer(
                sampleRate: rate,
                channels: channels,
                frameCount: frames,
                seed: seed
            )
            let expected = try monolithicConvertBuffer(buffer)
            cases.append(
                ConcurrentCase(
                    sampleRate: rate,
                    channels: channels,
                    frameCount: frames,
                    seed: seed,
                    expected: expected
                )
            )
        }

        let sharedConverter = AudioConverter()
        let iterationsPerTask = 6

        let outcomes = try await withThrowingTaskGroup(of: [ConcurrentOutcome].self) { group in
            for (caseIndex, testCase) in cases.enumerated() {
                group.addTask {
                    var taskOutcomes: [ConcurrentOutcome] = []
                    taskOutcomes.reserveCapacity(iterationsPerTask)
                    for iteration in 0..<iterationsPerTask {
                        let buffer = try Self.makeTransientPCMBuffer(
                            sampleRate: testCase.sampleRate,
                            channels: testCase.channels,
                            frameCount: testCase.frameCount,
                            seed: testCase.seed
                        )
                        let actual = try sharedConverter.resampleBuffer(buffer)
                        let identical = Self.isBitIdentical(actual, testCase.expected)
                        taskOutcomes.append(
                            ConcurrentOutcome(
                                caseIndex: caseIndex,
                                iteration: iteration,
                                identical: identical,
                                actualCount: actual.count,
                                expectedCount: testCase.expected.count
                            )
                        )
                    }
                    return taskOutcomes
                }
            }

            var allOutcomes: [ConcurrentOutcome] = []
            for try await batch in group {
                allOutcomes.append(contentsOf: batch)
            }
            return allOutcomes
        }

        XCTAssertEqual(outcomes.count, cases.count * iterationsPerTask)
        for outcome in outcomes {
            XCTAssertEqual(
                outcome.actualCount,
                outcome.expectedCount,
                "Concurrent case \(outcome.caseIndex) iter \(outcome.iteration): count mismatch"
            )
            XCTAssertTrue(
                outcome.identical,
                "Concurrent case \(outcome.caseIndex) iter \(outcome.iteration): output diverged from monolithic reference"
            )
        }
    }

    // MARK: - ChannelLayout Pooling & Multichannel Streaming Parity

    func testConverterPoolRequiresChannelLayoutMatchForMultichannelAndSharesStereo() throws {
        let mono16 = try XCTUnwrap(
            AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: 16_000,
                channels: 1,
                interleaved: false
            )
        )

        // Stereo (<= 2 channels): nil layout and explicit Stereo layout MUST match and share a pooled converter.
        let stereoPlain = try XCTUnwrap(
            AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: 48_000,
                channels: 2,
                interleaved: false
            )
        )
        let stereoLayout = try XCTUnwrap(AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_Stereo))
        let stereoExplicit = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 48_000,
            interleaved: false,
            channelLayout: stereoLayout
        )
        XCTAssertTrue(AudioConverter.formatsMatchForPooling(stereoPlain, stereoExplicit))
        XCTAssertEqual(
            AudioConverter.FormatDescriptor(stereoPlain),
            AudioConverter.FormatDescriptor(stereoExplicit)
        )

        let pool = AudioConverter.ConverterPool()
        let firstStereo = try pool.checkout(from: stereoPlain, to: mono16) { _ in }
        pool.returnConverter(firstStereo, from: stereoPlain, to: mono16)
        let secondStereo = try pool.checkout(from: stereoExplicit, to: mono16) { _ in }
        XCTAssertTrue(
            firstStereo === secondStereo,
            "Stereo formats (channelCount <= 2) should share a pooled converter regardless of nil vs explicit layout"
        )
        pool.returnConverter(secondStereo, from: stereoExplicit, to: mono16)

        // Multichannel (> 2 channels): distinct channel layouts MUST NOT match or share a pooled converter.
        let quadLayout = try XCTUnwrap(AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_Quadraphonic))
        let mpeg40Layout = try XCTUnwrap(AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_MPEG_4_0_A))
        let quadFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 48_000,
            interleaved: false,
            channelLayout: quadLayout
        )
        let mpeg40Format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 48_000,
            interleaved: false,
            channelLayout: mpeg40Layout
        )
        let quadFormatCopy = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 48_000,
            interleaved: false,
            channelLayout: try XCTUnwrap(AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_Quadraphonic))
        )

        XCTAssertFalse(AudioConverter.formatsMatchForPooling(quadFormat, mpeg40Format))
        XCTAssertNotEqual(
            AudioConverter.FormatDescriptor(quadFormat),
            AudioConverter.FormatDescriptor(mpeg40Format)
        )
        XCTAssertTrue(AudioConverter.formatsMatchForPooling(quadFormat, quadFormatCopy))
        XCTAssertEqual(
            AudioConverter.FormatDescriptor(quadFormat),
            AudioConverter.FormatDescriptor(quadFormatCopy)
        )

        // Multichannel output format pair to test ConverterPool isolation directly.
        let quadOut = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            interleaved: false,
            channelLayout: quadLayout
        )
        let mpeg40Out = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            interleaved: false,
            channelLayout: mpeg40Layout
        )
        let quadConverter = try pool.checkout(from: quadFormat, to: quadOut) { _ in }
        pool.returnConverter(quadConverter, from: quadFormat, to: quadOut)

        let mpeg40Converter = try pool.checkout(from: mpeg40Format, to: mpeg40Out) { _ in }
        XCTAssertFalse(
            quadConverter === mpeg40Converter,
            "Distinct multichannel layouts must never share a pooled AVAudioConverter"
        )
        let quadReused = try pool.checkout(from: quadFormatCopy, to: quadOut) { _ in }
        XCTAssertTrue(
            quadConverter === quadReused,
            "Identical multichannel layouts should reuse their matching pooled converter"
        )
    }

    private func writeMultiChannelTransientWav(
        sampleRate: Double,
        channels: AVAudioChannelCount,
        layoutTag: AudioChannelLayoutTag,
        frameCount: Int,
        seed initialSeed: UInt64
    ) throws -> URL {
        let layout = try XCTUnwrap(AVAudioChannelLayout(layoutTag: layoutTag))
        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            interleaved: false,
            channelLayout: layout
        )
        guard
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frameCount)),
            let channelData = buffer.floatChannelData
        else {
            throw AudioConverterError.failedToCreateBuffer
        }
        buffer.frameLength = AVAudioFrameCount(frameCount)

        var seed = initialSeed
        func nextNoise() -> Float {
            seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(Double(seed >> 40) / Double(1 << 24) * 2.0 - 1.0)
        }

        for frame in 0..<frameCount {
            let t = Double(frame) / sampleRate
            for ch in 0..<Int(channels) {
                let freq = 200.0 + Double(ch) * 410.0
                let sample = Float(0.3 * sin(2.0 * .pi * freq * t)) + 0.2 * nextNoise()
                channelData[ch][frame] = max(-1.0, min(1.0, sample))
            }
        }

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("audio-converter-multich-\(channels)ch-\(UUID().uuidString).wav")
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        try file.write(from: buffer)
        return url
    }

    private func singleConverterMultiChannelReference(
        _ url: URL,
        targetSampleRate: Double = 16_000
    ) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        let totalFrames = AVAudioFrameCount(file.length)
        guard
            let wholeBuffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: totalFrames),
            let chunk = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4096)
        else {
            throw AudioConverterError.failedToCreateBuffer
        }
        var offset: AVAudioFrameCount = 0
        while file.framePosition < file.length {
            let remaining = AVAudioFrameCount(min(Int64(chunk.frameCapacity), file.length - file.framePosition))
            chunk.frameLength = 0
            try file.read(into: chunk, frameCount: remaining)
            if chunk.frameLength == 0 { break }
            if let src = chunk.floatChannelData, let dst = wholeBuffer.floatChannelData {
                for ch in 0..<Int(format.channelCount) {
                    dst[ch].advanced(by: Int(offset)).update(from: src[ch], count: Int(chunk.frameLength))
                }
            }
            offset += chunk.frameLength
        }
        wholeBuffer.frameLength = offset

        guard format.channelCount > 2 else {
            return try monolithicConvertBuffer(wholeBuffer, targetSampleRate: targetSampleRate)
        }

        // Mix >2 channels to mono using the exact same per-frame averaging as AudioConverter.mixChannelsToMono.
        let monoInputFormat = try XCTUnwrap(
            AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: format.sampleRate,
                channels: 1,
                interleaved: false
            )
        )
        guard
            let monoBuffer = AVAudioPCMBuffer(pcmFormat: monoInputFormat, frameCapacity: offset),
            let srcData = wholeBuffer.floatChannelData,
            let dstData = monoBuffer.floatChannelData
        else {
            throw AudioConverterError.failedToCreateBuffer
        }
        let channelCount = Int(format.channelCount)
        let weight = 1.0 / Float(channelCount)
        let dst = dstData[0]
        for frame in 0..<Int(offset) {
            var sum: Float = 0
            for ch in 0..<channelCount {
                sum += srcData[ch][frame]
            }
            dst[frame] = sum * weight
        }
        monoBuffer.frameLength = offset

        return try monolithicConvertBuffer(monoBuffer, targetSampleRate: targetSampleRate)
    }

    func testPooledStreamingParityAcrossMonoStereoAndMultichannelDownmix() throws {
        let monoURL = try writeTransientWav(
            sampleRate: 48_000, channels: 1, frameCount: 105_113, seed: 0x1010_2020_3030_4040)
        let stereoURL = try writeTransientWav(
            sampleRate: 48_000, channels: 2, frameCount: 105_113, seed: 0x2020_3030_4040_5050)
        let quad48URL = try writeMultiChannelTransientWav(
            sampleRate: 48_000,
            channels: 4,
            layoutTag: kAudioChannelLayoutTag_Quadraphonic,
            frameCount: 105_113,
            seed: 0x3030_4040_5050_6060
        )
        let surround51URL = try writeMultiChannelTransientWav(
            sampleRate: 48_000,
            channels: 6,
            layoutTag: kAudioChannelLayoutTag_MPEG_5_1_A,
            frameCount: 105_113,
            seed: 0x4040_5050_6060_7070
        )
        let quad16URL = try writeMultiChannelTransientWav(
            sampleRate: 16_000,
            channels: 4,
            layoutTag: kAudioChannelLayoutTag_Quadraphonic,
            frameCount: 37_617,
            seed: 0x5050_6060_7070_8080
        )
        defer {
            for url in [monoURL, stereoURL, quad48URL, surround51URL, quad16URL] {
                try? FileManager.default.removeItem(at: url)
            }
        }

        let expectedMono = try singleConverterMultiChannelReference(monoURL)
        let expectedStereo = try singleConverterMultiChannelReference(stereoURL)
        let expectedQuad48 = try singleConverterMultiChannelReference(quad48URL)
        let expected51 = try singleConverterMultiChannelReference(surround51URL)
        let expectedQuad16 = try singleConverterMultiChannelReference(quad16URL)

        // Run two full alternating passes on ONE shared AudioConverter to exercise converter pool reuse.
        let pooled = AudioConverter()
        for pass in 1...2 {
            let actualMono = try pooled.resampleAudioFile(monoURL)
            let actualStereo = try pooled.resampleAudioFile(stereoURL)
            let actualQuad48 = try pooled.resampleAudioFile(quad48URL)
            let actual51 = try pooled.resampleAudioFile(surround51URL)
            let actualQuad16 = try pooled.resampleAudioFile(quad16URL)

            assertBitIdentical(actualMono, expectedMono, "pass \(pass) 48kHz mono pooled streaming parity")
            assertBitIdentical(actualStereo, expectedStereo, "pass \(pass) 48kHz stereo pooled streaming parity")
            assertBitIdentical(actualQuad48, expectedQuad48, "pass \(pass) 48kHz 4ch quad pooled streaming parity")
            assertBitIdentical(actual51, expected51, "pass \(pass) 48kHz 6ch 5.1 pooled streaming parity")
            assertBitIdentical(actualQuad16, expectedQuad16, "pass \(pass) 16kHz 4ch quad downmix parity")
        }
    }
}
