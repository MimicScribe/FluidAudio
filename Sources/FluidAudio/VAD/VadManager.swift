import AVFoundation
import Accelerate
@preconcurrency import CoreML
import Foundation
import OSLog

/// VAD Manager using the trained Silero VAD model
///
/// **Beta Status**: This VAD implementation is currently in beta.
/// While it performs well in testing environments,
/// it has not been extensively tested in production environments.
/// Use with caution in production applications.
///
public actor VadManager {

    private let logger = AppLogger(category: "VadManager")
    public let config: VadConfig
    private let audioConverter: AudioConverter = AudioConverter()

    /// Model expects 4096 new samples (256ms at 16kHz) plus 64-sample context (total 4160)
    public static let chunkSize = 4096
    private static let contextSize = VadState.contextLength
    private static let stateSize = 128
    private static let modelInputSize = chunkSize + contextSize
    public static let sampleRate = 16000

    private struct OutputNames {
        let vadOutput: String?
        let newHiddenState: String?
        let newCellState: String?
    }

    private struct OutputBackings {
        let vadOutputName: String
        let newHiddenStateName: String
        let newCellStateName: String
        let vadOutputArray: MLMultiArray
        /// `options[0]` backs bank 1 outputs; `options[1]` backs bank 0 outputs (zero input/output aliasing).
        let options: [MLPredictionOptions]
    }

    private struct InferenceResources {
        let audioArray: MLMultiArray
        /// Two distinct state banks (`bank 0`, `bank 1`) for alias-free ping-pong execution.
        let hiddenArrays: [MLMultiArray]
        let cellArrays: [MLMultiArray]
        /// `providers[0]` binds bank 0 inputs; `providers[1]` binds bank 1 inputs.
        let providers: [MLDictionaryFeatureProvider]
        let outputNames: OutputNames
        let outputBackings: OutputBackings?
    }

    private var vadModel: MLModel?
    private var inferenceResources: InferenceResources?
    internal let outputBackingsPolicy = OutputBackingsPolicy()

    public var isAvailable: Bool {
        return vadModel != nil
    }

    // MARK: - Main processing API

    /// Process an entire audio source from a file URL.
    /// Automatically converts the audio to 16kHz mono Float32 and processes in 4096-sample chunks (256ms).
    /// ```swift
    /// let manager = try await VadManager()
    /// let results = try await manager.process(audioURL)
    /// ```
    /// - Parameter url: Audio file URL
    /// - Returns: Array of per-chunk VAD results
    public func process(_ url: URL) async throws -> [VadResult] {
        let samples = try audioConverter.resampleAudioFile(url)
        return try await processAudioSamples(samples)
    }

    /// Process an entire in-memory audio buffer.
    /// Automatically converts the buffer to 16kHz mono Float32 and processes in 4096-sample chunks (256ms).
    /// ```swift
    /// let buffer: AVAudioPCMBuffer = ...
    /// let manager = try await VadManager()
    /// let results = try await manager.process(buffer)
    /// ```
    /// - Parameter audioBuffer: Source buffer in any format
    /// - Returns: Array of per-chunk VAD results
    public func process(_ audioBuffer: AVAudioPCMBuffer) async throws -> [VadResult] {
        let samples = try audioConverter.resampleBuffer(audioBuffer)
        return try await processAudioSamples(samples)
    }

    /// Process raw 16kHz mono samples.
    /// Processes audio in 4096-sample chunks (256ms at 16kHz).
    /// ```swift
    /// let samples = try AudioConverter().resampleAudioFile(audioURL)
    /// let manager = try await VadManager()
    /// let results = try await manager.process(samples)
    /// let rtfx = (Double(samples.count) / Double(VadManager.sampleRate)) /
    ///     results.reduce(0) { $0 + $1.processingTime }
    /// ```
    /// - Parameter samples: Audio samples (must be 16kHz, mono)
    /// - Returns: Array of per-chunk VAD results
    public func process(_ samples: [Float]) async throws -> [VadResult] {
        return try await processAudioSamples(samples)
    }

    /// Process raw 16kHz mono samples and return per-chunk speech probabilities without per-chunk state copies.
    /// Processes audio in 4096-sample chunks (256ms at 16kHz), starting from `VadState.initial()`.
    /// - Parameter samples: Audio samples (must be 16kHz, mono)
    /// - Returns: Array of per-chunk VAD probabilities
    public func processProbabilities(_ samples: [Float]) async throws -> [Float] {
        return try processProbabilitiesBatch(samples[...], state: VadState.initial()).probabilities
    }

    /// Initialize with configuration
    public init(
        config: VadConfig = .default,
        progressHandler: ProgressHandler? = nil
    ) async throws {
        self.config = config

        let startTime = Date()

        // Load the unified model
        try await loadUnifiedModel(progressHandler: progressHandler)

        let totalInitTime = Date().timeIntervalSince(startTime)
        logger.info("VAD system initialized in \(String(format: "%.2f", totalInitTime))s")
    }

    /// Internal initializer for logic-only use (e.g., unit tests) that avoids model loading.
    /// This allows calling segmentation helpers without performing any model I/O.
    internal init(skipModelLoading: Bool, config: VadConfig = .default) {
        self.config = config
        self.vadModel = nil
        self.inferenceResources = nil
        self.outputBackingsPolicy.reset()
        logger.info("VAD initialized in logic-only mode (no model loaded)")
    }

    /// Initialize with pre-loaded model
    public init(config: VadConfig = .default, vadModel: MLModel) {
        self.config = config
        self.vadModel = vadModel
        self.inferenceResources = Self.makeInferenceResources(for: vadModel, logger: logger)
        self.outputBackingsPolicy.reset()
        logger.info("VAD initialized with provided model")
    }

    /// Initialize from directory
    public init(
        config: VadConfig = .default,
        modelDirectory: URL,
        progressHandler: ProgressHandler? = nil
    ) async throws {
        self.config = config

        let startTime = Date()
        try await loadUnifiedModel(from: modelDirectory, progressHandler: progressHandler)

        let totalInitTime = Date().timeIntervalSince(startTime)
        logger.info("VAD system initialized in \(String(format: "%.2f", totalInitTime))s")
    }

    private func loadUnifiedModel(
        from directory: URL? = nil,
        progressHandler: ProgressHandler? = nil
    ) async throws {
        let baseDirectory = directory ?? getDefaultBaseDirectory()

        // Use ModelHub to load the model (handles downloading if needed)
        let models = try await ModelHub.loadModels(
            .vad,
            modelNames: Array(ModelNames.VAD.requiredModels),
            directory: baseDirectory.appendingPathComponent("Models"),
            computeUnits: config.computeUnits,
            progressHandler: progressHandler
        )

        // Get the VAD model
        guard let vadModel = models[ModelNames.VAD.sileroVadFile] else {
            logger.error("Failed to load VAD model from downloaded models")
            throw VadError.modelLoadingFailed
        }

        self.vadModel = vadModel
        self.inferenceResources = Self.makeInferenceResources(for: vadModel, logger: logger)
        self.outputBackingsPolicy.reset()
        logger.info("VAD model loaded successfully")
    }

    private static func makeInferenceResources(
        for model: MLModel,
        logger: AppLogger
    ) -> InferenceResources? {
        let outputDescriptions = model.modelDescription.outputDescriptionsByName
        let vadOutputName = resolveOutputName(in: outputDescriptions, matchingSubstrings: ["vad_output"])
        let newHiddenStateName = resolveOutputName(
            in: outputDescriptions, matchingSubstrings: ["new_hidden_state"]
        )
        let newCellStateName = resolveOutputName(
            in: outputDescriptions, matchingSubstrings: ["new_cell_state"]
        )
        let outputNames = OutputNames(
            vadOutput: vadOutputName,
            newHiddenState: newHiddenStateName,
            newCellState: newCellStateName
        )

        do {
            let audioShape: [NSNumber] = [1, NSNumber(value: Self.modelInputSize)]
            let stateShape: [NSNumber] = [1, NSNumber(value: Self.stateSize)]

            // Plain contiguous MLMultiArrays for CoreML compatibility with outputBackings
            let audioArray = try MLMultiArray(shape: audioShape, dataType: .float32)
            let hidden0 = try MLMultiArray(shape: stateShape, dataType: .float32)
            let hidden1 = try MLMultiArray(shape: stateShape, dataType: .float32)
            let cell0 = try MLMultiArray(shape: stateShape, dataType: .float32)
            let cell1 = try MLMultiArray(shape: stateShape, dataType: .float32)

            let provider0 = try MLDictionaryFeatureProvider(dictionary: [
                "audio_input": audioArray,
                "hidden_state": hidden0,
                "cell_state": cell0,
            ])
            let provider1 = try MLDictionaryFeatureProvider(dictionary: [
                "audio_input": audioArray,
                "hidden_state": hidden1,
                "cell_state": cell1,
            ])

            // Enable all-outputs outputBackings only when the model has exactly 3 float32 multiArray outputs
            // matching expected shapes, backing bank 0 -> bank 1 and bank 1 -> bank 0 (zero aliasing).
            var outputBackings: OutputBackings?
            if outputDescriptions.count == 3,
                let vadName = vadOutputName,
                let hiddenName = newHiddenStateName,
                let cellName = newCellStateName,
                vadName != hiddenName,
                vadName != cellName,
                hiddenName != cellName,
                let vadConstraint = outputDescriptions[vadName]?.multiArrayConstraint,
                let hiddenConstraint = outputDescriptions[hiddenName]?.multiArrayConstraint,
                let cellConstraint = outputDescriptions[cellName]?.multiArrayConstraint,
                vadConstraint.dataType == .float32,
                hiddenConstraint.dataType == .float32,
                cellConstraint.dataType == .float32,
                hiddenConstraint.shape.map(\.intValue) == [1, Self.stateSize],
                cellConstraint.shape.map(\.intValue) == [1, Self.stateSize]
            {
                let vadDims = vadConstraint.shape.map(\.intValue)
                if !vadDims.isEmpty && vadDims.allSatisfy({ $0 > 0 }) {
                    let vadShape = vadDims.map { NSNumber(value: $0) }
                    if let vadOutputArray = try? MLMultiArray(shape: vadShape, dataType: .float32),
                        vadOutputArray.count >= 1
                    {
                        let options0 = MLPredictionOptions()
                        options0.outputBackings = [
                            vadName: vadOutputArray,
                            hiddenName: hidden1,
                            cellName: cell1,
                        ]
                        let options1 = MLPredictionOptions()
                        options1.outputBackings = [
                            vadName: vadOutputArray,
                            hiddenName: hidden0,
                            cellName: cell0,
                        ]
                        outputBackings = OutputBackings(
                            vadOutputName: vadName,
                            newHiddenStateName: hiddenName,
                            newCellStateName: cellName,
                            vadOutputArray: vadOutputArray,
                            options: [options0, options1]
                        )
                    }
                }
            }

            return InferenceResources(
                audioArray: audioArray,
                hiddenArrays: [hidden0, hidden1],
                cellArrays: [cell0, cell1],
                providers: [provider0, provider1],
                outputNames: outputNames,
                outputBackings: outputBackings
            )
        } catch {
            logger.error("Failed to allocate VAD inference buffers: \(error)")
            return nil
        }
    }

    private static func resolveOutputName(
        in descriptions: [String: MLFeatureDescription],
        matchingSubstrings substrings: [String]
    ) -> String? {
        for name in substrings {
            if let description = descriptions[name], description.type == .multiArray {
                return name
            }
        }
        let sortedNames = descriptions.keys.sorted()
        for substring in substrings {
            let target = substring.lowercased()
            if let name = sortedNames.first(where: {
                $0.lowercased().contains(target) && descriptions[$0]?.type == .multiArray
            }) {
                return name
            }
        }
        return nil
    }

    private static func copyPadded(
        _ source: [Float],
        into destination: UnsafeMutablePointer<Float>,
        count expectedCount: Int
    ) {
        let copyCount = min(source.count, expectedCount)
        if copyCount > 0 {
            source.withUnsafeBufferPointer { src in
                if let base = src.baseAddress {
                    destination.update(from: base, count: copyCount)
                }
            }
        }
        if copyCount < expectedCount {
            vDSP_vclr(destination.advanced(by: copyCount), 1, vDSP_Length(expectedCount - copyCount))
        }
    }

    private static func copyChunkPadded(
        _ source: ArraySlice<Float>,
        into destination: UnsafeMutablePointer<Float>,
        count expectedCount: Int
    ) {
        let validCount = min(source.count, expectedCount)
        var lastSample: Float = 0.0
        if validCount > 0 {
            source.withUnsafeBufferPointer { src in
                if let base = src.baseAddress {
                    destination.update(from: base, count: validCount)
                    lastSample = base[validCount - 1]
                }
            }
        }
        if validCount < expectedCount {
            vDSP_vfill(
                &lastSample,
                destination.advanced(by: validCount),
                1,
                vDSP_Length(expectedCount - validCount)
            )
        }
    }

    private func getDefaultBaseDirectory() -> URL {
        let appSupport = FileManager.default.urls(
            for: .applicationSupportDirectory, in: .userDomainMask
        ).first!
        return appSupport.appendingPathComponent("FluidAudio", isDirectory: true)
    }

    /// Check if audio chunk is completely silent (all zeros or below threshold)
    private func isSilentAudio(_ audioChunk: [Float]) -> Bool {
        let silenceThreshold: Float = 1e-10
        return audioChunk.allSatisfy { abs($0) <= silenceThreshold }
    }

    internal func processChunk(_ audioChunk: [Float], inputState: VadState? = nil) async throws -> VadResult {
        try processChunkSlice(audioChunk[...], inputState: inputState)
    }

    private func processChunkSlice(
        _ audioChunk: ArraySlice<Float>,
        inputState: VadState? = nil
    ) throws -> VadResult {
        guard let loadedModel = vadModel else {
            throw VadError.notInitialized
        }

        let processingStartTime = Date()

        // Use input state or create initial state
        let currentState = inputState ?? VadState.initial()

        // Process through unified model (repeat-last padding / truncation handled directly in audioArray)
        let (rawProbability, newHiddenState, newCellState, nextContext) = try processUnifiedModel(
            audioChunk,
            inputState: currentState,
            model: loadedModel
        )
        let outputState = VadState(
            hiddenState: newHiddenState,
            cellState: newCellState,
            context: nextContext
        )
        let processingTime = Date().timeIntervalSince(processingStartTime)

        return VadResult(
            probability: rawProbability,
            isVoiceActive: rawProbability >= config.defaultThreshold,
            processingTime: processingTime,
            outputState: outputState
        )
    }

    private func processUnifiedModel(
        _ audioChunk: ArraySlice<Float>,
        inputState: VadState,
        model: MLModel
    ) throws -> (Float, [Float], [Float], [Float]) {
        guard let resources = inferenceResources else {
            throw VadError.modelProcessingFailed("VAD inference buffers are not initialized")
        }

        do {
            let result: (Float, [Float], [Float], [Float]) = try autoreleasepool {
                let audioPointer = resources.audioArray.dataPointer.assumingMemoryBound(to: Float.self)
                let chunkDestination = audioPointer.advanced(by: Self.contextSize)

                // Populate audio input (64-sample context followed by 4096-sample chunk)
                Self.copyPadded(inputState.context, into: audioPointer, count: Self.contextSize)
                Self.copyChunkPadded(audioChunk, into: chunkDestination, count: Self.chunkSize)

                // Next 64-sample context is the tail of the padded 4096-sample chunk
                let nextContext = Array(
                    UnsafeBufferPointer(
                        start: audioPointer.advanced(by: Self.chunkSize),
                        count: Self.contextSize
                    )
                )

                // Populate recurrent state inputs into bank 0 (no redundant vDSP_vclr before full copies)
                Self.copyPadded(
                    inputState.hiddenState,
                    into: resources.hiddenArrays[0].dataPointer.assumingMemoryBound(to: Float.self),
                    count: Self.stateSize
                )
                Self.copyPadded(
                    inputState.cellState,
                    into: resources.cellArrays[0].dataPointer.assumingMemoryBound(to: Float.self),
                    count: Self.stateSize
                )

                // Run prediction using providers[0] + options[0] (writes into bank 1 — zero aliasing)
                let (vadOutputArray, newHiddenStateArray, newCellStateArray) = try runPrediction(
                    model: model,
                    resources: resources,
                    inputBank: 0
                )

                guard vadOutputArray.count >= 1 else {
                    throw VadError.modelProcessingFailed("Empty VAD probability output")
                }
                guard
                    newHiddenStateArray.count >= Self.stateSize,
                    newCellStateArray.count >= Self.stateSize
                else {
                    throw VadError.modelProcessingFailed("Unexpected VAD state output size")
                }

                // Extract probability value (flatten the 1x1x1 output)
                let vadOutputPointer = vadOutputArray.dataPointer.assumingMemoryBound(to: Float.self)
                let probability = vadOutputPointer[0]

                // Convert output states back to arrays
                let newHiddenPointer = newHiddenStateArray.dataPointer.assumingMemoryBound(to: Float.self)
                let newHiddenState = Array(
                    UnsafeBufferPointer(
                        start: newHiddenPointer,
                        count: Self.stateSize
                    )
                )

                let newCellPointer = newCellStateArray.dataPointer.assumingMemoryBound(to: Float.self)
                let newCellState = Array(
                    UnsafeBufferPointer(
                        start: newCellPointer,
                        count: Self.stateSize
                    )
                )
                return (probability, newHiddenState, newCellState, nextContext)
            }

            return result

        } catch let vadError as VadError {
            throw vadError
        } catch {
            logger.error("Model processing failed: \(error)")
            throw VadError.modelProcessingFailed(error.localizedDescription)
        }
    }

    internal func processProbabilitiesBatch(
        _ samples: ArraySlice<Float>,
        state: VadState
    ) throws -> (probabilities: [Float], state: VadState) {
        guard !samples.isEmpty else {
            return ([], state)
        }
        guard let loadedModel = vadModel else {
            throw VadError.notInitialized
        }
        guard let resources = inferenceResources else {
            throw VadError.modelProcessingFailed("VAD inference buffers are not initialized")
        }

        // Copy initial LSTM state into bank 0 ONCE on entry
        Self.copyPadded(
            state.hiddenState,
            into: resources.hiddenArrays[0].dataPointer.assumingMemoryBound(to: Float.self),
            count: Self.stateSize
        )
        Self.copyPadded(
            state.cellState,
            into: resources.cellArrays[0].dataPointer.assumingMemoryBound(to: Float.self),
            count: Self.stateSize
        )

        // Maintain a local 64-sample context buffer initialized from input state
        var context = [Float](repeating: 0.0, count: Self.contextSize)
        context.withUnsafeMutableBufferPointer { ctxBuf in
            if let ctxBase = ctxBuf.baseAddress {
                Self.copyPadded(state.context, into: ctxBase, count: Self.contextSize)
            }
        }

        let sampleCount = samples.count
        let chunkCount = (sampleCount + Self.chunkSize - 1) / Self.chunkSize
        var probabilities: [Float] = []
        probabilities.reserveCapacity(chunkCount)

        var bank = 0

        do {
            try samples.withUnsafeBufferPointer { sampleBuffer in
                guard let sampleBase = sampleBuffer.baseAddress else {
                    return
                }

                for offset in stride(from: 0, to: sampleCount, by: Self.chunkSize) {
                    let validCount = min(Self.chunkSize, sampleCount - offset)
                    let nextBank = 1 - bank

                    let probability: Float = try autoreleasepool {
                        let audioPointer = resources.audioArray.dataPointer.assumingMemoryBound(to: Float.self)
                        let chunkDestination = audioPointer.advanced(by: Self.contextSize)
                        let nextContextSource = audioPointer.advanced(by: Self.chunkSize)

                        // Fill 64-sample context prefix
                        context.withUnsafeBufferPointer { ctxBuf in
                            if let ctxBase = ctxBuf.baseAddress {
                                audioPointer.update(from: ctxBase, count: Self.contextSize)
                            }
                        }

                        // Fill 4096-sample audio chunk (repeat-last padding on trailing partial chunk)
                        chunkDestination.update(from: sampleBase.advanced(by: offset), count: validCount)
                        if validCount < Self.chunkSize {
                            var lastSample = sampleBase[offset + validCount - 1]
                            vDSP_vfill(
                                &lastSample,
                                chunkDestination.advanced(by: validCount),
                                1,
                                vDSP_Length(Self.chunkSize - validCount)
                            )
                        }

                        // Capture last 64 samples of the (padded) chunk for next chunk / exit state
                        context.withUnsafeMutableBufferPointer { ctxBuf in
                            if let ctxBase = ctxBuf.baseAddress {
                                ctxBase.update(from: nextContextSource, count: Self.contextSize)
                            }
                        }

                        // Run prediction ping-ponging bank -> nextBank (zero [Float] state copies between chunks)
                        let (vadOutputArray, newHiddenStateArray, newCellStateArray) = try runPrediction(
                            model: loadedModel,
                            resources: resources,
                            inputBank: bank
                        )

                        guard vadOutputArray.count >= 1 else {
                            throw VadError.modelProcessingFailed("Empty VAD probability output")
                        }
                        guard
                            newHiddenStateArray.count >= Self.stateSize,
                            newCellStateArray.count >= Self.stateSize
                        else {
                            throw VadError.modelProcessingFailed("Unexpected VAD state output size")
                        }

                        // When CoreML honors outputBackings, newHidden/newCell already reside in nextBank.
                        // Copy only if unbacked or if CoreML returned a separate buffer.
                        let targetHidden = resources.hiddenArrays[nextBank]
                        if newHiddenStateArray.dataPointer != targetHidden.dataPointer {
                            targetHidden.dataPointer.assumingMemoryBound(to: Float.self).update(
                                from: newHiddenStateArray.dataPointer.assumingMemoryBound(to: Float.self),
                                count: Self.stateSize
                            )
                        }

                        let targetCell = resources.cellArrays[nextBank]
                        if newCellStateArray.dataPointer != targetCell.dataPointer {
                            targetCell.dataPointer.assumingMemoryBound(to: Float.self).update(
                                from: newCellStateArray.dataPointer.assumingMemoryBound(to: Float.self),
                                count: Self.stateSize
                            )
                        }

                        return vadOutputArray.dataPointer.assumingMemoryBound(to: Float.self)[0]
                    }

                    probabilities.append(probability)
                    bank = nextBank
                }
            }
        } catch let vadError as VadError {
            throw vadError
        } catch {
            logger.error("Model processing failed: \(error)")
            throw VadError.modelProcessingFailed(error.localizedDescription)
        }

        // Copy final bank[bank] LSTM state back out to VadState ONCE on exit
        let finalHiddenPointer = resources.hiddenArrays[bank].dataPointer.assumingMemoryBound(to: Float.self)
        let finalHiddenState = Array(
            UnsafeBufferPointer(start: finalHiddenPointer, count: Self.stateSize)
        )
        let finalCellPointer = resources.cellArrays[bank].dataPointer.assumingMemoryBound(to: Float.self)
        let finalCellState = Array(
            UnsafeBufferPointer(start: finalCellPointer, count: Self.stateSize)
        )

        let outputState = VadState(
            hiddenState: finalHiddenState,
            cellState: finalCellState,
            context: context
        )
        return (probabilities: probabilities, state: outputState)
    }

    private func runPrediction(
        model: MLModel,
        resources: InferenceResources,
        inputBank: Int
    ) throws -> (vadOutput: MLMultiArray, newHidden: MLMultiArray, newCell: MLMultiArray) {
        let provider = resources.providers[inputBank]
        let output: MLFeatureProvider
        if let backings = resources.outputBackings {
            let logger = self.logger
            output = try outputBackingsPolicy.attempt(
                backed: {
                    try model.prediction(from: provider, options: backings.options[inputBank])
                },
                unbacked: {
                    try model.prediction(from: provider)
                },
                onBackingFallback: { errorDescription, failures, disabled in
                    if disabled {
                        logger.warning(
                            "VAD outputBackings permanently disabled after \(failures) consecutive failures (\(errorDescription)); retried without outputBackings"
                        )
                    } else {
                        logger.warning(
                            "VAD outputBackings failure \(failures)/\(OutputBackingsPolicy.maxConsecutiveBackingFailures) (\(errorDescription)); retried without outputBackings"
                        )
                    }
                }
            )
        } else {
            output = try model.prediction(from: provider)
        }

        guard
            let vadOutputArray = extractOutput(
                from: output,
                cachedName: resources.outputNames.vadOutput,
                fallbackSubstrings: ["vad_output"]
            )
        else {
            logger.error("No vad output found")
            throw VadError.modelProcessingFailed("No VAD output")
        }

        guard
            let newHiddenStateArray = extractOutput(
                from: output,
                cachedName: resources.outputNames.newHiddenState,
                fallbackSubstrings: ["new_hidden_state"]
            )
        else {
            logger.error("No new hidden state output found")
            throw VadError.modelProcessingFailed("No new hidden state output")
        }

        guard
            let newCellStateArray = extractOutput(
                from: output,
                cachedName: resources.outputNames.newCellState,
                fallbackSubstrings: ["new_cell_state"]
            )
        else {
            logger.error("No new cell state output found")
            throw VadError.modelProcessingFailed("No new cell state output")
        }

        return (vadOutputArray, newHiddenStateArray, newCellStateArray)
    }

    private func extractOutput(
        from provider: MLFeatureProvider,
        cachedName: String?,
        fallbackSubstrings: [String]
    ) -> MLMultiArray? {
        if let name = cachedName,
            let value = provider.featureValue(for: name)?.multiArrayValue
        {
            return value
        }
        return featureValue(in: provider, matchingSubstrings: fallbackSubstrings)
    }

    private func featureValue(
        in provider: MLFeatureProvider,
        matchingSubstrings substrings: [String]
    ) -> MLMultiArray? {
        for name in substrings {
            if let value = provider.featureValue(for: name)?.multiArrayValue {
                return value
            }
        }
        for substring in substrings {
            let target = substring.lowercased()
            if let name = provider.featureNames.first(where: { $0.lowercased().contains(target) }) {
                if let value = provider.featureValue(for: name)?.multiArrayValue {
                    return value
                }
            }
        }
        return nil
    }

    /// Process audio samples using adaptive batch processing for optimal performance
    internal func processAudioSamples(_ audioData: [Float]) async throws -> [VadResult] {
        guard !audioData.isEmpty else {
            return []
        }

        let chunkCount = (audioData.count + Self.chunkSize - 1) / Self.chunkSize
        var results: [VadResult] = []
        results.reserveCapacity(chunkCount)
        var currentState = VadState.initial()

        for i in stride(from: 0, to: audioData.count, by: Self.chunkSize) {
            let endIndex = min(i + Self.chunkSize, audioData.count)
            let result = try processChunkSlice(audioData[i..<endIndex], inputState: currentState)
            results.append(result)
            currentState = result.outputState
        }

        return results
    }

    /// Get current configuration
    public var currentConfig: VadConfig {
        return config
    }
}
