import Foundation
import os

/// Bounded FIFO async channel providing backpressure between a producer and consumer.
///
/// Used by `OfflineDiarizerManager.prepare(...)` so segmentation cannot run arbitrarily
/// far ahead of embedding extraction, bounding peak live chunk memory while preserving
/// exact structured-concurrency cancellation and error propagation without deadlocks.
@available(macOS 14.0, iOS 17.0, *)
internal final class BoundedAsyncChannel<Element: Sendable>: AsyncSequence, @unchecked Sendable {

    private struct FIFOQueue<T: Sendable>: Sendable {
        private var storage: [T?] = []
        private var head = 0

        var count: Int { storage.count - head }
        var isEmpty: Bool { head == storage.count }

        mutating func enqueue(_ element: T) {
            storage.append(element)
        }

        mutating func dequeue() -> T? {
            guard head < storage.count, let element = storage[head] else {
                return nil
            }
            storage[head] = nil
            head += 1
            if head == storage.count {
                storage.removeAll(keepingCapacity: true)
                head = 0
            } else if head >= 32, head * 2 >= storage.count {
                storage.removeFirst(head)
                head = 0
            }
            return element
        }

        mutating func removeAll(keepingCapacity: Bool = false) {
            storage.removeAll(keepingCapacity: keepingCapacity)
            head = 0
        }
    }

    private struct ProducerWaiter: Sendable {
        let id: UInt64
        let element: Element
        let continuation: CheckedContinuation<Bool, Error>
    }

    private struct ConsumerWaiter: Sendable {
        let id: UInt64
        let continuation: CheckedContinuation<Element?, Error>
    }

    private struct State: Sendable {
        var buffer = FIFOQueue<Element>()
        var waitingProducers: [ProducerWaiter] = []
        var waitingConsumers: [ConsumerWaiter] = []
        var isFinished = false
        var error: Error?
        var nextWaiterID: UInt64 = 0
    }

    private enum SendFastResult {
        case sent(CheckedContinuation<Element?, Error>?)
        case closed
        case failed(Error)
        case suspend(UInt64)
    }

    private enum SendSlowAction {
        case parked
        case resumeSent(CheckedContinuation<Element?, Error>?)
        case resumeClosed
        case resumeError(Error)
    }

    private enum NextFastResult {
        case element(Element, CheckedContinuation<Bool, Error>?)
        case finished
        case failed(Error)
        case suspend(UInt64)
    }

    private enum NextSlowAction {
        case parked
        case resumeElement(Element, CheckedContinuation<Bool, Error>?)
        case resumeNil
        case resumeError(Error)
    }

    private let capacity: Int
    private let state: OSAllocatedUnfairLock<State>

    init(capacity: Int) {
        self.capacity = Swift.max(1, capacity)
        self.state = OSAllocatedUnfairLock(initialState: State())
    }

    /// Sends an element into the channel, suspending when `buffer.count == capacity`.
    ///
    /// - Returns: `true` if delivered/enqueued, `false` if the channel was cleanly finished.
    /// - Throws: The stored channel error if finished with error, or `CancellationError` if cancelled.
    func send(_ element: Element) async throws -> Bool {
        try Task.checkCancellation()

        let fast: SendFastResult = state.withLock { s in
            if let error = s.error {
                return .failed(error)
            }
            if s.isFinished {
                return .closed
            }
            if !s.waitingConsumers.isEmpty {
                let consumer = s.waitingConsumers.removeFirst()
                return .sent(consumer.continuation)
            }
            if s.buffer.count < capacity {
                s.buffer.enqueue(element)
                return .sent(nil)
            }
            s.nextWaiterID &+= 1
            return .suspend(s.nextWaiterID)
        }

        switch fast {
        case .sent(let consumerContinuation):
            consumerContinuation?.resume(returning: element)
            return true
        case .closed:
            return false
        case .failed(let error):
            throw error
        case .suspend(let waiterID):
            return try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    let action: SendSlowAction = state.withLock { s in
                        if Task.isCancelled {
                            return .resumeError(CancellationError())
                        }
                        if let error = s.error {
                            return .resumeError(error)
                        }
                        if s.isFinished {
                            return .resumeClosed
                        }
                        if !s.waitingConsumers.isEmpty {
                            let consumer = s.waitingConsumers.removeFirst()
                            return .resumeSent(consumer.continuation)
                        }
                        if s.buffer.count < capacity {
                            s.buffer.enqueue(element)
                            return .resumeSent(nil)
                        }
                        s.waitingProducers.append(
                            ProducerWaiter(id: waiterID, element: element, continuation: continuation)
                        )
                        return .parked
                    }

                    switch action {
                    case .parked:
                        break
                    case .resumeSent(let consumerContinuation):
                        consumerContinuation?.resume(returning: element)
                        continuation.resume(returning: true)
                    case .resumeClosed:
                        continuation.resume(returning: false)
                    case .resumeError(let error):
                        continuation.resume(throwing: error)
                    }
                }
            } onCancel: {
                let cancelled: CheckedContinuation<Bool, Error>? = state.withLock { s in
                    guard let index = s.waitingProducers.firstIndex(where: { $0.id == waiterID }) else {
                        return nil
                    }
                    return s.waitingProducers.remove(at: index).continuation
                }
                cancelled?.resume(throwing: CancellationError())
            }
        }
    }

    /// Pops the next buffered element in FIFO order, suspending while empty until an element arrives
    /// or the channel finishes.
    func next() async throws -> Element? {
        try Task.checkCancellation()

        let fast: NextFastResult = state.withLock { s in
            if let buffered = s.buffer.dequeue() {
                var resumedProducer: CheckedContinuation<Bool, Error>?
                if !s.waitingProducers.isEmpty {
                    let producer = s.waitingProducers.removeFirst()
                    s.buffer.enqueue(producer.element)
                    resumedProducer = producer.continuation
                }
                return .element(buffered, resumedProducer)
            }
            if !s.waitingProducers.isEmpty {
                let producer = s.waitingProducers.removeFirst()
                return .element(producer.element, producer.continuation)
            }
            if let error = s.error {
                return .failed(error)
            }
            if s.isFinished {
                return .finished
            }
            s.nextWaiterID &+= 1
            return .suspend(s.nextWaiterID)
        }

        switch fast {
        case .element(let element, let producerContinuation):
            producerContinuation?.resume(returning: true)
            return element
        case .finished:
            return nil
        case .failed(let error):
            throw error
        case .suspend(let waiterID):
            return try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    let action: NextSlowAction = state.withLock { s in
                        if Task.isCancelled {
                            return .resumeError(CancellationError())
                        }
                        if let buffered = s.buffer.dequeue() {
                            var resumedProducer: CheckedContinuation<Bool, Error>?
                            if !s.waitingProducers.isEmpty {
                                let producer = s.waitingProducers.removeFirst()
                                s.buffer.enqueue(producer.element)
                                resumedProducer = producer.continuation
                            }
                            return .resumeElement(buffered, resumedProducer)
                        }
                        if !s.waitingProducers.isEmpty {
                            let producer = s.waitingProducers.removeFirst()
                            return .resumeElement(producer.element, producer.continuation)
                        }
                        if let error = s.error {
                            return .resumeError(error)
                        }
                        if s.isFinished {
                            return .resumeNil
                        }
                        s.waitingConsumers.append(
                            ConsumerWaiter(id: waiterID, continuation: continuation)
                        )
                        return .parked
                    }

                    switch action {
                    case .parked:
                        break
                    case .resumeElement(let element, let producerContinuation):
                        producerContinuation?.resume(returning: true)
                        continuation.resume(returning: element)
                    case .resumeNil:
                        continuation.resume(returning: nil)
                    case .resumeError(let error):
                        continuation.resume(throwing: error)
                    }
                }
            } onCancel: {
                let cancelled: CheckedContinuation<Element?, Error>? = state.withLock { s in
                    guard let index = s.waitingConsumers.firstIndex(where: { $0.id == waiterID }) else {
                        return nil
                    }
                    return s.waitingConsumers.remove(at: index).continuation
                }
                cancelled?.resume(throwing: CancellationError())
            }
        }
    }

    /// Idempotently closes the channel.
    ///
    /// - When `error == nil` (clean EOF): preserves already-buffered items so the consumer drains
    ///   everything already sent, while resuming any waiting producers (`false`) and waiting
    ///   consumers (`nil`) outside the lock.
    /// - When `error != nil` (failure/abort): drains the buffer immediately and resumes ALL waiting
    ///   producers and consumers with the error outside the lock, guaranteeing zero deadlock when a
    ///   consumer throws while a producer is suspended.
    func finish(throwing error: Error? = nil) {
        let (producers, consumers, resumeError):
            (
                [CheckedContinuation<Bool, Error>],
                [CheckedContinuation<Element?, Error>],
                Error?
            ) = state.withLock { s in
                if let error {
                    if s.error == nil {
                        s.error = error
                    }
                    s.isFinished = true
                    s.buffer.removeAll(keepingCapacity: false)
                } else {
                    guard !s.isFinished else {
                        return ([], [], nil)
                    }
                    s.isFinished = true
                }

                let producerContinuations = s.waitingProducers.map(\.continuation)
                let consumerContinuations = s.waitingConsumers.map(\.continuation)
                s.waitingProducers.removeAll(keepingCapacity: false)
                s.waitingConsumers.removeAll(keepingCapacity: false)
                return (producerContinuations, consumerContinuations, s.error)
            }

        if let resumeError {
            for continuation in producers {
                continuation.resume(throwing: resumeError)
            }
            for continuation in consumers {
                continuation.resume(throwing: resumeError)
            }
        } else {
            for continuation in producers {
                continuation.resume(returning: false)
            }
            for continuation in consumers {
                continuation.resume(returning: nil)
            }
        }
    }

    struct AsyncIterator: AsyncIteratorProtocol {
        private let channel: BoundedAsyncChannel<Element>

        fileprivate init(channel: BoundedAsyncChannel<Element>) {
            self.channel = channel
        }

        mutating func next() async throws -> Element? {
            try await channel.next()
        }
    }

    func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(channel: self)
    }
}
