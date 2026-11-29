import Foundation
import os

/// Tracks consecutive CoreML `outputBackings` prediction failures and only
/// permanently disables output backings after `maxConsecutiveBackingFailures`
/// consecutive backing-only failures. Any successful backed prediction resets
/// the streak to zero so transient ANE/CoreML hiccups do not permanently
/// regress long-running sessions.
///
/// Only errors where `backed()` throws AND `unbacked()` succeeds count as
/// backing strikes; deterministic non-backing errors where both paths throw
/// are rethrown without recording a strike.
public final class OutputBackingsPolicy: Sendable {
    public static let maxConsecutiveBackingFailures = 3

    private struct State: Sendable {
        var consecutiveFailures: Int = 0
        var permanentlyDisabled: Bool = false
    }

    private let maxFailures: Int
    private let state = OSAllocatedUnfairLock<State>(initialState: State())

    public init(maxConsecutiveFailures: Int = OutputBackingsPolicy.maxConsecutiveBackingFailures) {
        self.maxFailures = max(1, maxConsecutiveFailures)
    }

    public var shouldUseBackings: Bool {
        state.withLock { !$0.permanentlyDisabled }
    }

    public var consecutiveFailures: Int {
        state.withLock { $0.consecutiveFailures }
    }

    public var isPermanentlyDisabled: Bool {
        state.withLock { $0.permanentlyDisabled }
    }

    /// Execute a state-safe prediction with `outputBackings`, falling back to
    /// `unbacked` on failure.
    ///
    /// A strike is recorded ONLY when `backed()` throws AND `unbacked()`
    /// succeeds. If `unbacked()` also throws, its error is rethrown without
    /// incrementing the consecutive failure streak. Any `backed()` success
    /// resets the streak to zero.
    public func attempt<T>(
        backed: () throws -> T,
        unbacked: () throws -> T,
        onBackingFallback: (
            (_ errorDescription: String, _ consecutiveFailures: Int, _ disabledPermanently: Bool) -> Void
        )? = nil
    ) throws -> T {
        guard shouldUseBackings else {
            return try unbacked()
        }
        do {
            let result = try backed()
            recordSuccess()
            return result
        } catch is CancellationError {
            throw CancellationError()
        } catch let backingError {
            if Task.isCancelled {
                throw backingError
            }
            let result = try unbacked()
            let (failures, disabled) = recordFailure()
            onBackingFallback?(backingError.localizedDescription, failures, disabled)
            return result
        }
    }

    /// Async counterpart to `attempt(backed:unbacked:onBackingFallback:)`.
    public func attempt<T>(
        backed: () async throws -> T,
        unbacked: () async throws -> T,
        onBackingFallback: (
            (_ errorDescription: String, _ consecutiveFailures: Int, _ disabledPermanently: Bool) -> Void
        )? = nil
    ) async throws -> T {
        guard shouldUseBackings else {
            return try await unbacked()
        }
        do {
            let result = try await backed()
            recordSuccess()
            return result
        } catch is CancellationError {
            throw CancellationError()
        } catch let backingError {
            if Task.isCancelled {
                throw backingError
            }
            let result = try await unbacked()
            let (failures, disabled) = recordFailure()
            onBackingFallback?(backingError.localizedDescription, failures, disabled)
            return result
        }
    }

    /// Record a successful backed prediction, clearing any prior transient failure streak.
    public func recordSuccess() {
        state.withLock { state in
            if !state.permanentlyDisabled {
                state.consecutiveFailures = 0
            }
        }
    }

    /// Record a backed prediction failure.
    /// - Returns: Current consecutive failure count and whether backings are now permanently disabled.
    @discardableResult
    public func recordFailure() -> (consecutiveFailures: Int, disabledPermanently: Bool) {
        state.withLock { state in
            state.consecutiveFailures += 1
            if state.consecutiveFailures >= maxFailures {
                state.permanentlyDisabled = true
            }
            return (state.consecutiveFailures, state.permanentlyDisabled)
        }
    }

    /// Reset policy state (for example, when loading a fresh model).
    public func reset() {
        state.withLock { $0 = State() }
    }
}
