import Foundation
import XCTest

@testable import FluidAudio

@available(macOS 14.0, iOS 17.0, *)
final class OutputBackingsPolicyTests: XCTestCase {

    private struct SimulatedBackingError: Error, LocalizedError {
        let message: String
        init(_ message: String = "Simulated transient CoreML outputBackings failure") {
            self.message = message
        }
        var errorDescription: String? { message }
    }

    private struct NonBackingFailure: Error, Equatable {
        let code: Int
    }

    // MARK: - Policy State Machine

    func testPolicyRecoversAfterTransientFailuresAndDisablesOnThirdConsecutiveFailure() {
        let policy = OutputBackingsPolicy()
        XCTAssertEqual(OutputBackingsPolicy.maxConsecutiveBackingFailures, 3)
        XCTAssertTrue(policy.shouldUseBackings)
        XCTAssertFalse(policy.isPermanentlyDisabled)
        XCTAssertEqual(policy.consecutiveFailures, 0)

        // Strikes 1 and 2 must NOT permanently disable backings.
        let strike1 = policy.recordFailure()
        XCTAssertEqual(strike1.consecutiveFailures, 1)
        XCTAssertFalse(strike1.disabledPermanently)
        XCTAssertTrue(policy.shouldUseBackings)

        let strike2 = policy.recordFailure()
        XCTAssertEqual(strike2.consecutiveFailures, 2)
        XCTAssertFalse(strike2.disabledPermanently)
        XCTAssertTrue(policy.shouldUseBackings)

        // A single backed success resets the streak to 0.
        policy.recordSuccess()
        XCTAssertEqual(policy.consecutiveFailures, 0)
        XCTAssertTrue(policy.shouldUseBackings)

        // Another 2 transient failures + success still stays enabled.
        _ = policy.recordFailure()
        _ = policy.recordFailure()
        policy.recordSuccess()
        XCTAssertEqual(policy.consecutiveFailures, 0)
        XCTAssertTrue(policy.shouldUseBackings)

        // 3 consecutive failures permanently disables backings.
        XCTAssertFalse(policy.recordFailure().disabledPermanently)
        XCTAssertFalse(policy.recordFailure().disabledPermanently)
        let strike3 = policy.recordFailure()
        XCTAssertEqual(strike3.consecutiveFailures, 3)
        XCTAssertTrue(strike3.disabledPermanently)
        XCTAssertFalse(policy.shouldUseBackings)
        XCTAssertTrue(policy.isPermanentlyDisabled)

        // recordSuccess does not undo permanent disable; reset() does.
        policy.recordSuccess()
        XCTAssertFalse(policy.shouldUseBackings)
        policy.reset()
        XCTAssertTrue(policy.shouldUseBackings)
        XCTAssertEqual(policy.consecutiveFailures, 0)
    }

    // MARK: - attempt(backed:unbacked:) Sync Helper

    func testAttemptRecoversOnTransientBackingFailuresAndDisablesAfterThreeConsecutive() throws {
        let policy = OutputBackingsPolicy()
        // Pattern: fail, fail, succeed (resets streak), fail, fail, fail (permanently disables).
        var backedShouldFail = [true, true, false, true, true, true]
        var backedCallCount = 0
        var unbackedCallCount = 0
        var fallbackEvents: [(failures: Int, disabled: Bool)] = []

        func invoke(_ value: Int) throws -> String {
            try policy.attempt(
                backed: {
                    backedCallCount += 1
                    let fail = !backedShouldFail.isEmpty ? backedShouldFail.removeFirst() : false
                    if fail {
                        throw SimulatedBackingError("backing-fail-\(value)")
                    }
                    return "backed-\(value)"
                },
                unbacked: {
                    unbackedCallCount += 1
                    return "unbacked-\(value)"
                },
                onBackingFallback: { _, failures, disabled in
                    fallbackEvents.append((failures, disabled))
                }
            )
        }

        // Call 1: backed fails (1/3) -> retries unbacked.
        XCTAssertEqual(try invoke(1), "unbacked-1")
        XCTAssertEqual(policy.consecutiveFailures, 1)
        XCTAssertTrue(policy.shouldUseBackings)

        // Call 2: backed fails (2/3) -> retries unbacked.
        XCTAssertEqual(try invoke(2), "unbacked-2")
        XCTAssertEqual(policy.consecutiveFailures, 2)
        XCTAssertTrue(policy.shouldUseBackings)

        // Call 3: backed succeeds -> resets streak to 0!
        XCTAssertEqual(try invoke(3), "backed-3")
        XCTAssertEqual(policy.consecutiveFailures, 0)
        XCTAssertTrue(policy.shouldUseBackings)

        // Calls 4, 5, 6: 3 consecutive backing-only failures -> permanently disables backings.
        XCTAssertEqual(try invoke(4), "unbacked-4")
        XCTAssertTrue(policy.shouldUseBackings)
        XCTAssertEqual(try invoke(5), "unbacked-5")
        XCTAssertTrue(policy.shouldUseBackings)
        XCTAssertEqual(try invoke(6), "unbacked-6")
        XCTAssertFalse(policy.shouldUseBackings)
        XCTAssertTrue(policy.isPermanentlyDisabled)

        XCTAssertEqual(backedCallCount, 6)
        XCTAssertEqual(unbackedCallCount, 5)
        XCTAssertEqual(fallbackEvents.count, 5)
        XCTAssertEqual(fallbackEvents.map(\.failures), [1, 2, 1, 2, 3])
        XCTAssertEqual(fallbackEvents.map(\.disabled), [false, false, false, false, true])

        // Call 7: skips backed completely and goes straight to unbacked.
        XCTAssertEqual(try invoke(7), "unbacked-7")
        XCTAssertEqual(backedCallCount, 6)
        XCTAssertEqual(unbackedCallCount, 6)
        XCTAssertEqual(fallbackEvents.count, 5)
    }

    func testAttemptDoesNotRecordStrikeWhenUnbackedAlsoThrows() throws {
        let policy = OutputBackingsPolicy()
        var backedCalls = 0
        var unbackedCalls = 0
        var fallbackCallbackCount = 0

        // 5 consecutive deterministic non-backing failures (both backed and unbacked throw)
        // must NEVER record a strike or disable output backings.
        for i in 1...5 {
            XCTAssertThrowsError(
                try policy.attempt(
                    backed: {
                        backedCalls += 1
                        throw SimulatedBackingError("deterministic-\(i)")
                    },
                    unbacked: {
                        unbackedCalls += 1
                        throw NonBackingFailure(code: i)
                    },
                    onBackingFallback: { _, _, _ in
                        fallbackCallbackCount += 1
                    }
                )
            ) { error in
                XCTAssertEqual(error as? NonBackingFailure, NonBackingFailure(code: i))
            }
            XCTAssertEqual(policy.consecutiveFailures, 0)
            XCTAssertTrue(policy.shouldUseBackings)
            XCTAssertFalse(policy.isPermanentlyDisabled)
        }
        XCTAssertEqual(backedCalls, 5)
        XCTAssertEqual(unbackedCalls, 5)
        XCTAssertEqual(fallbackCallbackCount, 0)

        // Interleaved: 1 backing-only strike, then 2 dual failures -> streak remains 1 (not 3!).
        let fallbackResult = try policy.attempt(
            backed: { throw SimulatedBackingError() },
            unbacked: { "recovered" }
        )
        XCTAssertEqual(fallbackResult, "recovered")
        XCTAssertEqual(policy.consecutiveFailures, 1)
        XCTAssertTrue(policy.shouldUseBackings)

        for code in [10, 11] {
            XCTAssertThrowsError(
                try policy.attempt(
                    backed: { throw SimulatedBackingError() },
                    unbacked: { throw NonBackingFailure(code: code) }
                )
            ) { error in
                XCTAssertEqual(error as? NonBackingFailure, NonBackingFailure(code: code))
            }
            XCTAssertEqual(policy.consecutiveFailures, 1)
            XCTAssertTrue(policy.shouldUseBackings)
        }

        // Next backed success clears the single strike back to 0.
        let ok = try policy.attempt(
            backed: { "backed-ok" },
            unbacked: { "unbacked-unused" }
        )
        XCTAssertEqual(ok, "backed-ok")
        XCTAssertEqual(policy.consecutiveFailures, 0)
        XCTAssertTrue(policy.shouldUseBackings)
    }

    // MARK: - attempt(backed:unbacked:) Async Helper

    func testAsyncAttemptHandlesBackingRecoveryNonBackingErrorsAndCancellation() async throws {
        let policy = OutputBackingsPolicy()
        var backedCalls = 0
        var unbackedCalls = 0

        // CancellationError from backed() rethrows immediately without invoking unbacked or striking.
        do {
            let _: String = try await policy.attempt(
                backed: {
                    await Task.yield()
                    backedCalls += 1
                    throw CancellationError()
                },
                unbacked: {
                    await Task.yield()
                    unbackedCalls += 1
                    return "should-not-run"
                }
            )
            XCTFail("Expected CancellationError")
        } catch is CancellationError {
            XCTAssertEqual(backedCalls, 1)
            XCTAssertEqual(unbackedCalls, 0)
            XCTAssertEqual(policy.consecutiveFailures, 0)
            XCTAssertTrue(policy.shouldUseBackings)
        }

        // Deterministic dual failure does not record a strike.
        for i in 1...4 {
            do {
                let _: String = try await policy.attempt(
                    backed: {
                        await Task.yield()
                        throw SimulatedBackingError()
                    },
                    unbacked: {
                        await Task.yield()
                        throw NonBackingFailure(code: i)
                    }
                )
                XCTFail("Expected NonBackingFailure")
            } catch let error as NonBackingFailure {
                XCTAssertEqual(error, NonBackingFailure(code: i))
            }
            XCTAssertEqual(policy.consecutiveFailures, 0)
            XCTAssertTrue(policy.shouldUseBackings)
        }

        // 2 backing-only failures + 1 backed success -> resets streak.
        for _ in 0..<2 {
            let value: String = try await policy.attempt(
                backed: {
                    await Task.yield()
                    throw SimulatedBackingError()
                },
                unbacked: {
                    await Task.yield()
                    return "unbacked"
                }
            )
            XCTAssertEqual(value, "unbacked")
        }
        XCTAssertEqual(policy.consecutiveFailures, 2)
        XCTAssertTrue(policy.shouldUseBackings)

        let resetValue: String = try await policy.attempt(
            backed: {
                await Task.yield()
                return "backed"
            },
            unbacked: {
                await Task.yield()
                return "unbacked"
            }
        )
        XCTAssertEqual(resetValue, "backed")
        XCTAssertEqual(policy.consecutiveFailures, 0)

        // 3 consecutive backing-only failures -> permanently disabled.
        for _ in 0..<3 {
            let _: String = try await policy.attempt(
                backed: {
                    await Task.yield()
                    throw SimulatedBackingError()
                },
                unbacked: {
                    await Task.yield()
                    return "unbacked"
                }
            )
        }
        XCTAssertFalse(policy.shouldUseBackings)
        XCTAssertTrue(policy.isPermanentlyDisabled)

        var backedInvokedAfterDisable = false
        let postDisable: String = try await policy.attempt(
            backed: {
                await Task.yield()
                backedInvokedAfterDisable = true
                return "backed"
            },
            unbacked: {
                await Task.yield()
                return "unbacked-direct"
            }
        )
        XCTAssertEqual(postDisable, "unbacked-direct")
        XCTAssertFalse(backedInvokedAfterDisable)
    }
}
