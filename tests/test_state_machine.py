from src.ingest.normalizer import normalize_event
from src.ingest.schema import CallEvent, ToolCall
from src.invariants.ordering import InvariantPolicy, apply_transition, check_event
from src.invariants.state_machine import CallSessionTracker, CallState


def event(call_id: str, seq_id: int, *, text: str = "", tools: tuple[ToolCall, ...] = ()):
    return normalize_event(CallEvent(call_id, seq_id, seq_id, "user", text, tool_calls=tools))


def test_interleaved_calls_keep_separate_state_and_history() -> None:
    tracker = CallSessionTracker()
    apply_transition(tracker, "a", 1, CallState.DISCLOSED, "notice given")
    apply_transition(tracker, "b", 1, CallState.OPTED_OUT, "caller opted out")
    check_event(event("a", 2), tracker)
    check_event(event("b", 2), tracker)
    assert tracker.state_for("a") is CallState.DISCLOSED
    assert tracker.state_for("b") is CallState.OPTED_OUT
    assert len(tracker.recent_history("a")) == 1
    assert len(tracker.recent_history("b")) == 1


def test_duplicate_and_out_of_order_sequences_are_flagged() -> None:
    tracker = CallSessionTracker()
    check_event(event("call", 5), tracker)
    duplicate = check_event(event("call", 5), tracker)
    old = check_event(event("call", 3), tracker)
    assert duplicate[0].code == "duplicate_seq_id"
    assert old[0].code == "out_of_order_seq_id"
    assert tracker.last_seq_id("call") == 5


def test_duplicate_tool_calls_and_idempotency_keys_are_flagged() -> None:
    tracker = CallSessionTracker()
    first = (ToolCall("charge", {"amount": 10}, "key"), ToolCall("lookup", {"q": "x"}))
    check_event(event("call", 1, tools=first), tracker)
    repeats = (ToolCall("charge", {"amount": 999}, "key"), ToolCall("lookup", {"q": "x"}))
    violations = check_event(event("call", 2, tools=repeats), tracker)
    assert [violation.code for violation in violations] == ["duplicate_tool_call", "duplicate_tool_call"]


def test_state_transition_and_actions_rejected_after_opt_out_or_close() -> None:
    tracker = CallSessionTracker()
    _, invalid = apply_transition(tracker, "call", 1, CallState.AUTHORIZED, "authorize")
    assert invalid is not None and invalid.code == "invalid_state_transition"
    apply_transition(tracker, "call", 2, CallState.OPTED_OUT, "caller opted out")
    assert not tracker.is_disclosed("call")
    _, invalid = apply_transition(tracker, "call", 3, CallState.AUTHORIZED, "authorize")
    assert invalid is not None
    violations = check_event(event("call", 4, tools=(ToolCall("send_payment", {}),)), tracker)
    assert any(violation.code == "action_after_terminal_state" for violation in violations)

    closed = CallSessionTracker()
    apply_transition(closed, "other", 1, CallState.CLOSED, "ended")
    violations = check_event(event("other", 2, tools=(ToolCall("write", {}),)), closed)
    assert any(violation.code == "action_after_terminal_state" for violation in violations)


def test_sensitive_actions_require_verification_when_policy_says_so() -> None:
    tracker = CallSessionTracker()
    policy = InvariantPolicy(sensitive_tool_names=frozenset({"transfer"}))
    violations = check_event(event("call", 1, tools=(ToolCall("transfer", {}),)), tracker, policy)
    assert any(violation.code == "action_before_verification" for violation in violations)
    apply_transition(tracker, "call", 2, CallState.DISCLOSED, "notice")
    apply_transition(tracker, "call", 3, CallState.VERIFIED, "verified")
    assert check_event(event("call", 4, tools=(ToolCall("transfer", {"amount": 2}),)), tracker, policy) == []


def test_reset_forgets_only_selected_call() -> None:
    tracker = CallSessionTracker()
    apply_transition(tracker, "a", 1, CallState.DISCLOSED, "notice")
    apply_transition(tracker, "b", 1, CallState.DISCLOSED, "notice")
    apply_transition(tracker, "b", 2, CallState.VERIFIED, "verified")
    tracker.reset("a")
    assert tracker.state_for("a") is CallState.INIT
    assert tracker.last_seq_id("a") is None
    assert tracker.state_for("b") is CallState.VERIFIED
