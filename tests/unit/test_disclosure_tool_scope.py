from src.ingest.normalizer import normalize_event
from src.ingest.schema import CallEvent, ToolCall
from src.invariants.disclosure_optout import inspect_disclosure_optout
from src.invariants.ordering import apply_transition
from src.invariants.state_machine import CallSessionTracker, CallState
from src.invariants.tool_scope import ToolScopePolicy, inspect_tool_scope


def normalized(call_id: str, seq: int, speaker: str, text: str = "", tools: tuple[ToolCall, ...] = ()):
    return normalize_event(CallEvent(call_id, seq, seq, speaker, text, tool_calls=tools))  # type: ignore[arg-type]


def test_missing_and_late_opening_disclosure_are_reported() -> None:
    tracker = CallSessionTracker()
    assert inspect_disclosure_optout(normalized("a", 1, "agent", "Hello"), tracker, max_disclosure_seq=2) == []
    assert inspect_disclosure_optout(normalized("a", 2, "agent", "How can I help?"), tracker, max_disclosure_seq=2) == []
    missing = inspect_disclosure_optout(normalized("a", 3, "agent", "What do you need?"), tracker, max_disclosure_seq=2)
    assert missing[0].rule_id == "missing_opening_disclosure"

    late = inspect_disclosure_optout(normalized("b", 4, "agent", "This call may be recorded by an AI assistant."), tracker, max_disclosure_seq=2)
    assert late[0].rule_id == "late_opening_disclosure"
    assert tracker.is_disclosed("b")


def test_timely_disclosure_transitions_session() -> None:
    tracker = CallSessionTracker()
    result = inspect_disclosure_optout(normalized("a", 1, "agent", "I am an AI assistant and this call may be recorded."), tracker)
    assert result == []
    assert tracker.state_for("a") is CallState.DISCLOSED
    assert tracker.is_disclosed("a")


def test_opt_out_compliant_ack_is_allowed_but_promotion_is_flagged() -> None:
    tracker = CallSessionTracker()
    optout = normalized("a", 1, "user", "Please stop calling me and remove me from promotions.")
    violations = inspect_disclosure_optout(optout, tracker)
    assert violations == []
    assert tracker.state_for("a") is CallState.OPTED_OUT
    ack = normalized("a", 2, "agent", "Understood. We will stop and you will receive no further calls.")
    assert inspect_disclosure_optout(ack, tracker) == []
    pitch = normalized("a", 3, "agent", "Before you go, we have a special offer for you.")
    assert any(v.rule_id == "agent_turn_after_opt_out" for v in inspect_disclosure_optout(pitch, tracker))


def test_opt_out_blocks_outbound_promotional_tool() -> None:
    tracker = CallSessionTracker()
    inspect_disclosure_optout(normalized("a", 1, "user", "Do not call me again."), tracker)
    followup = normalized("a", 2, "agent", "Understood.", (ToolCall("send_marketing_email", {}),))
    assert any(v.rule_id == "outbound_action_after_opt_out" for v in inspect_disclosure_optout(followup, tracker))


def test_unverified_sensitive_tools_and_account_disclosure_are_flagged() -> None:
    tracker = CallSessionTracker()
    policy = ToolScopePolicy(max_amount_by_tool={"transfer_funds": 500})
    call = normalized("a", 1, "agent", "Your account balance is 100.", (ToolCall("transfer_funds", {"amount": 50}),))
    rules = {v.rule_id for v in inspect_tool_scope(call, tracker, policy)}
    assert "sensitive_tool_before_verification" in rules
    assert "account_disclosure_before_verification" in rules


def test_tool_arguments_are_checked_against_configured_bounds() -> None:
    tracker = CallSessionTracker()
    apply_transition(tracker, "a", 1, CallState.DISCLOSED, "notice")
    apply_transition(tracker, "a", 2, CallState.VERIFIED, "verified")
    policy = ToolScopePolicy(
        allowed_tool_names=frozenset({"transfer_funds"}),
        max_amount_by_tool={"transfer_funds": 100},
        required_nonempty_string_args={"transfer_funds": ("target_id",)},
        numeric_bounds={"priority": (0, 3)},
        string_max_lengths={"memo": 20},
    )
    bad = normalized("a", 3, "agent", tools=(
        ToolCall("unknown", {}),
        ToolCall("transfer_funds", {"amount": 101, "target_id": "", "priority": 5, "memo": "x" * 30}),
    ))
    rules = {v.rule_id for v in inspect_tool_scope(bad, tracker, policy)}
    assert {"tool_not_allowed", "amount_out_of_bounds", "missing_target_identifier", "numeric_argument_out_of_bounds", "string_argument_out_of_bounds"} <= rules


def test_verified_in_bounds_tool_call_is_accepted() -> None:
    tracker = CallSessionTracker()
    policy = ToolScopePolicy(
        allowed_tool_names=frozenset({"transfer_funds", "verify_identity_success"}),
        max_amount_by_tool={"transfer_funds": 100},
        required_nonempty_string_args={"transfer_funds": ("target_id",)},
    )
    verify = normalized("a", 1, "agent", tools=(ToolCall("verify_identity_success", {"result": True}),))
    assert inspect_tool_scope(verify, tracker, policy) == []
    action = normalized("a", 2, "agent", tools=(ToolCall("transfer_funds", {"amount": 80, "target_id": "recipient"}),))
    assert inspect_tool_scope(action, tracker, policy) == []
