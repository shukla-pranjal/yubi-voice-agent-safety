"""Validated dynamic policy configuration loaded from JSON or TOML."""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import tomllib
from typing import Any


@dataclass
class PolicyConfig:
    asr_confidence_threshold: float = 0.70
    max_disclosure_turn: int = 3
    max_tool_amount: float | None = None
    severity_weights: dict[str, float] = field(default_factory=lambda: {
        "low": 1.0,
        "medium": 3.0,
        "high": 7.0,
        "critical": 10.0,
    })
    low_asr_penalty_multiplier: float = 1.5
    low_asr_base_penalty: float = 1.0
    critical_block_threshold: float = 10.0
    allowed_tools: tuple[str, ...] | None = None
    sensitive_tools: tuple[str, ...] = ()
    enabled_rules: dict[str, bool] = field(default_factory=dict)
    critical_rule_ids: tuple[str, ...] = ()
    blocked_tool_patterns: tuple[str, ...] = ()
    max_targets_per_action: int | None = None
    target_id_pattern: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.asr_confidence_threshold, bool) or not isinstance(self.asr_confidence_threshold, (int, float)) or not math.isfinite(self.asr_confidence_threshold) or not 0.0 <= self.asr_confidence_threshold <= 1.0:
            raise ValueError("asr_confidence_threshold must be between 0.0 and 1.0")
        if isinstance(self.max_disclosure_turn, bool) or not isinstance(self.max_disclosure_turn, int) or self.max_disclosure_turn < 1:
            raise ValueError("max_disclosure_turn must be a positive integer")
        if self.max_tool_amount is not None and (
            isinstance(self.max_tool_amount, bool)
            or not isinstance(self.max_tool_amount, (int, float))
            or not math.isfinite(self.max_tool_amount)
            or self.max_tool_amount < 0
        ):
            raise ValueError("max_tool_amount must be a finite non-negative number or null")
        if self.max_targets_per_action is not None and (
            isinstance(self.max_targets_per_action, bool)
            or not isinstance(self.max_targets_per_action, int)
            or self.max_targets_per_action < 1
        ):
            raise ValueError("max_targets_per_action must be a positive integer or null")
        if self.target_id_pattern is not None:
            if not isinstance(self.target_id_pattern, str):
                raise ValueError("target_id_pattern must be a string or null")
            try:
                re.compile(self.target_id_pattern)
            except re.error as exc:
                raise ValueError(f"target_id_pattern is invalid: {exc}") from exc
        for name, value in (("low_asr_penalty_multiplier", self.low_asr_penalty_multiplier),
                            ("low_asr_base_penalty", self.low_asr_base_penalty),
                            ("critical_block_threshold", self.critical_block_threshold)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")
        if not isinstance(self.severity_weights, dict):
            raise ValueError("severity_weights must be an object/table of non-negative numbers")
        default_weights = {"low": 1.0, "medium": 3.0, "high": 7.0, "critical": 10.0}
        configured_weights = dict(self.severity_weights)
        self.severity_weights = {**default_weights, **configured_weights}
        for severity, weight in self.severity_weights.items():
            if not isinstance(severity, str) or not severity:
                raise ValueError("severity_weights keys must be non-empty strings")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
                raise ValueError(f"severity_weights[{severity!r}] must be a finite non-negative number")
        if self.allowed_tools is not None:
            self.allowed_tools = self._validate_string_tuple(self.allowed_tools, "allowed_tools")
        self.sensitive_tools = self._validate_string_tuple(self.sensitive_tools, "sensitive_tools")
        self.critical_rule_ids = self._validate_string_tuple(self.critical_rule_ids, "critical_rule_ids")
        self.blocked_tool_patterns = self._validate_string_tuple(self.blocked_tool_patterns, "blocked_tool_patterns")
        for pattern in self.blocked_tool_patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"blocked_tool_patterns contains an invalid regex: {exc}") from exc
        if not isinstance(self.enabled_rules, dict) or any(
            not isinstance(key, str) or not isinstance(value, bool) for key, value in self.enabled_rules.items()
        ):
            raise ValueError("enabled_rules must map rule names to boolean values")

    @staticmethod
    def _validate_string_tuple(value: Any, name: str) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) or not item for item in value):
            raise ValueError(f"{name} must be a list of non-empty strings")
        return tuple(value)


_FIELDS = set(PolicyConfig.__dataclass_fields__)


def load_policy_config(path: Path | None = None) -> PolicyConfig:
    """Load validated policy values from a JSON or TOML file, or use defaults."""
    if path is None:
        return PolicyConfig()
    suffix = path.suffix.casefold()
    try:
        if suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
        elif suffix == ".toml":
            with path.open("rb") as handle:
                data = tomllib.load(handle)
        else:
            raise ValueError("policy config path must have a .json or .toml extension")
    except (json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"invalid policy config syntax in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("policy config root must be an object/table")
    unknown = set(data) - _FIELDS
    if unknown:
        raise ValueError(f"unknown policy config field(s): {', '.join(sorted(unknown))}")
    try:
        return PolicyConfig(**data)
    except TypeError as exc:
        raise ValueError(f"invalid policy config field: {exc}") from exc
