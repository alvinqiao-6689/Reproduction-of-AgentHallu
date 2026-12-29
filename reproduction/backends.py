
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

from .data import as_bool, as_step


@dataclass(frozen=True)
class GenerationResult:
    text: str
    input_tokens: int
    output_tokens: int


class Backend(Protocol):
    model_id: str
    thinking: bool

    def generate(
        self,
        question: Any,
        trajectory: list[str],
        sample: dict[str, Any] | None = None,
    ) -> GenerationResult: ...


class OracleBackend:
    """读取金标准标签的链路测试后端"""

    def __init__(self, method: str = "standard") -> None:
        self.model_id = "ORACLE_SMOKE_TEST_NOT_A_MODEL"
        self.method = method
        self.thinking = False

    def generate(
        self,
        question: Any,
        trajectory: list[str],
        sample: dict[str, Any] | None = None,
    ) -> GenerationResult:
        if sample is None:
            raise ValueError("OracleBackend requires the sample for a smoke test")
        gold_label = bool(as_bool(sample.get("is_hallucination")))
        gold_step = as_step(sample.get("hallucination_step"))
        current_step = 0
        if trajectory:
            match = re.search(r"^Step\s+(-?\d+):", trajectory[-1])
            current_step = int(match.group(1)) if match else len(trajectory)
        detected = gold_label and (
            self.method == "standard" or (gold_step is not None and current_step >= gold_step)
        )
        value: dict[str, Any] = {
            "is_hallucination": detected,
            "hallucination_reason": sample.get("hallucination_reason") if detected else None,
        }
        if self.method == "standard":
            value["hallucination_step"] = gold_step if detected else None
        text = json.dumps(value)
        input_tokens = sum(len(step.split()) for step in trajectory)
        return GenerationResult(text, input_tokens, len(text.split()))
