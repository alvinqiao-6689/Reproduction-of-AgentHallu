"""Conservative parsing for model-produced hallucination judgments."""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any, Iterator

from .data import as_bool, as_step


@dataclass(frozen=True)
class ParsedPrediction:
    is_hallucination: bool | None
    hallucination_step: int | None
    hallucination_reason: str | None
    status: str
    error: str | None = None


def _balanced_objects(text: str) -> Iterator[str]:
    """Yield balanced {...} candidates without being confused by braces in strings."""
    start: int | None = None
    depth = 0
    in_string = False
    escaped = False
    for index, character in enumerate(text):
        if start is None:
            if character == "{":
                start = index
                depth = 1
                in_string = False
                escaped = False
            continue
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                yield text[start : index + 1]
                start = None


def _escape_invalid_backslashes(text: str) -> str:
    text = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", text)
    return re.sub(r"\\u(?![0-9a-fA-F]{4})", r"\\\\u", text)


def _decode_candidate(candidate: str) -> Any:
    attempts = (candidate, _escape_invalid_backslashes(candidate))
    for attempt in attempts:
        try:
            return json.loads(attempt)
        except (json.JSONDecodeError, TypeError):
            pass
        try:
            # Handles Python-style True/False/None emitted by some checkpoints.
            return ast.literal_eval(attempt)
        except (ValueError, SyntaxError):
            pass
    # Last-resort repair is limited to trailing commas; no global replacement of
    # words inside an explanation is performed.
    repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
    return json.loads(_escape_invalid_backslashes(repaired))


def extract_prediction_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
    errors: list[str] = []
    for candidate in _balanced_objects(text):
        try:
            value = _decode_candidate(candidate)
        except (json.JSONDecodeError, ValueError, SyntaxError) as exc:
            errors.append(str(exc))
            continue
        if isinstance(value, dict) and (
            "is_hallucination" in value or "is_hallucinated" in value
        ):
            return value, None
    if not errors:
        errors.append("No JSON object with is_hallucination was found")
    return None, "; ".join(errors[-3:])


def parse_prediction(raw_text: str, standard: bool = True) -> ParsedPrediction:
    value, error = extract_prediction_object(raw_text)
    if value is None:
        return ParsedPrediction(None, None, None, "parse_error", error)

    label = as_bool(value.get("is_hallucination", value.get("is_hallucinated")))
    if label is None:
        return ParsedPrediction(None, None, None, "schema_error", "Invalid boolean label")

    reason = value.get("hallucination_reason")
    if reason is not None and not isinstance(reason, str):
        reason = json.dumps(reason, ensure_ascii=False)
    step = as_step(value.get("hallucination_step")) if standard else None
    if not label:
        # The official evaluator still reads a supplied step when the binary
        # prediction is false. Preserve that behaviour for Table 4 parity, but
        # surface the prompt-schema violation instead of silently hiding it.
        warning = "Non-hallucinated prediction should have null step and reason"
        if step is None and reason is None:
            return ParsedPrediction(False, None, None, "ok")
        return ParsedPrediction(False, step, reason, "schema_warning", warning)
    if standard and (step is None or step < 1):
        return ParsedPrediction(
            True,
            step,
            reason,
            "schema_error",
            "A hallucinated standard-prompt prediction requires a positive step",
        )
    if standard and not reason:
        return ParsedPrediction(
            True,
            step,
            reason,
            "schema_error",
            "A hallucinated prediction requires a non-empty explanation",
        )
    return ParsedPrediction(True, step, reason, "ok")
