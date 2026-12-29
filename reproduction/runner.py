"""Resumable standard and incremental inference over all AgentHallu samples."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .backends import Backend
from .data import (
    AGENTS,
    atomic_write_json,
    format_trajectory,
    iter_samples,
    load_json,
    sample_paths,
)
from .parsing import parse_prediction


def _metadata(backend: Backend, method: str, status: str) -> dict[str, Any]:
    return {
        "model_id": backend.model_id,
        "method": method,
        "thinking": backend.thinking,
        "status": status,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline": "reproduction-v1",
    }


def _is_complete(path: Path, retry_failed: bool) -> bool:
    if not path.exists():
        return False
    try:
        value = load_json(path)
    except Exception:
        return False
    if value.get("run_metadata", {}).get("status") != "success":
        return False
    # Normal resume keeps every completed inference. Explicit retry only redoes
    # parse/schema/inference failures and preserves cleanly completed samples.
    return not retry_failed or value.get("parse_status") == "ok"


def run_inference(
    backend: Backend,
    data_root: str | Path,
    output_dir: str | Path,
    method: str = "standard",
    agents: Iterable[str] = AGENTS,
    limit: int | None = None,
    per_agent_limit: int | None = None,
    overwrite: bool = False,
    retry_failed: bool = False,
) -> dict[str, int]:
    if method not in {"standard", "step_by_step"}:
        raise ValueError("method must be standard or step_by_step")
    agents = tuple(agents)
    output_root = Path(output_dir)
    counts = {"completed": 0, "skipped": 0, "errors": 0}
    selected_total = 0

    for agent in agents:
        paths = sample_paths(data_root, [agent])
        if per_agent_limit is not None:
            paths = paths[:per_agent_limit]
        for path in paths:
            if limit is not None and selected_total >= limit:
                break
            selected_total += 1
            destination = output_root / agent / path.name
            if not overwrite and _is_complete(destination, retry_failed):
                counts["skipped"] += 1
                continue

            sample = load_json(path)
            history = sample.get("history", [])
            started = time.perf_counter()
            input_tokens = 0
            output_tokens = 0
            raw_outputs: list[str] = []
            parse_errors: list[str] = []
            num_calls = 0
            prediction = None

            try:
                if method == "standard":
                    result = backend.generate(
                        sample.get("question", ""), format_trajectory(history), sample
                    )
                    num_calls = 1
                    input_tokens += result.input_tokens
                    output_tokens += result.output_tokens
                    raw_outputs.append(result.text)
                    prediction = parse_prediction(result.text, standard=True)
                    if prediction.error:
                        parse_errors.append(prediction.error)
                else:
                    detected = False
                    for index, entry in enumerate(history, start=1):
                        result = backend.generate(
                            sample.get("question", ""),
                            format_trajectory(history, upto=index),
                            sample,
                        )
                        num_calls += 1
                        input_tokens += result.input_tokens
                        output_tokens += result.output_tokens
                        raw_outputs.append(result.text)
                        current = parse_prediction(result.text, standard=False)
                        if current.error:
                            parse_errors.append(f"step {entry.get('step')}: {current.error}")
                            continue
                        if current.is_hallucination:
                            from .parsing import ParsedPrediction

                            prediction = ParsedPrediction(
                                True,
                                int(entry.get("step")),
                                current.hallucination_reason,
                                "ok",
                            )
                            detected = True
                            break
                    if not detected:
                        from .parsing import ParsedPrediction

                        prediction = ParsedPrediction(False, None, None, "ok")

                status = "ok"
                if parse_errors:
                    status = "partial_parse_errors" if prediction.status == "ok" else prediction.status
                sample["is_hallucination_prediction"] = prediction.is_hallucination
                sample["hallucination_step_prediction"] = prediction.hallucination_step
                sample["hallucination_reason_prediction"] = prediction.hallucination_reason
                sample["parse_status"] = status
                sample["parse_errors"] = parse_errors
                sample["token_num"] = input_tokens
                sample["output_token_num"] = output_tokens
                sample["num_model_calls"] = num_calls
                sample["latency_seconds"] = time.perf_counter() - started
                sample["raw_prediction"] = raw_outputs[0] if method == "standard" else raw_outputs
                sample["run_metadata"] = _metadata(backend, method, "success")
                counts["completed"] += 1
            except Exception as exc:
                sample["is_hallucination_prediction"] = None
                sample["hallucination_step_prediction"] = None
                sample["hallucination_reason_prediction"] = None
                sample["parse_status"] = "inference_error"
                sample["parse_errors"] = [f"{type(exc).__name__}: {exc}"]
                sample["raw_prediction"] = raw_outputs
                sample["token_num"] = input_tokens
                sample["output_token_num"] = output_tokens
                sample["num_model_calls"] = num_calls
                sample["latency_seconds"] = time.perf_counter() - started
                sample["run_metadata"] = _metadata(backend, method, "error")
                counts["errors"] += 1

            atomic_write_json(destination, sample)
            print(
                f"[{counts['completed'] + counts['errors'] + counts['skipped']}] "
                f"{agent}/{path.name}: {sample['parse_status']}",
                flush=True,
            )
    return counts
