"""Dataset loading and AgentHallu-compatible trajectory formatting."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

AGENTS = (
    "BFCL",
    "Camel",
    "Magentic_One",
    "Octotools",
    "OpenDeepSearch",
    "OpenManus",
    "SmolAgents",
)
HALLUCINATION_CATEGORIES = (
    "Planning Hallucination",
    "Retrieval Hallucination",
    "Reasoning Hallucination",
    "Human-Interaction Hallucination",
    "Tool-Use Hallucination",
)


def numeric_key(path: Path) -> tuple[int, str]:
    match = re.search(r"\d+", path.stem)
    return (int(match.group()) if match else 0, path.name)


def sample_paths(data_root: str | Path, agents: Iterable[str] = AGENTS) -> list[Path]:
    root = Path(data_root)
    paths: list[Path] = []
    for agent in agents:
        if agent not in AGENTS:
            raise ValueError(f"Unknown agent {agent!r}; choose from {AGENTS}")
        directory = root / agent
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing dataset directory: {directory}")
        paths.extend(sorted(directory.glob("*.json"), key=numeric_key))
    return paths


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def iter_samples(
    data_root: str | Path, agents: Iterable[str] = AGENTS
) -> Iterator[tuple[str, Path, dict[str, Any]]]:
    for path in sample_paths(data_root, agents):
        yield path.parent.name, path, load_json(path)


def question_text(question: Any) -> str:
    """Match the official implementation's string conversion exactly."""
    return question if isinstance(question, str) else str(question)


def _json_object(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ": "))


def _tool_call_chunks(tool_calls: list[dict[str, Any]] | None) -> list[str]:
    return [
        f'{{Calling tool: "{call.get("name")}" with arguments: '
        f'{_json_object(call.get("arguments", {}))}}}'
        for call in (tool_calls or [])
    ]


def _response_chunks(responses: list[Any] | None) -> list[str]:
    chunks: list[str] = []
    for response in responses or []:
        if isinstance(response, str):
            chunks.append(response)
        elif isinstance(response, dict):
            chunks.append(json.dumps(response, ensure_ascii=False))
        elif isinstance(response, list):
            chunks.append(", ".join(str(item) for item in response))
        else:
            # The official code silently ignores scalar responses. Preserving them
            # is safer and does not alter any shipped sample that lacks scalars.
            chunks.append(str(response))
    return chunks


def format_step(entry: dict[str, Any]) -> str:
    step = entry.get("step")
    # Keep None -> "None" to match the released formatter byte-for-byte.
    content = f"Content at step {step}: {{{entry.get('content')}}}"
    calls = f"Tool Calls at step {step}: {_tool_call_chunks(entry.get('tool_calls'))}"
    responses = (
        f"Tool Responses at step {step}: "
        f"{_response_chunks(entry.get('tool_responses'))}"
    )
    return f"Step {step}: " + "; ".join((content, calls, responses))


def format_trajectory(history: list[dict[str, Any]], upto: int | None = None) -> list[str]:
    selected = history if upto is None else history[:upto]
    return [format_step(entry) for entry in selected]


def as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    return None


def as_step(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        match = re.search(r"-?\d+", value)
        if match:
            return int(match.group())
    return None


def step_level(number_of_steps: int) -> str:
    if number_of_steps <= 5:
        return "Level 1 (<=5)"
    if number_of_steps <= 10:
        return "Level 2 (6-10)"
    return "Level 3 (>=11)"


def atomic_write_json(path: str | Path, value: Any) -> None:
    """Write a complete JSON file or leave the previous version untouched."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def dataset_fingerprint(data_root: str | Path) -> str:
    digest = hashlib.sha256()
    for path in sample_paths(data_root):
        digest.update(str(path.relative_to(data_root)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def audit_dataset(data_root: str | Path) -> dict[str, Any]:
    records = list(iter_samples(data_root))
    if not records:
        raise ValueError(f"No samples found under {data_root}")

    errors: list[str] = []
    category_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    agent_counts: Counter[str] = Counter()
    subcategory_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    level_counts: Counter[str] = Counter()
    step_counts: list[int] = []

    for agent, path, sample in records:
        history = sample.get("history")
        if not isinstance(history, list) or len(history) < 3:
            errors.append(f"{path}: history must contain at least three steps")
            continue
        label = as_bool(sample.get("is_hallucination"))
        if label is None:
            errors.append(f"{path}: invalid is_hallucination")
            continue
        label_counts["hallucinated" if label else "non_hallucinated"] += 1
        category = sample.get("hallucination_category") or "Non-Hallucination"
        category_counts[category] += 1
        domain_counts[str(sample.get("question_domain"))] += 1
        subcategory = sample.get("hallucination_subcategory")
        if subcategory:
            subcategory_counts[str(subcategory)] += 1
        agent_counts[agent] += 1
        step_counts.append(len(history))
        level_counts[step_level(len(history))] += 1
        history_steps = {as_step(entry.get("step")) for entry in history}
        gold_step = as_step(sample.get("hallucination_step"))
        if label:
            if category not in HALLUCINATION_CATEGORIES:
                errors.append(f"{path}: invalid category {category!r}")
            if gold_step not in history_steps:
                errors.append(f"{path}: gold step {gold_step} absent from history")
            if not sample.get("hallucination_reason"):
                errors.append(f"{path}: missing human explanation")
        elif gold_step is not None:
            errors.append(f"{path}: non-hallucinated sample has a gold step")

    return {
        "num_samples": len(records),
        "num_valid_samples": sum(label_counts.values()),
        "num_hallucinated": label_counts["hallucinated"],
        "num_non_hallucinated": label_counts["non_hallucinated"],
        "agents": dict(sorted(agent_counts.items())),
        "labels": dict(sorted(label_counts.items())),
        "categories": dict(sorted(category_counts.items())),
        "subcategories": dict(sorted(subcategory_counts.items())),
        "domains": dict(sorted(domain_counts.items())),
        "trajectory_levels": dict(sorted(level_counts.items())),
        "trajectory_steps": {
            "mean": sum(step_counts) / len(step_counts),
            "min": min(step_counts),
            "max": max(step_counts),
        },
        "validation_errors": errors,
        "sha256": dataset_fingerprint(data_root),
    }
