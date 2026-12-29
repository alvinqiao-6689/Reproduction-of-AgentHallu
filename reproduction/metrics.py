"""Table 4 metrics, subgroup analysis, uncertainty, and paper comparison."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from .data import AGENTS, as_bool, as_step, load_json, sample_paths, step_level

CATEGORY_SHORT = {
    "Planning Hallucination": "Planning",
    "Retrieval Hallucination": "Retrieval",
    "Reasoning Hallucination": "Reasoning",
    "Human-Interaction Hallucination": "Human",
    "Tool-Use Hallucination": "Tool-Use",
}

# Published reference values, in percent. These are never substituted for runs.
PAPER_QWEN3_8B = {
    "macro_f1": 49.5,
    "macro_recall": 54.2,
    "accuracy": 49.5,
    "step_accuracy": 15.1,
    "geval": 0.9,
    "categories": {
        "Planning Hallucination": {"step_accuracy": 4.5, "geval": 1.2},
        "Retrieval Hallucination": {"step_accuracy": 28.1, "geval": 1.3},
        "Reasoning Hallucination": {"step_accuracy": 17.0, "geval": 0.9},
        "Human-Interaction Hallucination": {"step_accuracy": 23.3, "geval": 1.2},
        "Tool-Use Hallucination": {"step_accuracy": 3.9, "geval": 0.2},
    },
}


def load_predictions(results_dir: str | Path) -> list[tuple[Path, dict[str, Any]]]:
    root = Path(results_dir)
    records: list[tuple[Path, dict[str, Any]]] = []
    for path in sample_paths(root, [agent for agent in AGENTS if (root / agent).is_dir()]):
        records.append((path, load_json(path)))
    if not records:
        raise ValueError(f"No prediction JSON files found under {root}")
    return records


def binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    _, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        average="macro",
        zero_division=0,
    )
    matrix = np.zeros((3, 3), dtype=int).tolist()
    # Rows/columns are non-hallucinated, hallucinated, and invalid respectively.
    for truth, prediction in zip(y_true, y_pred):
        matrix[truth][prediction if prediction in (0, 1) else 2] += 1
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix_with_invalid": matrix,
    }


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return [max(0.0, centre - margin), min(1.0, centre + margin)]


def _subset_metrics(records: list[tuple[Path, dict[str, Any]]]) -> dict[str, Any]:
    y_true: list[int] = []
    y_pred: list[int] = []
    step_true: list[int] = []
    step_pred: list[int] = []
    parse_ok = 0
    for _, item in records:
        truth = as_bool(item.get("is_hallucination"))
        if truth is None:
            continue
        prediction = as_bool(item.get("is_hallucination_prediction"))
        y_true.append(int(truth))
        y_pred.append(int(prediction) if prediction is not None else -1)
        if truth:
            gold = as_step(item.get("hallucination_step"))
            predicted = as_step(item.get("hallucination_step_prediction"))
            if gold is not None:
                step_true.append(gold)
                step_pred.append(predicted if predicted is not None else -1)
        if item.get("parse_status") == "ok":
            parse_ok += 1

    metrics = binary_metrics(y_true, y_pred)
    matches = sum(int(gold == predicted) for gold, predicted in zip(step_true, step_pred))
    metrics.update(
        {
            "num_samples": len(y_true),
            "num_hallucinated": len(step_true),
            "step_accuracy": matches / len(step_true) if step_true else 0.0,
            "step_accuracy_wilson_95": wilson_interval(matches, len(step_true)),
            "num_step_correct": matches,
            "parse_success_rate": parse_ok / len(records) if records else 0.0,
        }
    )
    return metrics


def _group_metrics(
    records: list[tuple[Path, dict[str, Any]]], key: Callable[[Path, dict[str, Any]], str]
) -> dict[str, Any]:
    groups: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
    for path, item in records:
        groups.setdefault(key(path, item), []).append((path, item))
    return {name: _subset_metrics(values) for name, values in sorted(groups.items())}


def evaluate_predictions(results_dir: str | Path) -> dict[str, Any]:
    records = load_predictions(results_dir)
    overall = _subset_metrics(records)
    overall["average_input_tokens"] = float(
        np.mean([item.get("token_num", 0) or 0 for _, item in records])
    )
    overall["average_output_tokens"] = float(
        np.mean([item.get("output_token_num", 0) or 0 for _, item in records])
    )
    overall["average_model_calls"] = float(
        np.mean([item.get("num_model_calls", 0) or 0 for _, item in records])
    )
    overall["average_latency_seconds"] = float(
        np.mean([item.get("latency_seconds", 0) or 0 for _, item in records])
    )
    overall["agent_file_counts"] = dict(Counter(path.parent.name for path, _ in records))
    overall["is_full_dataset"] = len(records) == 693 and set(overall["agent_file_counts"].values()) == {91, 93, 94, 47, 100, 104, 164}

    categories = _group_metrics(
        records, lambda _, item: item.get("hallucination_category") or "Non-Hallucination"
    )
    result = {
        "overall": overall,
        "by_category": categories,
        "by_domain": _group_metrics(records, lambda _, item: str(item.get("question_domain"))),
        "by_agent": _group_metrics(records, lambda path, _: path.parent.name),
        "by_trajectory_level": _group_metrics(
            records, lambda _, item: step_level(len(item.get("history", [])))
        ),
        "by_subcategory": _group_metrics(
            records,
            lambda _, item: item.get("hallucination_subcategory") or "Non-Hallucination",
        ),
    }
    return result


def compare_with_paper(metrics: dict[str, Any]) -> dict[str, Any]:
    overall = metrics["overall"]
    comparison: dict[str, Any] = {
        "unit": "percentage points for deltas; G-EVAL uses its 1-5 scale",
        "overall": {},
        "categories": {},
        "warning": "Deltas are descriptive only unless the run covers all 693 samples with the same model, prompt, decoding, and judge.",
    }
    for key in ("macro_f1", "macro_recall", "accuracy", "step_accuracy"):
        reproduced = overall[key] * 100
        comparison["overall"][key] = {
            "paper_percent": PAPER_QWEN3_8B[key],
            "reproduced_percent": reproduced,
            "delta_percentage_points": reproduced - PAPER_QWEN3_8B[key],
        }
    for category, reference in PAPER_QWEN3_8B["categories"].items():
        reproduced = metrics["by_category"].get(category, {}).get("step_accuracy", 0.0) * 100
        comparison["categories"][category] = {
            "paper_percent": reference["step_accuracy"],
            "reproduced_percent": reproduced,
            "delta_percentage_points": reproduced - reference["step_accuracy"],
        }
    return comparison


def add_geval_metrics(metrics: dict[str, Any], results_dir: str | Path) -> None:
    """Aggregate G-EVAL over all gold-hallucinated samples; missing scores count as zero."""
    records = load_predictions(results_dir)
    hallucinated = [(path, item) for path, item in records if as_bool(item.get("is_hallucination"))]
    scores = [float(item.get("geval_score", 0.0) or 0.0) for _, item in hallucinated]
    metrics["overall"]["geval"] = float(np.mean(scores)) if scores else 0.0
    metrics["overall"]["num_geval_scored"] = sum("geval_score" in item for _, item in hallucinated)
    for category, values in metrics["by_category"].items():
        subset = [item for _, item in hallucinated if (item.get("hallucination_category") or "Non-Hallucination") == category]
        values["geval"] = (
            float(np.mean([float(item.get("geval_score", 0.0) or 0.0) for item in subset]))
            if subset
            else 0.0
        )
        values["num_geval_scored"] = sum("geval_score" in item for item in subset)


def metrics_markdown(metrics: dict[str, Any], title: str = "AgentHallu evaluation") -> str:
    overall = metrics["overall"]
    comparison = compare_with_paper(metrics)
    lines = [
        f"# {title}",
        "",
        "> Paper values are reference targets, not locally reproduced results. All reproduced metrics below are computed only from the supplied prediction files.",
        "",
        f"- Samples: **{overall['num_samples']} / 693**; gold hallucinated: **{overall['num_hallucinated']} / 443**",
        f"- Full official dataset: **{overall['is_full_dataset']}**",
        f"- Parse success: **{overall['parse_success_rate'] * 100:.2f}%**",
        f"- Mean input tokens: **{overall['average_input_tokens']:.1f}**; mean output tokens: **{overall['average_output_tokens']:.1f}**",
        "",
        "| Metric | Paper Qwen3-8B (%) | Reproduced (%) | Delta (pp) |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "macro_f1": "Macro-F1",
        "macro_recall": "Macro-recall",
        "accuracy": "Judgment accuracy",
        "step_accuracy": "Step localization accuracy",
    }
    for key, label in labels.items():
        row = comparison["overall"][key]
        lines.append(
            f"| {label} | {row['paper_percent']:.1f} | {row['reproduced_percent']:.2f} | {row['delta_percentage_points']:+.2f} |"
        )
    ci = overall["step_accuracy_wilson_95"]
    lines.extend(
        [
            "",
            f"Step-accuracy Wilson 95% interval: [{ci[0] * 100:.2f}%, {ci[1] * 100:.2f}%].",
            "",
            "| Category | Gold n | Paper step Acc (%) | Reproduced (%) | Delta (pp) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for category, row in comparison["categories"].items():
        n = metrics["by_category"].get(category, {}).get("num_hallucinated", 0)
        lines.append(
            f"| {CATEGORY_SHORT.get(category, category)} | {n} | {row['paper_percent']:.1f} | "
            f"{row['reproduced_percent']:.2f} | {row['delta_percentage_points']:+.2f} |"
        )
    if "geval" in overall:
        lines.extend(
            [
                "",
                f"G-EVAL: **{overall['geval']:.3f}** on the 1-5 scale "
                f"({overall['num_geval_scored']}/{overall['num_hallucinated']} judged; missing scores count as zero).",
            ]
        )
    lines.extend(["", "## Metrics by trajectory length", "", "| Level | n | Judgment Acc (%) | Step Acc (%) |", "|---|---:|---:|---:|"])
    for level, row in metrics["by_trajectory_level"].items():
        lines.append(f"| {level} | {row['num_samples']} | {row['accuracy'] * 100:.2f} | {row['step_accuracy'] * 100:.2f} |")
    lines.extend(["", "## Metrics by domain", "", "| Domain | n | Judgment Acc (%) | Step Acc (%) |", "|---|---:|---:|---:|"])
    for domain, row in metrics["by_domain"].items():
        lines.append(f"| {domain} | {row['num_samples']} | {row['accuracy'] * 100:.2f} | {row['step_accuracy'] * 100:.2f} |")
    return "\n".join(lines) + "\n"
