#!/usr/bin/env python3
"""数据审计与无模型链路测试"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from reproduction.backends import OracleBackend
from reproduction.data import audit_dataset, atomic_write_json
from reproduction.metrics import evaluate_predictions, metrics_markdown
from reproduction.runner import run_inference


def run_audit(data_root: Path, output_dir: Path) -> None:
    result = audit_dataset(data_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / "audit.json", result)
    summary = [
        "# 数据审计结果",
        "",
        f"- 样本数：{result['num_samples']}",
        f"- 幻觉／非幻觉：{result['num_hallucinated']}／{result['num_non_hallucinated']}",
        f"- 平均轨迹长度：{result['trajectory_steps']['mean']:.6f}",
        f"- 验证错误数：{len(result['validation_errors'])}",
        f"- 数据 SHA-256：`{result['sha256']}`",
        "",
        "完整分类统计见 audit.json。",
    ]
    (output_dir / "简要结果.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("num_samples", "num_hallucinated", "num_non_hallucinated", "validation_errors")}, ensure_ascii=False, indent=2))


def run_smoke(data_root: Path, output_root: Path, per_agent_limit: int) -> None:
    print("读取金标准标签")
    for method in ("standard", "step_by_step"):
        output_dir = output_root / method
        counts = run_inference(
            OracleBackend(method=method),
            data_root,
            output_dir,
            method=method,
            per_agent_limit=per_agent_limit,
            overwrite=True,
        )
        metrics = evaluate_predictions(output_dir)
        evaluation_dir = output_dir / "evaluation"
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(evaluation_dir / "metrics.json", metrics)
        (evaluation_dir / "metrics.md").write_text(
            metrics_markdown(metrics, f"第 6 步链路测试：{method}"), encoding="utf-8"
        )
        print(method, counts, "samples=", metrics["overall"]["num_samples"])
    print("链路测试完成。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "smoke", "all"], nargs="?", default="all")
    parser.add_argument("--data-root", default="AgentHallu")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--per-agent-limit", type=int, default=1)
    args = parser.parse_args()
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    if args.command in {"audit", "all"}:
        run_audit(data_root, output_dir / "data_audit")
    if args.command in {"smoke", "all"}:
        run_smoke(data_root, output_dir / "smoke_test", args.per_agent_limit)


if __name__ == "__main__":
    main()
