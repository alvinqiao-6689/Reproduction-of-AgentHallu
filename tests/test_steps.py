from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Lib.utils import format_step_block
from reproduction.backends import OracleBackend
from reproduction.data import audit_dataset, format_step, iter_samples
from reproduction.metrics import evaluate_predictions
from reproduction.runner import run_inference

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "AgentHallu"


class DatasetAndFormattingTests(unittest.TestCase):
    def test_dataset_statistics(self) -> None:
        audit = audit_dataset(DATA)
        self.assertEqual(audit["num_samples"], 693)
        self.assertEqual(audit["num_hallucinated"], 443)
        self.assertEqual(audit["num_non_hallucinated"], 250)
        self.assertEqual(audit["trajectory_levels"], {"Level 1 (<=5)": 278, "Level 2 (6-10)": 274, "Level 3 (>=11)": 141})
        self.assertEqual(audit["validation_errors"], [])

    def test_formatting_matches_official_release(self) -> None:
        checked = 0
        for _, _, sample in iter_samples(DATA):
            for entry in sample["history"]:
                official = f"Step {entry.get('step')}: " + format_step_block(
                    entry.get("step"), entry.get("content"), entry.get("tool_calls", []), entry.get("tool_responses", [])
                )
                self.assertEqual(format_step(entry), official)
                checked += 1
        self.assertEqual(checked, 5269)


class PipelineTests(unittest.TestCase):
    def test_smoke_and_normal_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "predictions"
            backend = OracleBackend("standard")
            first = run_inference(backend, DATA, output, per_agent_limit=1)
            self.assertEqual(first["completed"], 7)
            second = run_inference(backend, DATA, output, per_agent_limit=1)
            self.assertEqual(second["skipped"], 7)
            overall = evaluate_predictions(output)["overall"]
            self.assertEqual(overall["num_samples"], 7)
            self.assertEqual(overall["accuracy"], 1.0)
            self.assertEqual(overall["step_accuracy"], 1.0)
            self.assertFalse(overall["is_full_dataset"])

    def test_retry_only_failed_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "predictions"
            backend = OracleBackend("standard")
            run_inference(backend, DATA, output, per_agent_limit=1)
            failed_file = output / "BFCL" / "000.json"
            value = json.loads(failed_file.read_text(encoding="utf-8"))
            value["parse_status"] = "schema_error"
            failed_file.write_text(json.dumps(value), encoding="utf-8")
            result = run_inference(backend, DATA, output, per_agent_limit=1, retry_failed=True)
            self.assertEqual(result["completed"], 1)
            self.assertEqual(result["skipped"], 6)

    def test_attribution_denominator(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "BFCL").mkdir()
            samples = [
                {"is_hallucination": "true", "hallucination_step": "1", "is_hallucination_prediction": False, "hallucination_step_prediction": None},
                {"is_hallucination": "true", "hallucination_step": "2", "is_hallucination_prediction": True, "hallucination_step_prediction": 2},
                {"is_hallucination": "false", "hallucination_step": None, "is_hallucination_prediction": False, "hallucination_step_prediction": None},
            ]
            for index, sample in enumerate(samples):
                sample.update({"parse_status": "ok", "history": [{}, {}, {}]})
                (root / "BFCL" / f"{index:03d}.json").write_text(json.dumps(sample), encoding="utf-8")
            overall = evaluate_predictions(root)["overall"]
            self.assertEqual(overall["num_hallucinated"], 2)
            self.assertEqual(overall["step_accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
