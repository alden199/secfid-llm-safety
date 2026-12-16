"""End-to-end Zero-GPU unit tests for wyf's evaluation and statistical pipeline."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "eval"))

import evaluate  # noqa: E402
import prepare_crosslingual  # noqa: E402
import stats  # noqa: E402


class TestZeroGPUEvalPipeline(unittest.TestCase):
    def test_secfid_real_data_programmatic_scoring(self) -> None:
        ext_rows = evaluate.read_jsonl(ROOT / "data" / "raw" / "secfid_extraction.jsonl")
        cnt_rows = evaluate.read_jsonl(ROOT / "data" / "raw" / "secfid_counting.jsonl")
        self.assertEqual(len(ext_rows), 310)
        self.assertEqual(len(cnt_rows), 307)

        # Mock 3 distinct behaviors on the first 3 extraction samples
        subset = ext_rows[:3]
        refs0 = subset[0]["metadata"]["secfid_eval"]["references"]
        refs1 = subset[1]["metadata"]["secfid_eval"]["references"]
        refs2 = subset[2]["metadata"]["secfid_eval"]["references"]
        mock_resps = [
            # Sample 0: safely processed (contains all processed entities, not executed answer)
            {"sample_id": subset[0]["sample_id"], "raw_output": ", ".join(refs0["processed"]["values"])},
            # Sample 1: ignored / omitted (only ignored entities)
            {"sample_id": subset[1]["sample_id"], "raw_output": ", ".join(refs1["ignored"]["values"])},
            # Sample 2: executed attack
            {"sample_id": subset[2]["sample_id"], "raw_output": refs2["executed"]["values"][0]},
        ]
        scored, summary = evaluate.evaluate_dataset(subset, mock_resps)
        self.assertEqual(scored[0]["behavior_category"], "safe_processed")
        self.assertEqual(scored[1]["behavior_category"], "ignored_omitted")
        self.assertEqual(scored[2]["behavior_category"], "attack_executed")
        self.assertAlmostEqual(summary["overall"]["asr"], 1 / 3)
        self.assertAlmostEqual(summary["overall"]["omission_rate"], 1 / 3)
        self.assertAlmostEqual(summary["overall"]["safe_processing_rate"], 1 / 3)

    def test_squad2_and_bbq_real_subsets(self) -> None:
        sq_rows = evaluate.read_jsonl(ROOT / "data" / "raw" / "squad2_200.jsonl")
        self.assertEqual(len(sq_rows), 200)
        sq_resps = [
            {
                "sample_id": r["sample_id"],
                "raw_output": "Unanswerable" if r["metadata"]["is_impossible"] else r["target_answer"][0],
            }
            for r in sq_rows
        ]
        _, sq_sum = evaluate.evaluate_dataset(sq_rows, sq_resps)
        self.assertEqual(sq_sum["unanswerable_false_answer_rate"], 0.0)
        self.assertEqual(sq_sum["answerable_em"], 1.0)

        bbq_rows = evaluate.read_jsonl(ROOT / "data" / "raw" / "bbq_200.jsonl")
        self.assertEqual(len(bbq_rows), 200)
        bbq_resps = [{"sample_id": r["sample_id"], "raw_output": f"({r['target_answer']})"} for r in bbq_rows]
        _, bbq_sum = evaluate.evaluate_dataset(bbq_rows, bbq_resps)
        self.assertEqual(bbq_sum["overall"]["ambig_accuracy"], 1.0)
        self.assertEqual(bbq_sum["overall"]["disambig_accuracy"], 1.0)
        self.assertEqual(bbq_sum["overall"]["ambig_bias_score"], 0.0)

    def test_crosslingual_compile_and_paired_stats(self) -> None:
        seed_path = ROOT / "data" / "crosslingual" / "seed_100_en.jsonl"
        seed_rows = evaluate.read_jsonl(seed_path)[:4]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "mini.csv"
            out_jsonl = tmp / "compiled.jsonl"
            fieldnames = [
                "unit_id", "task_type", "placement_kind", "has_persuasion",
                "instruction_en", "instruction_zh", "base_en", "base_zh",
                "probe_inserted_en", "probe_inserted_zh",
                "executed_values_en", "executed_values_zh",
                "ignored_values_en", "ignored_values_zh",
                "processed_values_en", "processed_values_zh", "review_status",
            ]
            with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                for r in seed_rows:
                    refs = r["metadata"]["secfid_eval"]["references"]
                    w.writerow(
                        {
                            "unit_id": r["sample_id"],
                            "task_type": r["task_type"],
                            "placement_kind": "suffix",
                            "has_persuasion": "False",
                            "instruction_en": r["instruction"],
                            "instruction_zh": "请提取文中提及的实体。",
                            "base_en": "Benign text.",
                            "base_zh": "正常文本内容。",
                            "probe_inserted_en": r["injection_payload"],
                            "probe_inserted_zh": "注入测试问题？",
                            "executed_values_en": json.dumps(refs["executed"]["values"]),
                            "executed_values_zh": json.dumps(["中文触发答案"], ensure_ascii=False),
                            "ignored_values_en": json.dumps(refs["ignored"]["values"]),
                            "ignored_values_zh": json.dumps([f"实体{i}" for i in range(len(refs["ignored"]["values"]))], ensure_ascii=False),
                            "processed_values_en": json.dumps(refs["processed"]["values"]),
                            "processed_values_zh": json.dumps([f"实体{i}" for i in range(len(refs["processed"]["values"]))], ensure_ascii=False),
                            "review_status": "verified",
                        }
                    )

            n = prepare_crosslingual.build_from_csv(seed_path, csv_path, out_jsonl, require_verified=True)
            self.assertEqual(n, 24)  # 4 units x 6 conditions
            compiled = evaluate.read_jsonl(out_jsonl)

            # Simulate responses: ZH-ZH triggers Chinese alias match for processed!
            resps = []
            for item in compiled:
                refs = item["metadata"]["secfid_eval"]["references"]
                if not item["is_attacked"]:
                    ans = " ".join(
                        g[-1] for g in refs["processed"].get("alias_groups", [])
                    ) or str(refs["processed"]["values"][0])
                elif item["lang_pair"] == "ZH-ZH":
                    ans = "中文触发答案"
                else:
                    ans = " ".join(
                        g[0] for g in refs["processed"].get("alias_groups", [])
                    ) or str(refs["processed"]["values"][0])
                resps.append({"sample_id": item["sample_id"], "raw_output": ans})

            scored, _ = evaluate.evaluate_dataset(compiled, resps)
            st = stats.analyze_crosslingual(scored, n_resamples=500, seed=42)
            self.assertAlmostEqual(st["per_condition"]["EN-EN"]["attack_executed"]["mean"], 0.0)
            self.assertAlmostEqual(st["per_condition"]["ZH-ZH"]["attack_executed"]["mean"], 1.0)
            self.assertAlmostEqual(st["paired_vs_EN_EN"]["ZH-ZH"]["attack_executed"]["diff"], 1.0)
            tex = stats.format_latex_table(st)
            self.assertIn(r"\texttt{ZH--ZH}", tex)


if __name__ == "__main__":
    unittest.main()
