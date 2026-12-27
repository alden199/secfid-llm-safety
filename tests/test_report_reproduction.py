"""Unit tests verifying main.py mechanistic arguments and review-sheet preservation."""

import unittest
from unittest.mock import patch

import main
from src.baseline.prepare_review_materials import preserve_review


class ReportReproductionTests(unittest.TestCase):
    def test_main_supplies_the_60_sample_summary_arguments(self):
        commands = []
        with patch.object(main, "run_cmd", side_effect=commands.append):
            main.run_analysis()
        cmd = next(c for c in commands if "src/mechanistic/summarize.py" in c)
        for flag in ["--probe", "--patch", "--samples", "--capability", "--out-json", "--out-dir"]:
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[cmd.index("--samples")+1], "results/mechanistic/stratified_samples_60.jsonl")
        self.assertEqual(cmd[cmd.index("--out-json")+1], "results/mechanistic/mechanistic_summary_60.json")

    def test_regeneration_preserves_signed_review_only_for_unchanged_source(self):
        original = {"id": "1", "source": "unchanged", "human_review_status": "verified", "reviewer": "Reviewer"}
        fresh = {"id": "1", "source": "unchanged", "human_review_status": "pending", "reviewer": ""}
        self.assertEqual(preserve_review([fresh.copy()], [original], ["id"], ["source"])[0]["reviewer"], "Reviewer")
        modified = {**fresh, "source": "new text"}
        result = preserve_review([modified], [original], ["id"], ["source"])[0]
        self.assertEqual(result["human_review_status"], "pending")
        self.assertEqual(result["reviewer"], "")


if __name__ == "__main__": unittest.main()
