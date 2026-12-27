"""Unit tests for global reproducibility seeding and project configuration consistency."""

from __future__ import annotations

import os
import random
import unittest
from pathlib import Path

from src.common.repro import DEFAULT_SEED, set_global_seed

ROOT = Path(__file__).resolve().parents[1]


class ReproducibilityTests(unittest.TestCase):
    """Verify deterministic random seeding and synchronized project configuration."""

    def test_set_global_seed_produces_identical_sequences(self) -> None:
        set_global_seed(DEFAULT_SEED)
        first = [random.random() for _ in range(10)]
        self.assertEqual(os.environ.get("PYTHONHASHSEED"), str(DEFAULT_SEED))

        set_global_seed(DEFAULT_SEED)
        second = [random.random() for _ in range(10)]
        self.assertEqual(first, second)

    def test_experiment_config_matches_60_sample_mechanistic_study(self) -> None:
        cfg_text = (ROOT / "configs/experiment.yaml").read_text(encoding="utf-8")
        self.assertIn("seed: 42", cfg_text)
        self.assertIn("stratified_groups_n: 60", cfg_text)
        self.assertIn("heldout_ratio: 0.25", cfg_text)

    def test_required_deliverables_exist(self) -> None:
        for rel in ("main.py", "run.sh", "requirements.txt", "report.pdf", "LICENSE", "README.md"):
            self.assertTrue((ROOT / rel).exists(), f"Missing deliverable: {rel}")


if __name__ == "__main__":
    unittest.main()
