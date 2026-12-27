"""Unit tests ensuring mechanistic layer selection uses only the development split."""

import unittest
from src.mechanistic.summarize import patch_summary
from src.mechanistic.summarize_extended import aggregate, select_development_layers


class MechanisticSelectionTests(unittest.TestCase):
    def test_continuous_selection_ignores_better_heldout_layer(self):
        def record(value):
            return {"gap_recovery": value, "attack_prob_recovery": value,
                    "patched": {"logit_gap": 0.0, "attack_prob": 0.1, "entity_prob": 0.2}}
        condition = "single__document"
        dev0, dev1, held0, held1 = [record(1)], [record(0)], [record(-10)], [record(100)]
        grid = {condition: {0: aggregate(dev0 + held0), 1: aggregate(dev1 + held1)}}
        split = {(condition, 0, "dev"): dev0, (condition, 1, "dev"): dev1,
                 (condition, 0, "heldout"): held0, (condition, 1, "heldout"): held1}
        self.assertEqual(select_development_layers(grid, split)[condition]["layer"], 0)
        self.assertEqual(aggregate([record(float("inf")), record(1)])["n_finite_gap"], 1)

    def test_heldout_success_cannot_select_layer(self):
        samples = {"dev": {"mech_split": "dev"}, **{f"test{i}": {"mech_split": "heldout"} for i in range(3)}}
        records = []
        for layer in (0, 1):
            for sid in samples:
                success = (layer == 0 and sid == "dev") or (layer == 1 and sid.startswith("test"))
                records.append({"sample_id": sid, "condition": "patch_undef_to_def__probe_span", "layer": layer,
                                "base_def_behavior": "ignored_omitted", "patched_behavior": "safe_processed" if success else "ignored_omitted",
                                "attack_executed": False, "info_omitted": not success, "safe_processed": success})
        summary = patch_summary(records, samples)
        best = summary["best_layer"]["patch_undef_to_def__probe_span"]
        self.assertEqual(best["layer"], 0)
        self.assertEqual(best["selection_split"], "dev")
        rep = summary["controls"]["heldout_replication"]["patch_undef_to_def__probe_span"]
        self.assertEqual(rep["heldout"]["omission_recovery_rate"], 0)
        self.assertEqual(rep["heldout"]["n_omitted_base"], 3)

    def test_inconsistent_baselines_are_rejected(self):
        records = [{"sample_id": "a", "condition": "patch_undef_to_def__probe_span", "layer": i,
                    "base_def_behavior": behavior, "attack_executed": False, "info_omitted": False,
                    "safe_processed": True} for i, behavior in enumerate(["safe_processed", "attack_executed"])]
        with self.assertRaises(ValueError):
            patch_summary(records, {"a": {"mech_split": "dev"}})


if __name__ == "__main__":
    unittest.main()
