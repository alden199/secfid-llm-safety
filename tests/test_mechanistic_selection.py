import unittest
from src.mechanistic.summarize import patch_summary


class MechanisticSelectionTests(unittest.TestCase):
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
