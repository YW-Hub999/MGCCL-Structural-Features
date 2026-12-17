import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from extract_features import extract_features
from merge_eoa_features import merge_features

ROOT = Path(__file__).resolve().parents[1]
TRANSACTIONS = ROOT / "example" / "transactions.csv"
BASE = ROOT / "example" / "base_eoa.csv"


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def extract(self, name, **kwargs):
        return extract_features(TRANSACTIONS, self.directory / f"{name}.csv", **kwargs)[0]

    def test_example_snapshot_and_boundary_values(self):
        f = self.extract("all")
        expected = pd.read_csv(ROOT / "example" / "expected_features.csv", index_col="addr")
        pd.testing.assert_frame_equal(f, expected, rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(f.loc["A", "recv_entropy"], 0.8112781244591328)
        self.assertAlmostEqual(f.loc["A", "starness"], 0.5)
        self.assertAlmostEqual(f.loc["B", "starness"], 1.0)
        self.assertAlmostEqual(f.loc["D", "recv_entropy"], 1.0)
        self.assertAlmostEqual(f.loc["G", "starness"], -0.5)
        np.testing.assert_array_equal(f["num_unique_recv"], f["star_k"])

    def test_count_weighted_entropy_only_changes_entropy(self):
        a = self.extract("row")
        b = self.extract("count", frequency="transaction_count")
        self.assertAlmostEqual(b.loc["A", "recv_entropy"],
                               -0.9 * math.log2(0.9) - 0.1 * math.log2(0.1))
        pd.testing.assert_frame_equal(a.drop(columns="recv_entropy"),
                                      b.drop(columns="recv_entropy"))

    def test_single_feature_modes(self):
        f = self.extract("all")
        for flag, columns in [("entropy", ["recv_entropy"]), ("star", ["starness"]),
                              ("both", ["recv_entropy", "starness"])]:
            variant = self.extract(flag, feature_set=flag)
            pd.testing.assert_frame_equal(variant, f[columns])

    def test_merge(self):
        self.extract("all")
        merged, info = merge_features(BASE, self.directory / "all.csv",
                                      self.directory / "merged.csv")
        expected = pd.read_csv(ROOT / "example" / "expected_merged.csv")
        pd.testing.assert_frame_equal(merged, expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(info["unmatched_rows"], 4)
        self.assertEqual(merged.loc[merged.Address == "Z", "starness"].iat[0], 0)

    def test_no_amount_column_and_missing_count(self):
        path = self.directory / "no_amount.csv"
        path.write_text(":START_ID,:END_ID\nA,B\nA,C\nA,B\n", encoding="utf-8")
        features, _ = extract_features(path, self.directory / "all.csv")
        self.assertEqual(features.loc["A", "avg_amount"], 0)
        self.assertAlmostEqual(features.loc["A", "max_recv_share"], 2 / 3)
        with self.assertRaises(ValueError):
            extract_features(path, self.directory / "count.csv", frequency="transaction_count")

    def test_no_overwrite_or_duplicate_feature_join(self):
        self.extract("all")
        with self.assertRaises(FileExistsError):
            self.extract("all")
        with self.assertRaises(ValueError):
            merge_features(BASE, self.directory / "all.csv", BASE, overwrite=True)
        dup = self.directory / "dup.csv"
        dup.write_text("addr,starness\nA,1\nA,0\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            merge_features(BASE, dup, self.directory / "invalid.csv")

    def test_benchmark_report(self):
        report = self.directory / "timings.json"
        _, info = extract_features(TRANSACTIONS, self.directory / "all.csv",
                                   report_file=report)
        self.assertTrue(report.is_file())
        self.assertEqual(info["edge_record_count"], 14)
        self.assertEqual(info["extracted_senders"], 6)
        self.assertGreater(info["timing"]["total_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
