"""Generated fixture checks: no external network or patient records."""
import unittest
import pandas as pd
from train_model import FEATURES, TARGET, prepare
class RegressionChecks(unittest.TestCase):
    def setUp(self):
        rows = [[20+i, 6+i/10, 30+i, i%5, 60+i, 2000+i*100, "X", "Demo", 3+i%5] for i in range(20)]
        self.df = pd.DataFrame(rows + rows[:5], columns=FEATURES+[TARGET])
    def test_duplicates(self):
        clean, _, _, _ = prepare(self.df)
        self.assertEqual(len(clean), 20)
    def test_no_group_leakage(self):
        _, groups, tr, te = prepare(self.df)
        self.assertTrue(set(groups.iloc[tr]).isdisjoint(groups.iloc[te]))
    def test_repeatable_split(self):
        a, b = prepare(self.df)[2:], prepare(self.df)[2:]
        self.assertEqual(a[0].tolist(), b[0].tolist())
        self.assertEqual(a[1].tolist(), b[1].tolist())

    def test_missing_columns(self):
        with self.assertRaises(ValueError): prepare(self.df.drop(columns=[TARGET]))
    def test_nan_numeric(self):
        self.df.loc[0, FEATURES[0]] = float("nan")
        with self.assertRaises(ValueError): prepare(self.df)
    def test_missing_category(self):
        self.df.loc[0, "Gender"] = ""
        with self.assertRaises(ValueError): prepare(self.df)
    def test_numeric_string(self):
        self.df[FEATURES[0]] = self.df[FEATURES[0]].astype(str)
        clean, _, _, _ = prepare(self.df)
        self.assertTrue(pd.api.types.is_numeric_dtype(clean[FEATURES[0]]))
