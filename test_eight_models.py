import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from eight_models import CHINESE, FEATURES, bootstrap_ci, evaluate, load_data, run_cv


class MarkerModel(BaseEstimator, ClassifierMixin):
    def fit(self, x, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x):
        p = x["neck_to_height_ratio"].to_numpy()
        return np.column_stack([1 - p, p])


class TestEightModels(unittest.TestCase):
    def test_load_chinese_columns_and_missing_group(self):
        df = pd.DataFrame({
            CHINESE["neck_to_height_ratio"]: [0.21, 0.23],
            CHINESE["age"]: [31, 56],
            CHINESE["post_preoxygenation_spo2"]: [99, 98],
            CHINESE["snoring"]: [0, 1],
            CHINESE["ciprofol"]: [1, 0],
            CHINESE["junior_clinician_dyad"]: [1, 0],
            CHINESE["chronic_pain"]: [0, 1],
            "患者编号": ["a", "b"],
            "outcome": [0, 1],
        })
        with patch("eight_models.pd.read_excel", return_value=df):
            x, y, groups = load_data("input.xlsx", "Sheet1", "患者编号", "outcome")
            self.assertEqual(list(x.columns), FEATURES)
            self.assertEqual(x.loc[0, "chronic_pain"], 0)
            self.assertEqual(x.loc[0, "ciprofol"], 1)
            self.assertEqual(x.loc[0, "junior_clinician_dyad"], 1)
            np.testing.assert_array_equal(y, [0, 1])
            np.testing.assert_array_equal(groups, ["a", "b"])
        df.loc[0, "患者编号"] = None
        with patch("eight_models.pd.read_excel", return_value=df):
            with self.assertRaisesRegex(ValueError, "Patient IDs"):
                load_data("input.xlsx", "Sheet1", "患者编号", "outcome")

    def test_patient_splits_and_eight_model_imputation_means(self):
        groups = np.repeat(np.arange(40), 2)
        y = np.repeat(np.arange(40) % 2, 2)
        x = pd.DataFrame({name: np.zeros(len(y)) for name in FEATURES})
        x["age"] = groups
        x["post_preoxygenation_spo2"] = 98
        calls = []

        def imputer(train, valid, *, m, maxit, seed, rscript):
            self.assertTrue(set(train.age).isdisjoint(set(valid.age)))
            calls.append((len(train), len(valid)))
            pairs = []
            for p in (0.1, 0.3):
                a, b = train.copy(), valid.copy()
                a["neck_to_height_ratio"] = p
                b["neck_to_height_ratio"] = p
                pairs.append((a, b))
            return pairs

        names = ["LR", "DT", "RF", "ET", "GBM", "HistGBM", "AdaBoost", "XGBoost"]
        prob, folds = run_cv(x, y, groups, m=2, maxit=1,
                             estimators={name: MarkerModel() for name in names}, imputer=imputer)
        self.assertEqual(len(calls), 5)
        self.assertEqual(set(prob), set(names))
        for values in prob.values():
            np.testing.assert_allclose(values, 0.2)
        for group in np.unique(groups):
            self.assertEqual(len(np.unique(folds[groups == group])), 1)
        result = evaluate(y, prob, groups)
        np.testing.assert_allclose(result["Youden_threshold"], 0.2)
        np.testing.assert_allclose(result["Accuracy"], 0.5)
        np.testing.assert_allclose(result["Recall"], 1.0)

    def test_bootstrap_preserves_patient_rows(self):
        groups = np.repeat(np.arange(20), 2)
        y = np.tile([0, 1], 20)
        p = np.repeat(np.linspace(0.05, 0.95, 20), 2)
        seen = []

        def score_capture(yy, pp, threshold):
            for value in np.unique(pp):
                indices = pp == value
                self.assertEqual(np.sum(yy[indices] == 0), np.sum(yy[indices] == 1))
            seen.append(True)
            return [0.5, 0.5, 0.5, 0.5]

        with patch("eight_models.score", side_effect=score_capture):
            intervals = bootstrap_ci(y, {"LR": p}, groups, {"LR": 0.5}, 10)
        self.assertEqual(len(seen), 10)
        np.testing.assert_allclose(intervals["LR"], np.full((2, 4), 0.5))


if __name__ == "__main__":
    unittest.main()
