import os
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from sharp7 import FEATURES, SHARP7, mice_rf_pair


def synthetic(n=100):
    rng = np.random.RandomState(82)
    x = np.column_stack([rng.normal(.22, .03, n), rng.normal(50, 12, n),
                         rng.uniform(95, 100, n), rng.binomial(1, .5, (n, 4))])
    return pd.DataFrame(x, columns=FEATURES)


class FastSHARP7(SHARP7):
    def _impute(self, train, test, seed):
        train = train.reset_index(drop=True)
        test = test.reset_index(drop=True)
        fill = train.mean()
        return [(train.fillna(fill), test.fillna(fill)) for _ in range(self.m)]


class TestWorkflow(unittest.TestCase):
    def test_screen_and_rescue_boundaries(self):
        model = FastSHARP7(("fixed", .5), ("fixed", .5))
        model.thresholds_ = {"lower": .4, "upper": .7, "sentinel": .6, "confirmatory": .8}
        values = np.array([[.4, .4, 0, 0], [.7, .7, 0, 0],
                           [.2, .2, .6, .8], [.2, .2, .599, .8],
                           [.2, .2, .6, .799]])
        result = model._classify(values, pd.RangeIndex(5))
        self.assertEqual(result.prediction.tolist(), [1, 1, 1, 0, 0])
        self.assertEqual(result.stratum.tolist(), ["gray_zone_positive", "high_confidence_positive",
                                                   "rescued_positive", "negative", "negative"])
        np.testing.assert_allclose(result.risk_score, [.4, .7, .2, .2, .2])

    def test_grouped_oof_and_probability_aggregation(self):
        x = synthetic()
        x.iloc[0, 0] = np.nan
        y = np.tile([0, 1], 50)
        groups = np.arange(len(y))
        models = [LogisticRegression(max_iter=1000) for _ in range(4)]
        model = FastSHARP7(("fixed", .5), ("fixed", .5), models=models, m=2, maxit=1)
        model.fit(x, y, groups)
        self.assertEqual(model.oof_.shape, (len(x), 4))
        self.assertTrue(np.isfinite(model.oof_).all())
        self.assertEqual(len(model.folds_), 5)
        for train, test in model._splits(x, y, groups, model.seed):
            self.assertFalse(set(groups[train]) & set(groups[test]))
        complete = x.fillna(x.mean())
        prediction = model.predict(complete)
        self.assertTrue(np.allclose(prediction.risk_score,
                                   (prediction.HistGBM + prediction.XGBoost) / 2))
        with self.assertRaisesRegex(ValueError, "missing"):
            model.predict(x)

    def test_real_mice_imputation(self):
        rscript = os.environ.get("SHARP7_RSCRIPT")
        if not rscript or not Path(rscript).exists():
            self.skipTest("Set SHARP7_RSCRIPT to run the R integration test")
        data = synthetic(80)
        train, test = data.iloc[:60].copy(), data.iloc[60:].copy()
        train.iloc[[2, 5, 9], 0] = np.nan
        train.iloc[[3, 6], 3] = np.nan
        train.iloc[[7, 8], 1] = np.nan
        test.iloc[[0, 2], 0] = np.nan
        test.iloc[[1, 3], 3] = np.nan
        pairs = mice_rf_pair(train, test, m=2, maxit=2, seed=123, rscript=rscript,
                             temp_dir=os.environ.get("SHARP7_TEST_TEMP_DIR"))
        self.assertEqual(len(pairs), 2)
        for actual_train, actual_test in pairs:
            self.assertFalse(actual_train.isna().any().any())
            self.assertFalse(actual_test.isna().any().any())
            for original, actual in ((train, actual_train), (test, actual_test)):
                original = original.reset_index(drop=True)
                mask = original.notna().to_numpy()
                np.testing.assert_allclose(original.to_numpy()[mask], actual.to_numpy()[mask])
                self.assertTrue(actual[FEATURES[3:]].isin([0, 1]).all().all())
        changed_test = test.copy()
        changed_test.loc[:, "age"] += 1000
        altered = mice_rf_pair(train, changed_test, m=2, maxit=2, seed=123, rscript=rscript,
                               temp_dir=os.environ.get("SHARP7_TEST_TEMP_DIR"))
        # RF draws donors for the missing training age values only from observed
        # training outcomes for that feature, even if held-out ages are extreme.
        observed_train_ages = set(train.age.dropna().round(10))
        for changed_train, _ in altered:
            self.assertTrue(set(changed_train.loc[[7, 8], "age"].round(10)) <= observed_train_ages)


if __name__ == "__main__":
    unittest.main()
