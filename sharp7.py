from pathlib import Path
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.validation import check_is_fitted

FEATURES = ["neck_to_height_ratio", "age", "post_preoxygenation_spo2", "snoring",
            "chronic_pain", "ciprofol", "junior_clinician_dyad"]
NAMES = ["HistGBM", "XGBoost", "TabPFN", "GBM"]


def operating_threshold(y, p, rule):
    kind, target = rule
    if kind == "fixed" and 0 <= target <= 1:
        return float(target)
    if kind not in {"sensitivity", "specificity"} or not 0 < target <= 1:
        raise ValueError("Use ('sensitivity'/'specificity', target) or ('fixed', probability).")
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    thresholds[0] = np.nextafter(1.0, 2.0)
    if kind == "sensitivity":
        return float(thresholds[tpr >= target].max())
    return float(thresholds[1 - fpr >= target].min())


def default_models(seed):
    from tabpfn import TabPFNClassifier
    from xgboost import XGBClassifier
    return [
        HistGradientBoostingClassifier(max_iter=220, learning_rate=0.045,
            max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=2, random_state=seed),
        XGBClassifier(n_estimators=280, max_depth=4, learning_rate=0.035,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=8,
            reg_alpha=0.08, reg_lambda=2.5, objective="binary:logistic",
            eval_metric="logloss", n_jobs=1, random_state=seed),
        TabPFNClassifier(device="auto", random_state=seed,
            categorical_features_indices=[3, 4, 5, 6]),
        GradientBoostingClassifier(n_estimators=180, learning_rate=0.035,
            max_depth=2, min_samples_leaf=20, subsample=0.85, random_state=seed),
    ]


def mice_rf_pair(train, test, *, m, maxit, seed, rscript="Rscript", temp_dir=None):
    executable = shutil.which(str(rscript))
    if executable is None:
        raise RuntimeError("Rscript not found. Install R with mice and ranger, or set rscript to its full path.")
    temp_root = Path(temp_dir) if temp_dir else None
    if temp_root:
        temp_root.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().with_name("mice_impute.R")
    with tempfile.TemporaryDirectory(prefix="sharp7_mice_", dir=temp_root) as folder:
        root = Path(folder)
        train.to_csv(root / "train.csv", index=False)
        test.to_csv(root / "test.csv", index=False)
        command = [executable, str(script), "train.csv", "test.csv", ".",
                   str(seed), str(m), str(maxit)]
        done = subprocess.run(command, cwd=root, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        if done.returncode:
            raise RuntimeError(f"R mice failed:\n{done.stderr}\n{done.stdout}")
        events = root / "mice_logged_events.csv"
        if events.exists():
            raise RuntimeError("R mice logged events; review input/collinearity before continuing:\n" +
                               events.read_text(encoding="utf-8", errors="replace"))
        result = []
        for i in range(1, m + 1):
            width = max(2, len(str(m)))
            a = pd.read_csv(root / f"train_{i:0{width}d}.csv")[FEATURES].astype(float)
            b = pd.read_csv(root / f"test_{i:0{width}d}.csv")[FEATURES].astype(float)
            if len(a) != len(train) or len(b) != len(test) or a.isna().any().any() or b.isna().any().any():
                raise ValueError("R mice returned incomplete or misaligned data.")
            result.append((a, b))
        return result


class SHARP7:
    def __init__(self, sentinel_rule, confirmatory_rule, seed=20260925, models=None,
                 m=20, maxit=50, rscript="Rscript", temp_dir=None):
        self.sentinel_rule = sentinel_rule
        self.confirmatory_rule = confirmatory_rule
        self.seed, self.models, self.m, self.maxit = seed, models, m, maxit
        self.rscript, self.temp_dir = rscript, temp_dir

    @staticmethod
    def _features(X):
        X = X.loc[:, FEATURES].astype(float)
        if np.isinf(X.to_numpy()).any():
            raise ValueError("Infinite feature values are not supported.")
        binary = X[FEATURES[3:]]
        if not binary.isin([0, 1]).where(binary.notna(), True).all().all():
            raise ValueError("The last four features must be coded 0/1 or missing.")
        return X.reset_index(drop=True)

    @staticmethod
    def _splits(X, y, groups, seed):
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups))
        for train, test in splits:
            if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
                raise ValueError("Each training and held-out fold must contain both outcomes.")
        return splits

    def _impute(self, train, test, seed):
        return mice_rf_pair(train, test, m=self.m, maxit=self.maxit, seed=seed,
                            rscript=self.rscript, temp_dir=self.temp_dir)

    def fit(self, X, y, groups):
        self.__dict__.pop("thresholds_", None)
        X = self._features(X)
        y, groups = np.asarray(y), np.asarray(groups)
        if y.ndim != 1 or groups.ndim != 1 or len(X) != len(y) or len(y) != len(groups):
            raise ValueError("X, y and groups must be row-aligned and have equal lengths.")
        if pd.isna(y).any() or pd.isna(groups).any() or set(np.unique(y)) != {0, 1}:
            raise ValueError("Use binary outcomes (0/1) and nonmissing patient identifiers.")
        if self.m < 1 or self.maxit < 1:
            raise ValueError("m and maxit must be positive integers.")
        for rule in (self.sentinel_rule, self.confirmatory_rule):
            operating_threshold([0, 1], [0.25, 0.75], rule)
        models = default_models(self.seed) if self.models is None else self.models
        if len(models) != 4:
            raise ValueError("Supply HistGBM, XGBoost, TabPFN and GBM in that order.")
        self.folds_, self.fold_id_ = [], np.empty(len(y), dtype=int)
        self.oof_ = np.empty((len(y), 4))
        for fold, (train, test) in enumerate(self._splits(X, y, groups, self.seed)):
            Xt, yt, gt = X.iloc[train].reset_index(drop=True), y[train], groups[train]
            inner_oof = np.empty((self.m, len(train), 2))
            inner = self._splits(Xt, yt, gt, self.seed + fold + 1)
            for k, (itr, iva) in enumerate(inner):
                pairs = self._impute(Xt.iloc[itr], Xt.iloc[iva], self.seed + 1000 * fold + 10 * k)
                for j, (imp_train, imp_valid) in enumerate(pairs):
                    for h in range(2):
                        est = clone(models[h]).fit(imp_train, yt[itr])
                        inner_oof[j, iva, h] = est.predict_proba(imp_valid)[:, 1]
            calibrators = [[LogisticRegression(C=1e6, solver="lbfgs").fit(
                inner_oof[j, :, h].reshape(-1, 1), yt) for h in range(2)] for j in range(self.m)]
            pairs = self._impute(Xt, X.iloc[test], self.seed + 1000 * fold + 999)
            fitted, heldout = [], []
            for j, (imp_train, imp_test) in enumerate(pairs):
                members, probs = [], []
                for h, prototype in enumerate(models):
                    est = clone(prototype).fit(imp_train, yt)
                    p = est.predict_proba(imp_test)[:, 1]
                    if h < 2:
                        p = calibrators[j][h].predict_proba(p.reshape(-1, 1))[:, 1]
                    members.append(est)
                    probs.append(p)
                fitted.append((members, calibrators[j]))
                heldout.append(np.column_stack(probs))
            self.folds_.append(fitted)
            self.oof_[test] = np.mean(heldout, axis=0)
            self.fold_id_[test] = fold + 1
        score = self.oof_[:, :2].mean(axis=1)
        self.thresholds_ = {
            "lower": operating_threshold(y, score, ("sensitivity", 0.75)),
            "upper": operating_threshold(y, score, ("specificity", 0.85)),
            "sentinel": operating_threshold(y, self.oof_[:, 2], self.sentinel_rule),
            "confirmatory": operating_threshold(y, self.oof_[:, 3], self.confirmatory_rule),
        }
        if self.thresholds_["upper"] <= self.thresholds_["lower"]:
            warnings.warn("Upper <= lower: the gray zone is empty.")
        return self

    def _classify(self, probabilities, index):
        t = self.thresholds_
        score = probabilities[:, :2].mean(axis=1)
        screen = score >= t["lower"]
        rescue = ~screen & (probabilities[:, 2] >= t["sentinel"]) & (probabilities[:, 3] >= t["confirmatory"])
        strata = np.select([screen & (score >= t["upper"]), screen, rescue],
                           ["high_confidence_positive", "gray_zone_positive", "rescued_positive"], default="negative")
        return pd.DataFrame(probabilities, columns=NAMES, index=index).assign(
            risk_score=score, prediction=(screen | rescue).astype(int), stratum=strata)

    def predict(self, X):
        check_is_fitted(self, "thresholds_")
        index = X.index
        X = self._features(X)

        all_predictions = []
        for fold in self.folds_:
            for models, calibrators in fold:
                probabilities = []
                for h, model in enumerate(models):
                    p = model.predict_proba(X)[:, 1]
                    if h < 2:
                        p = calibrators[h].predict_proba(p.reshape(-1, 1))[:, 1]
                    probabilities.append(p)
                all_predictions.append(np.column_stack(probabilities))
        return self._classify(np.mean(all_predictions, axis=0), index)
