import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             log_loss, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from sharp7 import FEATURES, SHARP7, mice_rf_pair


SEED = 20260925
CHINESE = {
    "neck_to_height_ratio": "颈高比",
    "age": "年龄",
    "post_preoxygenation_spo2": "吸氧后脉氧（%）",
    "snoring": "打鼾（0:无，1:有）",
    "chronic_pain": "其他慢性疼痛（0:无，1:有）",
    "ciprofol": "环泊酚（0:否，1:是）",
    "junior_clinician_dyad": "低年资麻醉医生配低年资内镜医生（0:否，1:是）",
}
PANEL = ["AUROC", "AUPRC", "Accuracy", "Recall"]


def models(seed=SEED):
    from xgboost import XGBClassifier

    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(
            C=.10, max_iter=2500, class_weight="balanced", solver="liblinear", random_state=seed)),
        "DT": DecisionTreeClassifier(max_depth=7, min_samples_leaf=30,
                                     class_weight="balanced", random_state=seed),
        "RF": RandomForestClassifier(n_estimators=260, max_depth=12, min_samples_leaf=8,
                                     max_features="sqrt", class_weight="balanced_subsample",
                                     n_jobs=6, random_state=seed),
        "ET": ExtraTreesClassifier(n_estimators=260, max_depth=14, min_samples_leaf=7,
                                   max_features=.65, class_weight="balanced_subsample",
                                   n_jobs=6, random_state=seed),
        "GBM": GradientBoostingClassifier(n_estimators=180, learning_rate=.035, max_depth=2,
                                          min_samples_leaf=20, subsample=.85, random_state=seed),
        "HistGBM": HistGradientBoostingClassifier(max_iter=220, learning_rate=.045,
                                                  max_leaf_nodes=15, min_samples_leaf=30,
                                                  l2_regularization=2., random_state=seed),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=seed),
            n_estimators=180, learning_rate=.04, algorithm="SAMME", random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=280, max_depth=4, learning_rate=.035,
                                 subsample=.8, colsample_bytree=.8, min_child_weight=8,
                                 reg_alpha=.08, reg_lambda=2.5, objective="binary:logistic",
                                 eval_metric="logloss", n_jobs=6, random_state=seed),
    }


def score(y, probability, threshold):
    predicted = probability >= threshold
    return [roc_auc_score(y, probability), average_precision_score(y, probability),
            accuracy_score(y, predicted), recall_score(y, predicted, zero_division=0)]


def bootstrap_ci(y, prob, groups, cuts, n, seed=SEED):
    rng = np.random.default_rng(seed + 7000)
    _, group_index = np.unique(groups, return_inverse=True)
    rows = np.split(np.argsort(group_index, kind="stable"), np.cumsum(np.bincount(group_index))[:-1])
    boot = {name: [] for name in prob}
    attempts = 0
    while len(next(iter(boot.values()))) < n and attempts < max(100, n * 20):
        attempts += 1
        idx = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        if np.unique(y[idx]).size < 2:
            continue
        for name, p in prob.items():
            boot[name].append(score(y[idx], p[idx], cuts[name]))
    if len(next(iter(boot.values()))) < n:
        raise ValueError("Unable to obtain enough bootstrap samples with both outcome classes.")
    return {name: np.percentile(values, [2.5, 97.5], axis=0) for name, values in boot.items()}


def run_cv(x, y, groups, *, m=20, maxit=50, seed=SEED, rscript="Rscript",
           estimators=None, imputer=None):
    x = SHARP7._features(x)
    y, groups = np.asarray(y), np.asarray(groups)
    if y.ndim != 1 or groups.ndim != 1 or len(x) != len(y) or len(y) != len(groups):
        raise ValueError("Features, outcomes and patient IDs must be aligned.")
    if pd.isna(y).any() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Outcomes must contain both classes, coded 0/1, with no missing values.")
    if pd.isna(groups).any() or any(not str(value).strip() for value in groups):
        raise ValueError("Every row requires a patient ID.")
    if m < 1 or maxit < 1:
        raise ValueError("m and maxit must be positive.")
    estimators = models(seed) if estimators is None else estimators
    if not estimators:
        raise ValueError("At least one model is required.")
    imputer = mice_rf_pair if imputer is None else imputer
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    prob = {name: np.full(len(y), np.nan) for name in estimators}
    fold_id = np.zeros(len(y), dtype=int)
    for fold, (train, valid) in enumerate(cv.split(x, y, groups), 1):
        if np.intersect1d(groups[train], groups[valid]).size or np.any(fold_id[valid]):
            raise RuntimeError("Patient groups overlap or validation folds are duplicated.")
        if np.unique(y[train]).size != 2 or np.unique(y[valid]).size != 2:
            raise ValueError("Each training and validation fold must contain both outcome classes.")
        fold_id[valid] = fold
        print(f"Fold {fold}: train={len(train)}, validation={len(valid)}, events={int(y[valid].sum())}", flush=True)
        pairs = imputer(x.iloc[train], x.iloc[valid], m=m, maxit=maxit,
                        seed=seed + fold, rscript=rscript)
        if len(pairs) != m:
            raise RuntimeError("Incorrect number of imputed datasets.")
        for name, estimator in estimators.items():
            predictions = []
            for x_train, x_valid in pairs:
                model = clone(estimator).fit(x_train, y[train])
                predictions.append(model.predict_proba(x_valid)[:, 1])
            prob[name][valid] = np.mean(predictions, axis=0)
    if not fold_id.all() or not all(np.isfinite(p).all() for p in prob.values()):
        raise RuntimeError("Incomplete out-of-fold predictions.")
    return prob, fold_id


def evaluate(y, prob, groups, bootstrap=0, seed=SEED):
    if bootstrap < 0:
        raise ValueError("bootstrap must be nonnegative.")
    y, groups = np.asarray(y), np.asarray(groups)
    cuts, results = {}, []
    for name, p in prob.items():
        fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
        valid = np.isfinite(thresholds)
        cut = cuts[name] = thresholds[valid][np.argmax((tpr - fpr)[valid])]
        results.append({"Model": name, "Youden_threshold": cut,
                        **dict(zip(PANEL, score(y, p, cut))),
                        "Brier": brier_score_loss(y, p),
                        "Log_loss": log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))})
    if bootstrap:
        intervals = bootstrap_ci(y, prob, groups, cuts, bootstrap, seed)
        for row in results:
            for j, metric in enumerate(PANEL):
                row[f"{metric}_L95"], row[f"{metric}_U95"] = intervals[row["Model"]][:, j]
    return pd.DataFrame(results).sort_values("AUROC", ascending=False)


def load_data(path, sheet, group_column, outcome_column=None):
    data = pd.read_excel(path, sheet_name=sheet)
    if outcome_column is None:
        candidates = [c for c in data.columns if "<92%" in str(c) and "(0:" in str(c)]
        if len(candidates) != 1:
            raise ValueError("Specify --outcome-column: outcome column could not be identified uniquely.")
        outcome_column = candidates[0]
    y = pd.to_numeric(data[outcome_column], errors="raise").to_numpy()
    x = data[[CHINESE[name] for name in FEATURES]].apply(pd.to_numeric, errors="raise")
    x.columns = FEATURES
    x = x.replace([np.inf, -np.inf], np.nan)
    groups = data[group_column]
    if groups.isna().any() or groups.astype(str).str.strip().eq("").any():
        raise ValueError("Patient IDs must not be blank or missing.")
    return x, y, groups.astype(str).str.strip().to_numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sheet", default="Sheet1")
    parser.add_argument("--group-column", default="患者名字")
    parser.add_argument("--outcome-column")
    parser.add_argument("--bootstrap", type=int, default=0)
    parser.add_argument("--m", type=int, default=20)
    parser.add_argument("--maxit", type=int, default=50)
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args()
    if args.bootstrap < 0 or args.m < 1 or args.maxit < 1:
        parser.error("--bootstrap must be nonnegative; --m and --maxit must be positive")
    x, y, groups = load_data(args.train, args.sheet, args.group_column, args.outcome_column)
    print(f"N={len(y)}, events={int(y.sum())}, patient groups={np.unique(groups).size}")
    prob, fold = run_cv(x, y, groups, m=args.m, maxit=args.maxit, rscript=args.rscript)
    result = evaluate(y, prob, groups, args.bootstrap)
    print(result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.out / "metrics.csv", index=False)
        pd.DataFrame({"Source_row": np.arange(1, len(y) + 1), "Fold": fold,
                      "Outcome": y, **prob}).to_csv(args.out / "oof_predictions.csv", index=False)


if __name__ == "__main__":
    main()
