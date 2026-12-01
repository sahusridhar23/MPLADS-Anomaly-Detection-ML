"""Train and evaluate leak-free supervised models for 1-year delay risk and completion duration."""

import json
import os
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.config import (
    ARTIFACTS_DIR,
    METRICS_DIR,
    MODELS_DIR,
    ONE_YEAR_CUTOFF_DATE,
    RANDOM_STATE,
    ensure_dirs,
)

NUM_FEATURES: List[str] = [
    "log_rec_amt",
    "wt_log_zscore",
    "wt_cost_ratio",
    "rec_to_san_days",
    "san_within_45d_num",
    "same_mp_day_count",
    "same_mp_day_amt_count",
    "desc_len",
    "desc_word_count",
    "near_threshold_flag",
    "is_round_lakh",
    "is_na_prefixed_type",
    "san_month_sin",
    "san_month_cos",
    "san_quarter",
    "log_alloc_amt",
    "mp_cum_works_at_san",
    "mp_cum_amt_ratio_at_san",
]

LOW_CARD_CATS: List[str] = ["Work category"]
HIGH_CARD_CATS: List[str] = ["State", "work_type_clean", "IDA", "mp_norm"]
TEXT_COL = "desc_clean"


def add_sanction_time_features(works: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly sanction-time features (zero post-sanction leakage)."""
    df = works.copy()
    df["log_rec_amt"] = np.log1p(df["rec_amt"].clip(lower=0.0))
    df["wt_log_zscore"] = df["wt_log_zscore"].fillna(0.0).clip(-10.0, 10.0)
    df["wt_cost_ratio"] = df["wt_cost_ratio"].fillna(1.0).clip(0.0, 50.0)
    df["rec_to_san_days"] = df["rec_to_san_days"].fillna(0.0).clip(lower=0.0)
    df["san_within_45d_num"] = (df["rec_to_san_days"] <= 45).astype(float)
    df["san_month"] = df["san_date"].dt.month.fillna(1)
    df["san_month_sin"] = np.sin(2 * np.pi * df["san_month"] / 12.0)
    df["san_month_cos"] = np.cos(2 * np.pi * df["san_month"] / 12.0)
    df["san_quarter"] = df["san_date"].dt.quarter.fillna(1)
    df["log_alloc_amt"] = np.log1p(df["alloc_amt"].fillna(df["alloc_amt"].median()).clip(lower=0.0))

    # Cumulative MP sanction volume up to each work's sanction date (sorted chronologically)
    df = df.sort_values(["mp_norm", "san_date", "rec_date"], kind="mergesort")
    san_only_amt = np.where(df["is_sanctioned"] == 1, df["rec_amt"].fillna(0.0), 0.0)
    df["_san_amt_tmp"] = san_only_amt
    df["mp_cum_works_at_san"] = df.groupby("mp_norm")["is_sanctioned"].cumsum()
    cum_amt = df.groupby("mp_norm")["_san_amt_tmp"].cumsum()
    df["mp_cum_amt_ratio_at_san"] = (cum_amt / df["alloc_amt"].fillna(1.47e8).clip(lower=1.0)).clip(0.0, 2.0)
    df = df.drop(columns=["_san_amt_tmp"]).sort_index()
    df[TEXT_COL] = df[TEXT_COL].fillna("")
    for c in LOW_CARD_CATS + HIGH_CARD_CATS:
        df[c] = df[c].fillna("UNKNOWN").astype(str)
    return df


def make_preprocessor(target_type: str = "binary") -> ColumnTransformer:
    """Create leak-free preprocessing pipeline (scaling + OHE + CV TargetEncoder + TF-IDF SVD)."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ohe_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    te_pipe = TargetEncoder(
        target_type=target_type,
        smooth="auto",
        cv=5,
        random_state=RANDOM_STATE,
    )
    text_pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=3000,
                    ngram_range=(1, 2),
                    min_df=5,
                    stop_words="english",
                ),
            ),
            ("svd", TruncatedSVD(n_components=24, random_state=RANDOM_STATE)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUM_FEATURES),
            ("ohe", ohe_pipe, LOW_CARD_CATS),
            ("te", te_pipe, HIGH_CARD_CATS),
            ("txt", text_pipe, TEXT_COL),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def get_feature_names(ct: ColumnTransformer) -> List[str]:
    """Extract readable feature names from fitted ColumnTransformer."""
    names = list(NUM_FEATURES)
    ohe = ct.named_transformers_["ohe"]
    names.extend(list(ohe.get_feature_names_out(LOW_CARD_CATS)))
    names.extend([f"te_{c}" for c in HIGH_CARD_CATS])
    svd = ct.named_transformers_["txt"].named_steps["svd"]
    names.extend([f"text_svd_{i}" for i in range(svd.n_components)])
    return names


def eval_clf(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def eval_reg(y_true_days: np.ndarray, y_pred_days: np.ndarray) -> Dict[str, float]:
    y_pred_days = np.clip(y_pred_days, 0.0, None)
    return {
        "mae_days": float(mean_absolute_error(y_true_days, y_pred_days)),
        "medae_days": float(median_absolute_error(y_true_days, y_pred_days)),
        "rmse_days": float(root_mean_squared_error(y_true_days, y_pred_days)),
        "r2": float(r2_score(y_true_days, y_pred_days)),
        "within_90d_acc": float(np.mean(np.abs(y_true_days - y_pred_days) <= 90.0)),
    }


def train_delay_classifier(df_all: pd.DataFrame) -> Tuple[Dict, pd.Series]:
    """Train & benchmark 3 classifiers on 1-year delay risk (san_date <= 2025-11-08)."""
    mask = (df_all["is_sanctioned"] == 1) & (df_all["san_date"] <= ONE_YEAR_CUTOFF_DATE)
    df = df_all.loc[mask].copy()
    y = (1.0 - df["completed_within_365d"].values).astype(int)  # 1 = delayed > 365 days
    feature_cols = NUM_FEATURES + LOW_CARD_CATS + HIGH_CARD_CATS + [TEXT_COL]
    X = df[feature_cols]

    print(f"\n[Task A: 1-Year Delay Classifier] N={len(df):,}, delayed_rate={y.mean():.3f}")

    candidates = {
        "LogisticRegression": lambda: Pipeline(
            [
                ("prep", make_preprocessor("binary")),
                ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE)),
            ]
        ),
        "RandomForest": lambda: Pipeline(
            [
                ("prep", make_preprocessor("binary")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=180,
                        max_depth=18,
                        min_samples_leaf=10,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": lambda: Pipeline(
            [
                ("prep", make_preprocessor("binary")),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=260,
                        learning_rate=0.06,
                        max_leaf_nodes=63,
                        min_samples_leaf=25,
                        l2_regularization=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_probs = {}
    results = {"n_samples": int(len(df)), "delayed_rate": float(y.mean()), "cv_models": {}, "temporal_holdout": {}}

    for name, builder in candidates.items():
        pipe = builder()
        oof_prob = cross_val_predict(pipe, X, y, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
        cv_probs[name] = oof_prob
        metrics = eval_clf(y, oof_prob)
        results["cv_models"][name] = metrics
        print(
            f"  5-Fold CV {name:22s} -> ROC-AUC={metrics['roc_auc']:.4f}, PR-AUC={metrics['pr_auc']:.4f}, "
            f"F1={metrics['f1']:.4f}, Acc={metrics['accuracy']:.4f}"
        )

    # Temporal Holdout: train <= 2025-06-30, test 2025-07-01 .. 2025-11-08
    split_dt = pd.Timestamp("2025-06-30")
    tr_idx = df["san_date"] <= split_dt
    te_idx = ~tr_idx
    for name, builder in candidates.items():
        pipe = builder()
        pipe.fit(X.loc[tr_idx], y[tr_idx])
        te_prob = pipe.predict_proba(X.loc[te_idx])[:, 1]
        t_met = eval_clf(y[te_idx], te_prob)
        results["temporal_holdout"][name] = t_met
        print(
            f"  Temporal  {name:22s} -> ROC-AUC={t_met['roc_auc']:.4f}, Acc={t_met['accuracy']:.4f}, F1={t_met['f1']:.4f}"
        )

    best_name = max(results["cv_models"], key=lambda k: results["cv_models"][k]["roc_auc"])
    results["best_model"] = best_name

    # Fit best model on all labeled training data & compute permutation importance on temporal test fold
    best_temp_pipe = candidates[best_name]()
    best_temp_pipe.fit(X.loc[tr_idx], y[tr_idx])
    perm = permutation_importance(
        best_temp_pipe,
        X.loc[te_idx],
        y[te_idx],
        n_repeats=5,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {"feature": feature_cols, "importance": perm.importances_mean}
    ).sort_values("importance", ascending=False)
    results["top_features"] = imp_df.head(12).to_dict(orient="records")

    # Fit final production classifier on full 41,815 cohort & score ALL sanctioned works
    final_clf = candidates[best_name]()
    final_clf.fit(X, y)
    joblib.dump(
        {"model": final_clf, "feature_cols": feature_cols, "best_name": best_name},
        os.path.join(MODELS_DIR, "delay_classifier.joblib"),
    )

    # Predict delay probability for all sanctioned works (using OOF for labeled cohort to avoid overfitting in tables)
    san_mask = df_all["is_sanctioned"] == 1
    pred_series = pd.Series(np.nan, index=df_all.index, dtype=float)
    pred_series.loc[san_mask] = final_clf.predict_proba(df_all.loc[san_mask, feature_cols])[:, 1]
    pred_series.loc[df.index] = cv_probs[best_name]

    # Plot ROC comparison & feature importance
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, probs in cv_probs.items():
        fpr, tpr, _ = roc_curve(y, probs)
        auc_val = results["cv_models"][name]["roc_auc"]
        axes[0].plot(fpr, tpr, lw=2.2 if name == best_name else 1.5, label=f"{name} (AUC={auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("Task A: 1-Year Delay Risk ROC Curves (5-Fold CV)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)

    top_imp = imp_df.head(10).iloc[::-1]
    axes[1].barh(top_imp["feature"], top_imp["importance"], color="#2b8cbe")
    axes[1].set_title(f"Top Drivers of 1-Year Delay ({best_name})")
    axes[1].set_xlabel("Permutation ROC-AUC Drop")
    plt.tight_layout()
    plt.savefig(os.path.join(METRICS_DIR, "supervised_delay_classifier.png"), dpi=160)
    plt.close(fig)

    return results, pred_series


def train_duration_regressor(df_all: pd.DataFrame) -> Tuple[Dict, pd.Series]:
    """Train & benchmark 3 regressors + quantile interval models for completion duration."""
    mask = (df_all["is_sanctioned"] == 1) & (df_all["is_completed"] == 1) & (df_all["san_to_comp_days"] >= 0)
    df = df_all.loc[mask].copy()
    y_days = df["san_to_comp_days"].values.astype(float)
    y_log = np.log1p(y_days)
    feature_cols = NUM_FEATURES + LOW_CARD_CATS + HIGH_CARD_CATS + [TEXT_COL]
    X = df[feature_cols]

    print(f"\n[Task B: Completion Duration Regressor] N={len(df):,}, median={np.median(y_days):.1f} days")

    candidates = {
        "Ridge": lambda: Pipeline(
            [
                ("prep", make_preprocessor("continuous")),
                ("reg", Ridge(alpha=10.0, random_state=RANDOM_STATE)),
            ]
        ),
        "RandomForestRegressor": lambda: Pipeline(
            [
                ("prep", make_preprocessor("continuous")),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=160,
                        max_depth=18,
                        min_samples_leaf=10,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoostingRegressor": lambda: Pipeline(
            [
                ("prep", make_preprocessor("continuous")),
                (
                    "reg",
                    HistGradientBoostingRegressor(
                        max_iter=260,
                        learning_rate=0.06,
                        max_leaf_nodes=63,
                        min_samples_leaf=25,
                        l2_regularization=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_preds_days = {}
    results = {"n_samples": int(len(df)), "median_actual_days": float(np.median(y_days)), "cv_models": {}}

    for name, builder in candidates.items():
        pipe = builder()
        oof_log = cross_val_predict(pipe, X, y_log, cv=kf, n_jobs=1)
        pred_days = np.expm1(np.clip(oof_log, 0.0, 7.5))
        oof_preds_days[name] = pred_days
        met = eval_reg(y_days, pred_days)
        results["cv_models"][name] = met
        print(
            f"  5-Fold CV {name:30s} -> MAE={met['mae_days']:.1f}d, MedAE={met['medae_days']:.1f}d, "
            f"RMSE={met['rmse_days']:.1f}d, R2={met['r2']:.4f}, <=90d={met['within_90d_acc']:.3f}"
        )

    best_name = min(results["cv_models"], key=lambda k: results["cv_models"][k]["mae_days"])
    results["best_model"] = best_name

    # Fit final point estimator + 10th/90th quantile interval estimators
    final_reg = candidates[best_name]()
    final_reg.fit(X, y_log)

    q10_reg = Pipeline(
        [
            ("prep", make_preprocessor("continuous")),
            (
                "reg",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=0.10,
                    max_iter=200,
                    learning_rate=0.06,
                    max_leaf_nodes=45,
                    min_samples_leaf=30,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    q90_reg = Pipeline(
        [
            ("prep", make_preprocessor("continuous")),
            (
                "reg",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=0.90,
                    max_iter=200,
                    learning_rate=0.06,
                    max_leaf_nodes=45,
                    min_samples_leaf=30,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    q10_reg.fit(X, y_log)
    q90_reg.fit(X, y_log)

    joblib.dump(
        {
            "model": final_reg,
            "q10_model": q10_reg,
            "q90_model": q90_reg,
            "feature_cols": feature_cols,
            "best_name": best_name,
        },
        os.path.join(MODELS_DIR, "duration_regressor.joblib"),
    )

    san_mask = df_all["is_sanctioned"] == 1
    pred_series = pd.Series(np.nan, index=df_all.index, dtype=float)
    pred_series.loc[san_mask] = np.expm1(
        np.clip(final_reg.predict(df_all.loc[san_mask, feature_cols]), 0.0, 7.5)
    )
    pred_series.loc[df.index] = oof_preds_days[best_name]

    # Plot actual vs predicted duration
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sample_idx = np.random.RandomState(RANDOM_STATE).choice(len(y_days), size=min(4000, len(y_days)), replace=False)
    best_preds = oof_preds_days[best_name]
    ax.scatter(y_days[sample_idx], best_preds[sample_idx], alpha=0.22, s=12, color="#1b9e77")
    lims = [0, 750]
    ax.plot(lims, lims, "r--", lw=1.5, label="Perfect Prediction")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual Completion Duration (Days)")
    ax.set_ylabel("Predicted Duration (Days)")
    ax.set_title(f"Task B: Completion Duration ({best_name}, MAE={results['cv_models'][best_name]['mae_days']:.1f}d)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(METRICS_DIR, "supervised_duration_regressor.png"), dpi=160)
    plt.close(fig)

    return results, pred_series


def train_supervised() -> Dict:
    """Run both supervised modeling tasks, save models/metrics, and enrich works_master."""
    ensure_dirs()
    works_path = os.path.join(ARTIFACTS_DIR, "works_master.parquet")
    works = pd.read_parquet(works_path)
    df_feat = add_sanction_time_features(works)

    clf_res, delay_prob = train_delay_classifier(df_feat)
    reg_res, pred_days = train_duration_regressor(df_feat)

    works["pred_delay_over_365d_prob"] = delay_prob.values
    works["pred_completion_days"] = pred_days.values
    works.to_parquet(works_path, index=False)

    report = {"delay_classifier": clf_res, "duration_regressor": reg_res}
    with open(os.path.join(METRICS_DIR, "supervised_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    train_supervised()
