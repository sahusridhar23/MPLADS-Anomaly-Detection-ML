"""Train and validate a 3-model unsupervised anomaly detection ensemble on MPLADS works."""

import json
import os
from typing import Dict, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler

from src.config import ARTIFACTS_DIR, METRICS_DIR, MODELS_DIR, RANDOM_STATE, ensure_dirs

UNSUPERVISED_FEATURES: List[str] = [
    "log_rec_amt",
    "wt_log_zscore",
    "rec_to_san_days",
    "observed_duration_days",
    "san_to_first_exp_eff",
    "comp_to_last_exp_eff",
    "disb_to_rec_ratio",
    "log_n_payments",
    "n_vendors",
    "max_payment_ratio",
    "in_progress_ratio",
    "round_payment_ratio",
    "log_payment_span_days",
    "log_same_mp_day_amt_count",
    "max_text_sim_same_mp",
    "log_near_dup_win",
    "log_desc_len",
    "mp_vendor_hhi",
    "primary_vendor_mp_share",
    "vendor_max_mp_dependence",
    "ida_vendor_hhi",
    "mp_san_util_pct",
]

FEATURE_LABELS: Dict[str, str] = {
    "log_rec_amt": "Extreme project amount",
    "wt_log_zscore": "Unusual cost vs same work type",
    "rec_to_san_days": "Abnormal recommendation-to-sanction delay",
    "observed_duration_days": "Abnormal execution duration",
    "san_to_first_exp_eff": "Abnormal time to first disbursement",
    "comp_to_last_exp_eff": "Disbursement gap relative to completion",
    "disb_to_rec_ratio": "Unusual disbursed-to-sanctioned ratio",
    "log_n_payments": "Unusual number of payment tranches",
    "n_vendors": "Multiple vendors on single work",
    "max_payment_ratio": "Single-tranche payment concentration",
    "in_progress_ratio": "High share of stuck/in-progress payments",
    "round_payment_ratio": "Round-number payment pattern",
    "log_payment_span_days": "Unusual payment time span",
    "log_same_mp_day_amt_count": "Same-day identical-amount MP batching",
    "max_text_sim_same_mp": "Near-duplicate work description",
    "log_near_dup_win": "Repeated similar works within 30 days",
    "log_desc_len": "Atypical description length",
    "mp_vendor_hhi": "High MP vendor concentration (HHI)",
    "primary_vendor_mp_share": "Dominant vendor share for MP",
    "vendor_max_mp_dependence": "Captive vendor dependence on single MP",
    "ida_vendor_hhi": "High district authority vendor concentration",
    "mp_san_util_pct": "High MP allocation utilization",
}


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Construct continuous behavioral feature matrix without leaking audit rule flags."""
    x = pd.DataFrame(index=df.index)
    x["log_rec_amt"] = np.log1p(df["rec_amt"].clip(lower=0.0))
    x["wt_log_zscore"] = df["wt_log_zscore"].fillna(0.0).clip(-10.0, 10.0)
    x["rec_to_san_days"] = df["rec_to_san_days"].fillna(df["age_since_rec_days"]).clip(lower=0.0)
    x["observed_duration_days"] = df["san_to_comp_days"].fillna(df["age_since_san_days"]).clip(lower=0.0)
    x["san_to_first_exp_eff"] = df["san_to_first_exp_days"].fillna(df["age_since_san_days"]).clip(lower=0.0)
    x["comp_to_last_exp_eff"] = df["comp_to_last_exp_days"].fillna(0.0).clip(-800.0, 800.0)
    x["disb_to_rec_ratio"] = df["disb_to_rec_ratio"].fillna(0.0).clip(0.0, 5.0)
    x["log_n_payments"] = np.log1p(df["n_payments"].clip(lower=0))
    x["n_vendors"] = df["n_vendors"].clip(lower=0)
    x["max_payment_ratio"] = df["max_payment_ratio"].fillna(0.0).clip(0.0, 1.0)
    x["in_progress_ratio"] = df["in_progress_ratio"].fillna(0.0).clip(0.0, 1.0)
    x["round_payment_ratio"] = df["round_payment_ratio"].fillna(0.0).clip(0.0, 1.0)
    x["log_payment_span_days"] = np.log1p(df["payment_span_days"].clip(lower=0.0))
    x["log_same_mp_day_amt_count"] = np.log1p(df["same_mp_day_amt_count"].clip(lower=1))
    x["max_text_sim_same_mp"] = df["max_text_sim_same_mp"].fillna(0.0).clip(0.0, 1.0)
    x["log_near_dup_win"] = np.log1p(df["near_dup_window_count"].clip(lower=0))
    x["log_desc_len"] = np.log1p(df["desc_len"].clip(lower=0))
    x["mp_vendor_hhi"] = df["mp_vendor_hhi"].fillna(0.0).clip(0.0, 1.0)
    x["primary_vendor_mp_share"] = df["primary_vendor_mp_share"].fillna(0.0).clip(0.0, 1.0)
    x["vendor_max_mp_dependence"] = df["vendor_max_mp_dependence"].fillna(0.0).clip(0.0, 1.0)
    x["ida_vendor_hhi"] = df["ida_vendor_hhi"].fillna(0.0).clip(0.0, 1.0)
    x["mp_san_util_pct"] = df["mp_san_util_pct"].fillna(0.0).clip(0.0, 150.0)
    return x[UNSUPERVISED_FEATURES]


def pct_rank(arr: np.ndarray) -> np.ndarray:
    """Convert raw anomaly scores to [0, 100] percentile ranks."""
    return rankdata(arr, method="average") / len(arr) * 100.0


def evaluate_against_weak_labels(
    scores_dict: Dict[str, np.ndarray], y_any: np.ndarray, y_multi: np.ndarray
) -> Dict:
    """Evaluate unsupervised anomaly rankings against held-out CAG/Guidelines 2023 flags."""
    base_any = float(y_any.mean())
    base_multi = float(y_multi.mean())
    results = {"base_rate_any": base_any, "base_rate_multi": base_multi, "models": {}}

    for name, score in scores_dict.items():
        order = np.argsort(-score)
        n = len(score)
        model_res = {
            "roc_auc_any": float(roc_auc_score(y_any, score)),
            "pr_auc_any": float(average_precision_score(y_any, score)),
            "roc_auc_multi": float(roc_auc_score(y_multi, score)),
            "pr_auc_multi": float(average_precision_score(y_multi, score)),
            "topk": {},
        }
        for frac in [0.01, 0.05, 0.10, 0.20]:
            k = max(1, int(n * frac))
            top_idx = order[:k]
            p_any = float(y_any[top_idx].mean())
            r_any = float(y_any[top_idx].sum() / max(1, y_any.sum()))
            p_mul = float(y_multi[top_idx].mean())
            model_res["topk"][f"top_{int(frac*100)}pct"] = {
                "k": k,
                "precision_any": p_any,
                "recall_any": r_any,
                "lift_any": p_any / max(base_any, 1e-9),
                "precision_multi": p_mul,
                "lift_multi": p_mul / max(base_multi, 1e-9),
            }
        results["models"][name] = model_res
    return results


def generate_unsupervised_plots(
    san_df: pd.DataFrame, scores_dict: Dict[str, np.ndarray], eval_res: Dict
) -> None:
    """Save validation lift and rule-capture visualizations."""
    sns.set_theme(style="whitegrid")

    # 1. Lift @ K comparison across models
    ks = [1, 5, 10, 20]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for m_name, m_data in eval_res["models"].items():
        lifts = [m_data["topk"][f"top_{k}pct"]["lift_any"] for k in ks]
        recalls = [m_data["topk"][f"top_{k}pct"]["recall_any"] * 100 for k in ks]
        lw = 2.6 if m_name == "Ensemble" else 1.6
        axes[0].plot(ks, lifts, marker="o", linewidth=lw, label=f"{m_name} (AUC={m_data['roc_auc_any']:.3f})")
        axes[1].plot(ks, recalls, marker="s", linewidth=lw, label=m_name)

    axes[0].axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Random Baseline (1.0x)")
    axes[0].set_title("Validation Lift vs Held-Out CAG/MPLADS Audit Rules")
    axes[0].set_xlabel("Top-K% Flagged Works")
    axes[0].set_ylabel("Lift over Random Baseline (x)")
    axes[0].legend(fontsize=8)

    axes[1].plot(ks, ks, color="gray", linestyle="--", linewidth=1, label="Random Baseline")
    axes[1].set_title("Recall of Audit-Violating Works by Top-K% Flagged")
    axes[1].set_xlabel("Top-K% Flagged Works")
    axes[1].set_ylabel("Recall (%)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(METRICS_DIR, "unsupervised_validation_lift.png"), dpi=160)
    plt.close(fig)

    # 2. Per-rule capture rate in Top 5% vs Top 10%
    rule_cols = [
        ("flag_zero_day_comp", "Zero-Day Completion"),
        ("flag_post_comp_pay_30d", "Post-Completion Payout (>30d)"),
        ("flag_completed_no_exp", "Completed w/ Zero Expenditure"),
        ("flag_tiny_unit_error", "Tiny Unit/Entry Error (<Rs.5k)"),
        ("flag_extreme_wt_cost", "Extreme Cost vs Work Type (>p99)"),
        ("flag_trust_over_50L", "Trust/Society > Rs.50L/FY"),
        ("flag_vendor_capture", "Single Vendor >=50% MP Share"),
        ("flag_heavy_batch_split", "Heavy Split/Batch Pattern"),
    ]
    ens_score = scores_dict["Ensemble"]
    top5 = ens_score >= np.percentile(ens_score, 95)
    top10 = ens_score >= np.percentile(ens_score, 90)
    rows = []
    for col, label in rule_cols:
        total = int(san_df[col].sum())
        if total == 0:
            continue
        rows.append(
            {
                "Rule": f"{label} (n={total:,})",
                "Top 5%": float(san_df.loc[top5, col].sum() / total * 100),
                "Top 10%": float(san_df.loc[top10, col].sum() / total * 100),
            }
        )
    cdf = pd.DataFrame(rows).sort_values("Top 10%", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(cdf))
    ax.barh(y - 0.18, cdf["Top 5%"], height=0.35, label="Top 5% Flagged", color="#d95f02")
    ax.barh(y + 0.18, cdf["Top 10%"], height=0.35, label="Top 10% Flagged", color="#1b9e77")
    ax.set_yticks(y)
    ax.set_yticklabels(cdf["Rule"])
    ax.set_xlabel("Capture Rate (%) by Purely Unsupervised Ensemble")
    ax.set_title("Capture Rate of Held-Out CAG / MPLADS 2023 Audit Irregularities")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(METRICS_DIR, "unsupervised_rule_capture.png"), dpi=160)
    plt.close(fig)


def extract_top_reasons(
    X_scaled: np.ndarray, df_sub: pd.DataFrame, max_reasons: int = 3
) -> List[str]:
    """Generate human-readable per-work anomaly explanations from feature z-scores and rule hits."""
    abs_z = np.abs(X_scaled)
    top_idx = np.argsort(-abs_z, axis=1)[:, :max_reasons]
    reasons_out = []

    rule_map = [
        ("flag_zero_day_comp", "Zero-day completion"),
        ("flag_post_comp_pay_30d", "Post-completion payout (>30d)"),
        ("flag_completed_no_exp", "Completed with Rs.0 expenditure"),
        ("flag_tiny_unit_error", "Tiny amount (<Rs.5,000 unit error)"),
        ("flag_extreme_wt_cost", "Extreme cost outlier (>4x type median)"),
        ("flag_trust_over_50L", "Trust/Society >Rs.50L FY cap"),
        ("flag_vendor_capture", "Single vendor >=50% MP share"),
        ("flag_heavy_batch_split", "Heavy same-day/split batching"),
        ("flag_missing_photo_comp", "Completed without photo"),
    ]
    rule_arrays = {col: df_sub[col].values for col, _ in rule_map}

    for i in range(len(df_sub)):
        hits = [lbl for col, lbl in rule_map if rule_arrays[col][i] == 1]
        feat_notes = []
        for j in top_idx[i]:
            if abs_z[i, j] >= 2.0:
                fname = UNSUPERVISED_FEATURES[j]
                feat_notes.append(FEATURE_LABELS.get(fname, fname))
        combined = hits[:2] + [n for n in feat_notes if n not in hits]
        if not combined:
            combined = [FEATURE_LABELS[UNSUPERVISED_FEATURES[top_idx[i, 0]]]]
        reasons_out.append(" | ".join(combined[:3]))
    return reasons_out


def train_unsupervised() -> Dict:
    """Fit 3-model unsupervised ensemble, score all works, validate, and persist artifacts."""
    ensure_dirs()
    works_path = os.path.join(ARTIFACTS_DIR, "works_master.parquet")
    works = pd.read_parquet(works_path)

    san_mask = works["is_sanctioned"] == 1
    san_df = works.loc[san_mask].copy()
    print(f"Training unsupervised anomaly ensemble on {len(san_df):,} sanctioned works...")

    X_df = build_feature_matrix(san_df)
    scaler = RobustScaler()
    X_scaled = np.clip(scaler.fit_transform(X_df), -12.0, 12.0)

    # 1. Isolation Forest
    iso = IsolationForest(
        n_estimators=300,
        max_samples=4096,
        contamination=0.05,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iso.fit(X_scaled)
    raw_if = -iso.decision_function(X_scaled)

    # 2. PCA Reconstruction Error
    pca = PCA(n_components=0.90, random_state=RANDOM_STATE)
    X_proj = pca.fit_transform(X_scaled)
    X_rec = pca.inverse_transform(X_proj)
    raw_pca = np.linalg.norm(X_scaled - X_rec, axis=1)

    # 3. Gaussian Mixture Negative Log-Likelihood
    gmm = GaussianMixture(
        n_components=8,
        covariance_type="diag",
        reg_covar=1e-4,
        max_iter=200,
        random_state=RANDOM_STATE,
    )
    gmm.fit(X_scaled)
    raw_gmm = -gmm.score_samples(X_scaled)

    # Weighted percentile-rank ensemble (emphasizing tree isolation & density over linear PCA)
    p_if = pct_rank(raw_if)
    p_pca = pct_rank(raw_pca)
    p_gmm = pct_rank(raw_gmm)
    ens_score = 0.55 * p_if + 0.30 * p_gmm + 0.15 * p_pca

    scores_dict = {
        "IsolationForest": p_if,
        "PCA_ReconError": p_pca,
        "GaussianMixture_NLL": p_gmm,
        "Ensemble": ens_score,
    }

    # Validate purely unsupervised scores against held-out CAG/Guidelines 2023 flags
    y_any = san_df["has_cag_violation"].values
    y_multi = san_df["has_multi_cag_violation"].values
    eval_res = evaluate_against_weak_labels(scores_dict, y_any, y_multi)
    print(
        f"Ensemble Validation -> ROC-AUC(any CAG rule)={eval_res['models']['Ensemble']['roc_auc_any']:.4f}, "
        f"ROC-AUC(multi rules)={eval_res['models']['Ensemble']['roc_auc_multi']:.4f}, "
        f"Top-5% Lift={eval_res['models']['Ensemble']['topk']['top_5pct']['lift_any']:.2f}x"
    )

    generate_unsupervised_plots(san_df, scores_dict, eval_res)

    # Compute compliance severity boost for unified operational risk score (0-100)
    compliance_score = np.clip(san_df["cag_violation_count"].values * 25.0 + san_df["flag_missing_photo_comp"].values * 10.0, 0.0, 100.0)
    risk_score = 0.65 * ens_score + 0.35 * compliance_score

    san_reasons = extract_top_reasons(X_scaled, san_df)

    # Initialize columns across full works_master (also score unsanctioned works on rec-stage anomalies)
    works["anomaly_score_if"] = np.nan
    works["anomaly_score_pca"] = np.nan
    works["anomaly_score_gmm"] = np.nan
    works["anomaly_score"] = np.nan
    works["risk_score"] = 0.0
    works["risk_tier"] = "Low"
    works["anomaly_reasons"] = ""

    works.loc[san_mask, "anomaly_score_if"] = p_if
    works.loc[san_mask, "anomaly_score_pca"] = p_pca
    works.loc[san_mask, "anomaly_score_gmm"] = p_gmm
    works.loc[san_mask, "anomaly_score"] = ens_score
    works.loc[san_mask, "risk_score"] = risk_score
    works.loc[san_mask, "anomaly_reasons"] = san_reasons

    # Lightweight anomaly scoring for unsanctioned recommendations (batching, cost, text duplicates, stale age)
    unsan_mask = ~san_mask
    if unsan_mask.sum() > 0:
        u = works.loc[unsan_mask]
        u_raw = (
            0.30 * pct_rank(np.abs(u["wt_log_zscore"].fillna(0.0).values))
            + 0.25 * pct_rank(u["same_mp_day_amt_count"].values)
            + 0.25 * pct_rank(u["max_text_sim_same_mp"].values)
            + 0.20 * pct_rank(u["age_since_rec_days"].values)
        )
        u_comp = np.clip(u["cag_violation_count"].values * 25.0, 0.0, 100.0)
        works.loc[unsan_mask, "anomaly_score"] = u_raw
        works.loc[unsan_mask, "risk_score"] = 0.65 * u_raw + 0.35 * u_comp
        works.loc[unsan_mask, "anomaly_reasons"] = np.where(
            u["same_mp_day_amt_count"] >= 10,
            "Heavy same-day batching (unsanctioned)",
            np.where(
                u["max_text_sim_same_mp"] >= 0.85,
                "Near-duplicate recommendation",
                np.where(u["age_since_rec_days"] > 180, "Stale unsanctioned >180d", "Recommendation cost/batch profile"),
            ),
        )

    works["risk_tier"] = pd.cut(
        works["risk_score"],
        bins=[-1.0, 50.0, 65.0, 75.0, 101.0],
        labels=["Low", "Medium", "High", "Critical"],
    ).astype(str)

    # Update MP & IDA summaries with mean/critical risk counts
    mp_risk = works.groupby("mp_norm", as_index=False).agg(
        mp_mean_risk_score=("risk_score", "mean"),
        mp_critical_works=("risk_tier", lambda s: int((s == "Critical").sum())),
        mp_high_or_crit_works=("risk_tier", lambda s: int(s.isin(["High", "Critical"]).sum())),
    )
    mp_sum = pd.read_parquet(os.path.join(ARTIFACTS_DIR, "mp_summary.parquet"))
    mp_sum = mp_sum.drop(columns=[c for c in mp_risk.columns if c != "mp_norm" and c in mp_sum.columns]).merge(mp_risk, on="mp_norm", how="left")
    mp_sum.to_parquet(os.path.join(ARTIFACTS_DIR, "mp_summary.parquet"), index=False)

    ida_risk = works.groupby("IDA", as_index=False).agg(
        ida_mean_risk_score=("risk_score", "mean"),
        ida_critical_works=("risk_tier", lambda s: int((s == "Critical").sum())),
        ida_high_or_crit_works=("risk_tier", lambda s: int(s.isin(["High", "Critical"]).sum())),
    )
    ida_sum = pd.read_parquet(os.path.join(ARTIFACTS_DIR, "ida_summary.parquet"))
    ida_sum = ida_sum.drop(columns=[c for c in ida_risk.columns if c != "IDA" and c in ida_sum.columns]).merge(ida_risk, on="IDA", how="left")
    ida_sum.to_parquet(os.path.join(ARTIFACTS_DIR, "ida_summary.parquet"), index=False)

    works.to_parquet(works_path, index=False)

    # Save model bundle
    bundle = {
        "features": UNSUPERVISED_FEATURES,
        "scaler": scaler,
        "isolation_forest": iso,
        "pca": pca,
        "gmm": gmm,
        "ref_raw_if": np.sort(raw_if),
        "ref_raw_pca": np.sort(raw_pca),
        "ref_raw_gmm": np.sort(raw_gmm),
    }
    joblib.dump(bundle, os.path.join(MODELS_DIR, "anomaly_ensemble.joblib"))

    with open(os.path.join(METRICS_DIR, "unsupervised_report.json"), "w", encoding="utf-8") as f:
        json.dump(eval_res, f, indent=2)

    return eval_res


if __name__ == "__main__":
    train_unsupervised()
