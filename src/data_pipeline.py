"""Unified data cleaning, cross-table merging, NLP similarity, and network feature pipeline."""

import os
import re
from typing import Dict, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    ARTIFACTS_DIR,
    CLUSTERING_THRESHOLDS,
    COMPLETION_TIMELINE_DAYS,
    DATA_DIR,
    DATASET_CUTOFF_DATE,
    SANCTION_MAX_DAYS,
    SANCTION_TIMELINE_DAYS,
    TRUST_SOCIETY_FY_LIMIT,
    ensure_dirs,
)


def load_raw_csv(filename: str) -> pd.DataFrame:
    """Load a Lok Sabha MPLADS CSV and strip trailing Grand Total rows."""
    path = os.path.join(DATA_DIR, filename)
    df = pd.read_csv(path, low_memory=False)
    df = df[df["Sr. No."].astype(str).str.strip() != "Grand Total"].copy()
    return df


def to_numeric_inr(series: pd.Series) -> pd.Series:
    """Convert formatted INR strings (with commas/whitespace) to float64."""
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def extract_work_id(series: pd.Series) -> pd.Series:
    """Extract canonical WS/MP.../YYYY-YYYY/... work ID from mixed Work strings."""
    cleaned = series.astype(str).str.replace("\t", " ", regex=False).str.strip()
    extracted = cleaned.str.extract(r"(WS/\s*MP\d+/\d{4}-\d{4}/\d+)", expand=False)
    return extracted.str.replace(r"\s+", "", regex=True)


def extract_work_type(series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Extract normalized work type label and whether it had an NA- prefix."""
    cleaned = series.astype(str).str.replace("\t", " ", regex=False).str.strip()
    raw_type = cleaned.str.replace(r"^WS/\s*MP\d+/\d{4}-\d{4}/\d+-", "", regex=True).str.strip()
    is_na_prefixed = raw_type.str.startswith("NA-").astype(int)
    clean_type = raw_type.str.replace(r"^NA-", "", regex=True).str.strip()
    return clean_type, is_na_prefixed


def normalize_mp_name(series: pd.Series) -> pd.Series:
    """Normalize MP names across tables by stripping honorifics and punctuation."""
    x = series.astype(str).str.upper().str.strip()
    x = x.str.replace(
        r"\b(SHRI|SMT\.?|DR\.?|ADV\.?|PROF\.?|KM\.?|MS\.?|MR\.?|HON'?BLE)\b",
        "",
        regex=True,
    )
    x = x.str.replace(r"[^A-Z0-9\s]", " ", regex=True)
    return x.str.replace(r"\s+", " ", regex=True).str.strip()


def normalize_text(series: pd.Series) -> pd.Series:
    """Normalize free-text work descriptions for exact/TF-IDF matching."""
    return (
        series.fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"[^a-z0-9\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def indian_fy_start_year(dates: pd.Series) -> pd.Series:
    """Return Indian Financial Year start year (Apr-Mar -> YYYY)."""
    return pd.Series(
        np.where(dates.dt.month >= 4, dates.dt.year, dates.dt.year - 1),
        index=dates.index,
    )


def compute_expenditure_aggregates(exp: pd.DataFrame) -> pd.DataFrame:
    """Aggregate payment-level Expenditure rows to one row per work_id."""
    exp = exp.copy()
    exp["is_success"] = (exp["Payment Status"] == "Payment Success").astype(int)
    exp["succ_amt"] = np.where(exp["is_success"] == 1, exp["exp_amt"], 0.0)
    exp["in_progress_flag"] = 1 - exp["is_success"]
    exp["is_round_10k"] = ((exp["exp_amt"] >= 10_000) & (exp["exp_amt"] % 10_000 == 0)).astype(int)

    # Primary vendor per work = vendor receiving largest total sum on that work
    wv = (
        exp.groupby(["work_id", "Vendor Name"], as_index=False)["exp_amt"]
        .sum()
        .sort_values(["work_id", "exp_amt"], ascending=[True, False])
    )
    primary_v = wv.drop_duplicates("work_id").rename(
        columns={"Vendor Name": "primary_vendor", "exp_amt": "primary_vendor_amt"}
    )

    agg = exp.groupby("work_id", as_index=False).agg(
        n_payments=("exp_amt", "count"),
        n_vendors=("Vendor Name", "nunique"),
        exp_total=("exp_amt", "sum"),
        exp_success_total=("succ_amt", "sum"),
        n_in_progress=("in_progress_flag", "sum"),
        first_exp_date=("exp_date", "min"),
        last_exp_date=("exp_date", "max"),
        max_single_payment=("exp_amt", "max"),
        min_single_payment=("exp_amt", "min"),
        round_10k_count=("is_round_10k", "sum"),
    )
    agg = agg.merge(primary_v, on="work_id", how="left")
    agg["in_progress_ratio"] = agg["n_in_progress"] / agg["n_payments"].clip(lower=1)
    agg["max_payment_ratio"] = agg["max_single_payment"] / agg["exp_total"].clip(lower=1.0)
    agg["round_payment_ratio"] = agg["round_10k_count"] / agg["n_payments"].clip(lower=1)
    agg["payment_span_days"] = (agg["last_exp_date"] - agg["first_exp_date"]).dt.days.clip(lower=0)
    return agg


def compute_network_tables(
    exp: pd.DataFrame, works: pd.DataFrame, alloc: pd.DataFrame, cal: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Vendor-MP-IDA concentration metrics and bipartite NetworkX stats."""
    # 1. Vendor-MP & Vendor-IDA edge tables
    v_mp = exp.groupby(["Vendor Name", "mp_norm"], as_index=False).agg(
        amt=("exp_amt", "sum"), n_pay=("exp_amt", "count"), n_works=("work_id", "nunique")
    )
    mp_exp_tot = v_mp.groupby("mp_norm")["amt"].sum().rename("mp_total_exp")
    v_mp = v_mp.merge(mp_exp_tot, on="mp_norm", how="left")
    v_mp["mp_share"] = v_mp["amt"] / v_mp["mp_total_exp"].clip(lower=1.0)

    v_tot = v_mp.groupby("Vendor Name")["amt"].sum().rename("vendor_total_amt")
    v_mp = v_mp.merge(v_tot, on="Vendor Name", how="left")
    v_mp["vendor_mp_dependence"] = v_mp["amt"] / v_mp["vendor_total_amt"].clip(lower=1.0)

    v_ida = exp.groupby(["Vendor Name", "IDA"], as_index=False).agg(amt=("exp_amt", "sum"))
    ida_exp_tot = v_ida.groupby("IDA")["amt"].sum().rename("ida_total_exp")
    v_ida = v_ida.merge(ida_exp_tot, on="IDA", how="left")
    v_ida["ida_share"] = v_ida["amt"] / v_ida["ida_total_exp"].clip(lower=1.0)

    # Bipartite Vendor-MP graph for degree & weighted concentration
    g_vmp = nx.Graph()
    for row in v_mp.itertuples(index=False):
        g_vmp.add_edge(f"V::{row[0]}", f"MP::{row[1]}", weight=float(row[2]))

    # Vendor-level summary
    exp_is_inprog = (exp["Payment Status"] != "Payment Success").astype(int)
    exp_tmp = exp.assign(_inprog=exp_is_inprog)
    vendor_df = exp_tmp.groupby("Vendor Name", as_index=False).agg(
        vendor_total_amt=("exp_amt", "sum"),
        vendor_n_payments=("exp_amt", "count"),
        vendor_n_works=("work_id", "nunique"),
        vendor_n_mps=("mp_norm", "nunique"),
        vendor_n_idas=("IDA", "nunique"),
        vendor_n_states=("State", "nunique"),
        vendor_in_progress_payments=("_inprog", "sum"),
    )
    vendor_top_mp = (
        v_mp.sort_values(["Vendor Name", "amt"], ascending=[True, False])
        .drop_duplicates("Vendor Name")[["Vendor Name", "mp_norm", "vendor_mp_dependence", "mp_share"]]
        .rename(
            columns={
                "mp_norm": "vendor_top_mp",
                "vendor_mp_dependence": "vendor_max_mp_dependence",
                "mp_share": "vendor_max_share_of_an_mp",
            }
        )
    )
    vendor_df = vendor_df.merge(vendor_top_mp, on="Vendor Name", how="left")
    vendor_df["vendor_in_progress_ratio"] = (
        vendor_df["vendor_in_progress_payments"] / vendor_df["vendor_n_payments"].clip(lower=1)
    )
    vendor_df["vendor_graph_degree"] = vendor_df["Vendor Name"].map(
        lambda v: g_vmp.degree(f"V::{v}") if g_vmp.has_node(f"V::{v}") else 0
    )

    # MP-level vendor HHI
    mp_hhi = (
        v_mp.groupby("mp_norm")
        .agg(
            mp_vendor_hhi=("mp_share", lambda s: float((s ** 2).sum())),
            mp_top_vendor_share=("mp_share", "max"),
            mp_n_vendors=("Vendor Name", "nunique"),
            mp_total_exp=("mp_total_exp", "first"),
        )
        .reset_index()
    )

    # IDA-level vendor HHI
    ida_hhi = (
        v_ida.groupby("IDA")
        .agg(
            ida_vendor_hhi=("ida_share", lambda s: float((s ** 2).sum())),
            ida_top_vendor_share=("ida_share", "max"),
            ida_n_vendors=("Vendor Name", "nunique"),
            ida_total_exp=("ida_total_exp", "first"),
        )
        .reset_index()
    )

    # MP-level works & compliance summary
    mp_works = works.groupby("mp_norm", as_index=False).agg(
        mp_name=("mp_name", "first"),
        State=("State", "first"),
        Constituency=("Constituency", "first"),
        mp_n_recommended=("rec_amt", "count"),
        mp_n_sanctioned=("is_sanctioned", "sum"),
        mp_n_completed=("is_completed", "sum"),
        mp_total_rec_amt=("rec_amt", "sum"),
        mp_total_san_amt=("san_amt_effective", "sum"),
        mp_median_san_days=("rec_to_san_days", "median"),
        mp_median_comp_days=("san_to_comp_days", "median"),
        mp_zero_day_comp=("flag_zero_day_comp", "sum"),
        mp_post_comp_pay=("flag_post_comp_pay_30d", "sum"),
        mp_missing_photo=("flag_missing_photo_comp", "sum"),
        mp_max_day_batch=("same_mp_day_count", "max"),
        mp_san_within_45d_rate=("san_within_45d", "mean"),
    )

    # Trust & Society max FY spend per MP
    ts_fy = (
        works[works["Work category"] == "Trust and Society"]
        .groupby(["mp_norm", "rec_fy"], as_index=False)["rec_amt"]
        .sum()
    )
    ts_max = (
        ts_fy.groupby("mp_norm", as_index=False)["rec_amt"]
        .max()
        .rename(columns={"rec_amt": "mp_trust_fy_max"})
    )

    alloc_clean = alloc[["mp_norm", "alloc_amt"]].drop_duplicates("mp_norm")
    cal_clean = cal.groupby("mp_norm", as_index=False)["cal_amt"].sum().rename(columns={"cal_amt": "calamity_amt"})

    mp_summary = (
        alloc_clean.merge(mp_works, on="mp_norm", how="left")
        .merge(mp_hhi, on="mp_norm", how="left")
        .merge(ts_max, on="mp_norm", how="left")
        .merge(cal_clean, on="mp_norm", how="left")
    )
    fill_zero_cols = [
        "mp_n_recommended", "mp_n_sanctioned", "mp_n_completed", "mp_total_rec_amt",
        "mp_total_san_amt", "mp_total_exp", "mp_zero_day_comp", "mp_post_comp_pay",
        "mp_missing_photo", "mp_max_day_batch", "mp_trust_fy_max", "calamity_amt",
        "mp_n_vendors",
    ]
    for c in fill_zero_cols:
        if c in mp_summary.columns:
            mp_summary[c] = mp_summary[c].fillna(0)
    mp_summary["mp_san_util_pct"] = (
        mp_summary["mp_total_san_amt"] / mp_summary["alloc_amt"].clip(lower=1.0) * 100.0
    )
    mp_summary["mp_exp_util_pct"] = (
        mp_summary["mp_total_exp"] / mp_summary["alloc_amt"].clip(lower=1.0) * 100.0
    )
    mp_summary["mp_completion_rate"] = (
        mp_summary["mp_n_completed"] / mp_summary["mp_n_sanctioned"].clip(lower=1)
    )
    mp_summary["mp_trust_violation"] = (mp_summary["mp_trust_fy_max"] > TRUST_SOCIETY_FY_LIMIT).astype(int)

    # IDA-level summary
    ida_works = works.groupby("IDA", as_index=False).agg(
        State=("State", "first"),
        ida_n_recommended=("rec_amt", "count"),
        ida_n_sanctioned=("is_sanctioned", "sum"),
        ida_n_completed=("is_completed", "sum"),
        ida_total_san_amt=("san_amt_effective", "sum"),
        ida_median_san_days=("rec_to_san_days", "median"),
        ida_median_comp_days=("san_to_comp_days", "median"),
        ida_zero_day_comp=("flag_zero_day_comp", "sum"),
        ida_post_comp_pay=("flag_post_comp_pay_30d", "sum"),
        ida_missing_photo=("flag_missing_photo_comp", "sum"),
        ida_san_within_45d_rate=("san_within_45d", "mean"),
    )
    ida_summary = ida_works.merge(ida_hhi, on="IDA", how="left")
    ida_summary["ida_completion_rate"] = (
        ida_summary["ida_n_completed"] / ida_summary["ida_n_sanctioned"].clip(lower=1)
    )
    ida_summary["ida_missing_photo_rate"] = (
        ida_summary["ida_missing_photo"] / ida_summary["ida_n_completed"].clip(lower=1)
    )

    return vendor_df, mp_summary, ida_summary, v_mp


def compute_intra_mp_text_similarity(works: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute intra-MP TF-IDF cosine similarity to flag near-duplicate and split works."""
    n = len(works)
    max_sim = np.zeros(n, dtype=np.float32)
    near_dup_cnt = np.zeros(n, dtype=np.int32)
    near_dup_win_cnt = np.zeros(n, dtype=np.int32)

    valid_mask = works["desc_clean"].str.len() >= 18
    valid_idx = np.where(valid_mask.values)[0]

    vec = TfidfVectorizer(
        max_features=20_000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
        dtype=np.float32,
    )
    tfidf = vec.fit_transform(works.loc[valid_mask, "desc_clean"])

    # Map global row position -> tfidf row position
    pos_map = np.full(n, -1, dtype=np.int32)
    pos_map[valid_idx] = np.arange(len(valid_idx), dtype=np.int32)

    rec_days = (works["rec_date"] - pd.Timestamp("2024-01-01")).dt.days.fillna(-9999).values
    rec_amts = works["rec_amt"].fillna(0.0).values
    mp_vals = works["mp_norm"].values

    pair_records = []
    # Group global indices by MP
    mp_groups: Dict[str, np.ndarray] = works.groupby("mp_norm").indices

    for mp, g_idx in mp_groups.items():
        # Filter to works with valid description
        v_mask = pos_map[g_idx] >= 0
        sub_global = g_idx[v_mask]
        k = len(sub_global)
        if k < 2:
            continue
        sub_tfidf = tfidf[pos_map[sub_global]]
        sim_mat = (sub_tfidf @ sub_tfidf.T).toarray()
        np.fill_diagonal(sim_mat, -1.0)

        max_sim[sub_global] = sim_mat.max(axis=1).clip(min=0.0)
        near_dup_cnt[sub_global] = (sim_mat >= 0.85).sum(axis=1)

        # Windowed similarity: sim >= 0.75 within 30 days
        d_sub = rec_days[sub_global]
        day_diff = np.abs(d_sub[:, None] - d_sub[None, :])
        win_mask = (sim_mat >= 0.75) & (day_diff <= 30)
        near_dup_win_cnt[sub_global] = win_mask.sum(axis=1)

        # Collect upper-triangle high-similarity pairs with differing amounts or close dates
        # (Exclude massive identical 100+ street light templates by capping per MP)
        iu, ju = np.where(np.triu(sim_mat, k=1) >= 0.88)
        if len(iu) > 0:
            sims = sim_mat[iu, ju]
            order = np.argsort(-sims)[:40]
            for idx_p in order:
                i_g = sub_global[iu[idx_p]]
                j_g = sub_global[ju[idx_p]]
                a1 = float(rec_amts[i_g])
                a2 = float(rec_amts[j_g])
                d_gap = int(abs(rec_days[i_g] - rec_days[j_g]))
                combined = a1 + a2
                crosses_thr = any(a1 < t and a2 < t and combined >= t for t in CLUSTERING_THRESHOLDS)
                pair_records.append(
                    {
                        "mp_norm": mp,
                        "work_idx_1": int(i_g),
                        "work_idx_2": int(j_g),
                        "similarity": float(sims[idx_p]),
                        "days_apart": d_gap,
                        "amt_1": a1,
                        "amt_2": a2,
                        "combined_amt": combined,
                        "crosses_threshold": bool(crosses_thr),
                    }
                )

    works = works.copy()
    works["max_text_sim_same_mp"] = max_sim
    works["near_dup_count_same_mp"] = near_dup_cnt
    works["near_dup_window_count"] = near_dup_win_cnt

    if pair_records:
        pairs_df = pd.DataFrame(pair_records)
        pairs_df["work_id_1"] = works["work_id"].iloc[pairs_df["work_idx_1"]].values
        pairs_df["work_id_2"] = works["work_id"].iloc[pairs_df["work_idx_2"]].values
        pairs_df["state"] = works["State"].iloc[pairs_df["work_idx_1"]].values
        pairs_df["ida_1"] = works["IDA"].iloc[pairs_df["work_idx_1"]].values
        pairs_df["rec_date_1"] = works["rec_date"].iloc[pairs_df["work_idx_1"]].values
        pairs_df["rec_date_2"] = works["rec_date"].iloc[pairs_df["work_idx_2"]].values
        pairs_df["desc_1"] = works["Work description"].iloc[pairs_df["work_idx_1"]].values
        pairs_df["desc_2"] = works["Work description"].iloc[pairs_df["work_idx_2"]].values
        pairs_df["work_type_1"] = works["work_type_clean"].iloc[pairs_df["work_idx_1"]].values
        pairs_df = pairs_df.sort_values(
            ["crosses_threshold", "similarity", "combined_amt"],
            ascending=[False, False, False],
        ).head(5000).reset_index(drop=True)
    else:
        pairs_df = pd.DataFrame()

    return works, pairs_df


def build_pipeline() -> Dict[str, pd.DataFrame]:
    """Run the full ingestion, merge, feature engineering, and artifact export pipeline."""
    ensure_dirs()
    print("[1/5] Loading raw Lok Sabha CSVs...")
    alloc = load_raw_csv("Allocated Limit for Honble MPs.csv")
    cal = load_raw_csv("Amount consented for Calamity.csv")
    rec = load_raw_csv("Works Recommended.csv")
    san = load_raw_csv("Works Sanctioned.csv")
    comp = load_raw_csv("Works Completed.csv")
    exp = load_raw_csv("Expenditure on Completed and On-going Works as on Date.csv")

    # Normalize MP names & numbers
    alloc["alloc_amt"] = to_numeric_inr(alloc["Allocated AMOUNT ( ₹ )"])
    alloc["mp_norm"] = normalize_mp_name(alloc["Hon'ble Members of Parliaments"])

    cal["cal_amt"] = to_numeric_inr(cal["Consent Amount ( ₹ )"])
    cal["mp_norm"] = normalize_mp_name(cal["Hon'ble Members of Parliament"])

    rec["work_id"] = extract_work_id(rec["WORK"])
    rec["work_type_clean"], rec["is_na_prefixed_type"] = extract_work_type(rec["WORK"])
    rec["rec_amt"] = to_numeric_inr(rec["RECOMMENDED AMOUNT   ( ₹ )"])
    rec["rec_date"] = pd.to_datetime(rec["Recommended date"], format="%d-%b-%Y", errors="coerce")
    rec["san_date"] = pd.to_datetime(rec["Sanction Date"], format="%d-%b-%Y", errors="coerce")
    rec["mp_norm"] = normalize_mp_name(rec["Hon'ble Members of Parliament"])
    rec["mp_name"] = rec["Hon'ble Members of Parliament"].astype(str).str.strip()
    rec["rec_fy"] = indian_fy_start_year(rec["rec_date"])

    san["work_id"] = extract_work_id(san["Work"])
    san["san_amt"] = to_numeric_inr(san["Sanction Amount ( ₹ )"])
    san["san_date_tbl"] = pd.to_datetime(san["Sanction Date"], format="%d-%b-%Y", errors="coerce")

    comp["work_id"] = extract_work_id(comp["Work"])
    comp["comp_amt"] = to_numeric_inr(comp["Amount Disbursed ( ₹ )"])
    comp["comp_date"] = pd.to_datetime(comp["Completion Date"], format="%d-%b-%Y", errors="coerce")
    comp["has_image"] = comp["Image"].notna().astype(int)

    exp["work_id"] = exp["Work ID"].astype(str).str.replace(r"\s+", "", regex=True)
    exp["exp_amt"] = to_numeric_inr(exp["Fund Disbursed Amount ( ₹ )"])
    exp["exp_date"] = pd.to_datetime(exp["Expenditure Date"], format="%d-%b-%Y", errors="coerce")
    exp["mp_norm"] = normalize_mp_name(exp["Hon'ble Members of Parliament"])

    print("[2/5] Aggregating expenditure and merging lifecycle tables...")
    exp_agg = compute_expenditure_aggregates(exp)

    works = rec.merge(
        san[["work_id", "san_amt", "Work Status"]],
        on="work_id",
        how="left",
    ).merge(
        comp[["work_id", "comp_amt", "comp_date", "has_image"]],
        on="work_id",
        how="left",
    ).merge(
        exp_agg,
        on="work_id",
        how="left",
    ).merge(
        alloc[["mp_norm", "alloc_amt"]].drop_duplicates("mp_norm"),
        on="mp_norm",
        how="left",
    )

    # Lifecycle status flags
    works["is_sanctioned"] = works["work_id"].notna().astype(int)
    works["is_completed"] = works["comp_date"].notna().astype(int)
    works["has_expenditure"] = works["exp_total"].notna().astype(int)
    works["san_amt_effective"] = np.where(
        works["is_sanctioned"] == 1,
        works["san_amt"].fillna(works["rec_amt"]),
        0.0,
    )

    # Time gap features
    works["rec_to_san_days"] = (works["san_date"] - works["rec_date"]).dt.days
    works["san_to_comp_days"] = (works["comp_date"] - works["san_date"]).dt.days
    works["san_to_first_exp_days"] = (works["first_exp_date"] - works["san_date"]).dt.days
    works["comp_to_last_exp_days"] = (works["last_exp_date"] - works["comp_date"]).dt.days
    works["age_since_rec_days"] = (DATASET_CUTOFF_DATE - works["rec_date"]).dt.days
    works["age_since_san_days"] = (DATASET_CUTOFF_DATE - works["san_date"]).dt.days
    works["san_within_45d"] = np.where(
        works["is_sanctioned"] == 1,
        (works["rec_to_san_days"] <= SANCTION_TIMELINE_DAYS).astype(float),
        np.nan,
    )
    works["completed_within_365d"] = np.where(
        (works["is_sanctioned"] == 1) & (works["san_date"] <= DATASET_CUTOFF_DATE - pd.Timedelta(days=COMPLETION_TIMELINE_DAYS)),
        ((works["is_completed"] == 1) & (works["san_to_comp_days"] <= COMPLETION_TIMELINE_DAYS)).astype(float),
        np.nan,
    )

    # Financial & Peer-Cost features
    works["exp_total"] = works["exp_total"].fillna(0.0)
    works["exp_success_total"] = works["exp_success_total"].fillna(0.0)
    works["n_payments"] = works["n_payments"].fillna(0).astype(int)
    works["n_vendors"] = works["n_vendors"].fillna(0).astype(int)
    works["n_in_progress"] = works["n_in_progress"].fillna(0).astype(int)
    works["in_progress_ratio"] = works["in_progress_ratio"].fillna(0.0)
    works["max_payment_ratio"] = works["max_payment_ratio"].fillna(0.0)
    works["round_payment_ratio"] = works["round_payment_ratio"].fillna(0.0)
    works["payment_span_days"] = works["payment_span_days"].fillna(0.0)

    works["disb_to_rec_ratio"] = works["exp_total"] / works["rec_amt"].clip(lower=1.0)
    works["comp_to_rec_ratio"] = np.where(
        works["comp_amt"].notna(),
        works["comp_amt"] / works["rec_amt"].clip(lower=1.0),
        np.nan,
    )

    # Robust z-score within work_type_clean (fallback to State/global when count < 10)
    wt_stats = works.groupby("work_type_clean")["rec_amt"].agg(
        wt_count="count",
        wt_median="median",
        wt_p99=lambda s: float(s.quantile(0.99)),
        wt_mad=lambda s: float(np.median(np.abs(s - np.median(s)))),
    )
    works = works.merge(wt_stats, on="work_type_clean", how="left")
    scale = np.maximum(works["wt_mad"] * 1.4826, works["wt_median"] * 0.25).clip(lower=1000.0)
    works["wt_log_zscore"] = (
        np.log1p(works["rec_amt"]) - np.log1p(works["wt_median"].clip(lower=1.0))
    ) / np.log1p(scale).clip(lower=0.25)
    works["wt_cost_ratio"] = works["rec_amt"] / works["wt_median"].clip(lower=1.0)

    # Threshold proximity & round-number indicators
    near_thr = np.zeros(len(works), dtype=int)
    for thr in CLUSTERING_THRESHOLDS:
        near_thr |= ((works["rec_amt"] >= thr * 0.98) & (works["rec_amt"] < thr)).astype(int)
    works["near_threshold_flag"] = near_thr
    works["is_round_lakh"] = ((works["rec_amt"] >= 100_000) & (works["rec_amt"] % 100_000 == 0)).astype(int)

    # Batching & description metadata
    works["desc_clean"] = normalize_text(works["Work description"])
    works["desc_len"] = works["Work description"].fillna("").astype(str).str.len()
    works["desc_word_count"] = works["desc_clean"].str.split().str.len()

    works["same_mp_day_count"] = works.groupby(["mp_norm", "rec_date"])["rec_amt"].transform("count")
    works["same_mp_day_amt_count"] = works.groupby(["mp_norm", "rec_date", "rec_amt"])["rec_amt"].transform("count")
    works["same_mp_exact_desc_count"] = np.where(
        works["desc_len"] >= 15,
        works.groupby(["mp_norm", "desc_clean"])["rec_amt"].transform("count"),
        1,
    )

    # Explicit MPLADS 2023 & CAG Audit Rule Flags (Held out from unsupervised ML inputs!)
    works["flag_zero_day_comp"] = ((works["is_completed"] == 1) & (works["san_to_comp_days"] == 0)).astype(int)
    works["flag_post_comp_pay_30d"] = (
        (works["is_completed"] == 1) & (works["comp_to_last_exp_days"] > 30)
    ).astype(int)
    works["flag_completed_no_exp"] = ((works["is_completed"] == 1) & (works["exp_total"] <= 0)).astype(int)
    works["flag_missing_photo_comp"] = ((works["is_completed"] == 1) & (works["has_image"] == 0)).astype(int)
    works["flag_tiny_unit_error"] = (works["rec_amt"] < 5_000).astype(int)
    works["flag_extreme_wt_cost"] = (
        (works["wt_count"] >= 20) & (works["rec_amt"] > works["wt_p99"]) & (works["wt_cost_ratio"] >= 4.0)
    ).astype(int)
    works["flag_sanction_delay_180d"] = (
        (works["is_sanctioned"] == 1) & (works["rec_to_san_days"] > 180)
    ).astype(int)

    # Trust & Society FY > 50L flag
    ts_fy_map = (
        works[works["Work category"] == "Trust and Society"]
        .groupby(["mp_norm", "rec_fy"])["rec_amt"]
        .transform("sum")
    )
    works["trust_fy_mp_total"] = 0.0
    works.loc[ts_fy_map.index, "trust_fy_mp_total"] = ts_fy_map.values
    works["flag_trust_over_50L"] = (
        (works["Work category"] == "Trust and Society")
        & (works["trust_fy_mp_total"] > TRUST_SOCIETY_FY_LIMIT)
    ).astype(int)

    print("[3/5] Computing intra-MP TF-IDF text similarity & duplicate/split pairs...")
    works, pairs_df = compute_intra_mp_text_similarity(works)

    print("[4/5] Building Vendor-MP-IDA concentration network & summaries...")
    vendor_df, mp_summary, ida_summary, v_mp = compute_network_tables(exp, works, alloc, cal)

    # Map network concentration onto works_master
    mp_net_cols = mp_summary[["mp_norm", "mp_vendor_hhi", "mp_top_vendor_share", "mp_san_util_pct"]].drop_duplicates("mp_norm")
    ida_net_cols = ida_summary[["IDA", "ida_vendor_hhi", "ida_top_vendor_share"]].drop_duplicates("IDA")
    v_mp_lookup = v_mp[["Vendor Name", "mp_norm", "mp_share"]].rename(
        columns={"Vendor Name": "primary_vendor", "mp_share": "primary_vendor_mp_share"}
    )
    v_dep_lookup = vendor_df[["Vendor Name", "vendor_n_mps", "vendor_max_mp_dependence"]].rename(
        columns={"Vendor Name": "primary_vendor"}
    )

    works = (
        works.merge(mp_net_cols, on="mp_norm", how="left")
        .merge(ida_net_cols, on="IDA", how="left")
        .merge(v_mp_lookup, on=["primary_vendor", "mp_norm"], how="left")
        .merge(v_dep_lookup, on="primary_vendor", how="left")
    )
    for c in ["mp_vendor_hhi", "mp_top_vendor_share", "ida_vendor_hhi", "ida_top_vendor_share",
              "primary_vendor_mp_share", "vendor_max_mp_dependence", "mp_san_util_pct"]:
        works[c] = works[c].fillna(0.0)
    works["vendor_n_mps"] = works["vendor_n_mps"].fillna(0).astype(int)

    # Weak audit label summary (for external validation of unsupervised anomaly models)
    works["flag_vendor_capture"] = (
        (works["primary_vendor_mp_share"] >= 0.50) & (works["exp_total"] > 0)
    ).astype(int)
    works["flag_heavy_batch_split"] = (
        (works["same_mp_day_amt_count"] >= 10) | ((works["near_dup_window_count"] >= 3) & (works["near_threshold_flag"] == 1))
    ).astype(int)

    weak_cols = [
        "flag_zero_day_comp",
        "flag_post_comp_pay_30d",
        "flag_completed_no_exp",
        "flag_tiny_unit_error",
        "flag_extreme_wt_cost",
        "flag_trust_over_50L",
        "flag_vendor_capture",
        "flag_heavy_batch_split",
    ]
    works["cag_violation_count"] = works[weak_cols].sum(axis=1)
    works["has_cag_violation"] = (works["cag_violation_count"] >= 1).astype(int)
    works["has_multi_cag_violation"] = (works["cag_violation_count"] >= 2).astype(int)

    # Clean up redundant raw columns before saving parquet
    drop_cols = ["Recommended date", "Sanction Date", "RECOMMENDED AMOUNT   ( ₹ )"]
    works_out = works.drop(columns=[c for c in drop_cols if c in works.columns])

    print("[5/5] Saving engineered datasets to artifacts/...")
    works_out.to_parquet(os.path.join(ARTIFACTS_DIR, "works_master.parquet"), index=False)
    mp_summary.to_parquet(os.path.join(ARTIFACTS_DIR, "mp_summary.parquet"), index=False)
    ida_summary.to_parquet(os.path.join(ARTIFACTS_DIR, "ida_summary.parquet"), index=False)
    vendor_df.to_parquet(os.path.join(ARTIFACTS_DIR, "vendor_network.parquet"), index=False)
    pairs_df.to_parquet(os.path.join(ARTIFACTS_DIR, "duplicate_pairs.parquet"), index=False)

    print(
        f"Done! works_master={len(works_out):,}, mp_summary={len(mp_summary):,}, "
        f"ida_summary={len(ida_summary):,}, vendors={len(vendor_df):,}, dup_pairs={len(pairs_df):,}"
    )
    return {
        "works_master": works_out,
        "mp_summary": mp_summary,
        "ida_summary": ida_summary,
        "vendor_network": vendor_df,
        "duplicate_pairs": pairs_df,
    }


if __name__ == "__main__":
    build_pipeline()
