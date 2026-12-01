"""Streamlit AI-Powered Monitoring, Anomaly Detection & Predictive Analytics Platform for MPLADS."""

import json
import os
from typing import Dict

import altair as alt
import joblib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    ARTIFACTS_DIR,
    CLUSTERING_THRESHOLDS,
    DATA_DIR,
    DATASET_CUTOFF_DATE,
    METRICS_DIR,
    MODELS_DIR,
    TRUST_SOCIETY_FY_LIMIT,
)
from src.data_pipeline import normalize_text

st.set_page_config(
    page_title="MPLADS AI Audit & Anomaly Intelligence",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom CSS for clean KPI cards and badges
st.markdown(
    """
    <style>
    .kpi-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 8px;
    }
    .kpi-title { font-size: 0.82rem; color: #475569; font-weight: 600; text-transform: uppercase; }
    .kpi-value { font-size: 1.55rem; color: #0f172a; font-weight: 700; margin-top: 2px; }
    .kpi-sub   { font-size: 0.78rem; color: #64748b; margin-top: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_inr(val: float) -> str:
    """Format INR value in Crores / Lakhs for executive readability."""
    if pd.isna(val):
        return "Rs. 0"
    if abs(val) >= 1e7:
        return f"Rs. {val / 1e7:,.2f} Cr"
    if abs(val) >= 1e5:
        return f"Rs. {val / 1e5:,.2f} L"
    return f"Rs. {val:,.0f}"


@st.cache_data(show_spinner="Loading engineered MPLADS datasets...")
def load_datasets() -> Dict[str, pd.DataFrame]:
    works = pd.read_parquet(os.path.join(ARTIFACTS_DIR, "works_master.parquet"))
    mp_sum = pd.read_parquet(os.path.join(ARTIFACTS_DIR, "mp_summary.parquet"))
    ida_sum = pd.read_parquet(os.path.join(ARTIFACTS_DIR, "ida_summary.parquet"))
    vendors = pd.read_parquet(os.path.join(ARTIFACTS_DIR, "vendor_network.parquet"))
    dup_pairs = pd.read_parquet(os.path.join(ARTIFACTS_DIR, "duplicate_pairs.parquet"))
    return {
        "works": works,
        "mp_sum": mp_sum,
        "ida_sum": ida_sum,
        "vendors": vendors,
        "dup_pairs": dup_pairs,
    }


@st.cache_data(show_spinner=False)
def load_expenditure_raw() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "Expenditure on Completed and On-going Works as on Date.csv")
    df = pd.read_csv(path, low_memory=False)
    df = df[df["Sr. No."].astype(str).str.strip() != "Grand Total"].copy()
    df["exp_amt"] = pd.to_numeric(
        df["Fund Disbursed Amount ( ₹ )"].astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )
    df["work_id"] = df["Work ID"].astype(str).str.replace(r"\s+", "", regex=True)
    x = df["Hon'ble Members of Parliament"].astype(str).str.upper().str.strip()
    x = x.str.replace(r"\b(SHRI|SMT\.?|DR\.?|ADV\.?|PROF\.?|KM\.?|MS\.?|MR\.?|HON'?BLE)\b", "", regex=True)
    x = x.str.replace(r"[^A-Z0-9\s]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    df["mp_norm"] = x
    return df


@st.cache_data(show_spinner=False)
def load_reports() -> Dict[str, Dict]:
    out = {}
    for key, fname in [("unsup", "unsupervised_report.json"), ("sup", "supervised_report.json")]:
        p = os.path.join(METRICS_DIR, fname)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                out[key] = json.load(f)
    return out


@st.cache_resource(show_spinner=False)
def load_models() -> Dict:
    return {
        "delay": joblib.load(os.path.join(MODELS_DIR, "delay_classifier.joblib")),
        "duration": joblib.load(os.path.join(MODELS_DIR, "duration_regressor.joblib")),
        "anomaly": joblib.load(os.path.join(MODELS_DIR, "anomaly_ensemble.joblib")),
    }


def kpi_card(title: str, value: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-title">{title}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def render_executive_overview(data: Dict[str, pd.DataFrame]) -> None:
    works = data["works"]
    mp_sum = data["mp_sum"]

    st.title("MPLADS AI Audit, Anomaly Detection & Predictive Analytics")
    st.caption(
        f"Lok Sabha 18th Term Dataset (2024-07-08 to {DATASET_CUTOFF_DATE.strftime('%Y-%m-%d')}) | "
        "Aligned with MPLADS Guidelines 2023 & CAG Performance Audit Norms"
    )

    # Top Filters
    with st.expander("Global Filters", expanded=False):
        c1, c2, c3 = st.columns(3)
        states = ["All"] + sorted(works["State"].dropna().unique().tolist())
        sel_state = c1.selectbox("State / UT", states, index=0)
        cats = ["All"] + sorted(works["Work category"].dropna().unique().tolist())
        sel_cat = c2.selectbox("Work Category", cats, index=0)
        tiers = ["All", "Critical", "High", "Medium", "Low"]
        sel_tier = c3.selectbox("Risk Tier", tiers, index=0)

    df = works
    if sel_state != "All":
        df = df[df["State"] == sel_state]
    if sel_cat != "All":
        df = df[df["Work category"] == sel_cat]
    if sel_tier != "All":
        df = df[df["risk_tier"] == sel_tier]

    n_rec = len(df)
    n_san = int(df["is_sanctioned"].sum())
    n_comp = int(df["is_completed"].sum())
    tot_exp = float(df["exp_total"].sum())
    tot_rec = float(df["rec_amt"].sum())
    n_crit_high = int(df["risk_tier"].isin(["Critical", "High"]).sum())

    cols = st.columns(5)
    with cols[0]:
        kpi_card("Recommended Works", f"{n_rec:,}", f"Est. Value: {fmt_inr(tot_rec)}")
    with cols[1]:
        kpi_card("Sanctioned Works", f"{n_san:,}", f"{n_san / max(1, n_rec) * 100:.1f}% of recommended")
    with cols[2]:
        kpi_card("Completed Works", f"{n_comp:,}", f"{n_comp / max(1, n_san) * 100:.1f}% of sanctioned")
    with cols[3]:
        kpi_card("Disbursed Expenditure", fmt_inr(tot_exp), f"{int(df['n_payments'].sum()):,} vendor payments")
    with cols[4]:
        kpi_card("Critical + High Risk", f"{n_crit_high:,}", f"{n_crit_high / max(1, n_rec) * 100:.1f}% flagged for audit")

    st.markdown("---")
    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("Risk Tier Distribution")
        tier_counts = (
            df["risk_tier"]
            .value_counts()
            .reindex(["Critical", "High", "Medium", "Low"], fill_value=0)
            .reset_index()
        )
        tier_counts.columns = ["Risk Tier", "Works"]
        color_scale = alt.Scale(
            domain=["Critical", "High", "Medium", "Low"],
            range=["#dc2626", "#f97316", "#eab308", "#16a34a"],
        )
        chart = (
            alt.Chart(tier_counts)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusTopLeft=5)
            .encode(
                x=alt.X("Risk Tier:N", sort=["Critical", "High", "Medium", "Low"]),
                y="Works:Q",
                color=alt.Color("Risk Tier:N", scale=color_scale, legend=None),
                tooltip=["Risk Tier", "Works"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart, width="stretch")

    with c_right:
        st.subheader("Triggered MPLADS 2023 & CAG Audit Irregularities")
        rule_stats = pd.DataFrame(
            [
                {"Audit Indicator": "Completed w/ Missing Photo", "Count": int(df["flag_missing_photo_comp"].sum())},
                {"Audit Indicator": "Single Vendor >=50% MP Share", "Count": int(df["flag_vendor_capture"].sum())},
                {"Audit Indicator": "Heavy Same-Day/Split Batching", "Count": int(df["flag_heavy_batch_split"].sum())},
                {"Audit Indicator": "Post-Completion Payment (>30d)", "Count": int(df["flag_post_comp_pay_30d"].sum())},
                {"Audit Indicator": "Zero-Day Completion (0 days)", "Count": int(df["flag_zero_day_comp"].sum())},
                {"Audit Indicator": "Sanction Delay > 180 Days", "Count": int(df["flag_sanction_delay_180d"].sum())},
                {"Audit Indicator": "Extreme Cost vs Work Type (>p99)", "Count": int(df["flag_extreme_wt_cost"].sum())},
                {"Audit Indicator": "Tiny Unit/Entry Error (<Rs.5k)", "Count": int(df["flag_tiny_unit_error"].sum())},
                {"Audit Indicator": "Trust/Society > Rs.50L FY Cap", "Count": int(df["flag_trust_over_50L"].sum())},
                {"Audit Indicator": "Completed w/ Zero Expenditure", "Count": int(df["flag_completed_no_exp"].sum())},
            ]
        ).sort_values("Count", ascending=True)
        r_chart = (
            alt.Chart(rule_stats)
            .mark_bar(color="#ea580c", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y("Audit Indicator:N", sort="-x", title=None),
                x=alt.X("Count:Q", title="Flagged Works"),
                tooltip=["Audit Indicator", "Count"],
            )
            .properties(height=300)
        )
        st.altair_chart(r_chart, width="stretch")

    st.subheader("State-Wise Risk & Execution Summary (Top 15 by Critical+High Risk Works)")
    st_agg = (
        df.groupby("State", as_index=False)
        .agg(
            Works=("rec_amt", "count"),
            Sanctioned=("is_sanctioned", "sum"),
            Completed=("is_completed", "sum"),
            Critical_High=("risk_tier", lambda s: int(s.isin(["Critical", "High"]).sum())),
            Zero_Day_Comp=("flag_zero_day_comp", "sum"),
            Post_Comp_Pay=("flag_post_comp_pay_30d", "sum"),
            Mean_Risk=("risk_score", "mean"),
            Total_Disbursed=("exp_total", "sum"),
        )
        .sort_values("Critical_High", ascending=False)
        .head(15)
    )
    st_agg["Mean_Risk"] = st_agg["Mean_Risk"].round(1)
    st_agg["Total_Disbursed"] = st_agg["Total_Disbursed"].apply(fmt_inr)
    st.dataframe(st_agg, width="stretch", hide_index=True)

    # Trust & Society > 50L highlight
    viol_mps = mp_sum[mp_sum["mp_trust_violation"] == 1][
        ["mp_name", "State", "Constituency", "mp_trust_fy_max", "mp_vendor_hhi", "mp_san_util_pct"]
    ].sort_values("mp_trust_fy_max", ascending=False)
    if len(viol_mps) > 0:
        with st.expander(f"MPLADS 2023 Trust & Society Ceiling Breaches (> Rs.50L/FY): {len(viol_mps)} MPs"):
            disp = viol_mps.copy()
            disp["mp_trust_fy_max"] = disp["mp_trust_fy_max"].apply(fmt_inr)
            disp["mp_vendor_hhi"] = disp["mp_vendor_hhi"].round(3)
            disp["mp_san_util_pct"] = disp["mp_san_util_pct"].round(1)
            st.dataframe(disp, width="stretch", hide_index=True)


def render_unsupervised_explorer(data: Dict[str, pd.DataFrame], reports: Dict) -> None:
    works = data["works"]
    st.title("Unsupervised Fraud & Anomaly Triage")
    st.caption(
        "Ensemble of Isolation Forest (55%), Gaussian Mixture NLL (30%), and PCA Reconstruction Error (15%) "
        "trained on continuous behavioral, financial, temporal, NLP, and network features — validated against held-out CAG/MPLADS 2023 audit rules."
    )

    tab1, tab2, tab3 = st.tabs(["Flagged Works Triage", "Single-Work Forensic Inspector", "Model Validation vs CAG Rules"])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        tier_sel = c1.multiselect("Risk Tier", ["Critical", "High", "Medium", "Low"], default=["Critical", "High"])
        state_sel = c2.selectbox("State", ["All"] + sorted(works["State"].dropna().unique().tolist()), key="u_state")
        rule_filter = c3.selectbox(
            "Audit Rule Filter",
            [
                "Any",
                "Zero-Day Completion",
                "Post-Completion Payout (>30d)",
                "Completed w/ Zero Expenditure",
                "Tiny Unit Error (<Rs.5k)",
                "Extreme Cost vs Work Type",
                "Trust/Society > Rs.50L FY",
                "Single Vendor >=50% MP Share",
                "Missing Photo on Completed",
            ],
        )
        min_amt = c4.number_input("Min Recommended Amt (Rs.)", min_value=0, value=0, step=50000)

        f = works[works["risk_tier"].isin(tier_sel)] if tier_sel else works.copy()
        if state_sel != "All":
            f = f[f["State"] == state_sel]
        if min_amt > 0:
            f = f[f["rec_amt"] >= min_amt]

        rule_col_map = {
            "Zero-Day Completion": "flag_zero_day_comp",
            "Post-Completion Payout (>30d)": "flag_post_comp_pay_30d",
            "Completed w/ Zero Expenditure": "flag_completed_no_exp",
            "Tiny Unit Error (<Rs.5k)": "flag_tiny_unit_error",
            "Extreme Cost vs Work Type": "flag_extreme_wt_cost",
            "Trust/Society > Rs.50L FY": "flag_trust_over_50L",
            "Single Vendor >=50% MP Share": "flag_vendor_capture",
            "Missing Photo on Completed": "flag_missing_photo_comp",
        }
        if rule_filter != "Any":
            f = f[f[rule_col_map[rule_filter]] == 1]

        f = f.sort_values("risk_score", ascending=False)
        st.write(f"Showing top **500** of **{len(f):,}** matching works:")
        show_cols = [
            "work_id", "risk_tier", "risk_score", "anomaly_score", "State", "mp_name", "IDA",
            "work_type_clean", "rec_amt", "exp_total", "rec_to_san_days", "san_to_comp_days",
            "primary_vendor", "anomaly_reasons",
        ]
        disp = f[show_cols].head(500).copy()
        disp["risk_score"] = disp["risk_score"].round(1)
        disp["anomaly_score"] = disp["anomaly_score"].round(1)
        st.dataframe(disp, width="stretch", hide_index=True)

        csv_bytes = f[show_cols].head(2000).to_csv(index=False).encode("utf-8")
        st.download_button("Download Top 2,000 Flagged Works (CSV)", csv_bytes, "mplads_flagged_works.csv", "text/csv")

    with tab2:
        st.subheader("Inspect Complete Work Lifecycle & Anomaly Breakdown")
        top_sample = works[works["work_id"].notna()].sort_values("risk_score", ascending=False)["work_id"].head(200).tolist()
        c_in1, c_in2 = st.columns([2, 1])
        manual_id = c_in1.text_input("Enter Work ID (e.g. WS/MP18182/2024-2025/134223)", value=top_sample[0] if top_sample else "")
        pick_id = c_in2.selectbox("Or pick from Top Critical Works", top_sample)
        target_id = manual_id.strip() if manual_id.strip() else pick_id

        row_df = works[works["work_id"] == target_id]
        if len(row_df) == 0:
            st.warning("Work ID not found in dataset. Try selecting one from the dropdown.")
        else:
            r = row_df.iloc[0]
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Unified Risk Score", f"{r['risk_score']:.1f} / 100", f"Tier: {r['risk_tier']}")
            mc2.metric("Unsupervised Score", f"{r['anomaly_score']:.1f} / 100", f"IF: {r['anomaly_score_if']:.0f} | GMM: {r['anomaly_score_gmm']:.0f}")
            mc3.metric("Recommended vs Disbursed", fmt_inr(r["rec_amt"]), f"Disbursed: {fmt_inr(r['exp_total'])}")
            pred_d = r.get("pred_delay_over_365d_prob", np.nan)
            mc4.metric(
                "1-Yr Delay Risk (Supervised)",
                f"{pred_d * 100:.1f}%" if pd.notna(pred_d) else "N/A",
                f"Est. Days: {r['pred_completion_days']:.0f}d" if pd.notna(r.get("pred_completion_days", np.nan)) else "",
            )

            st.info(f"**Primary Anomaly Drivers:** {r['anomaly_reasons']}")
            st.write(f"**Description:** {r['Work description']}")
            d1, d2 = st.columns(2)
            d1.write(
                {
                    "MP": r["mp_name"],
                    "Constituency": r["Constituency"],
                    "State": r["State"],
                    "District Authority (IDA)": r["IDA"],
                    "Category": r["Work category"],
                    "Work Type": r["work_type_clean"],
                    "Primary Vendor": r["primary_vendor"] if pd.notna(r["primary_vendor"]) else "None",
                    "Vendor Payments / Count": f"{int(r['n_payments'])} payments across {int(r['n_vendors'])} vendor(s)",
                }
            )
            d2.write(
                {
                    "Recommended Date": str(r["rec_date"])[:10],
                    "Sanction Date": str(r["san_date"])[:10] if pd.notna(r["san_date"]) else "Unsanctioned",
                    "First Payment Date": str(r["first_exp_date"])[:10] if pd.notna(r["first_exp_date"]) else "None",
                    "Completion Date": str(r["comp_date"])[:10] if pd.notna(r["comp_date"]) else "Ongoing",
                    "Last Payment Date": str(r["last_exp_date"])[:10] if pd.notna(r["last_exp_date"]) else "None",
                    "Rec -> Sanction (Days)": None if pd.isna(r["rec_to_san_days"]) else int(r["rec_to_san_days"]),
                    "Sanction -> Comp (Days)": None if pd.isna(r["san_to_comp_days"]) else int(r["san_to_comp_days"]),
                    "Completion Image Uploaded": "Yes" if r["has_image"] == 1 else "No",
                }
            )

    with tab3:
        unsup_rep = reports.get("unsup", {})
        if unsup_rep:
            rows = []
            for m_name, m_val in unsup_rep["models"].items():
                rows.append(
                    {
                        "Detector": m_name,
                        "ROC-AUC (Any CAG Rule)": round(m_val["roc_auc_any"], 4),
                        "ROC-AUC (Multi Rules)": round(m_val["roc_auc_multi"], 4),
                        "Top-5% Precision (Any)": f"{m_val['topk']['top_5pct']['precision_any']*100:.1f}%",
                        "Top-5% Lift (Any)": f"{m_val['topk']['top_5pct']['lift_any']:.2f}x",
                        "Top-5% Lift (Multi Rules)": f"{m_val['topk']['top_5pct']['lift_multi']:.2f}x",
                        "Top-10% Lift (Multi Rules)": f"{m_val['topk']['top_10pct']['lift_multi']:.2f}x",
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        p1, p2 = st.columns(2)
        lift_img = os.path.join(METRICS_DIR, "unsupervised_validation_lift.png")
        rule_img = os.path.join(METRICS_DIR, "unsupervised_rule_capture.png")
        if os.path.exists(lift_img):
            p1.image(lift_img, caption="Unsupervised Lift & Recall vs Held-Out Audit Rules")
        if os.path.exists(rule_img):
            p2.image(rule_img, caption="Capture Rate by Specific CAG / MPLADS 2023 Rule")


def render_duplicate_split_detector(data: Dict[str, pd.DataFrame]) -> None:
    works = data["works"]
    dup_pairs = data["dup_pairs"]

    st.title("Duplicate & Split-Work Detector (NLP + Threshold Clustering)")
    st.caption(
        "Detects near-duplicate work descriptions via intra-MP TF-IDF cosine similarity and highlights threshold-avoidance splitting."
    )

    t1, t2, t3 = st.tabs(["Top Duplicate & Split Pairs", "Threshold Avoidance & Batching", "Live Description Similarity Check"])

    with t1:
        c1, c2, c3 = st.columns(3)
        only_cross = c1.checkbox("Only pairs crossing MPLADS thresholds", value=True)
        min_sim = c2.slider("Minimum TF-IDF Cosine Similarity", 0.88, 1.00, 0.90, 0.01)
        st_filt = c3.selectbox("State", ["All"] + sorted(dup_pairs["state"].dropna().unique().tolist()), key="dup_st")

        dp = dup_pairs[dup_pairs["similarity"] >= min_sim]
        if only_cross:
            dp = dp[dp["crosses_threshold"]]
        if st_filt != "All":
            dp = dp[dp["state"] == st_filt]

        st.write(f"Showing top **300** of **{len(dp):,}** flagged pairs:")
        show = dp[
            ["mp_norm", "state", "similarity", "days_apart", "amt_1", "amt_2", "combined_amt", "crosses_threshold", "work_id_1", "work_id_2", "desc_1", "desc_2"]
        ].head(300).copy()
        show["similarity"] = show["similarity"].round(3)
        st.dataframe(show, width="stretch", hide_index=True)

    with t2:
        st.subheader("Threshold-Avoidance Clustering Around Round Sanctions")
        thr_rows = []
        amts = works["rec_amt"].dropna()
        for thr in CLUSTERING_THRESHOLDS:
            below = int(((amts >= thr * 0.98) & (amts < thr)).sum())
            above = int(((amts > thr) & (amts <= thr * 1.02)).sum())
            thr_rows.append({"Threshold": fmt_inr(thr), "Band": "2% Just Below (<T)", "Works": below})
            thr_rows.append({"Threshold": fmt_inr(thr), "Band": "2% Just Above (>T)", "Works": above})
        tdf = pd.DataFrame(thr_rows)
        tchart = (
            alt.Chart(tdf)
            .mark_bar()
            .encode(
                x=alt.X("Threshold:N", sort=[fmt_inr(t) for t in CLUSTERING_THRESHOLDS]),
                y="Works:Q",
                color=alt.Color("Band:N", scale=alt.Scale(range=["#dc2626", "#2563eb"])),
                xOffset="Band:N",
                tooltip=["Threshold", "Band", "Works"],
            )
            .properties(height=320)
        )
        st.altair_chart(tchart, width="stretch")

        st.subheader("Largest Same-MP, Same-Day, Identical-Amount Work Batches")
        batches = (
            works.groupby(["mp_name", "State", "rec_date", "rec_amt"], as_index=False)
            .agg(Work_Count=("work_id", "count"), Total_Batch_Amt=("rec_amt", "sum"), Sample_Desc=("Work description", "first"))
            .sort_values("Work_Count", ascending=False)
            .head(25)
        )
        batches["Total_Batch_Amt"] = batches["Total_Batch_Amt"].apply(fmt_inr)
        st.dataframe(batches, width="stretch", hide_index=True)

    with t3:
        st.subheader("Check Any Proposed Work Against an MP's Existing Recommendations")
        mp_list = sorted(works["mp_norm"].dropna().unique().tolist())
        sel_mp = st.selectbox("Select MP", mp_list, index=0)
        query_desc = st.text_area(
            "Enter Proposed Work Description",
            value="Construction of CC road and drainage system in village",
        )
        if st.button("Find Similar Existing Works"):
            sub = works[works["mp_norm"] == sel_mp].copy()
            sub_clean = sub["desc_clean"].fillna("")
            q_clean = normalize_text(pd.Series([query_desc])).iloc[0]
            if len(sub) == 0 or not q_clean:
                st.warning("No works or empty description.")
            else:
                vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
                mat = vec.fit_transform(pd.concat([pd.Series([q_clean]), sub_clean], ignore_index=True))
                sims = cosine_similarity(mat[0:1], mat[1:]).ravel()
                sub["similarity"] = sims
                top_m = sub.sort_values("similarity", ascending=False).head(10)
                st.dataframe(
                    top_m[["similarity", "work_id", "rec_date", "rec_amt", "is_sanctioned", "Work description"]].assign(
                        similarity=lambda d: d["similarity"].round(3)
                    ),
                    width="stretch",
                    hide_index=True,
                )


def render_vendor_network(data: Dict[str, pd.DataFrame]) -> None:
    mp_sum = data["mp_sum"]
    vendors = data["vendors"]
    exp_raw = load_expenditure_raw()

    st.title("Vendor–MP–IDA Concentration & Network Analytics")
    st.caption(
        "Analyzes fund concentration (Herfindahl-Hirschman Index), captive single-MP vendors, and bipartite MP-Vendor payment networks."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Unique Vendors Paid", f"{len(vendors):,}")
    captive = vendors[(vendors["vendor_max_mp_dependence"] >= 0.90) & (vendors["vendor_total_amt"] >= 1e7)]
    c2.metric("High-Value Captive Vendors (>=Rs.1Cr, >=90% 1 MP)", f"{len(captive):,}")
    conc_mps = mp_sum[(mp_sum["mp_top_vendor_share"] >= 0.50) & (mp_sum["mp_total_exp"] >= 5e6)]
    c3.metric("MPs w/ Single Vendor >=50% Spend (>=Rs.50L)", f"{len(conc_mps):,}")

    t1, t2 = st.tabs(["Concentration Leaderboards", "Interactive MP-Vendor Network Graph"])
    with t1:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Top MPs by Vendor Concentration (HHI, >=Rs.1 Cr Disbursed)")
            top_mp = (
                mp_sum[mp_sum["mp_total_exp"] >= 1e7]
                .sort_values("mp_top_vendor_share", ascending=False)
                .head(20)[["mp_name", "State", "mp_n_vendors", "mp_top_vendor_share", "mp_vendor_hhi", "mp_total_exp"]]
                .copy()
            )
            top_mp["mp_top_vendor_share"] = (top_mp["mp_top_vendor_share"] * 100).round(1).astype(str) + "%"
            top_mp["mp_vendor_hhi"] = top_mp["mp_vendor_hhi"].round(3)
            top_mp["mp_total_exp"] = top_mp["mp_total_exp"].apply(fmt_inr)
            st.dataframe(top_mp, width="stretch", hide_index=True)

        with col_b:
            st.subheader("Top Vendors by Total MPLADS Disbursement")
            top_v = (
                vendors.sort_values("vendor_total_amt", ascending=False)
                .head(20)[["Vendor Name", "vendor_total_amt", "vendor_n_works", "vendor_n_mps", "vendor_top_mp", "vendor_max_mp_dependence"]]
                .copy()
            )
            top_v["vendor_total_amt"] = top_v["vendor_total_amt"].apply(fmt_inr)
            top_v["vendor_max_mp_dependence"] = (top_v["vendor_max_mp_dependence"] * 100).round(1).astype(str) + "%"
            st.dataframe(top_v, width="stretch", hide_index=True)

    with t2:
        high_conc_mps = mp_sum[mp_sum["mp_total_exp"] >= 5e6].sort_values("mp_vendor_hhi", ascending=False)["mp_norm"].tolist()
        sel_mp = st.selectbox("Select MP to Visualize Vendor Flow Network", high_conc_mps, index=0)
        mp_edges = (
            exp_raw[exp_raw["mp_norm"] == sel_mp]
            .groupby("Vendor Name", as_index=False)["exp_amt"]
            .sum()
            .sort_values("exp_amt", ascending=False)
            .head(15)
        )
        if len(mp_edges) == 0:
            st.info("No expenditure edges for this MP.")
        else:
            g = nx.Graph()
            g.add_node(sel_mp, kind="MP")
            tot = mp_edges["exp_amt"].sum()
            for row in mp_edges.itertuples(index=False):
                v_label = f"{row[0][:26]}\n({row[1]/tot*100:.1f}%)"
                g.add_node(v_label, kind="Vendor")
                g.add_edge(sel_mp, v_label, weight=row[1])

            fig, ax = plt.subplots(figsize=(9, 5.2))
            pos = nx.spring_layout(g, seed=42, k=0.9)
            node_colors = ["#1d4ed8" if g.nodes[n]["kind"] == "MP" else "#ea580c" for n in g.nodes()]
            node_sizes = [1400 if g.nodes[n]["kind"] == "MP" else 450 for n in g.nodes()]
            widths = [max(1.0, (g[u][v]["weight"] / tot) * 12.0) for u, v in g.edges()]
            nx.draw_networkx_edges(g, pos, width=widths, alpha=0.55, edge_color="#64748b", ax=ax)
            nx.draw_networkx_nodes(g, pos, node_color=node_colors, node_size=node_sizes, ax=ax)
            nx.draw_networkx_labels(g, pos, font_size=7.5, font_weight="bold", ax=ax)
            ax.set_title(f"Top-15 Vendor Payment Network for {sel_mp} (Total shown: {fmt_inr(tot)})")
            ax.axis("off")
            st.pyplot(fig, width="stretch")
            plt.close(fig)


def render_supervised_predictor(data: Dict[str, pd.DataFrame], reports: Dict, models: Dict) -> None:
    works = data["works"]
    st.title("Supervised Early-Warning & Completion Duration Predictor")
    st.caption(
        "Trained strictly on sanction-time features (zero post-sanction leakage) to flag >365-day delay risk and estimate completion duration."
    )

    tab1, tab2 = st.tabs(["Live Work Risk & Duration Simulator", "Model Benchmark & Diagnostics"])

    with tab1:
        st.subheader("Simulate Any Proposed or Newly Sanctioned Work")
        states = sorted(works["State"].dropna().unique().tolist())
        c1, c2, c3 = st.columns(3)
        sel_state = c1.selectbox("State", states, index=states.index("Uttar Pradesh") if "Uttar Pradesh" in states else 0)
        state_idas = sorted(works[works["State"] == sel_state]["IDA"].dropna().unique().tolist())
        sel_ida = c2.selectbox("District Authority (IDA)", state_idas)
        state_mps = sorted(works[works["State"] == sel_state]["mp_norm"].dropna().unique().tolist())
        sel_mp = c3.selectbox("MP (Normalized)", state_mps)

        c4, c5, c6 = st.columns(3)
        sel_cat = c4.selectbox("Work Category", sorted(works["Work category"].dropna().unique().tolist()))
        top_types = works["work_type_clean"].value_counts().head(60).index.tolist()
        sel_type = c5.selectbox("Work Type", top_types)
        rec_amt = c6.number_input("Sanctioned Amount (Rs.)", min_value=1000, max_value=100_000_000, value=500_000, step=50_000)

        c7, c8, c9 = st.columns(3)
        rec_to_san = c7.slider("Recommendation-to-Sanction Delay (Days)", 0, 365, 60)
        batch_cnt = c8.slider("Same-Day Identical-Amt Batch Count", 1, 100, 1)
        san_month = c9.slider("Sanction Month", 1, 12, 6)

        desc_txt = st.text_input(
            "Work Description",
            value="Construction of CC road with drainage system in Gram Panchayat",
        )

        # Look up peer stats for work_type_clean & MP alloc
        wt_sub = works[works["work_type_clean"] == sel_type]["rec_amt"]
        wt_med = float(wt_sub.median()) if len(wt_sub) > 0 else 300_000.0
        wt_mad = float(np.median(np.abs(wt_sub - wt_med))) if len(wt_sub) > 0 else 100_000.0
        scale = max(wt_mad * 1.4826, wt_med * 0.25, 1000.0)
        wt_z = float(np.clip((np.log1p(rec_amt) - np.log1p(max(wt_med, 1.0))) / max(np.log1p(scale), 0.25), -10.0, 10.0))
        wt_ratio = float(np.clip(rec_amt / max(wt_med, 1.0), 0.0, 50.0))

        mp_sub = works[works["mp_norm"] == sel_mp]
        alloc_val = float(mp_sub["alloc_amt"].dropna().iloc[0]) if len(mp_sub["alloc_amt"].dropna()) > 0 else 1.47e8
        mp_cum_w = int(mp_sub["is_sanctioned"].sum())
        mp_cum_r = float(np.clip(mp_sub["san_amt_effective"].sum() / max(alloc_val, 1.0), 0.0, 2.0))

        near_thr = int(any(t * 0.98 <= rec_amt < t for t in CLUSTERING_THRESHOLDS))
        is_round_lakh = int(rec_amt >= 100_000 and rec_amt % 100_000 == 0)
        desc_clean = normalize_text(pd.Series([desc_txt])).iloc[0]

        row_in = pd.DataFrame(
            [
                {
                    "log_rec_amt": np.log1p(rec_amt),
                    "wt_log_zscore": wt_z,
                    "wt_cost_ratio": wt_ratio,
                    "rec_to_san_days": float(rec_to_san),
                    "san_within_45d_num": float(rec_to_san <= 45),
                    "same_mp_day_count": batch_cnt,
                    "same_mp_day_amt_count": batch_cnt,
                    "desc_len": len(desc_txt),
                    "desc_word_count": len(desc_clean.split()),
                    "near_threshold_flag": near_thr,
                    "is_round_lakh": is_round_lakh,
                    "is_na_prefixed_type": 0,
                    "san_month_sin": np.sin(2 * np.pi * san_month / 12.0),
                    "san_month_cos": np.cos(2 * np.pi * san_month / 12.0),
                    "san_quarter": (san_month - 1) // 3 + 1,
                    "log_alloc_amt": np.log1p(alloc_val),
                    "mp_cum_works_at_san": mp_cum_w,
                    "mp_cum_amt_ratio_at_san": mp_cum_r,
                    "Work category": sel_cat,
                    "State": sel_state,
                    "work_type_clean": sel_type,
                    "IDA": sel_ida,
                    "mp_norm": sel_mp,
                    "desc_clean": desc_clean,
                }
            ]
        )

        delay_prob = float(models["delay"]["model"].predict_proba(row_in)[:, 1][0])
        dur_point = float(np.expm1(np.clip(models["duration"]["model"].predict(row_in)[0], 0.0, 7.5)))
        dur_q10 = float(np.expm1(np.clip(models["duration"]["q10_model"].predict(row_in)[0], 0.0, 7.5)))
        dur_q90 = float(np.expm1(np.clip(models["duration"]["q90_model"].predict(row_in)[0], 0.0, 7.5)))

        r1, r2, r3 = st.columns(3)
        risk_lbl = "HIGH DELAY RISK" if delay_prob >= 0.6 else ("MODERATE RISK" if delay_prob >= 0.35 else "ON-TRACK LIKELY")
        r1.metric("1-Year Delay (>365d) Probability", f"{delay_prob * 100:.1f}%", risk_lbl)
        r2.metric("Expected Completion Duration", f"{dur_point:.0f} days", f"80% Band: {min(dur_q10, dur_point):.0f} - {max(dur_q90, dur_point):.0f} days")
        r3.metric("Peer Cost Benchmark", f"{wt_ratio:.2f}x type median", f"Type Median: {fmt_inr(wt_med)}")

    with tab2:
        sup_rep = reports.get("sup", {})
        if sup_rep:
            st.subheader("Task A: 1-Year Non-Completion / Delay Classifier (N=41,815)")
            clf_rows = []
            for m_name, met in sup_rep["delay_classifier"]["cv_models"].items():
                th = sup_rep["delay_classifier"]["temporal_holdout"][m_name]
                clf_rows.append(
                    {
                        "Model": m_name,
                        "5-Fold ROC-AUC": round(met["roc_auc"], 4),
                        "5-Fold PR-AUC": round(met["pr_auc"], 4),
                        "5-Fold Accuracy": f"{met['accuracy']*100:.2f}%",
                        "5-Fold F1": round(met["f1"], 4),
                        "Temporal Holdout ROC-AUC": round(th["roc_auc"], 4),
                        "Temporal Holdout Acc": f"{th['accuracy']*100:.2f}%",
                    }
                )
            st.dataframe(pd.DataFrame(clf_rows), width="stretch", hide_index=True)

            st.subheader("Task B: Sanction-to-Completion Duration Regressor (N=38,339 Completed Works)")
            reg_rows = []
            for m_name, met in sup_rep["duration_regressor"]["cv_models"].items():
                reg_rows.append(
                    {
                        "Model": m_name,
                        "5-Fold MAE (Days)": round(met["mae_days"], 1),
                        "5-Fold MedAE (Days)": round(met["medae_days"], 1),
                        "5-Fold RMSE (Days)": round(met["rmse_days"], 1),
                        "R2": round(met["r2"], 4),
                        "Within +/-90 Days": f"{met['within_90d_acc']*100:.1f}%",
                    }
                )
            st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

        p1, p2 = st.columns(2)
        c_img = os.path.join(METRICS_DIR, "supervised_delay_classifier.png")
        r_img = os.path.join(METRICS_DIR, "supervised_duration_regressor.png")
        if os.path.exists(c_img):
            p1.image(c_img, caption="Task A ROC Curves & Feature Importance")
        if os.path.exists(r_img):
            p2.image(r_img, caption="Task B Predicted vs Actual Duration")


def render_role_desk(data: Dict[str, pd.DataFrame]) -> None:
    works = data["works"]
    mp_sum = data["mp_sum"]
    ida_sum = data["ida_sum"]

    st.title("Role-Specific Decision Support Desk")
    role = st.radio(
        "Select Stakeholder Role",
        ["District Authority (IDA)", "Member of Parliament (MP)", "Ministry / CAG Auditor"],
        horizontal=True,
    )

    if role == "District Authority (IDA)":
        idas = sorted(ida_sum.sort_values("ida_high_or_crit_works", ascending=False)["IDA"].dropna().tolist())
        sel_ida = st.selectbox("Select District Authority (IDA)", idas)
        sub = works[works["IDA"] == sel_ida]
        irow = ida_sum[ida_sum["IDA"] == sel_ida].iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sanctioned Works", f"{int(irow['ida_n_sanctioned']):,}")
        c2.metric("Completion Rate", f"{irow['ida_completion_rate']*100:.1f}%")
        c3.metric("45-Day Sanction Compliance", f"{irow['ida_san_within_45d_rate']*100:.1f}%")
        c4.metric("High/Critical Works", f"{int(irow['ida_high_or_crit_works']):,}")

        st.subheader("Priority Action Queue for This IDA")
        overdue_unsan = sub[(sub["is_sanctioned"] == 0) & (sub["age_since_rec_days"] > 45)]
        stalled_san = sub[(sub["is_sanctioned"] == 1) & (sub["is_completed"] == 0) & (sub["age_since_san_days"] > 365)]
        missing_photo = sub[sub["flag_missing_photo_comp"] == 1]
        st.write(
            f"- **Pending Recommendations > 45 days (Guidelines Breach):** {len(overdue_unsan):,} works\n"
            f"- **Ongoing Works > 365 days without completion:** {len(stalled_san):,} works\n"
            f"- **Completed Works missing mandatory Geo-Tagged Photo:** {len(missing_photo):,} works"
        )
        st.dataframe(
            sub.sort_values("risk_score", ascending=False)[
                ["work_id", "risk_tier", "risk_score", "mp_name", "rec_amt", "exp_total", "pred_delay_over_365d_prob", "anomaly_reasons"]
            ].head(100),
            width="stretch",
            hide_index=True,
        )

    elif role == "Member of Parliament (MP)":
        mps = sorted(mp_sum.sort_values("mp_high_or_crit_works", ascending=False)["mp_norm"].dropna().tolist())
        sel_mp = st.selectbox("Select Hon'ble Member of Parliament", mps)
        sub = works[works["mp_norm"] == sel_mp]
        mrow = mp_sum[mp_sum["mp_norm"] == sel_mp].iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Allocated Limit", fmt_inr(mrow["alloc_amt"]), f"Sanctioned: {mrow['mp_san_util_pct']:.1f}%")
        c2.metric("Expenditure Utilization", f"{mrow['mp_exp_util_pct']:.1f}%", fmt_inr(mrow["mp_total_exp"]))
        c3.metric("Top Vendor Share / HHI", f"{mrow['mp_top_vendor_share']*100:.1f}%", f"HHI: {mrow['mp_vendor_hhi']:.3f}")
        c4.metric("Trust & Society FY Max", fmt_inr(mrow["mp_trust_fy_max"]), "BREACH >50L" if mrow["mp_trust_violation"] == 1 else "Within Cap")

        st.subheader("High-Risk & Delayed Works in Constituency")
        st.dataframe(
            sub.sort_values("risk_score", ascending=False)[
                ["work_id", "risk_tier", "risk_score", "work_type_clean", "rec_amt", "exp_total", "is_completed", "pred_delay_over_365d_prob", "anomaly_reasons"]
            ].head(100),
            width="stretch",
            hide_index=True,
        )

    else:
        st.subheader("National CAG / Ministry Top-Risk Watchlist")
        c1, c2 = st.columns(2)
        with c1:
            st.write("**Top 15 Highest-Risk MPs (by Critical Works & Vendor Capture)**")
            st.dataframe(
                mp_sum.sort_values(["mp_critical_works", "mp_vendor_hhi"], ascending=False)[
                    ["mp_name", "State", "mp_n_sanctioned", "mp_critical_works", "mp_top_vendor_share", "mp_zero_day_comp", "mp_trust_violation"]
                ].head(15),
                width="stretch",
                hide_index=True,
            )
        with c2:
            st.write("**Top 15 Highest-Risk District Authorities (IDAs)**")
            st.dataframe(
                ida_sum.sort_values(["ida_critical_works", "ida_zero_day_comp"], ascending=False)[
                    ["IDA", "State", "ida_n_sanctioned", "ida_critical_works", "ida_zero_day_comp", "ida_post_comp_pay", "ida_missing_photo_rate"]
                ].head(15),
                width="stretch",
                hide_index=True,
            )


def main() -> None:
    data = load_datasets()
    reports = load_reports()
    models = load_models()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Module",
        [
            "Executive Risk Command Center",
            "Unsupervised Fraud & Anomaly Triage",
            "Duplicate & Split-Work Detector",
            "Vendor-MP-IDA Concentration Network",
            "Supervised Delay & Duration Predictor",
            "Role-Specific Decision Support",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**Dataset:** {len(data['works']):,} Works | {len(data['mp_sum']):,} MPs | {len(data['vendors']):,} Vendors\n\n"
        "**Models Loaded:**\n"
        "- IF + GMM + PCA Ensemble\n"
        "- HistGradientBoosting Classifier\n"
        "- RandomForest + Quantile Regressor"
    )

    if page == "Executive Risk Command Center":
        render_executive_overview(data)
    elif page == "Unsupervised Fraud & Anomaly Triage":
        render_unsupervised_explorer(data, reports)
    elif page == "Duplicate & Split-Work Detector":
        render_duplicate_split_detector(data)
    elif page == "Vendor-MP-IDA Concentration Network":
        render_vendor_network(data)
    elif page == "Supervised Delay & Duration Predictor":
        render_supervised_predictor(data, reports, models)
    else:
        render_role_desk(data)


if __name__ == "__main__":
    main()
