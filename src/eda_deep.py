import os
import re
import numpy as np
import pandas as pd

DATA_DIR = os.path.join("data", "MPLADS_dataset", "lok sabha")


def load_csv(filename: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATA_DIR, filename), low_memory=False)
    return df[df["Sr. No."].astype(str).str.strip() != "Grand Total"].copy()


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def extract_work_id(s: pd.Series) -> pd.Series:
    cleaned = s.astype(str).str.replace("\t", " ", regex=False).str.strip()
    extracted = cleaned.str.extract(r"(WS/\s*MP\d+/\d{4}-\d{4}/\d+)", expand=False)
    return extracted.str.replace(r"\s+", "", regex=True)


def norm_mp(s: pd.Series) -> pd.Series:
    # Normalize honorifics, extra spaces, case
    x = s.astype(str).str.upper().str.strip()
    x = x.str.replace(r"\b(SHRI|SMT\.?|DR\.?|ADV\.?|PROF\.?|KM\.?|MS\.?|MR\.?|HON'?BLE)\b", "", regex=True)
    x = x.str.replace(r"[^A-Z0-9\s]", " ", regex=True)
    x = x.str.replace(r"\s+", " ", regex=True).str.strip()
    return x


def main():
    alloc = load_csv("Allocated Limit for Honble MPs.csv")
    cal = load_csv("Amount consented for Calamity.csv")
    rec = load_csv("Works Recommended.csv")
    san = load_csv("Works Sanctioned.csv")
    comp = load_csv("Works Completed.csv")
    exp = load_csv("Expenditure on Completed and On-going Works as on Date.csv")

    rec["work_id"] = extract_work_id(rec["WORK"])
    rec["rec_amt"] = to_num(rec["RECOMMENDED AMOUNT   ( ₹ )"])
    rec["rec_date"] = pd.to_datetime(rec["Recommended date"], format="%d-%b-%Y", errors="coerce")
    rec["san_date"] = pd.to_datetime(rec["Sanction Date"], format="%d-%b-%Y", errors="coerce")
    rec["mp_norm"] = norm_mp(rec["Hon'ble Members of Parliament"])

    san["work_id"] = extract_work_id(san["Work"])
    san["san_amt"] = to_num(san["Sanction Amount ( ₹ )"])
    san["san_date"] = pd.to_datetime(san["Sanction Date"], format="%d-%b-%Y", errors="coerce")

    comp["work_id"] = extract_work_id(comp["Work"])
    comp["comp_amt"] = to_num(comp["Amount Disbursed ( ₹ )"])
    comp["comp_date"] = pd.to_datetime(comp["Completion Date"], format="%d-%b-%Y", errors="coerce")

    exp["work_id"] = exp["Work ID"].astype(str).str.replace(r"\s+", "", regex=True)
    exp["exp_amt"] = to_num(exp["Fund Disbursed Amount ( ₹ )"])
    exp["exp_date"] = pd.to_datetime(exp["Expenditure Date"], format="%d-%b-%Y", errors="coerce")
    exp["mp_norm"] = norm_mp(exp["Hon'ble Members of Parliament"])

    alloc["alloc_amt"] = to_num(alloc["Allocated AMOUNT ( ₹ )"])
    alloc["mp_norm"] = norm_mp(alloc["Hon'ble Members of Parliaments"])

    print("=== 1. MP MATCHING ===")
    a_mps = set(alloc["mp_norm"])
    r_mps = set(rec["mp_norm"])
    e_mps = set(exp["mp_norm"])
    print(f"alloc={len(a_mps)}, rec={len(r_mps)}, exp={len(e_mps)}")
    print(f"rec in alloc: {len(r_mps & a_mps)}, missing: {len(r_mps - a_mps)} -> {list(r_mps - a_mps)[:10]}")
    # Check constituency match too
    a_const = set(alloc["Constituency"].astype(str).str.upper().str.strip())
    r_const = set(rec["Constituency"].astype(str).str.upper().str.strip())
    print(f"const alloc={len(a_const)}, rec={len(r_const)}, rec in alloc={len(r_const & a_const)}, diff={r_const - a_const}")

    print("\n=== 2. SAN_AMT vs REC_AMT EXACTNESS ===")
    m_rs = rec[rec["work_id"].notna()].merge(san[["work_id", "san_amt"]], on="work_id", how="inner")
    diff = (m_rs["san_amt"] - m_rs["rec_amt"]).abs()
    print("Exact match (diff == 0):", (diff == 0).sum(), "/", len(m_rs))
    print("diff > 1:", (diff > 1).sum())
    if (diff > 1).sum() > 0:
        print(m_rs[diff > 1][["work_id", "rec_amt", "san_amt"]].head(10))

    print("\n=== 3. UNMATCHED IDS & DUPLICATE WORK_IDS ===")
    print("Duplicate work_id in rec:", rec["work_id"].dropna().duplicated().sum())
    print("Duplicate work_id in san:", san["work_id"].dropna().duplicated().sum())
    print("Duplicate work_id in comp:", comp["work_id"].dropna().duplicated().sum())
    rec_ids = set(rec["work_id"].dropna())
    san_only = set(san["work_id"]) - rec_ids
    comp_only = set(comp["work_id"]) - rec_ids
    exp_only = set(exp["work_id"]) - rec_ids
    print(f"Unmatched in rec: san={len(san_only)}, comp={len(comp_only)}, exp={len(exp_only)}")
    print("Sample comp_only work_ids:", list(comp_only)[:5])
    # Check if comp_only has financial year 2023-2024 or earlier?
    if comp_only:
        print("comp_only sample rows:", comp[comp["work_id"].isin(list(comp_only)[:5])][["work_id", "Completion Date", "Amount Disbursed ( ₹ )"]].to_dict(orient="records"))

    print("\n=== 4. EXTREME & ZERO-DAY ANOMALIES ===")
    m = rec[rec["work_id"].notna()].merge(
        comp[["work_id", "comp_amt", "comp_date", "Image"]], on="work_id", how="left"
    )
    m["san_to_comp_days"] = (m["comp_date"] - m["san_date"]).dt.days
    m["rec_to_san_days"] = (m["san_date"] - m["rec_date"]).dt.days
    zero_comp = m[m["san_to_comp_days"] == 0]
    print("san_to_comp_days == 0 count:", len(zero_comp))
    print("  Top states for 0-day completion:\n", zero_comp["State"].value_counts().head(10))
    print("  Sample 0-day completion:\n", zero_comp[["work_id", "State", "rec_amt", "comp_amt", "Recommended date", "Sanction Date", "comp_date", "Work description"]].head(5).to_string())

    print("\nVery small or very large rec_amt:")
    print("  rec_amt < 10,000:", (rec["rec_amt"] < 10000).sum())
    print("  rec_amt > 50,00,000 (50 Lakh):", (rec["rec_amt"] > 5_000_000).sum())
    print("  rec_amt > 1,00,00,000 (1 Crore):", (rec["rec_amt"] > 10_000_000).sum())
    print("  Sample rec_amt < 1000:", rec[rec["rec_amt"] < 1000][["work_id", "State", "rec_amt", "Work description"]].head(5).to_string())

    print("\n=== 5. POTENTIAL SPLIT WORKS (Same MP, Same Date, Same/Similar Description or Exact Same Amount) ===")
    # Group by mp_norm, rec_date, rec_amt
    same_mp_date_amt = rec.groupby(["mp_norm", "rec_date", "rec_amt"]).size()
    print("Groups (same MP + same rec_date + same rec_amt) with >= 3 works:", (same_mp_date_amt >= 3).sum())
    print("Total works in >=5 identical-amount-same-day-same-MP batches:", same_mp_date_amt[same_mp_date_amt >= 5].sum())
    top_batches = same_mp_date_amt.sort_values(ascending=False).head(10)
    print("Top identical-amount-same-day batches:\n", top_batches)

    # Same exact normalized description by same MP
    rec["desc_clean"] = rec["Work description"].fillna("").str.lower().str.replace(r"[^a-z0-9\s]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    non_empty = rec[rec["desc_clean"].str.len() > 15]
    dup_desc = non_empty.groupby(["mp_norm", "desc_clean"]).size()
    print("Exact duplicate descriptions (>15 chars) for same MP (count >= 2):", (dup_desc >= 2).sum(), "total works:", dup_desc[dup_desc >= 2].sum())
    print("Top duplicate descriptions for same MP:\n", dup_desc.sort_values(ascending=False).head(5))

    print("\n=== 6. VENDOR CONCENTRATION ===")
    # Vendor share per MP
    mp_v = exp.groupby(["mp_norm", "Vendor Name"])["exp_amt"].sum().reset_index()
    mp_tot = mp_v.groupby("mp_norm")["exp_amt"].sum().rename("mp_total")
    mp_v = mp_v.merge(mp_tot, on="mp_norm")
    mp_v["share"] = mp_v["exp_amt"] / mp_v["mp_total"]
    mp_hhi = mp_v.groupby("mp_norm").agg(
        hhi=("share", lambda s: (s ** 2).sum()),
        top_vendor_share=("share", "max"),
        n_vendors=("Vendor Name", "nunique"),
        mp_total=("mp_total", "first"),
    )
    print("MP Vendor HHI summary:\n", mp_hhi.describe())
    print("MPs with single vendor > 50% of total funds (with >= 50L total):", ((mp_hhi["top_vendor_share"] > 0.5) & (mp_hhi["mp_total"] >= 5e6)).sum())
    print("Top 5 highest-concentration MPs (>= 1 Cr spent):\n", mp_hhi[mp_hhi["mp_total"] >= 1e7].sort_values("top_vendor_share", ascending=False).head(5))

    print("\n=== 7. EXPENDITURE PAYMENT PATTERNS ===")
    exp_w = exp.groupby("work_id").agg(
        n_pay=("exp_amt", "count"),
        n_vendors=("Vendor Name", "nunique"),
        exp_total=("exp_amt", "sum"),
        n_inprog=("Payment Status", lambda s: (s != "Payment Success").sum()),
        span_days=("exp_date", lambda s: (s.max() - s.min()).days),
    ).reset_index()
    print("Works by payment count:\n", exp_w["n_pay"].value_counts().head(10))
    print("Max payments on single work:", exp_w["n_pay"].max(), "| Max vendors on single work:", exp_w["n_vendors"].max())
    print("Works with >=2 vendors:", (exp_w["n_vendors"] >= 2).sum())

    print("\n=== 8. SUPERVISED LEARNING FEASIBILITY ===")
    # For sanctioned works: how many were sanctioned before 2025-11-08 (at least 1 year old)?
    cutoff_1yr = pd.Timestamp("2025-11-08")
    old_san = m[m["san_date"] <= cutoff_1yr].copy()
    old_san["completed"] = old_san["comp_date"].notna().astype(int)
    old_san["completed_within_365d"] = (old_san["comp_date"].notna() & (old_san["san_to_comp_days"] <= 365)).astype(int)
    print(f"Works sanctioned <= 2025-11-08: {len(old_san)}")
    print(f"  Completed rate (any time): {old_san['completed'].mean():.3f}")
    print(f"  Completed within 365d rate: {old_san['completed_within_365d'].mean():.3f}")

    # For disbursement ratio on old_san or completed works:
    exp_w2 = exp.groupby("work_id")["exp_amt"].sum().rename("exp_total").reset_index()
    old_san = old_san.merge(exp_w2, on="work_id", how="left")
    old_san["exp_total"] = old_san["exp_total"].fillna(0.0)
    old_san["disb_ratio"] = old_san["exp_total"] / old_san["rec_amt"].replace(0, np.nan)
    print("  old_san disb_ratio quantiles:", old_san["disb_ratio"].quantile([0, 0.25, 0.5, 0.75, 0.9, 1.0]).to_dict())
    print("  old_san zero disbursement rate:", (old_san["exp_total"] == 0).mean())

    # On completed works: disbursement shortfall (comp_amt / rec_amt < 0.90)
    comp_m = m[m["comp_date"].notna()].copy()
    comp_m["comp_ratio"] = comp_m["comp_amt"] / comp_m["rec_amt"].replace(0, np.nan)
    print("  Completed works comp_amt/rec_amt quantiles:", comp_m["comp_ratio"].quantile([0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).to_dict())
    print("  Completed works with comp_ratio < 0.80:", (comp_m["comp_ratio"] < 0.80).mean())

    # Also unsanctioned vs sanctioned for works recommended <= 2025-11-08:
    old_rec = rec[rec["rec_date"] <= cutoff_1yr].copy()
    old_rec["is_sanctioned"] = old_rec["work_id"].notna().astype(int)
    print(f"Works recommended <= 2025-11-08: {len(old_rec)}, sanctioned rate: {old_rec['is_sanctioned'].mean():.3f}")


if __name__ == "__main__":
    main()
