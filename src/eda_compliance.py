import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join("data", "MPLADS_dataset", "lok sabha")


def load_csv(filename: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATA_DIR, filename), low_memory=False)
    return df[df["Sr. No."].astype(str).str.strip() != "Grand Total"].copy()


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def norm_mp(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.upper().str.strip()
    x = x.str.replace(r"\b(SHRI|SMT\.?|DR\.?|ADV\.?|PROF\.?|KM\.?|MS\.?|MR\.?|HON'?BLE)\b", "", regex=True)
    x = x.str.replace(r"[^A-Z0-9\s]", " ", regex=True)
    return x.str.replace(r"\s+", " ", regex=True).str.strip()


def main():
    alloc = load_csv("Allocated Limit for Honble MPs.csv")
    cal = load_csv("Amount consented for Calamity.csv")
    rec = load_csv("Works Recommended.csv")
    comp = load_csv("Works Completed.csv")
    exp = load_csv("Expenditure on Completed and On-going Works as on Date.csv")

    rec["work_id"] = rec["WORK"].astype(str).str.replace("\t", " ", regex=False).str.extract(r"(WS/\s*MP\d+/\d{4}-\d{4}/\d+)", expand=False).str.replace(r"\s+", "", regex=True)
    rec["work_type"] = rec["WORK"].astype(str).str.replace("\t", " ", regex=False).str.replace(r"^WS/\s*MP\d+/\d{4}-\d{4}/\d+-", "", regex=True).str.strip()
    rec["rec_amt"] = to_num(rec["RECOMMENDED AMOUNT   ( ₹ )"])
    rec["rec_date"] = pd.to_datetime(rec["Recommended date"], format="%d-%b-%Y", errors="coerce")
    rec["san_date"] = pd.to_datetime(rec["Sanction Date"], format="%d-%b-%Y", errors="coerce")
    rec["mp_norm"] = norm_mp(rec["Hon'ble Members of Parliament"])
    # Indian FY (Apr-Mar)
    rec["rec_fy"] = np.where(rec["rec_date"].dt.month >= 4, rec["rec_date"].dt.year, rec["rec_date"].dt.year - 1)

    alloc["alloc_amt"] = to_num(alloc["Allocated AMOUNT ( ₹ )"])
    alloc["mp_norm"] = norm_mp(alloc["Hon'ble Members of Parliaments"])
    cal["cal_amt"] = to_num(cal["Consent Amount ( ₹ )"])
    cal["mp_norm"] = norm_mp(cal["Hon'ble Members of Parliament"])

    exp["work_id"] = exp["Work ID"].astype(str).str.replace(r"\s+", "", regex=True)
    exp["exp_amt"] = to_num(exp["Fund Disbursed Amount ( ₹ )"])
    exp["mp_norm"] = norm_mp(exp["Hon'ble Members of Parliament"])

    # 1. Trust & Society FY spending per MP
    ts = rec[rec["Work category"] == "Trust and Society"]
    ts_fy = ts.groupby(["mp_norm", "rec_fy"])["rec_amt"].agg(["count", "sum"]).reset_index()
    print("Trust & Society works:", len(ts), "| MP-FY combos > 50 Lakh:", (ts_fy["sum"] > 5_000_000).sum())
    print("Top Trust & Society MP-FY sums:\n", ts_fy.sort_values("sum", ascending=False).head(10))

    # 2. MP Allocation vs Recommended / Sanctioned / Disbursed
    mp_rec = rec.groupby("mp_norm").agg(
        total_rec=("rec_amt", "sum"),
        total_san=("rec_amt", lambda s: s[rec.loc[s.index, "work_id"].notna()].sum()),
        n_works=("rec_amt", "count"),
    ).reset_index()
    mp_exp = exp.groupby("mp_norm")["exp_amt"].sum().rename("total_exp").reset_index()
    mp_cal = cal.groupby("mp_norm")["cal_amt"].sum().rename("total_cal").reset_index()
    mp_df = alloc[["mp_norm", "State", "Constituency", "alloc_amt"]].merge(mp_rec, on="mp_norm", how="left").merge(mp_exp, on="mp_norm", how="left").merge(mp_cal, on="mp_norm", how="left")
    mp_df[["total_rec", "total_san", "total_exp", "total_cal"]] = mp_df[["total_rec", "total_san", "total_exp", "total_cal"]].fillna(0)
    mp_df["san_util_pct"] = mp_df["total_san"] / mp_df["alloc_amt"] * 100
    mp_df["rec_util_pct"] = mp_df["total_rec"] / mp_df["alloc_amt"] * 100
    print("\nMP Sanctioned > 100% of Allocated Limit:", (mp_df["san_util_pct"] > 100).sum())
    print("MP Recommended > 150% of Allocated Limit:", (mp_df["rec_util_pct"] > 150).sum())
    print("Top 10 MP Sanctioned Utilization %:\n", mp_df.sort_values("san_util_pct", ascending=False)[["mp_norm", "State", "alloc_amt", "total_san", "total_exp", "san_util_pct"]].head(10).to_string())

    # 3. Threshold clustering (just below 20k, 50k, 1L, 5L, 10L, 25L, 50L)
    print("\nThreshold clustering in rec_amt:")
    for thr in [20_000, 50_000, 100_000, 500_000, 1_000_000, 2_500_000, 5_000_000]:
        just_below = ((rec["rec_amt"] >= thr * 0.98) & (rec["rec_amt"] < thr)).sum()
        exact = (rec["rec_amt"] == thr).sum()
        just_above = ((rec["rec_amt"] > thr) & (rec["rec_amt"] <= thr * 1.02)).sum()
        print(f"  Thr {thr:>9,}: [0.98T, T)={just_below:5d} | ==T={exact:6d} | (T, 1.02T]={just_above:5d}")

    # 4. Work-type extreme unit costs
    rec["clean_type"] = rec["work_type"].str.replace(r"^NA-", "", regex=True)
    wt_stats = rec.groupby("clean_type")["rec_amt"].agg(["count", "median", lambda s: s.quantile(0.99)]).rename(columns={"<lambda_0>": "p99"})
    print("\nTop 10 work types by median cost (count >= 50):")
    print(wt_stats[wt_stats["count"] >= 50].sort_values("median", ascending=False).head(10).to_string())

    # 5. Zero-day completion inspection
    comp["work_id"] = comp["Work"].astype(str).str.replace("\t", " ", regex=False).str.extract(r"(WS/\s*MP\d+/\d{4}-\d{4}/\d+)", expand=False).str.replace(r"\s+", "", regex=True)
    comp["comp_date"] = pd.to_datetime(comp["Completion Date"], format="%d-%b-%Y", errors="coerce")
    m = rec[rec["work_id"].notna()].merge(comp[["work_id", "comp_date"]], on="work_id", how="inner")
    m["san_to_comp"] = (m["comp_date"] - m["san_date"]).dt.days
    print("\nSan-to-comp days <= 7 count:", (m["san_to_comp"] <= 7).sum(), "| == 0:", (m["san_to_comp"] == 0).sum())
    print("0-day completion work types:\n", m[m["san_to_comp"] == 0]["clean_type"].value_counts().head(10))


if __name__ == "__main__":
    main()
