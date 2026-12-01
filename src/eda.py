import os
import re
import numpy as np
import pandas as pd

DATA_DIR = os.path.join("data", "MPLADS_dataset", "lok sabha")


def load_csv(filename: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, filename)
    df = pd.read_csv(path, low_memory=False)
    df = df[df["Sr. No."].astype(str).str.strip() != "Grand Total"].copy()
    return df


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def extract_work_id(s: pd.Series) -> pd.Series:
    cleaned = s.astype(str).str.replace("\t", " ", regex=False).str.strip()
    extracted = cleaned.str.extract(r"(WS/\s*MP\d+/\d{4}-\d{4}/\d+)", expand=False)
    return extracted.str.replace(r"\s+", "", regex=True)


def extract_work_type(s: pd.Series) -> pd.Series:
    cleaned = s.astype(str).str.replace("\t", " ", regex=False).str.strip()
    return cleaned.str.replace(r"^WS/\s*MP\d+/\d{4}-\d{4}/\d+-", "", regex=True).str.strip()


def main():
    alloc = load_csv("Allocated Limit for Honble MPs.csv")
    cal = load_csv("Amount consented for Calamity.csv")
    rec = load_csv("Works Recommended.csv")
    san = load_csv("Works Sanctioned.csv")
    comp = load_csv("Works Completed.csv")
    exp = load_csv("Expenditure on Completed and On-going Works as on Date.csv")

    print("=== 1. BASIC SHAPES ===")
    for name, df in [("alloc", alloc), ("cal", cal), ("rec", rec), ("san", san), ("comp", comp), ("exp", exp)]:
        print(f"{name:6s}: {len(df):7d} rows, {df.shape[1]} cols")

    rec["work_id"] = extract_work_id(rec["WORK"])
    rec["work_type"] = extract_work_type(rec["WORK"])
    rec["rec_amt"] = to_num(rec["RECOMMENDED AMOUNT   ( ₹ )"])
    rec["rec_date"] = pd.to_datetime(rec["Recommended date"], format="%d-%b-%Y", errors="coerce")
    rec["san_date_in_rec"] = pd.to_datetime(rec["Sanction Date"], format="%d-%b-%Y", errors="coerce")

    san["work_id"] = extract_work_id(san["Work"])
    san["work_type"] = extract_work_type(san["Work"])
    san["san_amt"] = to_num(san["Sanction Amount ( ₹ )"])
    san["rec_date"] = pd.to_datetime(san["Recommended date"], format="%d-%b-%Y", errors="coerce")
    san["san_date"] = pd.to_datetime(san["Sanction Date"], format="%d-%b-%Y", errors="coerce")

    comp["work_id"] = extract_work_id(comp["Work"])
    comp["work_type"] = extract_work_type(comp["Work"])
    comp["comp_amt"] = to_num(comp["Amount Disbursed ( ₹ )"])
    comp["comp_date"] = pd.to_datetime(comp["Completion Date"], format="%d-%b-%Y", errors="coerce")

    exp["work_id"] = exp["Work ID"].astype(str).str.replace(r"\s+", "", regex=True)
    exp["exp_amt"] = to_num(exp["Fund Disbursed Amount ( ₹ )"])
    exp["exp_date"] = pd.to_datetime(exp["Expenditure Date"], format="%d-%b-%Y", errors="coerce")

    alloc["alloc_amt"] = to_num(alloc["Allocated AMOUNT ( ₹ )"])
    cal["cal_amt"] = to_num(cal["Consent Amount ( ₹ )"])

    print("\n=== 2. DATE RANGES ===")
    print("rec_date:", rec["rec_date"].min(), "->", rec["rec_date"].max(), "| nulls:", rec["rec_date"].isna().sum())
    print("san_date (in rec):", rec["san_date_in_rec"].min(), "->", rec["san_date_in_rec"].max(), "| nulls:", rec["san_date_in_rec"].isna().sum())
    print("san_date (in san):", san["san_date"].min(), "->", san["san_date"].max(), "| nulls:", san["san_date"].isna().sum())
    print("comp_date:", comp["comp_date"].min(), "->", comp["comp_date"].max(), "| nulls:", comp["comp_date"].isna().sum())
    print("exp_date:", exp["exp_date"].min(), "->", exp["exp_date"].max(), "| nulls:", exp["exp_date"].isna().sum())

    print("\n=== 3. HOW WORKS SANCTIONED (21K) WAS SLICED ===")
    san_num = pd.to_numeric(san["work_id"].str.split("/").str[-1], errors="coerce")
    rec_num = pd.to_numeric(rec["work_id"].dropna().str.split("/").str[-1], errors="coerce")
    print("  san suffix:", san_num.min(), san_num.median(), san_num.max())
    print("  rec suffix:", rec_num.min(), rec_num.median(), rec_num.max())
    print("san States count:", san["State"].nunique(), "| rec States count:", rec["State"].nunique())
    print("san MPs count:", san["Hon'ble Members of Parliament"].nunique(), "| rec MPs count:", rec["Hon'ble Members of Parliament"].nunique())

    print("\n=== 4. CATEGORICAL DISTRIBUTIONS ===")
    print("rec Work category:\n", rec["Work category"].value_counts(dropna=False))
    print("\nsan Work Status:\n", san["Work Status"].value_counts(dropna=False))
    print("\nexp Payment Status:\n", exp["Payment Status"].value_counts(dropna=False))
    print("\ncomp Image non-null:", comp["Image"].notna().sum(), "/", len(comp))
    print("\nTop 10 work_types in rec:\n", rec["work_type"].value_counts().head(10))

    print("\n=== 5. AMOUNTS SUMMARY ===")
    for label, ser in [
        ("rec_amt", rec["rec_amt"]),
        ("san_amt", san["san_amt"]),
        ("comp_amt", comp["comp_amt"]),
        ("exp_amt (per payment)", exp["exp_amt"]),
        ("alloc_amt", alloc["alloc_amt"]),
    ]:
        q = ser.quantile([0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).to_dict()
        print(f"{label}: n={ser.notna().sum()}, <=0={(ser <= 0).sum()}, nulls={ser.isna().sum()}")
        print("  quantiles:", {round(k, 2): round(v, 2) for k, v in q.items()})

    print("\n=== 6. CROSS-TABLE CONSISTENCY & ANOMALY SIGNALS ===")
    exp_is_success = exp["Payment Status"] == "Payment Success"
    exp["_succ_amt"] = np.where(exp_is_success, exp["exp_amt"], 0.0)
    exp["_not_succ"] = np.where(~exp_is_success, 1, 0)
    exp_agg = exp.groupby("work_id").agg(
        n_payments=("exp_amt", "count"),
        n_vendors=("Vendor Name", "nunique"),
        exp_total=("exp_amt", "sum"),
        exp_success_total=("_succ_amt", "sum"),
        n_failed_or_progress=("_not_succ", "sum"),
        first_exp_date=("exp_date", "min"),
        last_exp_date=("exp_date", "max"),
    ).reset_index()

    rec_sanctioned = rec[rec["work_id"].notna()].copy()
    m = rec_sanctioned.merge(
        san[["work_id", "san_amt", "san_date", "Work Status"]],
        on="work_id",
        how="left",
        suffixes=("", "_san_tbl"),
    ).merge(
        comp[["work_id", "comp_amt", "comp_date", "Image"]],
        on="work_id",
        how="left",
    ).merge(
        exp_agg,
        on="work_id",
        how="left",
    )

    m["rec_to_san_days"] = (m["san_date_in_rec"] - m["rec_date"]).dt.days
    m["san_to_comp_days"] = (m["comp_date"] - m["san_date_in_rec"]).dt.days
    m["san_to_first_exp_days"] = (m["first_exp_date"] - m["san_date_in_rec"]).dt.days
    m["comp_to_last_exp_days"] = (m["last_exp_date"] - m["comp_date"]).dt.days

    print("Merged sanctioned works:", len(m))
    print("  With san_tbl match:", m["san_amt"].notna().sum())
    print("  With comp match:", m["comp_date"].notna().sum())
    print("  With exp match:", m["exp_total"].notna().sum())

    print("\nTime gap anomalies:")
    print("  rec_to_san_days < 0:", (m["rec_to_san_days"] < 0).sum())
    print("  san_to_comp_days < 0:", (m["san_to_comp_days"] < 0).sum())
    print("  san_to_comp_days == 0:", (m["san_to_comp_days"] == 0).sum())
    print("  san_to_first_exp_days < 0 (paid before sanction):", (m["san_to_first_exp_days"] < 0).sum())
    print("  comp_to_last_exp_days > 30 (paid >30d after completion):", (m["comp_to_last_exp_days"] > 30).sum())
    print("  comp_to_last_exp_days > 180:", (m["comp_to_last_exp_days"] > 180).sum())

    print("\nTime gap quantiles (non-null):")
    for col in ["rec_to_san_days", "san_to_comp_days", "san_to_first_exp_days", "comp_to_last_exp_days"]:
        s = m[col].dropna()
        print(f"  {col}: n={len(s)}, min={s.min()}, p25={s.quantile(0.25):.1f}, med={s.median():.1f}, p75={s.quantile(0.75):.1f}, p95={s.quantile(0.95):.1f}, max={s.max()}")

    print("\nAmount discrepancies:")
    both_rs = m[m["san_amt"].notna() & m["rec_amt"].notna()]
    print("  san_amt > rec_amt*1.01:", (both_rs["san_amt"] > both_rs["rec_amt"] * 1.01).sum(), "/", len(both_rs))
    print("  san_amt < rec_amt*0.99:", (both_rs["san_amt"] < both_rs["rec_amt"] * 0.99).sum(), "/", len(both_rs))

    both_re = m[m["exp_total"].notna() & m["rec_amt"].notna()]
    print("  exp_total > rec_amt*1.01:", (both_re["exp_total"] > both_re["rec_amt"] * 1.01).sum(), "/", len(both_re))
    print("  exp_total > rec_amt*1.10:", (both_re["exp_total"] > both_re["rec_amt"] * 1.10).sum(), "/", len(both_re))

    both_se = m[m["exp_total"].notna() & m["san_amt"].notna()]
    print("  exp_total > san_amt*1.01:", (both_se["exp_total"] > both_se["san_amt"] * 1.01).sum(), "/", len(both_se))

    both_ce = m[m["exp_total"].notna() & m["comp_amt"].notna()]
    print("  abs(exp_total - comp_amt) > 100:", ((both_ce["exp_total"] - both_ce["comp_amt"]).abs() > 100).sum(), "/", len(both_ce))
    print("  comp_amt > rec_amt*1.05:", (m["comp_amt"].notna() & (m["comp_amt"] > m["rec_amt"] * 1.05)).sum())
    print("  comp with NO expenditure record:", (m["comp_date"].notna() & m["exp_total"].isna()).sum())
    print("  comp with NO image:", (m["comp_date"].notna() & m["Image"].isna()).sum())

    print("\n=== 7. UNSANCTIONED RECOMMENDATIONS ===")
    unsan = rec[rec["work_id"].isna()].copy()
    print("Unsanctioned count:", len(unsan))
    print("  rec_date min/max:", unsan["rec_date"].min(), "->", unsan["rec_date"].max())
    print("  rec_amt median/max:", unsan["rec_amt"].median(), unsan["rec_amt"].max())

    print("\n=== 8. VENDOR & IDA CONCENTRATION ===")
    print("Unique vendors:", exp["Vendor Name"].nunique())
    print("Unique IDAs (in rec):", rec["IDA"].nunique())
    print("Top 10 vendors by payment count:\n", exp["Vendor Name"].value_counts().head(10))
    print("Top 10 vendors by total disbursed:\n", exp.groupby("Vendor Name")["exp_amt"].sum().sort_values(ascending=False).head(10))

    print("\n=== 9. MP NAME CONSISTENCY ACROSS TABLES ===")
    mp_alloc = set(alloc["Hon'ble Members of Parliaments"].str.strip().str.upper())
    mp_rec = set(rec["Hon'ble Members of Parliaments"].str.strip().str.upper())
    mp_exp = set(exp["Hon'ble Members of Parliament"].str.strip().str.upper())
    print("MPs uppercase: alloc=", len(mp_alloc), "rec=", len(mp_rec), "exp=", len(mp_exp))
    print("rec MPs in alloc:", len(mp_rec & mp_alloc), "missing from alloc:", len(mp_rec - mp_alloc))
    print("Sample missing MPs from alloc:", list(mp_rec - mp_alloc)[:10])


if __name__ == "__main__":
    main()
