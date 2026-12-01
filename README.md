# MPLADS AI Anomaly Detection & Predictive Analytics

An end-to-end Machine Learning and Interactive Audit Intelligence platform for the **Members of Parliament Local Area Development Scheme (MPLADS — Lok Sabha)** dataset, built to address the analytical gaps identified in the project proposal and aligned with **MPLADS Guidelines 2023** and **CAG Performance Audit (Report No. 31 of 2010)**.

---

## 1. Key Dataset Insights & Handling

The raw Lok Sabha tables in `data/MPLADS_dataset/lok sabha/` span **08-Jul-2024 to 08-Nov-2026**:
- `Works Recommended.csv`: **116,683** works (**87,474** with `Sanction Date` and `WS/...` Work IDs + **29,209** unsanctioned recommendations).
- `Works Sanctioned.csv`: Capped at **21,000** rows by the portal export button, while `Works Recommended.csv` retains all **87,474** sanctioned works and **100%** of matched `Sanction Amount == Recommended Amount` (`20,947 / 20,947` exact matches). Anchoring the pipeline on `Works Recommended.csv` recovers the full lifecycle.
- `Works Completed.csv`: **38,487** completed works.
- `Expenditure on Completed and On-going Works as on Date.csv`: **95,158** vendor payment rows across **63,572** unique works and **26,571** unique vendors.
- `Allocated Limit for Honble MPs.csv` (**543** MPs) and `Amount consented for Calamity.csv` (**12** records): MP names and constituencies normalize to **100%** match (`538 / 538`).

### Notable Audit & Irregularity Signals Uncovered
- **929** works completed on the **exact day of sanction** (`san_to_comp_days == 0`), including roads and community centers.
- **1,318** completed works received vendor disbursements **> 30 days after official completion** (`254` works > 180 days after).
- **9,250** completed works lack a completion photograph; **63** completed works show ₹0 tracked expenditure.
- **24** MP-Financial-Year combinations exceeded the **₹50 Lakh/FY Trust & Society ceiling**.
- **81** MPs (with ≥ ₹50 Lakh disbursed) directed **≥ 50%** of their total MPLADS expenditure to a single vendor.
- Sharp **threshold-avoidance clustering** just below round thresholds (e.g., 868 works in `[19.6k, 20k)` vs 6 in `(20k, 20.4k]`; 3,077 works in `[4.9L, 5L)` vs 195 in `(5L, 5.1L]`).

---

## 2. Machine Learning Architecture

### A. Unsupervised Anomaly Detection (`src/train_unsupervised.py`)
Trained on **87,474** sanctioned works using **22 continuous behavioral features** (cost peer z-scores, lifecycle timing gaps, disbursement ratios, payment tranches, intra-MP TF-IDF similarity, batching, and Vendor-MP-IDA HHI concentration), with **explicit CAG / Guidelines 2023 rule flags held out** for unbiased validation:
- **Models:** Weighted Percentile Ensemble of **Isolation Forest (55%)**, **Gaussian Mixture Model NLL (30%)**, and **PCA Reconstruction Error (15%)**.
- **Validation vs. Held-Out Multi-Rule CAG Violations (`base rate = 6.17%`):**
  - **Ensemble ROC-AUC:** `0.7826` (Isolation Forest: `0.7746`, GMM: `0.7334`, PCA: `0.6301`)
  - **Top-5% Lift:** `4.00x` (`24.7%` multi-rule precision vs `6.17%` baseline)
  - **Top-10% Lift:** `3.39x`
  - **ROC-AUC (Any CAG Rule):** `0.6815`

### B. Duplicate & Split-Work Detection + Network Analytics (`src/data_pipeline.py`)
- Intra-MP **TF-IDF (1–2 gram) cosine similarity** flags near-duplicate work descriptions and threshold-crossing split pairs (`5,000` top pairs exported).
- Bipartite **NetworkX** Vendor–MP and Vendor–IDA graphs compute Herfindahl-Hirschman Index (HHI) and captive-vendor dependence.

### C. Supervised Early-Warning & Timeline Prediction (`src/train_supervised.py`)
Both tasks use **strictly sanction-time features** (zero post-sanction leakage), leak-free out-of-fold `TargetEncoder`, and TF-IDF + `TruncatedSVD` text features:
1. **Task A — 1-Year Non-Completion / Delay Classifier (`N = 41,815` works sanctioned ≤ `2025-11-08`, delayed rate = `43.6%`):**
   - `HistGradientBoostingClassifier`: **5-Fold ROC-AUC = `0.9344`**, PR-AUC = `0.9195`, Accuracy = `85.63%` | Temporal Holdout ROC-AUC = `0.7714`, Accuracy = `70.68%`
   - `RandomForestClassifier`: 5-Fold ROC-AUC = `0.9292`, Accuracy = `84.76%` | Temporal Holdout ROC-AUC = `0.7798`
   - `LogisticRegression`: 5-Fold ROC-AUC = `0.8718`, Accuracy = `78.70%` | Temporal Holdout ROC-AUC = `0.7604`
2. **Task B — Sanction-to-Completion Duration Regressor (`N = 38,339` completed works, median = `163.0` days):**
   - `RandomForestRegressor`: **5-Fold MAE = `51.6` days**, **MedAE = `24.7` days**, RMSE = `86.5` days, $R^2$ = `0.6308`, **Within ±90 days = `81.2%`**
   - `HistGradientBoostingRegressor`: MAE = `56.1` days, MedAE = `30.5` days, $R^2$ = `0.6077` (+ 10th/90th Quantile Prediction Intervals)
   - `Ridge`: MAE = `72.5` days, MedAE = `49.7` days, $R^2$ = `0.4548`

---

## 3. Running the Project

```bash
# 1. Install dependencies (if needed)
pip install -r requirements.txt

# 2. Run the full data pipeline & train all unsupervised + supervised models
python -m src.run_all

# 3. Launch the interactive Streamlit Dashboard
streamlit run app.py
```

### Streamlit Dashboard Modules (`app.py`)
1. **Executive Risk Command Center**: KPIs, Risk Tier breakdown, State-wise rankings, and MPLADS 2023 / CAG violation overview.
2. **Unsupervised Fraud & Anomaly Triage**: Filterable audit queue, CSV export, single-work forensic lifecycle inspector, and validation charts.
3. **Duplicate & Split-Work Detector**: Near-duplicate pairs, threshold-avoidance clustering charts, batch detector, and live description similarity checker.
4. **Vendor–MP–IDA Concentration Network**: HHI leaderboards, captive vendors, and interactive NetworkX payment flow graphs.
5. **Supervised Delay & Duration Predictor**: Live work risk & 80%-interval completion simulator + model benchmark tables.
6. **Role-Specific Decision Support**: Tailored views for **District Authorities (IDA)**, **Members of Parliament (MP)**, and **Ministry / CAG Auditors**.
