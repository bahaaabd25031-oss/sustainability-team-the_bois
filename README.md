# 🌪️ Iraq Dust-Storm Early Warning — Track 1

**Data & AI Hackathon · University of Baghdad – College of AI · Ministry of Youth & Sports**
**Track 1: Forecasting dust waves & vegetation degradation in Iraq (Environment & climate sustainability, SDGs 13 & 15)**

🔗 **Live app:** `https://<your-app-name>.streamlit.app` ← *add your Streamlit link here*

> **ملخص بالعربية:** بنينا نموذج تعلّم آلة يتنبأ بحدوث موجة غبار (تصنيف ثنائي) في خمس محافظات عراقية اعتمادًا على الحرارة والرطوبة والرياح والضغط ومؤشر الغطاء النباتي (NDVI) وتركيز الغبار PM10. نظّفنا البيانات (توحيد 24 صيغة لأسماء المحافظات إلى 5، ومعالجة 20 قيمة غير منطقية، وحذف 12 سجلًا مكررًا)، ثم قارنّا خمسة نماذج بالتحقق المتقاطع. النموذج الفائز **هجين**: نموذج Gradient Boosting يُستخدم عند توفر قراءة PM10، ونموذج Random Forest للإنذار المبكر يُستخدم عند غيابها. حقق النموذج **F1 = 0.998** في التحقق المتقاطع و**دقة 100%** على بيانات التحقق، ويتنبأ بالعواصف حتى بدون قراءة الغبار بدقة F1 ≈ 0.90. يتضمن المشروع واجهة تفاعلية بـ Streamlit.

---

## 📊 Results at a glance

| | Value |
|---|---|
| **Final model** | Hybrid — Gradient-Boosting *detector* + Random-Forest *early-warning* model |
| **Cross-validated F1** (5-fold, stratified) | **0.998 ± 0.004** |
| **Cross-validated accuracy** | **0.998** |
| **Hold-out validation** (20 %, never used for selection) | Accuracy **1.00** · F1 **1.00** · ROC-AUC **1.00** |
| **Accuracy on hard rows (PM10 missing)** | **94 %** (vs 59 % for Random Forest / Gradient Boosting alone) |
| **Forecast without any PM10 reading** | F1 **0.90** · ROC-AUC **0.95** |
| **Submission** | `submission_track1.csv` — 100 rows · 65 storms / 35 calm |

### Model comparison

| Model | CV F1 | CV accuracy | Accuracy when PM10 missing | Val. accuracy | Val. F1 |
|---|---|---|---|---|---|
| **Hybrid (GB + RF early-warning)** 🥇 | **0.998** | **0.998** | **0.94** | 1.00 | 1.000 |
| Random Forest | 0.986 | 0.983 | 0.59 | 1.00 | 1.000 |
| Gradient Boosting | 0.986 | 0.983 | 0.59 | 1.00 | 1.000 |
| Logistic Regression | 0.986 | 0.983 | 0.94 | 1.00 | 1.000 |
| KNN (k = 7) | 0.932 | 0.913 | 0.82 | 0.92 | 0.938 |

The model is **chosen by cross-validated F1** on the training part only. Several strong models score 100 % on the 100-row validation split, which contains only five PM10-missing rows, so cross-validation is what separates them.

---

## 🧹 1. Data cleaning & EDA

| Issue found | Count (train) | Fix |
|---|---|---|
| Governorate written in **24 different ways** (`BAGHDAD`, `baghdad`, `Baghdad␣`, `Dhi_Qar`, `بغداد`, `الأنبار`, `ذي قار` …) | 70 rows | strip spaces, `_` → space, case-fold, map Arabic names → **5 canonical names** |
| **Impossible values**: temperature −45 / 145 / 210 °C, humidity −10 / 185 / 250 %, wind 480 / 620 km/h | 20 values | values outside physical limits → `NaN` (treated as missing, row kept) |
| **Missing values** (≈ 4 % per column) | 129 cells raw · 149 after outliers → NaN | median imputation + "was-missing" flags, **inside the model pipeline** |
| **Exact duplicate records** | 12 rows | removed (training file only — every test ID must get a prediction) |

Physical limits used: temperature −15…60 °C · humidity 0…100 % · wind 0…150 km/h · pressure 900…1100 hPa · NDVI 0…1 · PM10 0…10 000 µg/m³.

**Key EDA findings**
* **PM10 separates the classes almost perfectly.** The highest PM10 on a calm day is 290 µg/m³ and the lowest on a storm day is 325 µg/m³. The hard cases are the **22 records where PM10 is missing**.
* Storm days are **windier, drier, and have less vegetation (lower NDVI)**. Bare soil feeds dust, which ties directly to the "vegetation degradation" theme of this track.
* **Anbar** and **Dhi Qar** have the highest storm rates and **Nineveh** the lowest. Storms peak **April–October** (the *Shamal* season).

## ⚙️ 2. Feature engineering, scaling & encoding

* **Season:** the month becomes `Month_sin` and `Month_cos`, a cyclical encoding that keeps December next to January.
* **Numeric columns:** `SimpleImputer(median, add_indicator=True)` followed by **`StandardScaler`**.
* **Governorate:** **`OneHotEncoder`** (unknown names are ignored safely).
* `Record_ID` is never used as an input.

### Leakage prevention
1. Duplicates are removed **before** the split, so no record can appear in both train and validation.
2. Cleaning is rule-based and row-wise (nothing is learned from the data).
3. Imputation and scaling are fitted **inside a scikit-learn `Pipeline`**, only on the rows being trained in each CV fold and split.
4. The hold-out validation split is used **once**, for reporting. It is never used for model selection.

## 🤖 3. Modelling & evaluation

Protocol: stratified **80/20 train/validation split**, then **5-fold stratified cross-validation** on the 80 %. Metrics reported: **Accuracy, F1**, Precision, Recall and ROC-AUC. Candidates: Logistic Regression, KNN, Random Forest, Gradient Boosting, and our hybrid.

### Why a hybrid model?
```
                     ┌── PM10 available ──► Detector (Gradient Boosting, all features)
 new record ─► clean ┤
                     └── PM10 missing ────► Early-warning (Random Forest, NO PM10)
```
A single model learns to rely on PM10. When PM10 is missing, the median fill (≈ 490 µg/m³, a storm-level value) pushes that model toward "storm". The early-warning model **never saw PM10**, so it learned the weather and vegetation patterns instead. This raises accuracy on those rows from 59 % to 94 %.

The early-warning model is also a real **forecasting tool**. It estimates storm risk from weather and NDVI *before* dust is measured, with F1 ≈ 0.90. Its most important inputs (permutation importance) are wind speed, humidity, governorate and temperature. NDVI is clearly lower on storm days (median 0.17 vs 0.27), but it overlaps with governorate, so shuffling NDVI alone costs the model little.

## 📄 4. Submission

`submission_track1.csv` holds exactly two columns, **`Record_ID, Dust_Storm`**: 100 rows, in the same order as `iraq_dust_test.csv`. The notebook checks this format with assertions. Four test records with no PM10 reading were handled by the early-warning model.

---

## 🖥️ Interactive app (bonus)

`app.py` is a Streamlit dashboard with six tabs:

| Tab | What you can do |
|---|---|
| 🏠 **Overview** | headline metrics, a map of storm risk by governorate, the approach |
| 🔮 **Predict** | sliders for every indicator, one-click scenarios, a probability gauge, a comparison with typical calm and storm days, and **what-if curves** |
| 🧹 **Data Cleaning** | a Sankey diagram of name fixes, an outlier explorer, missing values, raw vs clean data |
| 📊 **Insights** | PM10 threshold, seasonality, NDVI vs wind, distribution explorer, correlation matrix |
| 🤖 **Model Lab** | leaderboard, hybrid architecture, confusion matrices, ROC curves, permutation importance |
| 📁 **Batch & Submission** | score the test file or any uploaded CSV and download `submission_track1.csv` |

Models are trained once when the app starts (about 15 s) and then cached. No pickled model files are needed, so there are no library-version conflicts on Streamlit Cloud.

---

## 🗂️ Repository structure

```
├── app.py                      # Streamlit dashboard (bonus front-end)
├── dust_pipeline.py            # ALL cleaning, feature & model logic (single source of truth)
├── dust_storm_track1.ipynb     # documented notebook with every step and its output
├── train.py                    # one-command reproduction → submission + metrics
├── submission_track1.csv       # final predictions (Record_ID, Dust_Storm)
├── data/
│   ├── iraq_dust_train.csv
│   └── iraq_dust_test.csv
├── outputs/
│   ├── leaderboard.csv         # metrics for every model
│   └── metrics.json            # summary of the final run
├── .streamlit/config.toml      # app theme
└── requirements.txt
```

## ▶️ How to run

```bash
pip install -r requirements.txt

python train.py                 # reproduce submission_track1.csv + metrics (~15 s)
jupyter notebook dust_storm_track1.ipynb   # step-by-step walkthrough
streamlit run app.py            # launch the dashboard locally
```

All random steps use `random_state = 42`, so results are reproducible.

### Deploying the app on Streamlit Community Cloud
1. Push this folder to a **public** GitHub repository.
2. Go to **share.streamlit.io**, then **New app**, then pick the repo, branch `main`, main file `app.py`.
3. Deploy, then paste the resulting `*.streamlit.app` link at the top of this README.
4. *(Optional)* edit `TEAM_NAME` and `GITHUB_URL` at the top of `app.py`.

## ⚠️ Limitations & next steps
* The dataset is small (500 clean rows, 22 without PM10), so the early-warning model would benefit from more examples.
* Real forecasting would add *lagged* features (previous days' wind, multi-day drought indices) and satellite aerosol (AOD) data.
* The 50 % decision threshold could be lowered to favour recall when missing a storm costs more than a false alarm (health alerts, airport closures).

---
*Built with Python, pandas, scikit-learn, Plotly and Streamlit.*
