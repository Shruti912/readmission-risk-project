# 🏥 AI-Powered Healthcare Risk Prediction and Clinical Decision Support System

**🩺 Predicting 30-day hospital readmission in diabetic patients** | Independent Study, Fall 2026 | Shruti Patel

> ⚠️ Decision-support prototype built on public, de-identified data from 1999 to 2008. Scores rank patients for follow-up; they are not probabilities and must not be used for patient care.

## 🔗 Links

| Item | Link |
|---|---|
| 💻 Source code (GitHub) | https://github.com/shruti912/readmission-risk-project |
| 🚀 Live Streamlit application | https://shruti912-readmission-risk-project-appapp-w6qrqj.streamlit.app/ |
| 📊 Power BI dashboard (published in the Power BI service) | https://app.powerbi.com/groups/me/reports/0bf87933-aefe-48b9-aaa0-5c6ddc9dc791?ctid=57fc081d-a628-4efc-aa72-112e11cb072a&pbi_source=linkShare |
| 🗂️ Dataset (UCI Diabetes 130-US Hospitals) | https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008 |

A PDF export of the Power BI dashboard is also in `reports/`.

## 🎯 Research questions

**Primary.** Can machine learning models predict 30-day hospital readmission risk in diabetic patients using clinical, demographic and utilization history data, and which factors are the strongest drivers of that risk?

**Secondary.** (1) Does a diabetes medication change during the stay relate to readmission? (2) Do utilization history variables predict readmission better than clinical severity variables?

## 🛠️ What the project does

1. 🧹 **Cleaning (Python and SQL).** Merges the ID-mapping file, handles missing values, removes encounters ending in death or hospice, keeps each patient's first encounter (101,766 encounters reduced to 69,990 patients) so no patient is in both training and test data.
2. ⚙️ **Feature engineering.** Visit totals, medication counts, diagnosis groups, 3-digit ICD-9 codes, comorbidity flags, per-day care-intensity ratios and a grouped discharge destination.
3. 🔍 **Exploratory analysis.** Readmission by age, admission type, discharge destination and prior visits.
4. 🤖 **Models.** Logistic Regression, Random Forest and XGBoost, class-weighted, with stratified 5-fold cross-validation, a held-out test set, bootstrap confidence intervals and a rank-average ensemble. Metrics: AUC-ROC, PR-AUC, and precision and recall by risk band.
5. 💡 **Explainability.** SHAP values from XGBoost, summed per original feature and grouped into feature families.
6. 📝 **Plain-language summaries.** One short narrative per test patient, generated from a fixed template filled with the patient's own SHAP values. This is template-based, not a language model, by design: it can only state what the model used. A language-model rewrite is future work.
7. 📊 **Dashboards.** A three-page Power BI dashboard and a four-page Streamlit application (Overview, Risk drivers, Patient lookup, About and limitations).
8. 🗄️ **System integration.** A SQLite database (`data/readmission.db`) holds raw encounters, features, decoding tables and model outputs.
9. 🌐 **Deployment.** The Streamlit application is hosted on Streamlit Community Cloud.

## 📈 Main findings

- 📉 All three model families reach a test AUC of about 0.65 to 0.665. Tuning, new features and ensembling did not change this, which points to a ceiling set by the information in the data.
- 🎯 The ranking is still useful: the top 10% of test patients had a readmission rate of 22.9%, against 6.3% for the bottom 70%, and contained 25.5% of all readmissions.
- 🏆 Discharge destination is the strongest driver, followed by diagnoses, earlier inpatient stays, age and length of stay.
- ⚖️ The model adds only a modest improvement over simple rules at the same number of flagged patients.
- 👥 Ranking quality is broadly similar across age, gender and race groups, but older patients are flagged much more often.
- 💊 Medication change during the stay is only weakly associated with readmission, and this is not causal.

## 📁 Repository layout

```
app/              Streamlit application (app.py, requirements.txt, app/data/ result files)
data/
  raw/            Original UCI files (download from the link above)
  processed/      Cleaned and feature-engineered data
  powerbi/        Tables exported for the Power BI dashboard
  patient_summaries.csv
  readmission.db  SQLite database
models/           Saved XGBoost pipeline and risk-band thresholds
notebooks/        01_data_audit.ipynb, 02_modeling_and_explainability.ipynb
reports/          Power BI file and PDF export, written reports
src/              Helper code
```

## ▶️ How to run

```bash
git clone https://github.com/shruti912/readmission-risk-project.git
cd readmission-risk-project
python -m venv venv
# Windows: venv\Scripts\activate      macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

# 1. Download the UCI dataset into data/raw/
# 2. Run notebooks/01_data_audit.ipynb, then notebooks/02_modeling_and_explainability.ipynb
# 3. Launch the application locally
streamlit run app/app.py
```

The Streamlit application reads the small result files in `app/data/`, so it runs without the raw data.

## ⚠️ Limitations

- The data are from 1999 to 2008 and from a single dataset, with no external validation; clinical practice has changed since.
- The model uses discharge destination and diagnoses, which are known only at discharge, so it cannot be used at admission.
- Scores rank patients; they are not probabilities. Precision in the High band is about 23%, and the Low band still holds about half of all readmissions.
- SHAP and the medication analysis show associations, not causes.
- Race and gender are model inputs but are excluded from the patient summaries; a real system would need a formal fairness evaluation.
- Summaries are template-based, and the application has not been validated on current patients.

## 📚 Data source and citation

Strack, B., et al. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. *BioMed Research International*. Data: UCI Machine Learning Repository, Diabetes 130-US Hospitals for Years 1999-2008.

MIMIC-IV was considered and not used because its credentialing process (CITI training and a data use agreement) could take weeks within a one-semester timeline.
