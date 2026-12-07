"""Hospital readmission risk: decision-support prototype (Streamlit).

The app only reads small saved CSV files from the data folder next to this file.
It does not retrain or re-run the model, so it starts quickly and behaves the same everywhere.
"""
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Readmission Risk Decision Support", layout="wide")

DATA = Path(__file__).parent / "data"
NAVY, BLUE, TEAL, RED, AMBER, GREEN, GRAY = (
    "#0B2545", "#0F6CBD", "#12B5A6", "#E5484D", "#F5A524", "#2FB380", "#64748B")
BANDS = ["Low", "Medium", "High"]
BAND_COLOR = {"Low": GREEN, "Medium": AMBER, "High": RED}

st.markdown(
    f"""
<style>
.hero {{background:{NAVY}; padding:18px 24px; border-radius:10px; margin-bottom:18px;}}
.hero h1 {{color:white; font-size:26px; margin:0; padding:0;}}
.hero p {{color:#9CC9F5; margin:4px 0 0 0; font-size:14px;}}
.badge {{display:inline-block; padding:6px 18px; border-radius:20px; color:white;
         font-weight:600; font-size:20px;}}
</style>
<div class="hero"><h1>Hospital Readmission Risk Intelligence</h1>
<p>Decision-support prototype | UCI Diabetes 130-US Hospitals (1999-2008) | Not a clinical tool</p></div>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name)


def plural(text: str) -> str:
    """Turn '7 hospital visit(s)' into '7 hospital visits' and '1 inpatient stay(s)' into '1 inpatient stay'."""
    def fix(m):
        n = int(m.group(1))
        return f"{n} {m.group(2)}" + ("" if n == 1 else "s")
    return re.sub(r"(\d+) ((?:[\w\-]+ )*?[\w\-]+)\(s\)", fix, text)


EXTRA_ICD = {   # names for diagnosis codes that the saved summaries show only as numbers
    "820": "hip fracture", "997": "surgical complication", "998": "complication of a procedure",
    "681": "finger or toe infection (cellulitis)", "345": "epilepsy", "332": "Parkinson disease",
    "290": "dementia", "785": "heart or circulation symptoms", "787": "digestive symptoms",
    "788": "urinary symptoms", "790": "abnormal blood test findings", "719": "joint disorder",
    "733": "bone disorder", "278": "overweight or obesity", "402": "hypertensive heart disease",
    "162": "lung cancer", "197": "cancer that has spread to the lungs or digestive organs",
    "578": "gastrointestinal bleeding", "784": "head or neck symptoms", "8": "intestinal infection",
    "41": "bacterial infection (site not specified)", "38": "septicemia (blood infection)",
}


def chapter(code: str) -> str:
    """Broad ICD-9 chapter, used when a diagnosis code has no specific name in the list above."""
    if code.startswith("V"):
        return "health-service or status code"
    if code.startswith("E"):
        return "external cause of injury"
    n = int(code)
    for top, name in [(139, "infectious disease"), (239, "cancer or other neoplasm"),
                      (279, "endocrine or metabolic disorder"), (289, "blood disorder"),
                      (319, "mental health condition"), (389, "nervous system or sense-organ condition"),
                      (459, "heart or circulatory disease"), (519, "respiratory disease"),
                      (579, "digestive disease"), (629, "kidney, urinary or genital condition"),
                      (679, "pregnancy-related condition"), (709, "skin condition"),
                      (739, "muscle or bone condition"), (759, "congenital condition"),
                      (779, "newborn-period condition"), (799, "symptom or ill-defined condition"),
                      (999, "injury or poisoning")]:
        if n <= top:
            return name
    return "other condition"


def tidy(text: str) -> str:
    """Make the saved summaries easier to read: plurals, diagnosis names, extreme percentiles, '23.0' -> '23'."""
    text = plural(text)
    text = re.sub(
        r"(primary|secondary|additional) diagnosis \(ICD-9 code ([VE]?\d+)\)",
        lambda m: f"{m.group(1)} diagnosis: {EXTRA_ICD.get(m.group(2)) or chapter(m.group(2))} (ICD-9 {m.group(2)})",
        text)
    text = re.sub(
        r"higher risk than about (\d+)% of patients",
        lambda m: ("higher risk than nearly all patients" if int(m.group(1)) >= 99
                   else "higher risk than almost no patients" if int(m.group(1)) == 0
                   else m.group(0)), text)
    text = re.sub(r"about (\d+)\.0\b", lambda m: m.group(0) if m.group(1) == "1" else f"about {m.group(1)}", text)
    return text


SHORT = {
    "Admission and discharge context": "Admission and discharge",
    "Diabetes management and medications": "Diabetes and medications",
    "All except utilization history": "All except utilization",
    "Primary diagnosis (ICD-9, 3-digit)": "Primary diagnosis (ICD-9)",
    "Secondary diagnosis (ICD-9, 3-digit)": "Secondary diagnosis (ICD-9)",
    "Tertiary diagnosis (ICD-9, 3-digit)": "Tertiary diagnosis (ICD-9)",
    "Prior inpatient stays x length of stay": "Inpatient stays x stay length",
}


def hbar(df, y, x, title, color=BLUE, fmt=".1f", domain=None):
    """Horizontal bar chart, longest bar first, value labels at the end of each bar."""
    df = df.copy()
    df[y] = df[y].replace(SHORT)
    scale = alt.Scale(domain=domain) if domain else alt.Undefined
    base = alt.Chart(df).encode(
        y=alt.Y(f"{y}:N", sort="-x", title=None,
                axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        x=alt.X(f"{x}:Q", title=None, scale=scale),
    )
    bars = base.mark_bar(color=color, clip=True)   # clip: with a zoomed axis the bars must not spill over the labels
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text(f"{x}:Q", format=fmt))
    return (bars + labels).properties(title=title, height=30 * len(df) + 50)


page = st.sidebar.radio(
    "Page", ["Overview", "Risk drivers", "Patient lookup", "About and limitations"])
st.sidebar.caption(
    "Prototype built on public, de-identified data from 1999 to 2008. "
    "Scores rank patients for follow-up; they are not predictions for an individual.")

# ---------------------------------------------------------------- Overview
if page == "Overview":
    bands = load("risk_bands.csv").set_index("risk_band").loc[BANDS].reset_index()
    perf = load("model_performance.csv")
    overall = bands["readmitted"].sum() / bands["patients"].sum() * 100
    high = bands[bands["risk_band"] == "High"].iloc[0]
    best = perf.loc[perf["test_auc"].idxmax()]

    c = st.columns(4)
    c[0].metric("Held-out test patients", f"{int(bands['patients'].sum()):,}")
    c[1].metric("Best test AUC", f"{best['test_auc']:.3f}")
    c[2].metric("Readmission rate, High band", f"{high['rate_pct']:.1f}%",
                f"{high['rate_pct'] / overall:.2f}x the overall {overall:.1f}%", delta_color="off")
    c[3].metric("Readmissions in High band", f"{high['share_of_readmissions_pct']:.1f}%")

    left, right = st.columns(2)
    with left:
        bars = alt.Chart(bands).mark_bar().encode(
            x=alt.X("risk_band:N", sort=BANDS, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rate_pct:Q", title="Actual readmission rate (%)"),
            color=alt.Color("risk_band:N", legend=None,
                            scale=alt.Scale(domain=BANDS, range=[GREEN, AMBER, RED])))
        labels = bars.mark_text(dy=-8).encode(
            text=alt.Text("rate_pct:Q", format=".1f"), color=alt.value(NAVY))
        st.altair_chart((bars + labels).properties(
            title="Actual readmission rate by risk band", height=320), width="stretch")
    with right:
        dec = load("risk_deciles.csv")
        bars = alt.Chart(dec).mark_bar(color=BLUE).encode(
            x=alt.X("decile:O", title=f"Risk decile (1 = lowest risk; dashed line = overall {overall:.1f}%)",
                axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rate_pct:Q", title="Actual readmission rate (%)"))
        rule = alt.Chart(pd.DataFrame({"y": [overall]})).mark_rule(
            color=GRAY, strokeDash=[5, 5]).encode(y="y:Q")
        st.altair_chart((bars + rule).properties(
            title="Actual readmission rate by risk decile",
            height=320), width="stretch")

    st.subheader("Model comparison on the held-out test set")
    nf = st.column_config.NumberColumn(format="%.3f")
    st.dataframe(perf.rename(columns={
        "model": "Model", "feature_set": "Feature set", "test_auc": "Test AUC",
        "ci_low": "AUC 95% CI low", "ci_high": "AUC 95% CI high", "pr_auc": "PR-AUC"}),
        hide_index=True, width="stretch",
        column_config={"Test AUC": nf, "AUC 95% CI low": nf, "AUC 95% CI high": nf, "PR-AUC": nf})
    st.info(
        "How to read this: patients are ranked by predicted risk (bottom 70% = Low, next 20% = Medium, "
        "top 10% = High). Actual readmission rises from the Low to the High band, so the ranking carries "
        "information. The Low band still contains about half of all readmissions, so Low means lower "
        "priority, not safe. All models score within about 0.01 AUC of each other, with overlapping "
        "confidence intervals.")

# ------------------------------------------------------------ Risk drivers
elif page == "Risk drivers":
    left, right = st.columns(2)
    with left:
        st.altair_chart(hbar(load("shap_importance.csv"), "label", "mean_abs_shap",
                             "Top risk factors (mean |SHAP|)", fmt=".3f"), width="stretch")
    with right:
        st.altair_chart(hbar(load("shap_families.csv"), "family", "share_pct",
                             "Share of total importance by feature family (%)", color=TEAL),
                        width="stretch")
    left, right = st.columns(2)
    with left:
        st.altair_chart(hbar(load("discharge_rates.csv"), "destination", "rate_pct",
                             "Readmission rate by discharge destination (%)", color=RED, fmt=".2f"),
                        width="stretch")
    with right:
        st.altair_chart(hbar(load("feature_groups.csv"), "feature_group", "mean_auc",
                             "Predictive power by feature group (AUC)",
                             color=TEAL, fmt=".3f", domain=[0.5, 0.66]), width="stretch")
    st.caption("In the feature-group chart, an AUC of 0.50 means no better than chance.")
    st.info(
        "Discharge destination is the most influential factor, more than twice the next feature. "
        "Patients discharged to a rehabilitation facility are readmitted about 3.8 times as often as "
        "patients discharged home. SHAP shows what the model relies on, not what causes readmission.")

# ---------------------------------------------------------- Patient lookup
elif page == "Patient lookup":
    summ = load("patient_summaries.csv")
    for col in ["factors_up", "factors_down", "summary"]:
        summ[col] = summ[col].fillna("").map(tidy)
    bands = load("risk_bands.csv").set_index("risk_band")

    st.write("Choose a patient from the held-out test set to see their risk band and the main factors "
             "behind it. This is a prototype for ranking patients, not a clinical tool.")
    top = st.columns([2, 2, 2])
    band_pick = top[0].selectbox("Risk band", ["All", "High", "Medium", "Low"])
    pool = summ if band_pick == "All" else summ[summ["risk_band"] == band_pick]
    pool = pool.sort_values("risk_percentile", ascending=False)
    ids = pool["patient_nbr"].tolist()

    if "pid" not in st.session_state:
        st.session_state.pid = ids[0]
    top[1].markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    if top[1].button("Pick a random patient"):
        st.session_state.pid = int(pool.sample(1).iloc[0]["patient_nbr"])
    if st.session_state.pid not in ids:
        st.session_state.pid = ids[0]
    pid = top[2].selectbox("Patient ID", ids, index=ids.index(st.session_state.pid))
    st.session_state.pid = pid
    show_outcome = st.checkbox("Show the actual outcome (for evaluation only)")

    row = pool[pool["patient_nbr"] == pid].iloc[0]
    band = row["risk_band"]

    head = st.columns([1, 1, 2])
    head[0].markdown(
        f'<span class="badge" style="background:{BAND_COLOR[band]}">{band} risk</span>',
        unsafe_allow_html=True)
    head[1].metric("Risk percentile", f"{row['risk_percentile']:.1f}")
    head[2].caption(
        f"Among held-out test patients in the {band} band, "
        f"{bands.loc[band, 'rate_pct']:.1f}% were actually readmitted within 30 days "
        f"(overall rate about 9%).")

    cols = st.columns(2)
    with cols[0]:
        st.markdown("**Main factors raising the score**")
        ups = [f for f in row["factors_up"].split("; ") if f]
        st.markdown("\n".join(f"- {f}" for f in ups) if ups else "No single factor stands out.")
    with cols[1]:
        st.markdown("**Main factors lowering the score**")
        downs = [f for f in row["factors_down"].split("; ") if f]
        st.markdown("\n".join(f"- {f}" for f in downs) if downs else "No single factor stands out.")

    st.markdown("**Plain-language summary**")
    st.info(row["summary"])
    if show_outcome:
        st.write(f"Actual outcome in the data: **{row['actual_outcome']}**")
    st.caption("A risk band is a prompt to review the patient, not a prediction that they will be "
               "readmitted: even in the High band, most patients are not readmitted.")

# ------------------------------------------------------ About and limitations
else:
    st.markdown(
        """
### What this is
A decision-support prototype built for an Independent Study project. It ranks diabetic patients by their
risk of being readmitted to hospital within 30 days of discharge, shows which factors drive the ranking,
and explains each patient's ranking in plain language.

### Data and method
- **Data:** UCI Diabetes 130-US Hospitals, 1999 to 2008. After keeping one encounter per patient and
  removing patients who died or entered hospice, 69,990 patients remain, and 8.98% were readmitted.
- **Models:** Logistic Regression, Random Forest and XGBoost, compared with cross-validation and a
  held-out test set of 13,998 patients. The three models perform alike (AUC about 0.65 to 0.665).
- **Explanations:** SHAP values show how much each factor pushed a patient's score up or down.
- **Risk bands:** the test patients are ranked by score. The bottom 70% are Low, the next 20% Medium and
  the top 10% High.

### Limitations
- **Old data.** Practice has changed since 1999 to 2008, so the patterns may not hold today.
- **Used at discharge.** The model uses discharge destination and all diagnoses, which are known only at
  discharge. It cannot be used at admission.
- **Ranking, not probability.** The scores come from a class-weighted model. They rank patients and do not
  give a percentage chance of readmission.
- **Modest accuracy.** Most High-band patients are not readmitted, and the Low band still holds about half
  of all readmissions.
- **Association, not cause.** SHAP and the dashboard show what the model relies on, not what causes
  readmission.
- **Race and gender** are not presented as reasons for any patient's risk. Payer code is an
  administrative variable and likely stands in for care setting.
- **Not a clinical tool.** It has not been validated on current patients and must not be used for
  patient care.
        """)