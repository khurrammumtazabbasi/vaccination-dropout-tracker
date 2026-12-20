"""
Local Flask Web Application for the Vaccination Drop-out Tracker.

Runs 100% locally with zero external APIs:
- Loads the locally trained Scikit-Learn model (models/dropout_model.joblib)
- Loads the cleaned Punjab MICS6 survey CSV (data/processed/punjab_child_vaccination.csv)
- Computes fair outreach area rankings via Wilson Score Lower Bound
- Serves an interactive HTML/CSS/JS dashboard (compatible with local run & Vercel)
"""

import json
import sys
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, redirect, render_template, request, url_for

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from area_ranking import rank_outreach_areas  # noqa: E402

app = Flask(
    __name__,
    template_folder=str(Path(__file__).resolve().parent / "templates"),
    static_folder=str(Path(__file__).resolve().parent / "static"),
)

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "punjab_child_vaccination.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "dropout_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics_summary.json"

# Load local data and locally trained model once at startup
SURVEY_DF = pd.read_csv(DATA_PATH)
MODEL = joblib.load(MODEL_PATH)
with open(METRICS_PATH, "r", encoding="utf-8") as f:
    METRICS_SUMMARY = json.load(f)

AREA_RANKINGS = rank_outreach_areas(SURVEY_DF, area_col="district", target_col="dropout")

# Dropdown options extracted directly from the real survey dataset
OPTIONS = {
    "districts": sorted(SURVEY_DF["district"].dropna().unique().tolist()),
    "divisions": sorted(SURVEY_DF["division"].dropna().unique().tolist()),
    "residences": sorted(SURVEY_DF["residence"].dropna().unique().tolist()),
    "genders": sorted(SURVEY_DF["child_gender"].dropna().unique().tolist()),
    "educations": sorted(SURVEY_DF["mother_education"].dropna().unique().tolist()),
    "wealths": sorted(SURVEY_DF["wealth_quintile"].dropna().unique().tolist()),
    "cards": sorted(SURVEY_DF["has_vaccination_card"].dropna().unique().tolist()),
}

# Build district -> division mapping so the form stays consistent
DISTRICT_TO_DIVISION = (
    SURVEY_DF.dropna(subset=["district", "division"])
    .drop_duplicates(subset=["district"])
    .set_index("district")["division"]
    .to_dict()
)


def build_dashboard_context(prediction_result=None, form_values=None, active_tab="overview"):
    """Prepare summary statistics, rankings, and model metrics for the HTML view."""
    total_children = int(len(SURVEY_DF))
    total_dropouts = int(SURVEY_DF["dropout"].sum())
    completed_count = total_children - total_dropouts
    overall_rate = round((total_dropouts / total_children) * 100, 2) if total_children else 0.0

    # Group breakdowns for Overview charts
    residence_stats = [
        {
            "label": str(k),
            "rate": round(float(v) * 100, 2),
        }
        for k, v in SURVEY_DF.groupby("residence")["dropout"].mean().items()
    ]
    education_stats = [
        {
            "label": str(k),
            "rate": round(float(v) * 100, 2),
        }
        for k, v in SURVEY_DF.groupby("mother_education")["dropout"].mean().sort_values(ascending=False).items()
    ]

    return {
        "total_children": total_children,
        "total_dropouts": total_dropouts,
        "completed_count": completed_count,
        "overall_rate": overall_rate,
        "total_districts": int(AREA_RANKINGS["district"].nunique()),
        "residence_stats": residence_stats,
        "education_stats": education_stats,
        "rankings": AREA_RANKINGS.to_dict(orient="records"),
        "metrics": METRICS_SUMMARY,
        "options": OPTIONS,
        "prediction": prediction_result,
        "form_values": form_values or {},
        "active_tab": active_tab,
    }


@app.route("/", methods=["GET"])
def index():
    """Render the interactive 4-tab dashboard."""
    ctx = build_dashboard_context(active_tab="overview")
    return render_template("index.html", **ctx)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Run local ML prediction from form inputs (redirect GET to dashboard)."""
    if request.method == "GET":
        return redirect(url_for("index"))
    district = request.form.get("district", OPTIONS["districts"][0])
    division = DISTRICT_TO_DIVISION.get(district, OPTIONS["divisions"][0])
    residence = request.form.get("residence", OPTIONS["residences"][0])
    child_gender = request.form.get("child_gender", OPTIONS["genders"][0])
    child_age_months = int(request.form.get("child_age_months", 15))
    mother_education = request.form.get("mother_education", OPTIONS["educations"][0])
    wealth_quintile = request.form.get("wealth_quintile", OPTIONS["wealths"][0])
    has_card = request.form.get("has_vaccination_card", OPTIONS["cards"][0])
    bcg_received = int(request.form.get("bcg_received", 1))

    input_df = pd.DataFrame([{
        "child_age_months": child_age_months,
        "bcg_received": bcg_received,
        "district": district,
        "division": division,
        "residence": residence,
        "child_gender": child_gender,
        "mother_education": mother_education,
        "wealth_quintile": wealth_quintile,
        "has_vaccination_card": has_card,
    }])

    prob = float(MODEL.predict_proba(input_df)[0][1])
    prob_pct = round(prob * 100, 1)

    if prob_pct >= 55:
        risk_level = "High Risk"
        badge_class = "risk-high"
        advice = "Schedule priority Lady Health Worker (LHW) home follow-up and SMS reminder before Penta-3 / Measles-1 due date."
    elif prob_pct >= 35:
        risk_level = "Medium Risk"
        badge_class = "risk-medium"
        advice = "Send automated vaccination reminder and verify child's EPI card at nearest BHU outreach camp."
    else:
        risk_level = "Low Risk"
        badge_class = "risk-low"
        advice = "Child is likely to complete remaining doses; keep standard routine EPI schedule reminder active."

    prediction_result = {
        "probability_pct": prob_pct,
        "risk_level": risk_level,
        "badge_class": badge_class,
        "advice": advice,
        "district": district,
        "division": division,
    }
    ctx = build_dashboard_context(
        prediction_result=prediction_result,
        form_values=request.form.to_dict(),
        active_tab="predictor",
    )
    return render_template("index.html", **ctx)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
