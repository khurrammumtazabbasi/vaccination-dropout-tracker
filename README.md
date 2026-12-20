# Vaccination Drop-out Tracker (Punjab EPI — UNICEF MICS6)

A BS AI (3rd Semester) machine learning and local web application project that predicts which children (aged 12–23 months) are likely to miss later vaccine doses (**Penta-3** or **Measles-1** after receiving **Penta-1**) and ranks outreach districts fairly while avoiding small-sample bias.

---

## Project Guidelines Compliance
1. **Real-Time Public Health Problem:** Built on official **UNICEF MICS6 Pakistan (Punjab)** survey data (`ch.sav`, `7,142` children across `36` districts).
2. **No Pretrained Models:** **Logistic Regression**, **Decision Tree**, and **Random Forest** are trained completely from scratch using `scikit-learn`.
3. **App Development Included:** Interactive HTML/CSS/JS dashboard powered by a local **Flask** server (`app/app.py`).
4. **No External APIs:** Zero third-party or external APIs. The app loads only the local `.joblib` model and local `.csv` dataset.
5. **Version Control (AI Template Format):** Organized in standard Data Science / AI repository structure (`data/`, `notebooks/`, `src/`, `models/`, `app/`, `tests/`).

---

## Folder Structure
```text
vaccination-dropout-tracker/
├── .gitignore
├── README.md
├── VIVA_GUIDE.md
├── requirements.txt
├── vercel.json
├── data/
│   ├── raw/                  # Original MICS6 ch.sav
│   └── processed/            # Clean CSV (punjab_child_vaccination.csv)
├── notebooks/
│   └── 01_eda_and_experiments.ipynb
├── src/
│   ├── extract_data.py       # Convert ch.sav -> clean CSV
│   ├── preprocessing.py      # Split + ColumnTransformer pipeline
│   ├── train.py              # Train 3 models & save best .joblib
│   ├── evaluate.py           # Classification report & top risk factors
│   └── area_ranking.py       # Wilson Score Lower Bound area ranking
├── models/
│   ├── dropout_model.joblib
│   └── metrics_summary.json
├── app/
│   ├── app.py                # Local Flask server (also Vercel-ready)
│   ├── templates/index.html
│   └── static/
│       ├── css/style.css
│       └── js/main.js
└── tests/
    └── test_ranking.py       # Unit test for small-sample fairness
```

---

## Setup & Run in Anaconda (Recommended)

Open **Anaconda Prompt** and navigate to this project folder:

```bash
cd "Outreach Area Ranking/vaccination-dropout-tracker"

# 1. Create and activate a Conda environment
conda create -n dropout-tracker python=3.11 -y
conda activate dropout-tracker

# 2. Install required libraries
pip install -r requirements.txt
```

### Run the ML Pipeline Step-by-Step
```bash
# (Optional) Re-extract clean CSV from data/raw/ch.sav
python src/extract_data.py

# Train Logistic Regression, Decision Tree & Random Forest from scratch
python src/train.py

# Print Test Set Classification Report & Top Risk Factors
python src/evaluate.py

# Run small-sample ranking unit tests
python tests/test_ranking.py
```

### Launch the Local Web App (No API)
```bash
python app/app.py
```
Then open your browser at: `http://127.0.0.1:5000`

### Open EDA Notebook in Anaconda
```bash
jupyter notebook notebooks/01_eda_and_experiments.ipynb
```

---

## Version Control (GitHub Push Guide)
```bash
git init
git add .
git commit -m "Initial AI template project: MICS6 preprocessing, 3 models, Wilson ranking, and Flask app"
git branch -M main
git remote add origin https://github.com/<your-username>/vaccination-dropout-tracker.git
git push -u origin main
```

---

## Deploy on Vercel (Optional Hosting)
`vercel.json` is already configured to serve `app/app.py` with `@vercel/python` using the local `models/dropout_model.joblib` and `data/processed/punjab_child_vaccination.csv`.

### Option A: Deploy via Vercel Website (Easiest)
1. Push this repository to **GitHub** (make sure `data/processed/punjab_child_vaccination.csv` and `models/dropout_model.joblib` are pushed).
2. Go to [vercel.com](https://vercel.com), log in with GitHub, and click **Add New → Project**.
3. Import your `vaccination-dropout-tracker` repository.
4. Keep Root Directory as `.` (default) and click **Deploy**.

### Option B: Deploy via Vercel CLI
```bash
npm install -g vercel
vercel login
vercel --prod
```
