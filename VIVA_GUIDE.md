# Viva Preparation Guide — Vaccination Drop-out Tracker

Simple, clear answers for the most common BS AI 3rd-Semester Viva questions:

### 1. Why did you use `.sav` and convert it to `.csv`?
- **Answer:** Official **UNICEF MICS6 Pakistan (Punjab)** survey data is released in IBM SPSS (`.sav`) format (`ch.sav` = Children Under-5). We used `pyreadstat` in `src/extract_data.py` to filter children aged **12–23 months** who started Penta-1 (`7,142` rows across `36` districts) and saved a clean `.csv` (`data/processed/punjab_child_vaccination.csv`).

### 2. How did you define the target (`dropout = 1` vs `0`)?
- **Answer:** Following WHO/EPI guidelines, among children aged 12–23 months who received the initial **Penta-1** dose, if a child missed **Penta-3 OR Measles-1**, `dropout = 1` (`909` children, `12.73%`). If they received both, `dropout = 0` (`6,233` children).
- **Important:** `Penta-3` and `Measles-1` are NOT included in input features `X` so there is **zero data leakage**.

### 3. Why did you split the data BEFORE preprocessing?
- **Answer:** We split into **70% Train / 15% Validation / 15% Test** (`stratify=y`) first, and wrap `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside a `scikit-learn` `ColumnTransformer` + `Pipeline`. That way, medians, means, and categories are learned **only from the Train set**, preventing data leakage.

### 4. Why Logistic Regression, Decision Tree, and Random Forest (and NOT Linear Regression)?
- **Answer:** Predicting whether a child will miss a dose (`1` or `0`) is a **Binary Classification** problem, not a continuous number prediction, so **Linear Regression** is inappropriate. We trained 3 classifiers from scratch using `class_weight="balanced"` and compared them on the **Validation set** using **ROC-AUC** and **Recall**.
- **Why Recall & ROC-AUC?** In public health, missing an at-risk child (False Negative) is worse than sending an extra reminder (False Positive). **Logistic Regression** achieved the best Validation **ROC-AUC (`0.7466`)** and **Recall (`62.5%`)**, and scored **`0.7260` ROC-AUC** (`63.5%` Recall) on the unseen Test set.

### 5. How do you avoid unfair conclusions from small samples when ranking outreach areas?
- **Answer:** If Area A has `2` children and `1` dropout (`50%`), and Area B has `300` children and `105` dropouts (`35%`), naive percentage ranking puts Area A at `#1`. We use the **Wilson Score Lower Bound (95% Confidence Interval)** in `src/area_ranking.py`. It pulls tiny-sample estimates down so only districts with both high dropout rates and reliable sample sizes rank at the top.
