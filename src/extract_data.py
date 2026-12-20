"""
Step 1: Extract and clean Pakistan Punjab MICS6 child immunization data (ch.sav -> CSV).

This script reads the raw SPSS (.sav) file from UNICEF MICS6 Punjab, filters
children aged 12-23 months who started their vaccination schedule (Penta-1),
creates a clean binary `dropout` target (1 = missed Penta-3 or Measles-1,
0 = completed both), and saves a simple CSV file for ML training.
"""

from pathlib import Path
import pandas as pd
import pyreadstat


def is_card_dose_given(series: pd.Series) -> pd.Series:
    """Return True if a vaccination card column shows the dose was given."""
    text = series.astype(str).str.strip().str.upper()
    invalid = {"", "NAN", "NONE", "NOT GIVEN", "NO RESPONSE", "DK", "MISSING"}
    return series.notna() & (~text.isin(invalid))


def build_clean_dataset(raw_sav_path: Path, output_csv_path: Path) -> pd.DataFrame:
    """Load ch.sav, filter 12-23 month cohort, build dropout target, and save CSV."""
    cols = [
        "hh7",         # District (outreach area)
        "division",    # Division
        "HH6",         # Area (Urban / Rural)
        "HL4",         # Child Sex
        "CAGE",        # Child Age in months
        "melevel",     # Mother's Education
        "windex5",     # Household Wealth Quintile
        "IM2",         # Has Vaccination Card
        "IM14",        # BCG recall
        "IM6BD",       # BCG card day
        "IM6PENTA1D",  # Penta-1 card day
        "IM6PENTA3D",  # Penta-3 card day
        "IM20",        # Ever given Pentavalent (recall)
        "IM21",        # Times received Pentavalent (recall)
        "IM6M1D",      # Measles-1 card day
        "IM26",        # Ever given Measles (recall)
    ]

    df, _ = pyreadstat.read_sav(
        str(raw_sav_path),
        usecols=cols,
        apply_value_formats=True,
    )

    # Filter WHO/UNICEF standard cohort: children aged 12 to 23 months
    df = df[(df["CAGE"] >= 12) & (df["CAGE"] <= 23)].copy()

    # Helper numeric count for mother recall Pentavalent doses (IM21)
    im21_num = pd.to_numeric(df["IM21"], errors="coerce").fillna(0)
    im20_yes = df["IM20"].astype(str).str.strip().str.upper() == "YES"
    im26_yes = df["IM26"].astype(str).str.strip().str.upper() == "YES"

    # Determine whether each dose was received (via card OR mother recall)
    bcg_given = is_card_dose_given(df["IM6BD"]) | (
        df["IM14"].astype(str).str.strip().str.upper() == "YES"
    )
    penta1_given = is_card_dose_given(df["IM6PENTA1D"]) | (im20_yes & (im21_num >= 1))
    penta3_given = is_card_dose_given(df["IM6PENTA3D"]) | (im20_yes & (im21_num >= 3))
    measles1_given = is_card_dose_given(df["IM6M1D"]) | im26_yes

    # Keep children who started their schedule (received Penta-1)
    df = df[penta1_given].copy()

    # Target: 1 if child missed Penta-3 or Measles-1, 0 if completed both
    missed_later_dose = (~penta3_given.loc[df.index]) | (~measles1_given.loc[df.index])

    clean_df = pd.DataFrame({
        "district": df["hh7"].astype(str).str.strip(),
        "division": df["division"].astype(str).str.strip(),
        "residence": df["HH6"].astype(str).str.strip(),
        "child_gender": df["HL4"].astype(str).str.strip(),
        "child_age_months": pd.to_numeric(df["CAGE"], errors="coerce").astype("Int64"),
        "mother_education": df["melevel"].astype(str).str.strip(),
        "wealth_quintile": df["windex5"].astype(str).str.strip(),
        "has_vaccination_card": df["IM2"].astype(str).str.strip(),
        "bcg_received": bcg_given.loc[df.index].astype(int),
        "dropout": missed_later_dose.astype(int),
    })

    # Replace string 'nan' from categorical conversions with proper missing values
    clean_df = clean_df.replace({"nan": pd.NA, "None": pd.NA, "": pd.NA})

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_csv_path, index=False)
    return clean_df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    raw_file = project_root / "data" / "raw" / "ch.sav"
    out_file = project_root / "data" / "processed" / "punjab_child_vaccination.csv"

    result = build_clean_dataset(raw_file, out_file)
    print(f"Saved clean CSV to: {out_file}")
    print(f"Total rows (12-23m started Penta-1): {len(result)}")
    print("Dropout distribution (0=Completed, 1=Dropped Out):")
    print(result["dropout"].value_counts())
    print(f"Dropout rate: {result['dropout'].mean() * 100:.2f}%")
