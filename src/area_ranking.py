"""
Outreach Area Ranking using the Wilson Score Lower Bound.

Why this matters:
If Area A has 2 children and 1 missed a dose (50% raw dropout), and Area B
has 300 children and 105 missed a dose (35% raw dropout), ranking by raw
percentage unfairly puts Area A at #1. The Wilson Score Lower Bound calculates
the 95% confidence lower bound so small samples do not dominate the ranking.
"""

import math
import pandas as pd


def wilson_lower_bound(dropouts: int, total: int, z: float = 1.96) -> float:
    """
    Compute the Wilson Score 95% confidence interval lower bound.

    Parameters:
        dropouts: Number of children who dropped out in the area.
        total: Total children surveyed in the area (N).
        z: Z-score for confidence level (1.96 for 95% confidence).

    Returns:
        Lower bound proportion between 0.0 and 1.0.
    """
    if total <= 0:
        return 0.0

    p = dropouts / total
    z2 = z * z
    denominator = 1.0 + (z2 / total)
    center = p + (z2 / (2.0 * total))
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    lower = (center - margin) / denominator
    return max(0.0, min(1.0, lower))


def rank_outreach_areas(
    df: pd.DataFrame,
    area_col: str = "district",
    target_col: str = "dropout",
) -> pd.DataFrame:
    """
    Group survey data by outreach area and rank fairly using Wilson Score.

    Returns a DataFrame containing sample size (N), dropout count,
    raw dropout percentage, Wilson lower-bound score %, raw rank, and fair rank.
    """
    grouped = (
        df.groupby(area_col, dropna=True)[target_col]
        .agg(total_children="count", dropouts="sum")
        .reset_index()
    )

    grouped["raw_rate_pct"] = (grouped["dropouts"] / grouped["total_children"] * 100).round(2)
    grouped["wilson_score_pct"] = grouped.apply(
        lambda row: round(
            wilson_lower_bound(int(row["dropouts"]), int(row["total_children"])) * 100, 2
        ),
        axis=1,
    )

    # Raw rank (naive percentage) vs Fair rank (Wilson Score Lower Bound)
    grouped["raw_rank"] = (
        grouped["raw_rate_pct"].rank(ascending=False, method="min").astype(int)
    )
    grouped = grouped.sort_values(
        by=["wilson_score_pct", "total_children"], ascending=[False, False]
    ).reset_index(drop=True)
    grouped["fair_rank"] = grouped.index + 1

    return grouped[[
        "fair_rank",
        "raw_rank",
        area_col,
        "total_children",
        "dropouts",
        "raw_rate_pct",
        "wilson_score_pct",
    ]]
