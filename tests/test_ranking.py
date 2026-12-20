"""
Unit tests for small-sample outreach area ranking (Wilson Score Lower Bound).
"""

import sys
import unittest
from pathlib import Path
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from area_ranking import rank_outreach_areas, wilson_lower_bound


class TestAreaRanking(unittest.TestCase):
    """Verify that small-sample areas do not unfairly outrank large-sample areas."""

    def test_small_sample_does_not_rank_first(self):
        # Area A: 2 children, 1 dropout -> 50% raw rate (tiny sample)
        # Area B: 300 children, 105 dropouts -> 35% raw rate (reliable sample)
        rows = (
            [{"district": "Area A (Small)", "dropout": 1}] * 1
            + [{"district": "Area A (Small)", "dropout": 0}] * 1
            + [{"district": "Area B (Large)", "dropout": 1}] * 105
            + [{"district": "Area B (Large)", "dropout": 0}] * 195
        )
        df = pd.DataFrame(rows)
        ranked = rank_outreach_areas(df)

        top_area = ranked.iloc[0]["district"]
        self.assertEqual(top_area, "Area B (Large)")
        self.assertGreater(
            ranked.iloc[0]["wilson_score_pct"],
            ranked.iloc[1]["wilson_score_pct"],
        )

    def test_zero_total_returns_zero(self):
        self.assertEqual(wilson_lower_bound(0, 0), 0.0)


if __name__ == "__main__":
    unittest.main()
