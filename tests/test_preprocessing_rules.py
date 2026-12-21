import unittest
from unittest.mock import patch

import pandas as pd

from tools.preprocessing import correct_pre_years, fix_all_translation_artists


class PreprocessingRuleTests(unittest.TestCase):
    def test_inferred_unresolved_and_legitimate_artists(self):
        data = pd.DataFrame({
            "artist": [
                "Genius English Translations",
                "Genius English Translations",
                "Perfume Genius",
            ],
            "title": [
                "Artist Name - Song (English Translation)",
                "No separator",
                "Song",
            ],
        })
        fixed = fix_all_translation_artists(data)
        expected = ["Artist Name", "Genius English Translations", "Perfume Genius"]
        self.assertEqual(fixed["artist"].tolist(), expected)

    def test_year_rules_unchanged(self):
        data = pd.DataFrame({"id": [1, 2, 3], "year": [1, 1700, 1801]})
        cached = pd.DataFrame(
            {"release_date": ["2001-01-01", "1700-01-01", None]},
            index=[1, 2, 3],
        )
        with patch("tools.preprocessing.get_info_batch", return_value=cached):
            fixed, accepted, suspicious, missing = correct_pre_years(1900, data, "Test")
        self.assertEqual(accepted, [1])
        self.assertEqual(suspicious, [2])
        self.assertEqual(missing, [3])
        self.assertEqual(fixed.loc[0, "year"], 2001)
        self.assertTrue(fixed.loc[1:, "year"].isna().all())


if __name__ == "__main__":
    unittest.main()
