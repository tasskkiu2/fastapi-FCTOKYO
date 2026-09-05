import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from fctokyo_modeling import add_time_series_features, split_by_test_season


class HistoryFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.matches = pd.DataFrame({
            'date': pd.date_range('2023-12-20', periods=10),
            '入場者数': [1000 * i for i in range(1, 11)],
            'スコア': ['1-0'] * 10,
        })
        self.columns = ['rolling_mean_3']

    def test_current_and_future_outcomes_do_not_change_features(self):
        expected = add_time_series_features(self.matches)
        changed = self.matches.copy()
        changed.loc[5:, '入場者数'] = 999999
        changed.loc[5:, 'スコア'] = '0-9'
        actual = add_time_series_features(changed)
        assert_frame_equal(expected.loc[:5, self.columns], actual.loc[:5, self.columns])

    def test_unsorted_input_and_complete_history(self):
        expected = add_time_series_features(self.matches)
        actual = add_time_series_features(self.matches.sample(frac=1, random_state=42))
        assert_frame_equal(expected, actual)
        for window in [3]:
            column = f'rolling_mean_{window}'
            self.assertTrue(actual[column].iloc[:window].isna().all())
            self.assertEqual(actual[column].iloc[window], 1000 * (window + 1) / 2)

    def test_unknown_target_still_has_history(self):
        self.matches.loc[9, '入場者数'] = float('nan')
        result = add_time_series_features(self.matches)
        self.assertEqual(result.loc[9, 'rolling_mean_3'], 8000)

    def test_holdout_excludes_future_seasons(self):
        df = pd.DataFrame({'シーズン': [2023, 2024, 2025]})
        x = pd.DataFrame({'feature': [1, 2, 3]})
        y = pd.Series([10, 20, 30])
        train, test, _, _ = split_by_test_season(df, x, y)
        self.assertEqual(train.index.tolist(), [0])
        self.assertEqual(test.index.tolist(), [1])


if __name__ == '__main__':
    unittest.main()
