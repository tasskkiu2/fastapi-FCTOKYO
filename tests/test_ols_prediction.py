import unittest

import numpy as np

from fctokyo_modeling import (
    NUMERIC_FEATURES, build_feature_matrix, predict_match, prepare_dataset, train_ols,
)


class OLSPredictionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = prepare_dataset()
        cls.result, cls.model = train_ols()

    def test_single_prediction_matches_batch(self):
        x, _ = build_feature_matrix(self.df, NUMERIC_FEATURES, ['アウェイ'])
        for position, (_, match) in enumerate(self.df.iterrows()):
            if match['シーズン'] != 2024:
                continue
            actual = predict_match(
                self.model, opponent=match['アウェイ'],
                is_holiday=bool(match['休日フラグ']),
                is_national=bool(match['国立フラグ']),
                previous_attendances=self.df['入場者数'].iloc[position-3:position].tolist(),
                season=2024,
            )
            expected = float(self.model.predict(x.loc[[match.name]]).iloc[0])
            self.assertAlmostEqual(actual, expected, places=6)

    def test_invalid_input_is_rejected(self):
        args = dict(opponent='浦和', is_holiday=True, is_national=False, season=2024)
        for history in ([100, 200], [100, 200, np.nan], [-1, 200, 300]):
            with self.assertRaises(ValueError):
                predict_match(self.model, previous_attendances=history, **args)
        args['opponent'] = '未登録チーム'
        with self.assertRaises(ValueError):
            predict_match(self.model, previous_attendances=[100, 200, 300], **args)

    def test_model_has_no_weather_features(self):
        self.assertTrue(np.isfinite(self.result.rmse))
        for name in ['rain_flag', 'temperature', 'rain', 'temp_zone']:
            self.assertNotIn(name, self.model.model.exog_names)


if __name__ == '__main__':
    unittest.main()
