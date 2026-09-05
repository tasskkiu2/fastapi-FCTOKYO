"""Weather-free OLS attendance prediction for FC Tokyo home matches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

MATCH_DATA_PATH = RAW_DATA_DIR / "J1_tokyo_home_2015-2024.csv"
TARGET_COLUMN = "入場者数"


@dataclass(frozen=True)
class ModelResult:
    name: str
    r2: float
    rmse: float


def load_match_data(path: str | Path = MATCH_DATA_PATH) -> pd.DataFrame:
    """Load raw FC Tokyo home-match data."""
    return pd.read_csv(path)


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add flags and date-related fields shared across analyses."""
    df = df.copy()
    df["コロナ禍ダミー"] = df["シーズン"].isin([2020, 2021]).astype(int)
    df["国立フラグ"] = df["スタジアム"].str.contains("国立", na=False).astype(int)
    df["試合日"] = df["試合日"].astype(str)
    df["曜日"] = df["試合日"].str.extract(r"[（(]([^)）]+)[)）]")
    df["休日フラグ"] = df["曜日"].str.contains("土|日|祝", na=False).astype(int)
    df["date"] = pd.to_datetime(
        df["試合日"].str.extract(r"(\d{2}/\d{2}/\d{2})")[0],
        format="%y/%m/%d",
    )
    return df


def add_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """Use only earlier home matches, sorted by date, for history features."""
    df = df.sort_values("date", key=pd.to_datetime, kind="stable").copy()
    attendance = df[TARGET_COLUMN]
    df["rolling_mean_3"] = attendance.shift(1).rolling(window=3).mean()
    return df


def prepare_dataset(match_path: str | Path = MATCH_DATA_PATH) -> pd.DataFrame:
    """Build the OLS dataset using match data only."""
    return add_time_series_features(add_basic_features(load_match_data(match_path)))


def build_feature_matrix(
    df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str] | None = None,
    target: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Create a statsmodels/sklearn-ready X/y pair with aligned rows."""
    categorical_features = categorical_features or []
    parts = [df[numeric_features].astype(float)]

    for column in categorical_features:
        parts.append(pd.get_dummies(df[column], drop_first=True).astype(float))

    x = pd.concat(parts, axis=1)
    x = sm.add_constant(x, has_constant="add")
    y = df[target].astype(float)
    valid_index = x.dropna().index.intersection(y.dropna().index)
    return x.loc[valid_index], y.loc[valid_index]


def split_by_test_season(
    df: pd.DataFrame,
    x: pd.DataFrame,
    y: pd.Series,
    test_season: int = 2024,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Use one season as the holdout set."""
    season = df.loc[x.index, "シーズン"].astype(int)
    train_mask = season < test_season
    test_mask = season == test_season
    return x[train_mask], x[test_mask], y[train_mask], y[test_mask]


def score_predictions(y_true: pd.Series, y_pred: np.ndarray) -> tuple[float, float]:
    """Return R2 and RMSE for a prediction vector."""
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return r2, rmse


def fit_ols(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[ModelResult, sm.regression.linear_model.RegressionResultsWrapper]:
    model = sm.OLS(y_train, x_train).fit()
    r2, rmse = score_predictions(y_test, model.predict(x_test))
    return ModelResult("OLS", r2, rmse), model


NUMERIC_FEATURES = [
    "コロナ禍ダミー", "国立フラグ", "休日フラグ", "rolling_mean_3",
]


def train_ols(test_season: int = 2024):
    """Train on earlier seasons and return holdout metrics plus the fitted OLS."""
    df = prepare_dataset()
    # Keep the historical category schema, including the baseline team (京都).
    # Unobserved training categories have no estimated opponent effect.
    x, y = build_feature_matrix(df, NUMERIC_FEATURES, ["アウェイ"])
    splits = split_by_test_season(df, x, y, test_season)
    return fit_ols(*splits)


def predict_match(
    model,
    *,
    opponent: str,
    is_holiday: bool,
    is_national: bool,
    previous_attendances: list[float],
    season: int,
    baseline_opponent: str = "京都",
) -> float:
    """Predict one match from the last three completed home-match attendances.

    The default baseline matches the bundled CSV's get_dummies schema.
    An unknown opponent is rejected rather than silently mapped to the baseline.
    """
    history = np.asarray(previous_attendances, dtype=float)
    if history.shape != (3,) or not np.isfinite(history).all() or (history < 0).any():
        raise ValueError("直前のホーム3試合の入場者数を、非負の数値で指定してください。")
    columns = model.model.exog_names
    opponents = set(columns) - set(NUMERIC_FEATURES) - {"const"}
    if opponent != baseline_opponent and opponent not in opponents:
        raise ValueError(f"未対応の対戦相手です: {opponent}")
    row = pd.DataFrame(0.0, index=[0], columns=columns)
    row.loc[0, "const"] = 1.0
    row.loc[0, "コロナ禍ダミー"] = float(season in (2020, 2021))
    row.loc[0, "国立フラグ"] = float(is_national)
    row.loc[0, "休日フラグ"] = float(is_holiday)
    row.loc[0, "rolling_mean_3"] = history.mean()
    if opponent in opponents:
        row.loc[0, opponent] = 1.0
    return float(model.predict(row).iloc[0])


if __name__ == "__main__":
    result, _ = train_ols()
    print(f"OLS (天候なし): R2={result.r2:.3f}, RMSE={result.rmse:,.0f} 人")
