from fastapi import FastAPI
from pydantic import BaseModel
import joblib

from fctokyo_modeling import train_ols, predict_match


app = FastAPI()

model = joblib.load("model.pkl")


class MatchInput(BaseModel):
    opponent: str
    is_holiday: bool
    is_national: bool
    previous_attendances: list[int]
    season: int


@app.post("/predict")
def predict(data: MatchInput):
    attendance = predict_match(
        model,
        opponent=data.opponent,
        is_holiday=data.is_holiday,
        is_national=data.is_national,
        previous_attendances=data.previous_attendances,
        season=data.season,
    )

    return {
        "predicted_attendance": round(attendance)
    }