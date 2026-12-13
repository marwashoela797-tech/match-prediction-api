from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Match Prediction API")

app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

model = joblib.load("model.pkl")
features = joblib.load("features.pkl")
teams = pd.read_csv("team_state.csv")
names = sorted(teams["name"])


class MatchRequest(BaseModel):
    home: str
    away: str


def make_row(home_name, away_name):
    hs = teams[teams["name"] == home_name].iloc[0]
    as_ = teams[teams["name"] == away_name].iloc[0]
    row = {
        "home_points_last5": hs["points_last5"], "home_gf_last5": hs["gf_last5"],
        "home_ga_last5": hs["ga_last5"], "away_points_last5": as_["points_last5"],
        "away_gf_last5": as_["gf_last5"], "away_ga_last5": as_["ga_last5"],
        "home_rating": hs["rating"], "away_rating": as_["rating"],
        "home_elo": hs["elo"], "away_elo": as_["elo"],
    }
    row["rating_diff"] = row["home_rating"] - row["away_rating"]
    row["points_diff"] = row["home_points_last5"] - row["away_points_last5"]
    row["gf_diff"] = row["home_gf_last5"] - row["away_gf_last5"]
    row["ga_diff"] = row["home_ga_last5"] - row["away_ga_last5"]
    row["elo_diff"] = row["home_elo"] - row["away_elo"]
    return pd.DataFrame([row])[features]


@app.get("/teams")
def get_teams():
    return {"teams": names}


@app.post("/predict")
def predict(req: MatchRequest):
    if req.home == req.away:
        raise HTTPException(status_code=400, detail="Choose two different teams")
    if req.home not in names or req.away not in names:
        raise HTTPException(status_code=404, detail="Team not found")

    proba = dict(zip(model.classes_, model.predict_proba(make_row(req.home, req.away))[0]))
    best = max(proba, key=proba.get)

    return {
        "home": req.home,
        "away": req.away,
        "predicted_outcome": best,
        "probabilities": {k: round(float(proba[k]) * 100, 1)
                          for k in ["Home Win", "Draw", "Away Win"]},
    }