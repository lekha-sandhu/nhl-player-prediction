import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.features import build_features
from src.ingest import load_player_seasons


def predict_current_season(model, df: pd.DataFrame) -> pd.DataFrame:
    feature_df = build_features(df)
    latest_season = feature_df["season"].max()

    current = feature_df[
        feature_df["season"] == latest_season
    ].copy()
    current = current[current["prev_points"].notna()].copy()    
    
    features = [
        "prev_goals",
        "prev_assists",
        "prev_points",
        "prev_shots",
    ]
    current["predicted_points"] = model.predict(current[features])

    current["prediction_season"] = current["season"] + 1

    cols = [
        "prediction_season",
        "player_name",
        "team",
        "position",
        "predicted_points"
    ]

    return current[cols].sort_values(
        "predicted_points",
        ascending=False
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/player_seasons.csv")
    parser.add_argument("--model", default="outputs/model.joblib")
    parser.add_argument("--out", default="outputs/predictions.csv")
    args = parser.parse_args()

    df = load_player_seasons(args.input)
    model = joblib.load(args.model)
    preds = predict_current_season(model, df)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(args.out, index=False)
    print(preds.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
