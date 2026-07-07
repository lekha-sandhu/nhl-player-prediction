import pandas as pd
from pathlib import Path

RAW_PATH = "data/raw/moneypuck_all_seasons.csv"
OUT_PATH = "data/processed/player_seasons.csv"

def main():
    print("Loading dataset...")

    df = pd.read_csv(RAW_PATH)

    print("Original shape:", df.shape)

    df.columns = [c.strip() for c in df.columns]

    # ---- MoneyPuck correct mappings ----
    rename_map = {
        "name": "player_name",
        "season": "season",
        "team": "team",
        "position": "position",
        "games_played": "games_played",
        "I_F_goals": "goals",
        "I_F_primaryAssists": "primary_assists",
        "I_F_secondaryAssists": "secondary_assists",
        "I_F_points": "points",
        "I_F_shotsOnGoal": "shots",
        "iceTimePerGame": "toi_per_game",
    }

    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # ---- FIX: rebuild assists + points if needed ----
    if "goals" in df.columns and "primary_assists" in df.columns and "secondary_assists" in df.columns:
        df["assists"] = df["primary_assists"] + df["secondary_assists"]

    if "points" not in df.columns and "goals" in df.columns:
        df["points"] = df["goals"] + df.get("assists", 0)

    # ---- KEEP IMPORTANT FEATURES ----
    keep = [
        "season",
        "player_name",
        "team",
        "position",
        "games_played",
        "goals",
        "assists",
        "points",
        "shots",
        "toi_per_game",
    ]

    df = df[[c for c in keep if c in df.columns]]

    df = df.dropna(subset=["player_name", "season"])

    print("Clean shape:", df.shape)

    df = df.sort_values(["player_name", "season"])

    for col in ["goals", "assists", "points", "shots"]:
        df[f"prev_{col}"] = df.groupby("player_name")[col].shift(1)

    df["target_next_points"] = df.groupby("player_name")["points"].shift(-1)

    df = df.dropna(subset=["prev_points", "target_next_points"])

    Path("data/processed").mkdir(parents=True, exist_ok=True)

    print("Final shape:", df.shape)

    df.to_csv(OUT_PATH, index=False)

    print("Saved to:", OUT_PATH)
    print(df.head())

if __name__ == "__main__":
    main()
