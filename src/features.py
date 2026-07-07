import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.sort_values(["player_name", "season"])

    out["points_per_game"] = out["points"] / out["games_played"].replace(0, pd.NA)    
    
    lag_map = {
        "games_played": "prev_games_played",
        "goals": "prev_goals",
        "assists": "prev_assists",
        "points": "prev_points",
        "points_per_game": "prev_points_per_game",
        "shots": "prev_shots",
    }

    for src, dst in lag_map.items():
        out[dst] = out.groupby("player_name")[src].shift(1)

    out["rolling_2yr_points"] = (
        out.groupby("player_name")["points"]
        .transform(lambda s: s.shift(1).rolling(2, min_periods=1).mean())
    )

    out["rolling_2yr_points_per_game"] = (
        out.groupby("player_name")["points_per_game"]
        .transform(lambda s: s.shift(1).rolling(2, min_periods=1).mean())
    )

    out["target_next_points"] = out.groupby("player_name")["points"].shift(-1)
    return out
