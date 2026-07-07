import pandas as pd


def load_player_seasons(path: str) -> pd.DataFrame:
    return pd.read_csv(path)
