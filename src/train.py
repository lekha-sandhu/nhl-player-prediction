import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error

DATA_PATH = "data/processed/player_seasons.csv"
MODEL_PATH = "outputs/model.joblib"


def main():
    print("TRAIN SCRIPT STARTED")

    df = pd.read_csv(DATA_PATH)

    print("Loaded:", df.shape)

    # --- required columns check ---
    required = [
        "prev_goals",
        "prev_assists",
        "prev_points",
        "prev_shots",
        "target_next_points"
    ]

    df = df.dropna(subset=required)

    features = [
        "prev_goals",
        "prev_assists",
        "prev_points",
        "prev_shots",
    ]

    X = df[features]
    y = df["target_next_points"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", ElasticNet(alpha=0.1, l1_ratio=0.5))
    ])

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)

    print("MAE:", mae)

    Path("outputs").mkdir(exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("Saved model to:", MODEL_PATH)


if __name__ == "__main__":
    main()