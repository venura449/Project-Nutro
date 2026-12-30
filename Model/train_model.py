import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "Data" / "processed" / "integrated_nutrition_db.csv"
ARTIFACT_DIR = BASE_DIR / "Model" / "artifacts"

FEATURES = [
    "energy_kcal",
    "protein_g",
    "carbs_g",
    "fat_g",
    "fibre_g",
]

DISTANCE_METRIC = "euclidean"
IMPUTATION_STRATEGY = "median"


def load_dataset(file_path: Path) -> pd.DataFrame:
    """Load and validate the integrated nutrition dataset."""

    if not file_path.exists():
        raise FileNotFoundError(f"Nutrition dataset not found: {file_path}")

    data = pd.read_csv(file_path)

    required_columns = FEATURES + ["source", "food_category"]
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if data.empty:
        raise ValueError("The nutrition dataset is empty.")

    return data


def train_model(
    data: pd.DataFrame,
) -> tuple:
    """Preprocess nutritional features and train the KNN model."""

    imputer = SimpleImputer(strategy=IMPUTATION_STRATEGY)
    scaler = StandardScaler()

    # Handle missing nutritional values.
    numeric_values = imputer.fit_transform(data[FEATURES])

    # Standardize nutritional features.
    scaled_values = scaler.fit_transform(numeric_values)

    # Train nearest-neighbour model.
    knn_model = NearestNeighbors(
        metric=DISTANCE_METRIC,
        algorithm="auto",
    )

    knn_model.fit(scaled_values)

    return imputer, scaler, knn_model


def save_artifacts(
    data: pd.DataFrame,
    imputer: SimpleImputer,
    scaler: StandardScaler,
    knn_model: NearestNeighbors,
) -> None:

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    data.to_pickle(ARTIFACT_DIR / "nutrition_data.pkl")

    joblib.dump(
        imputer,
        ARTIFACT_DIR / "nutrient_imputer.joblib",
    )

    joblib.dump(
        scaler,
        ARTIFACT_DIR / "nutrient_scaler.joblib",
    )

    joblib.dump(
        knn_model,
        ARTIFACT_DIR / "knn_model.joblib",
    )


def generate_metadata(data: pd.DataFrame) -> dict:

    return {
        "dataset": str(DATA_PATH),
        "records": int(len(data)),
        "features": FEATURES,
        "algorithm": ("NearestNeighbors with standardized nutrient features"),
        "distance_metric": DISTANCE_METRIC,
        "missing_value_strategy": (
            f"{IMPUTATION_STRATEGY} imputation during modelling"
        ),
        "sources": (data["source"].value_counts().to_dict()),
        "categories": sorted(data["food_category"].dropna().unique().tolist()),
    }


def save_metadata(data: pd.DataFrame) -> None:
    """Save model metadata as a JSON file."""

    metadata = generate_metadata(data)

    metadata_path = ARTIFACT_DIR / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )


def main() -> None:

    print("Starting nutrition recommendation model training...")

    data = load_dataset(DATA_PATH)

    imputer, scaler, knn_model = train_model(data)

    save_artifacts(
        data=data,
        imputer=imputer,
        scaler=scaler,
        knn_model=knn_model,
    )

    save_metadata(data)

    print("\nModel training completed successfully.")
    print(f"Total records: {len(data):,}")
    print(f"Features used: {len(FEATURES)}")
    print(f"Model artifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
