"""Train and evaluate the XGBoost Telecom Upsell Recommendation model."""

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "telecom_upsell_synthetic_100k.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

PACKAGE_ORDER = {
    "DATA5": 1,
    "DATA10": 2,
    "DATA20": 3,
    "DATA30": 4,
    "DATA50": 5,
    "DATA100": 6,
}

FEATURE_COLUMNS = [
    "current_package_encoded",
    "data_pressure",
    "device_5g_support",
    "max_data_day",
    "price_sensitivity",
    "topup_avg_amount",
    "promo_sms_open_rate",
    "balance_to_price",
    "remaining_balance",
    "age",
]


def load_and_prepare_data(csv_path: Path, sample_rows: int | None = None):
    df = pd.read_csv(csv_path)
    if sample_rows and sample_rows < len(df):
        df = (
            df.groupby("upsell_package", group_keys=False)
            .apply(lambda g: g.sample(max(1, int(len(g) * sample_rows / len(df))), random_state=42))
            .reset_index(drop=True)
        )

    df["current_package_encoded"] = df["current_package"].map(PACKAGE_ORDER)
    if df["current_package_encoded"].isnull().any():
        unknown = df.loc[df["current_package_encoded"].isnull(), "current_package"].unique()
        raise ValueError(f"Unknown current_package values: {unknown}")

    # Downcast numeric columns to float32/int32 to halve RAM and speed up XGBoost histogram binning
    X = df[FEATURE_COLUMNS].copy()
    for col in X.columns:
        if X[col].dtype == "float64":
            X[col] = X[col].astype("float32")
        elif X[col].dtype == "int64":
            X[col] = X[col].astype("int32")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["upsell_package"])
    return df, X, y, label_encoder


def train_and_evaluate(
    sample_rows: int | None = None,
    incremental: bool = False,
    data_path: Path = DATA_PATH,
):
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df, X, y, label_encoder = load_and_prepare_data(data_path, sample_rows=sample_rows)

    # 70% train, 15% validation, 15% test (stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    model_path = ARTIFACTS_DIR / "xgb_upsell_model.joblib"
    base_booster = None
    if incremental and model_path.exists():
        old_bundle = joblib.load(model_path)
        old_classes = list(old_bundle["label_encoder"].classes_)
        new_classes = list(label_encoder.classes_)
        if old_classes != new_classes:
            raise ValueError(
                "Incremental training requires the same target classes as the "
                f"existing model. Existing={old_classes}; new={new_classes}. "
                "Run a full training instead."
            )
        base_booster = old_bundle["model"].get_booster()
        print("Incremental warm-start enabled from existing model.")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        max_bin=256,
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        eval_metric="mlogloss",
        early_stopping_rounds=25,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        xgb_model=base_booster,
        verbose=False,
    )

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    prec_weighted = float(precision_score(y_test, y_pred, average="weighted"))
    rec_weighted = float(recall_score(y_test, y_pred, average="weighted"))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted"))
    f1_macro = float(f1_score(y_test, y_pred, average="macro"))

    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=list(label_encoder.classes_),
        output_dict=True,
    )

    importances = {
        feat: round(float(imp), 4)
        for feat, imp in sorted(
            zip(FEATURE_COLUMNS, model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    # Save model bundle
    model_path = ARTIFACTS_DIR / "xgb_upsell_model.joblib"
    joblib.dump(
        {
            "model": model,
            "label_encoder": label_encoder,
            "feature_columns": FEATURE_COLUMNS,
            "package_order": PACKAGE_ORDER,
        },
        model_path,
    )

    metadata = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "classes": list(label_encoder.classes_),
        "feature_columns": FEATURE_COLUMNS,
        "best_iteration": int(getattr(model, "best_iteration", model.n_estimators)),
        "metrics_test": {
            "accuracy": round(acc, 4),
            "precision_weighted": round(prec_weighted, 4),
            "recall_weighted": round(rec_weighted, 4),
            "f1_weighted": round(f1_weighted, 4),
            "f1_macro": round(f1_macro, 4),
        },
        "classification_report": report_dict,
        "feature_importances": importances,
    }

    metadata_path = ARTIFACTS_DIR / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"Model saved to: {model_path}")
    print(f"Metadata saved to: {metadata_path}")
    print(f"Training & eval time: {elapsed:.2f}s (tree_method=hist)")
    print(f"Test Accuracy:  {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Test Precision: {prec_weighted:.4f}")
    print(f"Test Recall:    {rec_weighted:.4f}")
    print(f"Test F1 (w):    {f1_weighted:.4f}")
    print(f"Test F1 (macro):{f1_macro:.4f}")
    print("\nFeature Importances:")
    for k, v in importances.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train XGBoost Telecom Upsell model")
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Optional stratified sample size for fast training on huge datasets",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Continue training from existing model (warm-start) on new data",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DATA_PATH,
        help="Path to a CSV dataset with the required features and upsell_package label",
    )
    args = parser.parse_args()
    train_and_evaluate(
        sample_rows=args.sample_rows,
        incremental=args.incremental,
        data_path=args.data_path,
    )
