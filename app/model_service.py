"""XGBoost model loading and inference service."""

import asyncio
import json
from typing import Any

import joblib
import pandas as pd

from app.business_rules import apply_business_rules, generate_reasons
from app.config import (
    MAX_CONCURRENT_INFERENCE,
    METADATA_PATH,
    MODEL_PATH,
    PACKAGE_CATALOG,
    XGBOOST_NTHREAD,
)


class UpsellModelService:
    """Wraps the trained XGBoost model and business rules pipeline."""

    def __init__(self) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. Run train_model.py first."
            )
        bundle = joblib.load(MODEL_PATH)
        self.model = bundle["model"]
        self.label_encoder = bundle["label_encoder"]
        self.feature_columns: list[str] = bundle["feature_columns"]
        self.package_order: dict[str, int] = bundle["package_order"]

        # Limit in-memory XGBoost inference threads for predictable RAM/CPU on Render Free
        if hasattr(self.model, "set_params"):
            self.model.set_params(n_jobs=XGBOOST_NTHREAD)
        if hasattr(self.model, "get_booster"):
            self.model.get_booster().set_param("nthread", XGBOOST_NTHREAD)

        self.max_concurrent_inference = MAX_CONCURRENT_INFERENCE
        self._inference_semaphore: asyncio.Semaphore | None = None

        self.metadata: dict[str, Any] = {}
        if METADATA_PATH.exists():
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

    def _get_semaphore(self) -> asyncio.Semaphore:
        if self._inference_semaphore is None:
            self._inference_semaphore = asyncio.Semaphore(self.max_concurrent_inference)
        return self._inference_semaphore

    async def predict_upsell_async(self, features: dict[str, Any]) -> dict[str, Any]:
        """Run CPU-bound XGBoost inference in a worker thread with bounded concurrency."""
        async with self._get_semaphore():
            return await asyncio.to_thread(self.predict_upsell, features)

    def predict_upsell(self, features: dict[str, Any]) -> dict[str, Any]:
        current_pkg = features["current_package"]
        current_price = PACKAGE_CATALOG[current_pkg]["price_vnd"]

        balance_to_price = features.get("balance_to_price")
        if balance_to_price is None:
            balance_to_price = float(features["remaining_balance"]) / current_price

        row = {
            "current_package_encoded": self.package_order[current_pkg],
            "data_pressure": float(features["data_pressure"]),
            "device_5g_support": int(features["device_5g_support"]),
            "max_data_day": float(features["max_data_day"]),
            "price_sensitivity": float(features["price_sensitivity"]),
            "topup_avg_amount": float(features["topup_avg_amount"]),
            "promo_sms_open_rate": float(features["promo_sms_open_rate"]),
            "balance_to_price": float(balance_to_price),
            "remaining_balance": float(features["remaining_balance"]),
            "age": int(features["age"]),
        }

        X_input = pd.DataFrame([row], columns=self.feature_columns)
        probs_array = self.model.predict_proba(X_input)[0]
        probabilities = {
            str(cls_name): float(prob)
            for cls_name, prob in zip(self.label_encoder.classes_, probs_array)
        }

        valid_candidates, filtered_out, mapping_note = apply_business_rules(
            probabilities=probabilities,
            current_package=current_pkg,
            device_5g_support=int(features["device_5g_support"]),
            recently_cancelled_packages=features.get("recently_cancelled_packages", []),
            remaining_balance=float(features["remaining_balance"]),
            price_sensitivity=float(features["price_sensitivity"]),
            data_pressure=float(features["data_pressure"]),
            deprecated_packages=features.get("deprecated_packages", []),
        )

        recommended = valid_candidates[0] if valid_candidates else None
        alternatives = valid_candidates[1:] if len(valid_candidates) > 1 else []

        enriched_features = {**features, "balance_to_price": balance_to_price}
        reasons, reason_details, chatbot_message = generate_reasons(
            enriched_features, recommended, mapping_note=mapping_note
        )

        return {
            "action_type": "UPSELL" if recommended is not None else "NONE",
            "pipeline_branch": "BRANCH_B_AI_UPSELL",
            "fast_check_reason": None,
            "current_package": current_pkg,
            "recommended_package": recommended,
            "alternative_packages": alternatives,
            "filtered_out": filtered_out,
            "reasons": reasons,
            "reason_details": reason_details,
            "mapping_note": mapping_note,
            "chatbot_message": chatbot_message,
            "can_upsell": recommended is not None,
        }
