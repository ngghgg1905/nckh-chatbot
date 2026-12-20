"""Generate a reproducible synthetic 100k-row upsell training dataset.

The generated labels are rule-simulated, not observed customer choices. Money
features use the same numeric unit as the workbook package prices (KIP).
"""

import argparse
import csv
import json
import random
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
PACKAGE_PATH = BASE_DIR / "data" / "packages.json"
DEFAULT_OUTPUT = BASE_DIR / "data" / "telecom_upsell_synthetic_100k.csv"
PACKAGE_CODES = {
    "60K", "75K", "95K", "120K", "150K", "5G200", "5G300",
}
PACKAGE_ORDER = {
    "DATA5": 1,
    "DATA10": 2,
    "DATA20": 3,
    "DATA30": 4,
    "DATA50": 5,
    "DATA100": 6,
}

# Legacy model input tiers use their current numeric profile. The workbook
# itself does not contain these legacy identifiers, so this is not a real crosswalk.
CURRENT_TIER_PROFILE = {
    "DATA5": (50_000, 5.0),
    "DATA10": (100_000, 10.0),
    "DATA20": (150_000, 20.0),
    "DATA30": (180_000, 30.0),
    "DATA50": (250_000, 50.0),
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

CSV_COLUMNS = [
    "current_package",
    "data_pressure",
    "device_5g_support",
    "max_data_day",
    "price_sensitivity",
    "topup_avg_amount",
    "promo_sms_open_rate",
    "balance_to_price",
    "remaining_balance",
    "age",
    "upsell_package",
]


def load_packages() -> list[dict]:
    records = json.loads(PACKAGE_PATH.read_text(encoding="utf-8"))
    packages = [
        package
        for package in records
        if package["code"] in PACKAGE_CODES
        and package["cycle_days"] == 30
        and package.get("is_active", True)
    ]
    found = {package["code"] for package in packages}
    if found != PACKAGE_CODES:
        raise ValueError(f"Package catalog mismatch. Missing: {sorted(PACKAGE_CODES - found)}")
    return packages


def _sample_pressure(rng: random.Random) -> float:
    band = rng.choices(
        ["low", "normal", "high", "very_high"],
        weights=[0.10, 0.25, 0.40, 0.25],
        k=1,
    )[0]
    limits = {
        "low": (0.35, 0.9),
        "normal": (0.9, 1.5),
        "high": (1.5, 4.0),
        "very_high": (4.0, 10.0),
    }
    return round(rng.uniform(*limits[band]) * rng.lognormvariate(0, 0.12), 4)


def _sample_customer(rng: random.Random, package_tiers: list[str]) -> dict:
    tier = rng.choices(
        package_tiers,
        weights=[0.36, 0.32, 0.18, 0.09, 0.05],
        k=1,
    )[0]
    current_price, current_data_gb = CURRENT_TIER_PROFILE[tier]
    if tier in {"DATA20", "DATA30", "DATA50"}:
        device_5g = 1
    else:
        device_5g = int(rng.random() < 0.48)
    data_pressure = _sample_pressure(rng)
    price_sensitivity = round(rng.betavariate(2.1, 2.4) * 1.6, 4)
    age = int(max(16, min(75, round(rng.triangular(18, 70, 32)))))
    digital_affinity = rng.betavariate(2.0, 2.0)
    promo_open_rate = round(min(1.0, max(0.0, digital_affinity * 0.75 + rng.uniform(0, 0.25))), 4)

    max_data_day = current_data_gb * 1024 * (0.025 + 0.075 * data_pressure)
    max_data_day *= rng.lognormvariate(0, 0.32)
    max_data_day = round(min(40_000.0, max(100.0, max_data_day)), 1)

    budget_factor = max(
        0.45,
        1.65 + data_pressure * 0.13 - price_sensitivity * 0.52 + rng.gauss(0, 0.4),
    )
    topup_avg_amount = round(
        max(3_000.0, current_price * budget_factor * rng.lognormvariate(0, 0.2)),
        1,
    )
    remaining_balance = round(
        max(0.0, current_price * rng.lognormvariate(0.15, 0.78)),
        1,
    )
    return {
        "current_package": tier,
        "current_price": current_price,
        "current_data_gb": current_data_gb,
        "data_pressure": data_pressure,
        "device_5g_support": device_5g,
        "max_data_day": max_data_day,
        "price_sensitivity": price_sensitivity,
        "topup_avg_amount": topup_avg_amount,
        "promo_sms_open_rate": promo_open_rate,
        "balance_to_price": round(remaining_balance / current_price, 4),
        "remaining_balance": remaining_balance,
        "age": age,
    }


def _choose_target(
    customer: dict,
    packages: list[dict],
) -> str:
    eligible = [
        package
        for package in packages
        if package["price_kip"] > customer["current_price"]
        and (not package["requires_5g"] or customer["device_5g_support"] == 1)
    ]
    if not eligible:
        raise ValueError(f"No eligible target for current tier {customer['current_package']}")

    monthly_budget = (
        0.6 * customer["topup_avg_amount"]
        + 0.4 * customer["remaining_balance"]
    )
    affordable = [
        package for package in eligible
        if package["price_kip"] <= monthly_budget
    ]
    choices = affordable or [
        min(eligible, key=lambda package: package["price_kip"])
    ]

    estimated_monthly_need = max(
        1.0,
        0.7 * customer["current_data_gb"] * customer["data_pressure"]
        + 0.3 * customer["max_data_day"] * 30 / 1024,
    )
    sufficient = [
        package for package in choices
        if package["data_gb"] >= estimated_monthly_need
    ]
    if sufficient:
        selected = min(
            sufficient,
            key=lambda package: (package["price_kip"], package["data_gb"]),
        )
    else:
        selected = max(
            choices,
            key=lambda package: (package["data_gb"], -package["price_kip"]),
        )
    return selected["code"]


def generate_dataset(row_count: int, seed: int, output_path: Path) -> dict[str, int]:
    rng = random.Random(seed)
    packages = load_packages()
    tier_names = list(CURRENT_TIER_PROFILE)
    counts: dict[str, int] = {}
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for _ in range(row_count):
            customer = _sample_customer(rng, tier_names)
            target = _choose_target(customer, packages)
            counts[target] = counts.get(target, 0) + 1
            writer.writerow(
                {
                    "current_package": customer["current_package"],
                    "data_pressure": customer["data_pressure"],
                    "device_5g_support": customer["device_5g_support"],
                    "max_data_day": customer["max_data_day"],
                    "price_sensitivity": customer["price_sensitivity"],
                    "topup_avg_amount": customer["topup_avg_amount"],
                    "promo_sms_open_rate": customer["promo_sms_open_rate"],
                    "balance_to_price": customer["balance_to_price"],
                    "remaining_balance": customer["remaining_balance"],
                    "age": customer["age"],
                    "upsell_package": target,
                }
            )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be greater than zero")

    counts = generate_dataset(args.rows, args.seed, args.output)
    print(f"Generated {args.rows:,} synthetic rows: {args.output}")
    print(f"Distinct target packages: {len(counts)}")
    for package, count in sorted(counts.items()):
        print(f"  {package}: {count:,} ({count / args.rows:.1%})")
    print("All monetary features and package prices use KIP.")
    print("Synthetic labels are simulated choices, not observed customer behavior.")


if __name__ == "__main__":
    main()
