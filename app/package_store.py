"""SQLite-backed catalog for the 48 real telecom packages."""

from contextlib import closing
import json
import sqlite3
import threading
from pathlib import Path
from typing import Optional

from app.config import resolve_db_path

CREATE_PACKAGES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS packages (
    code TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    product_line TEXT NOT NULL,
    cycle_group TEXT NOT NULL,
    cycle_days INTEGER NOT NULL,
    price_kip INTEGER NOT NULL,
    price_display TEXT NOT NULL,
    data_gb REAL NOT NULL,
    data_mb INTEGER NOT NULL,
    requires_5g INTEGER NOT NULL DEFAULT 0,
    is_active INTEGER NOT NULL DEFAULT 1,
    description TEXT NOT NULL DEFAULT ''
)
"""

SEED_PACKAGES_PATH = Path(__file__).resolve().parent.parent / "data" / "packages.json"
_CATALOG_LOCK = threading.RLock()
_INITIALIZED_DATABASES: set[Path] = set()
_CATALOG_CACHE: dict[tuple[Path, bool], tuple[dict, ...]] = {}


def get_package_db_path(db_path: Optional[Path] = None) -> Path:
    return db_path or resolve_db_path()


def init_package_db(db_path: Optional[Path] = None) -> int:
    target = get_package_db_path(db_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with _CATALOG_LOCK:
        with closing(sqlite3.connect(target, timeout=30)) as conn, conn:
            conn.execute(CREATE_PACKAGES_TABLE_SQL)
            if SEED_PACKAGES_PATH.exists():
                rows = json.loads(SEED_PACKAGES_PATH.read_text(encoding="utf-8"))
                conn.executemany(
                    """
                    INSERT INTO packages (
                        code, name, product_line, cycle_group, cycle_days,
                        price_kip, price_display, data_gb, data_mb,
                        requires_5g, is_active, description
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(code) DO UPDATE SET
                        name = excluded.name,
                        product_line = excluded.product_line,
                        cycle_group = excluded.cycle_group,
                        cycle_days = excluded.cycle_days,
                        price_kip = excluded.price_kip,
                        price_display = excluded.price_display,
                        data_gb = excluded.data_gb,
                        data_mb = excluded.data_mb,
                        requires_5g = excluded.requires_5g,
                        description = excluded.description
                    """,
                    [
                        (
                            row["code"], row["name"], row["product_line"],
                            row["cycle_group"], row["cycle_days"], row["price_kip"],
                            row["price_display"], row["data_gb"], row["data_mb"],
                            1 if row.get("requires_5g") else 0,
                            1 if row.get("is_active", True) else 0,
                            row.get("description", ""),
                        )
                        for row in rows
                    ],
                )
            count = int(conn.execute("SELECT COUNT(*) FROM packages").fetchone()[0])
        _INITIALIZED_DATABASES.add(target)
        _invalidate_cache(target)
        return count


def _row_to_dict(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["requires_5g"] = bool(item["requires_5g"])
    item["is_active"] = bool(item["is_active"])
    item["price_vnd"] = item["price_kip"]
    item["data_gb"] = float(item["data_gb"])
    return item


def _invalidate_cache(target: Path) -> None:
    for key in [key for key in _CATALOG_CACHE if key[0] == target]:
        del _CATALOG_CACHE[key]


def _ensure_initialized(db_path: Optional[Path]) -> Path:
    target = get_package_db_path(db_path).resolve()
    with _CATALOG_LOCK:
        if target not in _INITIALIZED_DATABASES:
            init_package_db(target)
    return target


def _load_catalog(target: Path, active_only: bool) -> tuple[dict, ...]:
    key = (target, active_only)
    with _CATALOG_LOCK:
        cached = _CATALOG_CACHE.get(key)
        if cached is None:
            with closing(sqlite3.connect(target, timeout=30)) as conn:
                conn.row_factory = sqlite3.Row
                sql = "SELECT * FROM packages"
                if active_only:
                    sql += " WHERE is_active = 1"
                sql += " ORDER BY price_kip, cycle_days, code"
                cached = tuple(
                    _row_to_dict(row) for row in conn.execute(sql).fetchall()
                )
            _CATALOG_CACHE[key] = cached
        return tuple(dict(package) for package in cached)


def list_packages(active_only: bool = False, db_path: Optional[Path] = None) -> list[dict]:
    target = _ensure_initialized(db_path)
    return list(_load_catalog(target, active_only))


def get_package(
    code: str,
    db_path: Optional[Path] = None,
    *,
    conn: Optional[sqlite3.Connection] = None,
) -> Optional[dict]:
    if conn is not None:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM packages WHERE code = ?", (code.strip(),)
        ).fetchone()
        return _row_to_dict(row) if row else None

    target = _ensure_initialized(db_path)
    return next(
        (package for package in _load_catalog(target, active_only=False)
         if package["code"] == code.strip()),
        None,
    )


def set_package_status(code: str, is_active: bool, db_path: Optional[Path] = None) -> Optional[dict]:
    target = _ensure_initialized(db_path)
    with _CATALOG_LOCK:
        with closing(sqlite3.connect(target, timeout=30)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute(
                "UPDATE packages SET is_active = ? WHERE code = ?",
                (1 if is_active else 0, code.strip()),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM packages WHERE code = ?", (code.strip(),)
            ).fetchone()
        _invalidate_cache(target)
        return _row_to_dict(row) if row else None


def legacy_tier_for_package(package_code: str, db_path: Optional[Path] = None) -> str:
    """Map a real 48-package code to one of the 6 legacy model tiers."""
    if package_code in {"DATA5", "DATA10", "DATA20", "DATA30", "DATA50", "DATA100"}:
        return package_code

    package = get_package(package_code, db_path)
    if not package:
        return "DATA10"

    price = int(package["price_kip"])
    data = float(package["data_gb"])
    if package["requires_5g"]:
        return "DATA100"
    if price <= 10_000:
        return "DATA5"
    if price <= 40_000:
        return "DATA10"
    if price <= 100_000 and data <= 30:
        return "DATA20"
    if price <= 150_000:
        return "DATA30"
    if price <= 300_000:
        return "DATA50"
    return "DATA100"


def map_legacy_package_to_real(
    legacy_code: str,
    current_code: str,
    db_path: Optional[Path] = None,
) -> Optional[dict]:
    """Map a legacy model output to the nearest active package in the 48-package catalog."""
    current = get_package(current_code, db_path)
    legacy_legacy_prices = {
        "DATA5": 50_000,
        "DATA10": 100_000,
        "DATA20": 150_000,
        "DATA30": 180_000,
        "DATA50": 250_000,
        "DATA100": 400_000,
    }
    current_price = (
        int(current["price_kip"])
        if current
        else legacy_legacy_prices.get(current_code, 0)
    )

    target_ranges = {
        "DATA5": (0, 15_000, 5.0),
        "DATA10": (5_000, 40_000, 10.0),
        "DATA20": (20_000, 100_000, 20.0),
        "DATA30": (30_000, 150_000, 30.0),
        "DATA50": (100_000, 300_000, 50.0),
        "DATA100": (150_000, 10_000_000, 100.0),
    }
    low, high, target_data = target_ranges.get(legacy_code, (0, 300_000, 30.0))
    candidates = [
        p for p in list_packages(active_only=True, db_path=db_path)
        if p["price_kip"] > current_price
        and low <= p["price_kip"] <= high
        and not (p["requires_5g"] and current and not current["requires_5g"])
    ]
    if not candidates:
        candidates = [
            p for p in list_packages(active_only=True, db_path=db_path)
            if p["price_kip"] > current_price
            and not (p["requires_5g"] and current and not current["requires_5g"])
        ]
    if legacy_code == "DATA100":
        five_g_candidates = [
            p for p in candidates
            if p["requires_5g"] and p["price_kip"] > current_price
        ]
        if five_g_candidates:
            candidates = five_g_candidates

    def distance(package: dict) -> float:
        price_score = abs(float(package["price_kip"]) - (low + high) / 2) / max(high, 1)
        data_score = abs(package["data_gb"] - target_data) / max(target_data, 1)
        cycle_penalty = abs(package["cycle_days"] - (current["cycle_days"] if current else 30)) / 360
        return price_score + 0.35 * data_score + 0.10 * cycle_penalty

    return min(candidates, key=distance) if candidates else None
