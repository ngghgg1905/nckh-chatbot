"""SQLite customer store simulating Redis Static Features + OCS Real-time Info."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Generator, Optional

from app.config import (
    DATA_PATH,
    PACKAGE_CATALOG,
    SEED_DATA_PATH,
    SQLITE_TIMEOUT_SECONDS,
    resolve_db_path,
)
from app.package_store import get_package, init_package_db
from app.time_utils import registered_within_24h

SAMPLE_FIRST_NAMES = [
    "Nguyễn", "Trần", "Lê", "Phạm", "Hoàng",
    "Huỳnh", "Phan", "Vũ", "Võ", "Đặng",
]
SAMPLE_LAST_NAMES = [
    "Minh Anh", "Quốc Bảo", "Gia Huy", "Thảo Vy", "Thanh Tùng",
    "Ngọc Hà", "Đức Mạnh", "Khánh Linh", "Hoàng Nam", "Phương Thảo",
]

CREATE_CUSTOMERS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    phone_number TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    current_package TEXT NOT NULL,
    data_pressure REAL NOT NULL,
    device_5g_support INTEGER NOT NULL,
    max_data_day REAL NOT NULL,
    price_sensitivity REAL NOT NULL,
    topup_avg_amount REAL NOT NULL,
    promo_sms_open_rate REAL NOT NULL,
    balance_to_price REAL NOT NULL,
    remaining_balance REAL NOT NULL,
    age INTEGER NOT NULL,
    recently_cancelled_packages TEXT NOT NULL DEFAULT '[]',
    is_blacklisted INTEGER NOT NULL DEFAULT 0,
    last_registered_at TEXT,
    remaining_data_mb REAL NOT NULL DEFAULT 0.0,
    expiry_days INTEGER NOT NULL DEFAULT 5,
    last_topup_at TEXT
)
"""

INSERT_CUSTOMER_SQL = """
INSERT OR IGNORE INTO customers (
    customer_id, phone_number, full_name, current_package,
    data_pressure, device_5g_support, max_data_day, price_sensitivity,
    topup_avg_amount, promo_sms_open_rate, balance_to_price,
    remaining_balance, age, recently_cancelled_packages,
    is_blacklisted, last_registered_at, remaining_data_mb,
    expiry_days, last_topup_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def get_db_path(db_path: Optional[Path] = None) -> Path:
    return Path(db_path) if db_path is not None else resolve_db_path()


@contextmanager
def _managed_connection(
    db_path: Optional[Path] = None,
    *,
    autocommit_mode: bool = False,
    initialize_wal: bool = False,
) -> Generator[sqlite3.Connection, None, None]:
    """Open a configured SQLite connection and always close it on exit."""
    target_path = get_db_path(db_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    isolation_level = None if autocommit_mode else ""
    conn = sqlite3.connect(
        target_path,
        timeout=SQLITE_TIMEOUT_SECONDS,
        isolation_level=isolation_level,
    )
    conn.row_factory = sqlite3.Row
    try:
        busy_ms = int(SQLITE_TIMEOUT_SECONDS * 1000)
        conn.execute(f"PRAGMA busy_timeout = {busy_ms}")
        if initialize_wal:
            conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        yield conn
    finally:
        conn.close()


def _ensure_columns(conn: sqlite3.Connection) -> None:
    """Safely add new Pipeline.txt columns if upgrading an existing DB."""
    existing_cols = {
        row["name"] for row in conn.execute("PRAGMA table_info(customers)").fetchall()
    }
    migrations = [
        ("is_blacklisted", "INTEGER NOT NULL DEFAULT 0"),
        ("last_registered_at", "TEXT"),
        ("remaining_data_mb", "REAL NOT NULL DEFAULT 0.0"),
        ("expiry_days", "INTEGER NOT NULL DEFAULT 5"),
        ("last_topup_at", "TEXT"),
    ]
    for col_name, col_def in migrations:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE customers ADD COLUMN {col_name} {col_def}")


def _load_seed_rows_from_json(seed_path: Path) -> list[tuple[Any, ...]]:
    """Load demo customers from JSON without reading the full training dataset."""
    records = json.loads(seed_path.read_text(encoding="utf-8"))
    now_utc = datetime.now(timezone.utc)
    rows: list[tuple[Any, ...]] = []
    for rec in records:
        last_reg = rec.get("last_registered_at")
        hours_ago = rec.get("last_registered_hours_ago")
        if last_reg is None and hours_ago is not None:
            last_reg = (now_utc - timedelta(hours=float(hours_ago))).isoformat()
        rows.append(
            (
                str(rec["customer_id"]),
                str(rec["phone_number"]),
                str(rec["full_name"]),
                str(rec["current_package"]),
                float(rec["data_pressure"]),
                int(rec["device_5g_support"]),
                float(rec["max_data_day"]),
                float(rec["price_sensitivity"]),
                float(rec["topup_avg_amount"]),
                float(rec["promo_sms_open_rate"]),
                float(rec["balance_to_price"]),
                float(rec["remaining_balance"]),
                int(rec["age"]),
                json.dumps(rec.get("recently_cancelled_packages") or []),
                1 if rec.get("is_blacklisted") else 0,
                last_reg,
                float(rec.get("remaining_data_mb", 0.0)),
                int(rec.get("expiry_days", 5)),
                rec.get("last_topup_at"),
            )
        )
    return rows


def _load_seed_rows_from_csv(seed_count: int = 100) -> list[tuple[Any, ...]]:
    """Fallback seed loader from the synthetic training dataset."""
    import pandas as pd

    df = pd.read_csv(DATA_PATH)
    sampled = (
        df.groupby("current_package", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), seed_count // 4), random_state=42))
        .reset_index(drop=True)
    )
    rows: list[tuple[Any, ...]] = []
    for idx, row in sampled.iterrows():
        num = idx + 1
        customer_id = f"KH{num:04d}"
        phone_number = f"0901{num:06d}"
        full_name = (
            f"{SAMPLE_FIRST_NAMES[idx % len(SAMPLE_FIRST_NAMES)]} "
            f"{SAMPLE_LAST_NAMES[(idx // len(SAMPLE_FIRST_NAMES)) % len(SAMPLE_LAST_NAMES)]}"
        )
        pressure = float(row["data_pressure"])
        rem_data = 0.0 if pressure >= 1.5 else round(max(100.0, (1.5 - pressure) * 1024), 1)
        rows.append(
            (
                customer_id,
                phone_number,
                full_name,
                str(row["current_package"]),
                pressure,
                int(row["device_5g_support"]),
                float(row["max_data_day"]),
                float(row["price_sensitivity"]),
                float(row["topup_avg_amount"]),
                float(row["promo_sms_open_rate"]),
                float(row["balance_to_price"]),
                float(row["remaining_balance"]),
                int(row["age"]),
                "[]",
                0,
                None,
                rem_data,
                (idx % 10) + 1,
                None,
            )
        )
    return rows


def _get_seed_rows(seed_count: int = 100) -> list[tuple[Any, ...]]:
    if SEED_DATA_PATH.exists():
        return _load_seed_rows_from_json(SEED_DATA_PATH)
    if DATA_PATH.exists():
        return _load_seed_rows_from_csv(seed_count=seed_count)
    return []


def init_customer_db(seed_count: int = 100, db_path: Optional[Path] = None) -> int:
    """Create customers table and seed sample customers ONLY when the table is empty.

    Never overwrites an existing populated database and prevents duplicate seeding.
    Returns the total number of customer records in the database after initialization.
    """
    init_package_db(db_path)
    with _managed_connection(
        db_path=db_path,
        autocommit_mode=True,
        initialize_wal=True,
    ) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(CREATE_CUSTOMERS_TABLE_SQL)
            _ensure_columns(conn)
            count = int(conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0])
            if count == 0:
                rows_to_insert = _get_seed_rows(seed_count=seed_count)
                if rows_to_insert:
                    conn.executemany(INSERT_CUSTOMER_SQL, rows_to_insert)
                count = int(conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0])
            conn.execute("COMMIT")
            return count
        except Exception:
            conn.execute("ROLLBACK")
            raise


def reset_customer_db(db_path: Optional[Path] = None) -> int:
    """Manually reset the demo database back to the clean 100-customer seed state.

    Intended ONLY for explicit manual CLI scripts (scripts/reset_demo_db.py).
    """
    init_package_db(db_path)
    rows_to_insert = _get_seed_rows()
    if not rows_to_insert:
        raise FileNotFoundError(
            f"Seed data not found at {SEED_DATA_PATH} or {DATA_PATH}."
        )
    with _managed_connection(
        db_path=db_path,
        autocommit_mode=True,
        initialize_wal=True,
    ) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(CREATE_CUSTOMERS_TABLE_SQL)
            _ensure_columns(conn)
            conn.execute("DELETE FROM customers")
            conn.executemany(INSERT_CUSTOMER_SQL, rows_to_insert)
            count = int(conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0])
            conn.execute("COMMIT")
            return count
        except Exception:
            conn.execute("ROLLBACK")
            raise


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["recently_cancelled_packages"] = json.loads(
        data.get("recently_cancelled_packages") or "[]"
    )
    data["is_blacklisted"] = bool(data.get("is_blacklisted", 0))
    return data


def _fetch_customer_row(
    conn: sqlite3.Connection,
    phone_number: Optional[str] = None,
    customer_id: Optional[str] = None,
) -> Optional[sqlite3.Row]:
    if phone_number:
        return conn.execute(
            "SELECT * FROM customers WHERE phone_number = ?", (phone_number.strip(),)
        ).fetchone()
    if customer_id:
        return conn.execute(
            "SELECT * FROM customers WHERE customer_id = ?", (customer_id.strip().upper(),)
        ).fetchone()
    return None


def check_db_health(db_path: Optional[Path] = None) -> bool:
    """Verify SQLite database is reachable and responds to a lightweight query."""
    try:
        with _managed_connection(db_path=db_path) as conn:
            row = conn.execute("SELECT 1").fetchone()
            return row is not None and row[0] == 1
    except Exception:
        return False


def get_customer(
    phone_number: Optional[str] = None,
    customer_id: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Optional[dict[str, Any]]:
    with _managed_connection(db_path=db_path) as conn:
        row = _fetch_customer_row(conn, phone_number=phone_number, customer_id=customer_id)
        return _row_to_dict(row) if row else None


def list_customers(
    limit: int = 20,
    offset: int = 0,
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    with _managed_connection(db_path=db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM customers ORDER BY customer_id LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


def topup_customer(
    amount_vnd: float,
    phone_number: Optional[str] = None,
    customer_id: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Simulate real-time balance top-up in OCS inside an atomic SQLite transaction."""
    if amount_vnd <= 0:
        raise ValueError("Số tiền nạp phải lớn hơn 0.")

    with _managed_connection(db_path=db_path, autocommit_mode=True) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = _fetch_customer_row(
                conn, phone_number=phone_number, customer_id=customer_id
            )
            if not row:
                raise ValueError("Không tìm thấy khách hàng.")

            customer = _row_to_dict(row)
            real_package = get_package(customer["current_package"], conn=conn)
            pkg_price = (
                int(real_package["price_kip"])
                if real_package
                else PACKAGE_CATALOG[customer["current_package"]]["price_vnd"]
            )
            prev_balance = float(customer["remaining_balance"])
            new_balance = float(prev_balance + amount_vnd)
            new_balance_to_price = new_balance / pkg_price
            now_iso = datetime.now(timezone.utc).isoformat()

            conn.execute(
                """
                UPDATE customers
                SET remaining_balance = ?, balance_to_price = ?, last_topup_at = ?
                WHERE customer_id = ?
                """,
                (new_balance, new_balance_to_price, now_iso, customer["customer_id"]),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    return {
        "success": True,
        "message": f"Nạp thành công {amount_vnd:,.0f}đ cho thuê bao {customer['phone_number']}.",
        "customer_id": customer["customer_id"],
        "phone_number": customer["phone_number"],
        "previous_balance": prev_balance,
        "new_balance": new_balance,
        "last_topup_at": now_iso,
    }


def register_package(
    target_package: str,
    phone_number: Optional[str] = None,
    customer_id: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Register an upsell package inside an atomic SQLite transaction."""
    with _managed_connection(db_path=db_path, autocommit_mode=True) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            real_target = get_package(target_package, db_path=db_path, conn=conn)
            if real_target:
                pkg = {
                    "name": real_target["name"],
                    "price_vnd": int(real_target["price_kip"]),
                    "data_gb": float(real_target["data_gb"]),
                    "requires_5g": bool(real_target["requires_5g"]),
                    "is_active": bool(real_target["is_active"]),
                }
            elif target_package in PACKAGE_CATALOG:
                pkg = PACKAGE_CATALOG[target_package]
            else:
                raise ValueError(f"Gói cước '{target_package}' không tồn tại.")

            if not pkg.get("is_active", True):
                raise ValueError(f"Gói cước '{target_package}' đã ngừng kinh doanh.")

            row = _fetch_customer_row(
                conn, phone_number=phone_number, customer_id=customer_id
            )
            if not row:
                raise ValueError("Không tìm thấy khách hàng.")

            customer = _row_to_dict(row)
            prev_pkg = customer["current_package"]
            real_prev = get_package(prev_pkg, db_path=db_path, conn=conn)
            if real_prev:
                prev_info = {
                    "price_vnd": int(real_prev["price_kip"]),
                    "data_gb": float(real_prev["data_gb"]),
                }
            else:
                prev_info = PACKAGE_CATALOG[prev_pkg]
            prev_price = prev_info["price_vnd"]
            prev_data_gb = prev_info["data_gb"]

            if customer.get("is_blacklisted"):
                raise ValueError(
                    "Khách hàng thuộc danh sách hạn chế (Blacklist), không thể đăng ký gói."
                )
            if registered_within_24h(customer.get("last_registered_at")):
                raise ValueError(
                    "Khách hàng vừa đăng ký gói cước trong vòng 24 giờ qua, vui lòng thử lại sau."
                )
            if pkg["requires_5g"] and customer["device_5g_support"] == 0:
                raise ValueError("Thiết bị chỉ hỗ trợ 4G, không thể đăng ký gói 5G.")
            if pkg["price_vnd"] <= prev_price:
                raise ValueError("Chỉ hỗ trợ nâng cấp lên gói có giá cao hơn gói hiện tại.")
            if target_package in set(customer.get("recently_cancelled_packages") or []):
                raise ValueError(
                    "Không thể đăng ký gói cước khách hàng vừa hủy gần đây (Rule 3)."
                )
            if customer["remaining_balance"] < pkg["price_vnd"]:
                raise ValueError(
                    f"Số dư ({customer['remaining_balance']:,.0f}đ) không đủ để đăng ký "
                    f"{pkg['name']} ({pkg['price_vnd']:,}đ)."
                )

            new_balance = float(customer["remaining_balance"] - pkg["price_vnd"])
            new_balance_to_price = round(new_balance / pkg["price_vnd"], 4)
            # Research formula: data_pressure = avg_data_mb / current_package_data.
            # On immediate upgrade, avg_data_mb is unchanged while package data scales by new_gb/prev_gb.
            new_data_pressure = round(
                float(customer["data_pressure"]) * (prev_data_gb / pkg["data_gb"]), 4
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            new_data_mb = float(pkg["data_gb"] * 1024)

            conn.execute(
                """
                UPDATE customers
                SET current_package = ?, remaining_balance = ?, balance_to_price = ?,
                    data_pressure = ?, last_registered_at = ?, remaining_data_mb = ?, expiry_days = 30
                WHERE customer_id = ?
                """,
                (
                    target_package,
                    new_balance,
                    new_balance_to_price,
                    new_data_pressure,
                    now_iso,
                    new_data_mb,
                    customer["customer_id"],
                ),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    return {
        "success": True,
        "message": f"Đăng ký thành công {pkg['name']} cho thuê bao {customer['phone_number']}.",
        "customer_id": customer["customer_id"],
        "phone_number": customer["phone_number"],
        "previous_package": prev_pkg,
        "new_package": target_package,
        "price_vnd": pkg["price_vnd"],
        "remaining_balance": new_balance,
    }
