"""Durable SQLite storage for the commerce provider core.

The provider owns its facts in a single SQLite database file managed with the
stdlib ``sqlite3`` module (no new dependency). Every operation opens its own
connection inside ``asyncio.to_thread``; WAL journaling plus ``BEGIN
IMMEDIATE`` serialize writers while readers stay concurrent. Explicit
transactions wrap every unit of work, and the schema is created idempotently
at startup, so state survives service restarts on the same file.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

# Column lists for the two tables an in-place rebuild recreates (see
# _admit_refunded_status). SCHEMA and the rebuild share this text, so the
# rebuilt table can never drift from the one a fresh file gets.
ORDERS_COLUMNS = """
    order_id      TEXT PRIMARY KEY,
    owner_user_id INTEGER NOT NULL,
    quote_id      TEXT NOT NULL,
    total_minor   INTEGER NOT NULL,
    currency      TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('awaiting_payment', 'processing', 'paid', 'failed', 'refunded')),
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
"""

PAYMENTS_COLUMNS = """
    payment_id    TEXT PRIMARY KEY,
    owner_user_id INTEGER NOT NULL,
    order_id      TEXT NOT NULL,
    total_minor   INTEGER NOT NULL,
    currency      TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('awaiting_payment', 'processing', 'paid', 'failed', 'refunded')),
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
"""

_REBUILD_COLUMNS = {"orders": ORDERS_COLUMNS, "payments": PAYMENTS_COLUMNS}

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS carts (
    cart_id           TEXT PRIMARY KEY,
    owner_user_id     INTEGER NOT NULL,
    version           INTEGER NOT NULL,
    ordered_order_id  TEXT,
    subtotal_minor    INTEGER NOT NULL,
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cart_lines (
    cart_id          TEXT NOT NULL REFERENCES carts(cart_id) ON DELETE CASCADE,
    line_no          INTEGER NOT NULL,
    sku_id           TEXT NOT NULL,
    name             TEXT NOT NULL,
    attributes_json  TEXT NOT NULL,
    quantity         INTEGER NOT NULL,
    unit_price_minor INTEGER NOT NULL,
    subtotal_minor   INTEGER NOT NULL,
    PRIMARY KEY (cart_id, line_no)
);

CREATE TABLE IF NOT EXISTS quotes (
    quote_id       TEXT PRIMARY KEY,
    owner_user_id  INTEGER NOT NULL,
    cart_id        TEXT NOT NULL,
    cart_version   INTEGER NOT NULL,
    lines_json     TEXT NOT NULL,
    subtotal_minor INTEGER NOT NULL,
    shipping_minor INTEGER NOT NULL,
    total_minor    INTEGER NOT NULL,
    currency       TEXT NOT NULL,
    expires_at     TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('open', 'consumed')),
    order_id       TEXT,
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders ({ORDERS_COLUMNS});

CREATE TABLE IF NOT EXISTS payments ({PAYMENTS_COLUMNS});

CREATE TABLE IF NOT EXISTS stock_deltas (
    sku_id     TEXT NOT NULL,
    order_id   TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    delta      INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (sku_id, order_id)
);

CREATE TABLE IF NOT EXISTS operations (
    request_key  TEXT PRIMARY KEY,
    owner_user_id INTEGER NOT NULL,
    kind         TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    status       TEXT NOT NULL,
    result_json  TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fault_rules (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT NOT NULL,
    mode       TEXT NOT NULL,
    target     TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dynamic_categories (
    category_key        TEXT PRIMARY KEY,
    name                TEXT NOT NULL,
    normalized_name     TEXT NOT NULL UNIQUE,
    description         TEXT NOT NULL,
    domain              TEXT NOT NULL,
    attributes_json     TEXT NOT NULL,
    variant_key         TEXT NOT NULL,
    variant_values_json TEXT NOT NULL,
    base_price_minor    INTEGER NOT NULL,
    source_query        TEXT NOT NULL,
    seq                 INTEGER NOT NULL UNIQUE,
    created_at          TEXT NOT NULL,
    brand_styles_json   TEXT
);

CREATE INDEX IF NOT EXISTS idx_carts_owner ON carts(owner_user_id);
CREATE INDEX IF NOT EXISTS idx_quotes_cart ON quotes(cart_id);
CREATE INDEX IF NOT EXISTS idx_orders_owner ON orders(owner_user_id);
CREATE INDEX IF NOT EXISTS idx_payments_order ON payments(order_id);
CREATE INDEX IF NOT EXISTS idx_stock_deltas_sku ON stock_deltas(sku_id);
CREATE INDEX IF NOT EXISTS idx_operations_owner ON operations(owner_user_id);
"""


class Database:
    """Async facade over a per-operation ``sqlite3`` connection."""

    def __init__(self, path: str, *, busy_timeout_ms: int = 5_000) -> None:
        self.path = path
        self.busy_timeout_ms = busy_timeout_ms

    def _new_connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.path,
            timeout=self.busy_timeout_ms / 1000,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA synchronous=NORMAL")
        return connection

    def _startup(self) -> None:
        connection = self._new_connection()
        try:
            connection.executescript(SCHEMA)
            # CREATE TABLE IF NOT EXISTS cannot evolve an existing file:
            # minted-category naming landed after the first deployments, so
            # older SQLite files need the column added in place (NULL keeps
            # legacy rows on the fallback naming grid).
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(dynamic_categories)")
            }
            if "brand_styles_json" not in columns:
                connection.execute(
                    "ALTER TABLE dynamic_categories ADD COLUMN brand_styles_json TEXT"
                )
            self._admit_refunded_status(connection)
        finally:
            connection.close()

    @staticmethod
    def _admit_refunded_status(connection: sqlite3.Connection) -> None:
        """Rebuild orders/payments whose CHECK predates the 'refunded' status.

        The refund mutation sets both rows to 'refunded'; the first schema
        allowed only awaiting_payment/processing/paid/failed, so EVERY refund
        failed the CHECK and surfaced as a 504 — the purchase then sat on
        "unknown" for good (live, 2026-11-30). SQLite cannot alter a CHECK in
        place: the tables are rebuilt by the book (new table, copy rows,
        drop old, rename) inside one transaction with foreign keys off and
        verified afterwards. A file already admitting 'refunded' is left
        untouched, so this is idempotent.
        """
        for table in ("orders", "payments"):
            row = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
            ).fetchone()
            if row is None or "'refunded'" in str(row["sql"]):
                continue
            connection.execute("PRAGMA foreign_keys = OFF")
            try:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    columns = _REBUILD_COLUMNS[table]
                    connection.execute(f"CREATE TABLE {table}__rebuild ({columns})")
                    connection.execute(f"INSERT INTO {table}__rebuild SELECT * FROM {table}")
                    connection.execute(f"DROP TABLE {table}")
                    connection.execute(f"ALTER TABLE {table}__rebuild RENAME TO {table}")
                    connection.execute("COMMIT")
                except BaseException:
                    with contextlib.suppress(sqlite3.Error):
                        connection.execute("ROLLBACK")
                    raise
            finally:
                connection.execute("PRAGMA foreign_keys = ON")
            broken = connection.execute("PRAGMA foreign_key_check").fetchall()
            if broken:
                raise sqlite3.IntegrityError(
                    f"{table}: foreign keys broken after rebuild: {broken[:3]}"
                )

    def _run_read(self, work: Callable[[sqlite3.Connection], T]) -> T:
        connection = self._new_connection()
        try:
            return work(connection)
        finally:
            connection.close()

    def _run_write(self, work: Callable[[sqlite3.Connection], T]) -> T:
        connection = self._new_connection()
        try:
            connection.execute("BEGIN IMMEDIATE")
            try:
                result = work(connection)
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    connection.execute("ROLLBACK")
                raise
            connection.execute("COMMIT")
            return result
        finally:
            connection.close()

    async def startup(self) -> None:
        """Create the schema (idempotent, safe across concurrent starts)."""

        await asyncio.to_thread(self._startup)

    async def read(self, work: Callable[[sqlite3.Connection], T]) -> T:
        """Run a read-only unit of work on a fresh connection."""

        return await asyncio.to_thread(self._run_read, work)

    async def write(self, work: Callable[[sqlite3.Connection], T]) -> T:
        """Run one explicit ``BEGIN IMMEDIATE`` transaction and commit it."""

        return await asyncio.to_thread(self._run_write, work)


__all__ = ["Database", "SCHEMA"]
