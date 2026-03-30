"""Ingest NinjaTrader Grid CSV exports into DuckDB."""

from __future__ import annotations

import hashlib
import logging
import numbers
from collections import deque
from pathlib import Path
from typing import Any, Iterator

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)

POINT_VALUES: dict[str, float] = {
    "ES": 50.0,
    "NQ": 20.0,
    "MES": 5.0,
    "MNQ": 2.0,
}

EXPECTED_COLUMNS = [
    "Instrument",
    "Action",
    "Quantity",
    "Price",
    "Time",
    "ID",
    "E/X",
    "Position",
    "Order ID",
    "Name",
    "Commission",
    "Rate",
    "Account",
    "Connection",
]

DB_PATH = Path(__file__).resolve().parent / "trades.db"
# Folder for drops — always resolved next to this file, not relative to cwd.
IMPORT_FOLDER = Path(__file__).resolve().parent / "import_folder"


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    return df[EXPECTED_COLUMNS]


def _parse_commission(val: Any) -> float:
    s = str(val).strip().replace("$", "").replace(",", "")
    if not s:
        return 0.0
    return float(s)


def _str_cell(val: Any) -> str:
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val).strip()


def normalize_account_value(val: Any) -> str:
    """
    Stable string for Account column values (broker IDs, Sim101, custom names).
    Handles pandas/CSV reading numbers as float/int so real accounts are not mangled.
    """
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in ("nan", "none", "<na>"):
            return ""
        return s
    # bool subclasses int; handle before numbers.Integral so True/False stay "True"/"False".
    if isinstance(val, bool):
        return str(val).strip()
    # numpy.integer / numpy.floating and other numeric scalars (not plain Python int/float).
    if isinstance(val, numbers.Integral):
        return str(int(val))
    if isinstance(val, numbers.Real):
        f = float(val)
        if f.is_integer():
            return str(int(f))
        return str(val).rstrip("0").rstrip(".") if "." in str(val) else str(val)
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none") else s


def _ex_kind(val: Any) -> str | None:
    """Return 'entry' or 'exit' for NinjaTrader E/X column."""
    s = str(val).strip().upper()
    if s in ("EXIT", "X") or s.startswith("EXIT"):
        return "exit"
    if s in ("ENTRY", "E") or s.startswith("ENTRY"):
        return "entry"
    return None


def _direction_from_position(position_val: Any) -> str | None:
    """Infer Long/Short: prefer LONG/SHORT keywords, else first L vs S (per spec)."""
    s = str(position_val).strip().upper()
    if not s or s in ("-", "—"):
        return None
    if "SHORT" in s:
        return "Short"
    if "LONG" in s:
        return "Long"
    if "S" in s:
        return "Short"
    if "L" in s:
        return "Long"
    return None


def _direction_from_entry_row(entry: pd.Series) -> str | None:
    """Direction for PnL: prefer Position (e.g. 1 L); else Action (some exports use Position '-')."""
    d = _direction_from_position(entry["Position"])
    if d is not None:
        return d
    action = str(entry.get("Action", "")).strip().upper()
    if action == "BUY":
        return "Long"
    if action == "SELL":
        return "Short"
    return None


def root_instrument(instrument: Any) -> str:
    return str(instrument).strip().split()[0]


def load_grid_csv(path: str | Path) -> pd.DataFrame:
    """Read a NinjaTrader Grid CSV and normalize types."""
    path = Path(path)
    # Force Account as text so broker IDs / custom names are never parsed as float.
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"Account": str})
    df = _normalize_columns(df)
    df["Account"] = df["Account"].map(normalize_account_value)
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    if df["Time"].isna().any():
        bad = df.loc[df["Time"].isna()].index.tolist()
        raise ValueError(f"Could not parse Time for row indices: {bad[:20]}")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["Commission"] = df["Commission"].map(_parse_commission)
    df["ID"] = df["ID"].map(lambda x: str(x).strip())
    return df


def _iter_trade_rows(df: pd.DataFrame) -> Iterator[tuple[pd.Series, pd.Series]]:
    """FIFO pair Entry then Exit per (Account, Instrument), time-ordered."""
    key_cols = ["Account", "Instrument"]
    df = df.sort_values(["Account", "Instrument", "Time"]).reset_index(drop=True)
    for (_, _), group in df.groupby(key_cols, sort=False):
        pending: deque[pd.Series] = deque()
        for _, row in group.iterrows():
            kind = _ex_kind(row["E/X"])
            if kind == "entry":
                pending.append(row)
            elif kind == "exit":
                if not pending:
                    logger.warning(
                        "Exit without matching entry: account=%s instrument=%s time=%s",
                        row["Account"],
                        row["Instrument"],
                        row["Time"],
                    )
                    continue
                entry = pending.popleft()
                yield entry, row
            else:
                logger.warning("Unknown E/X value %r — skipping row", row["E/X"])


def gross_pnl(
    direction: str,
    entry_price: float,
    exit_price: float,
    quantity: float,
    point_value: float,
) -> float:
    if direction == "Short":
        return (entry_price - exit_price) * point_value * quantity
    if direction == "Long":
        return (exit_price - entry_price) * point_value * quantity
    raise ValueError(f"Unknown direction: {direction}")


def trade_id_hash(account: Any, entry_fill_id: Any, exit_fill_id: Any) -> str:
    raw = f"{account}|{entry_fill_id}|{exit_fill_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_trades(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Pair fills and compute PnL. Returns (trades DataFrame, FIFO entry/exit pair count)."""
    pairs = list(_iter_trade_rows(df))
    n_fifo_pairs = len(pairs)
    rows: list[dict[str, Any]] = []
    for entry, exit_ in pairs:
        account = entry["Account"]
        instrument_full = entry["Instrument"]
        root = root_instrument(instrument_full)
        if root not in POINT_VALUES:
            logger.warning(
                "Skipping trade: unknown instrument root %r (from %r)",
                root,
                instrument_full,
            )
            continue
        point_value = POINT_VALUES[root]
        direction = _direction_from_entry_row(entry)
        if direction is None:
            logger.warning(
                "Skipping trade: cannot infer direction from Position %r Action %r",
                entry["Position"],
                entry.get("Action"),
            )
            continue
        qty = float(entry["Quantity"])
        ep = float(entry["Price"])
        xp = float(exit_["Price"])
        comm = float(entry["Commission"]) + float(exit_["Commission"])
        gp = gross_pnl(direction, ep, xp, qty, point_value)
        net = gp - comm
        et = entry["Time"]
        xt = exit_["Time"]
        if hasattr(et, "to_pydatetime"):
            et = et.to_pydatetime()
        if hasattr(xt, "to_pydatetime"):
            xt = xt.to_pydatetime()
        hold = (pd.Timestamp(xt) - pd.Timestamp(et)).total_seconds()
        account_s = normalize_account_value(account)
        tid = trade_id_hash(account_s, entry["ID"], exit_["ID"])
        rows.append(
            {
                "trade_id": tid,
                "account": account_s,
                "instrument": root,
                "direction": direction,
                "entry_time": et,
                "exit_time": xt,
                "entry_price": ep,
                "exit_price": xp,
                "quantity": qty,
                "gross_pnl": gp,
                "commission": comm,
                "net_pnl": net,
                "exit_reason": _str_cell(exit_["Name"]),
                "hold_seconds": float(hold),
            }
        )
    return pd.DataFrame(rows), n_fifo_pairs


def ensure_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS trades (
            trade_id VARCHAR PRIMARY KEY,
            account VARCHAR,
            instrument VARCHAR,
            direction VARCHAR,
            entry_time TIMESTAMP,
            exit_time TIMESTAMP,
            entry_price DOUBLE,
            exit_price DOUBLE,
            quantity DOUBLE,
            gross_pnl DOUBLE,
            commission DOUBLE,
            net_pnl DOUBLE,
            exit_reason VARCHAR,
            hold_seconds DOUBLE
        );
        """
    )


def insert_trades(con: duckdb.DuckDBPyConnection, trades: pd.DataFrame) -> int:
    """Insert trades; skip duplicates by trade_id. Returns number of rows inserted."""
    if trades.empty:
        return 0
    ensure_schema(con)
    con.register("_trades_new", trades)
    before = con.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    con.execute(
        """
        INSERT INTO trades (
            trade_id, account, instrument, direction,
            entry_time, exit_time, entry_price, exit_price, quantity,
            gross_pnl, commission, net_pnl, exit_reason, hold_seconds
        )
        SELECT
            trade_id, account, instrument, direction,
            entry_time, exit_time, entry_price, exit_price, quantity,
            gross_pnl, commission, net_pnl, exit_reason, hold_seconds
        FROM _trades_new t
        WHERE NOT EXISTS (
            SELECT 1 FROM trades x WHERE x.trade_id = t.trade_id
        );
        """
    )
    con.unregister("_trades_new")
    after = con.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    return int(after - before)


def ingest_csv(
    path: str | Path,
    db_path: str | Path | None = None,
    *,
    verbose: bool = True,
) -> int:
    """Load one NinjaTrader Grid CSV and append new trades to DuckDB. Returns insert count."""
    db_path = Path(db_path).resolve() if db_path is not None else DB_PATH.resolve()
    path = Path(path).resolve()
    df = load_grid_csv(path)
    unique_accounts = sorted(
        {normalize_account_value(x) for x in df["Account"].unique() if normalize_account_value(x)},
        key=str.lower,
    )
    print(f"[ingest] Unique Account values in CSV ({len(unique_accounts)}): {unique_accounts}")
    trades, n_fifo_pairs = build_trades(df)
    if verbose:
        print(f"[ingest] file={path}")
        print(f"  CSV rows read: {len(df)}")
        print(f"  Entry/exit pairs matched (FIFO): {n_fifo_pairs}")
        print(f"  Trades after filters (instrument/direction): {len(trades)}")
    con = duckdb.connect(str(db_path))
    try:
        inserted = insert_trades(con, trades)
    finally:
        con.close()
    if verbose:
        print(f"  Trades written to database: {inserted} (db={db_path})")
    return inserted


def ingest_paths(
    paths: list[str | Path],
    db_path: str | Path | None = None,
    *,
    verbose: bool = True,
) -> int:
    """Ingest multiple CSV files; returns total inserted rows."""
    total = 0
    for p in paths:
        total += ingest_csv(p, db_path=db_path, verbose=verbose)
    return total


if __name__ == "__main__":
    import argparse
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _script_dir = Path(__file__).resolve().parent
    print(f"Script directory (ingestor.py): {_script_dir}")
    print(f"Current working directory: {Path.cwd()}")
    print(
        f"import_folder (fixed next to script, not cwd): {IMPORT_FOLDER.resolve()} "
        f"(exists={IMPORT_FOLDER.is_dir()})"
    )
    print(
        "Note: relative CSV paths resolve from the current working directory, "
        f"not from import_folder. Use {IMPORT_FOLDER.name}\\file.csv only if cwd is the script folder."
    )

    parser = argparse.ArgumentParser(description="Ingest NinjaTrader Grid CSV into trades.db")
    parser.add_argument("csv", nargs="+", help="Path(s) to NinjaTrader Grid CSV file(s)")
    parser.add_argument(
        "--db",
        default=str(DB_PATH),
        help=f"DuckDB file (default: {DB_PATH})",
    )
    args = parser.parse_args()
    _ir = IMPORT_FOLDER.resolve()
    for raw in args.csv:
        try:
            ap = Path(raw).resolve()
            under_import = _ir == ap.parent or _ir in ap.parents
        except (OSError, ValueError):
            ap = Path(raw)
            under_import = False
        print(f"Input path {raw!r} -> {ap} (under import_folder: {under_import})")

    n = ingest_paths(args.csv, db_path=args.db, verbose=True)
    print(f"Total new trades inserted (all files): {n}", file=sys.stderr)
