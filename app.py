"""Plotly Dash trading journal UI."""

from __future__ import annotations

import calendar
import json
from datetime import date, datetime
from pathlib import Path

import dash
import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, callback, dash_table, dcc, html

from metrics import compute_metrics

import logging
import threading

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from ingestor import IMPORT_FOLDER, ingest_csv, normalize_account_value

logger = logging.getLogger(__name__)

# Avoid spamming logs when the refresh interval re-runs sync_accounts with the same accounts.
_last_account_sync_fingerprint: tuple[str, ...] | None = None

DB_PATH = Path(__file__).resolve().parent / "trades.db"

INSTRUMENT_FILTER_OPTIONS = ["ES", "NQ", "MES", "MNQ"]

TABLE_COLUMNS = [
    "account",
    "instrument",
    "direction",
    "entry_time",
    "exit_time",
    "entry_price",
    "exit_price",
    "gross_pnl",
    "net_pnl",
    "exit_reason",
]

# Compact dashboard: all main charts use the same pixel height (layout + figure builders).
CHART_HEIGHT = 300
# Account / instrument comparison row: shorter than main charts so the trade list gets more room
# (15% vs CHART_HEIGHT, then a further 10% off that height).
COMPARISON_CHART_HEIGHT = int(round(CHART_HEIGHT * 0.85 * 0.9))
TRADE_TABLE_MAX_HEIGHT_PX = 250 + (CHART_HEIGHT - COMPARISON_CHART_HEIGHT)

# Dark theme (dashboard-wide)
THEME_PAGE_BG = "#0f172a"
THEME_CARD_BG = "#1e293b"
THEME_TEXT = "#e2e8f0"
THEME_BORDER = "#334155"
THEME_POS = "#16a34a"
THEME_NEG = "#dc2626"
THEME_ACCENT = "#3b82f6"
THEME_MUTED = "#94a3b8"

# Calendar heatmap columns (Mon–Sun); short labels stay horizontal on the top axis.
HEATMAP_WEEKDAY_LABELS = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]


def _apply_dark_chart_layout(fig: go.Figure) -> go.Figure:
    """Unified Plotly dark styling: paper/plot background, text, axis line/tick colors.

    Does not set ``showgrid`` so callers can keep category x-axes without vertical grid lines.
    """
    fig.update_layout(
        paper_bgcolor=THEME_CARD_BG,
        plot_bgcolor=THEME_CARD_BG,
        font=dict(color=THEME_TEXT),
        legend=dict(font=dict(color=THEME_TEXT)),
    )
    fig.update_xaxes(
        gridcolor=THEME_BORDER,
        zerolinecolor=THEME_BORDER,
        linecolor=THEME_BORDER,
        tickfont=dict(color=THEME_TEXT),
        title_font=dict(color=THEME_TEXT),
    )
    fig.update_yaxes(
        gridcolor=THEME_BORDER,
        zerolinecolor=THEME_BORDER,
        linecolor=THEME_BORDER,
        tickfont=dict(color=THEME_TEXT),
        title_font=dict(color=THEME_TEXT),
    )
    return fig


def load_trades_from_db() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        try:
            df = con.execute("SELECT * FROM trades").df()
        except Exception:
            return pd.DataFrame()
    finally:
        con.close()
    if df.empty:
        return df
    for col in ("entry_time", "exit_time"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


_import_timer_lock = threading.Lock()
_import_pending: dict[str, threading.Timer] = {}
_INGEST_DEBOUNCE_SEC = 1.25


def _run_auto_ingest(resolved_path: str) -> None:
    path = Path(resolved_path)
    if not path.is_file() or path.suffix.lower() != ".csv":
        return
    try:
        n = ingest_csv(path, verbose=True)
        logger.info("Auto-ingest: %s new trade(s) from %s", n, path.name)
    except Exception:
        logger.exception("Auto-ingest failed: %s", path)


def _schedule_auto_ingest(src_path: str) -> None:
    try:
        key = str(Path(src_path).resolve())
    except OSError:
        return
    if not key.lower().endswith(".csv"):
        return

    def _fire() -> None:
        with _import_timer_lock:
            _import_pending.pop(key, None)
        _run_auto_ingest(key)

    with _import_timer_lock:
        old = _import_pending.pop(key, None)
        if old is not None:
            old.cancel()
        t = threading.Timer(_INGEST_DEBOUNCE_SEC, _fire)
        _import_pending[key] = t
        t.start()


class ImportCsvHandler(FileSystemEventHandler):
    def on_created(self, event):
        if not event.is_directory:
            _schedule_auto_ingest(event.src_path)

    def on_modified(self, event):
        if not event.is_directory:
            _schedule_auto_ingest(event.src_path)


def start_import_folder_watcher() -> Observer:
    folder = IMPORT_FOLDER.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    observer = Observer()
    observer.schedule(ImportCsvHandler(), str(folder), recursive=False)
    observer.start()
    logger.info("Watching for CSV drops: %s", folder)
    return observer



def month_options_from_df(df: pd.DataFrame) -> list[dict[str, str]]:
    if df.empty or "exit_time" not in df.columns:
        return []
    t = pd.to_datetime(df["exit_time"])
    keys = sorted({(int(y), int(m)) for y, m in zip(t.dt.year, t.dt.month)})
    return [{"label": f"{y:04d}-{m:02d}", "value": f"{y:04d}-{m:02d}"} for y, m in keys]


def default_month_value(opts: list[dict[str, str]]) -> str | None:
    if not opts:
        return None
    return opts[-1]["value"]


def _parse_date_picker_value(val: object) -> date | None:
    if val is None or val == "":
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return datetime.strptime(s[:10], "%Y-%m-%d").date()
        except ValueError:
            return None
    return None


def filter_trades_by_exit_date_range(
    df: pd.DataFrame,
    from_d: date | None,
    to_d: date | None,
) -> pd.DataFrame:
    """Keep rows whose exit calendar date is within [from_d, to_d] when set; both None = no filter."""
    if df.empty or "exit_time" not in df.columns:
        return df
    if from_d is None and to_d is None:
        return df
    t = pd.to_datetime(df["exit_time"], errors="coerce")
    d = t.dt.date
    mask = pd.Series(True, index=df.index)
    if from_d is not None:
        mask &= d >= from_d
    if to_d is not None:
        mask &= d <= to_d
    mask &= t.notna()
    return df.loc[mask].copy()


def filter_trades_by_instruments(df: pd.DataFrame, selected: list[str] | None) -> pd.DataFrame:
    """Keep rows whose root instrument symbol is in ``selected``; empty selection → no rows."""
    if df.empty or "instrument" not in df.columns:
        return df
    if not selected:
        return df.iloc[0:0].copy()
    root = df["instrument"].astype(str).str.strip().str.split().str[0]
    return df.loc[root.isin(set(selected))].copy()


def apply_trading_filters(
    df: pd.DataFrame,
    accounts: list[str] | None,
    from_date: object,
    to_date: object,
    instruments: list[str] | None,
) -> pd.DataFrame:
    """
    AND-combine account, exit date range, and instrument filters.
    A trade must satisfy every active filter to remain.
    """
    if df.empty:
        return df
    if not accounts:
        return df.iloc[0:0].copy()
    out = df[df["account"].isin(accounts)].copy()
    out = filter_trades_by_exit_date_range(
        out,
        _parse_date_picker_value(from_date),
        _parse_date_picker_value(to_date),
    )
    out = filter_trades_by_instruments(out, instruments)
    return out


def build_calendar_heatmap(
    df: pd.DataFrame,
    year: int,
    month: int,
) -> go.Figure:
    """7 columns Mon–Sun; rows = weeks; z = daily net PnL; NaN = no trades / padding."""
    weeks = calendar.monthcalendar(year, month)
    daily: dict[str, float] = {}
    if not df.empty and "exit_time" in df.columns and "net_pnl" in df.columns:
        d = df.copy()
        # ISO strings avoid date/Timestamp key mismatches after JSON round-trips.
        d["_d"] = pd.to_datetime(d["exit_time"], errors="coerce").dt.strftime("%Y-%m-%d")
        daily = d.groupby("_d", as_index=False)["net_pnl"].sum()
        daily = {str(r["_d"]): float(r["net_pnl"]) for _, r in daily.iterrows()}

    z: list[list[float]] = []
    text: list[list[str]] = []
    hover: list[list[str]] = []
    customdata: list[list[str | None]] = []

    for week in weeks:
        rz, rt, rh, rc = [], [], [], []
        for d in week:
            if d == 0:
                rz.append(float("nan"))
                rt.append("")
                rh.append("")
                rc.append(None)
            else:
                day_dt = date(year, month, d)
                day_key = day_dt.isoformat()
                pnl = daily.get(day_key)
                if pnl is None:
                    rz.append(float("nan"))
                    rt.append(str(d))
                    rh.append(f"{day_dt.isoformat()}<br>No trades")
                    rc.append(None)
                else:
                    rz.append(pnl)
                    rt.append(str(d))
                    rh.append(f"{day_key}<br>Net PnL: {pnl:,.2f}")
                    rc.append(day_key)
        z.append(rz)
        text.append(rt)
        hover.append(rh)
        customdata.append(rc)

    z_arr = np.array(z, dtype=float)
    finite = z_arr[np.isfinite(z_arr)]
    max_abs = float(np.max(np.abs(finite))) if finite.size else 1.0
    if max_abs == 0:
        max_abs = 1.0

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=HEATMAP_WEEKDAY_LABELS,
            y=[f"Week {i + 1}" for i in range(len(weeks))],
            text=text,
            texttemplate="%{text}",
            hovertext=hover,
            hoverinfo="text",
            customdata=customdata,
            colorscale=[
                [0.0, THEME_NEG],
                [0.5, THEME_CARD_BG],
                [1.0, THEME_POS],
            ],
            zmid=0,
            zmin=-max_abs,
            zmax=max_abs,
            showscale=True,
            colorbar=dict(
                title=dict(text="Net PnL", font=dict(color=THEME_TEXT)),
                tickfont=dict(color=THEME_TEXT),
                bgcolor=THEME_CARD_BG,
                bordercolor=THEME_BORDER,
            ),
            textfont=dict(color=THEME_TEXT, size=11, family="Segoe UI, system-ui, sans-serif"),
            # Small gaps between tiles; axis grid is off so lines do not paint over day numbers.
            xgap=2,
            ygap=2,
        )
    )
    fig.update_layout(
        title=dict(
            text=(
                f"{year:04d}-{month:02d} daily net PnL"
                f"<br><span style='font-size:11px;color:{THEME_MUTED};line-height:1.5'>"
                "Each cell = sum of net PnL for exits on that calendar day · Gray = no exits</span>"
            ),
            x=0,
            xanchor="left",
            font=dict(color=THEME_TEXT),
            pad=dict(b=14),
        ),
        xaxis_side="top",
        height=CHART_HEIGHT,
        # Title is two lines; short Mo–Su ticks are horizontal below title.
        margin=dict(l=48, r=12, t=92, b=36),
        plot_bgcolor=THEME_CARD_BG,
        paper_bgcolor=THEME_CARD_BG,
        font=dict(color=THEME_TEXT),
        yaxis_autorange="reversed",
        dragmode=False,
    )
    # Heatmap text sits in cell centers; default axis grids draw on top and cross the digits.
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        tickangle=0,
        tickfont=dict(color=THEME_TEXT),
        linecolor=THEME_BORDER,
        showline=True,
        mirror=False,
    )
    fig.update_yaxes(
        showgrid=False,
        zeroline=False,
        tickfont=dict(color=THEME_TEXT),
        linecolor=THEME_BORDER,
        showline=True,
        mirror=False,
    )
    return fig


def trades_to_table_records(df: pd.DataFrame) -> list[dict]:
    if df.empty:
        return []
    out = df[TABLE_COLUMNS].copy()
    for col in ("entry_time", "exit_time"):
        out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d %H:%M:%S")
    for col in ("entry_price", "exit_price", "gross_pnl", "net_pnl"):
        out[col] = out[col].map(lambda x: round(float(x), 2))
    return out.to_dict("records")


def parse_month(s: str | None) -> tuple[int, int] | None:
    if not s:
        return None
    try:
        y, m = s.split("-")
        return int(y), int(m)
    except (ValueError, AttributeError):
        return None


def _day_iso_from_heatmap_click(point: dict, month_val: str | None) -> str | None:
    """Resolve YYYY-MM-DD from a heatmap click. Plotly often omits customdata or z on heatmap clicks."""
    cd = point.get("customdata")
    if isinstance(cd, (list, tuple)) and len(cd) == 1:
        cd = cd[0]
    if cd is not None and not (isinstance(cd, float) and np.isnan(cd)):
        s = str(cd).strip()
        if s and s.lower() != "none":
            return s

    parsed = parse_month(month_val)
    if not parsed:
        return None
    year, month = parsed
    weeks = calendar.monthcalendar(year, month)
    n_cols = len(HEATMAP_WEEKDAY_LABELS)

    week_i: int | None = None
    day_j: int | None = None

    pi = point.get("pointIndex")
    if pi is not None:
        if isinstance(pi, (list, tuple)) and len(pi) >= 2:
            week_i, day_j = int(pi[0]), int(pi[1])
        elif isinstance(pi, (int, float)) and not isinstance(pi, bool):
            idx = int(pi)
            week_i = idx // n_cols
            day_j = idx % n_cols

    y_lab = point.get("y")
    x_lab = point.get("x")
    if week_i is None or day_j is None:
        if y_lab is None or x_lab is None:
            return None
        if isinstance(x_lab, (int, float)) and not isinstance(x_lab, bool):
            day_j = int(x_lab)
            if not (0 <= day_j <= 6):
                return None
        else:
            x_str = str(x_lab).strip()
            try:
                day_j = HEATMAP_WEEKDAY_LABELS.index(x_str)
            except ValueError:
                return None
        if isinstance(y_lab, (int, float)) and not isinstance(y_lab, bool):
            week_i = int(y_lab)
        else:
            y_str = str(y_lab).strip()
            if not y_str.lower().startswith("week"):
                return None
            try:
                week_i = int(y_str.split()[-1]) - 1
            except (ValueError, IndexError):
                return None

    if week_i is None or day_j is None:
        return None
    if week_i < 0 or week_i >= len(weeks) or not (0 <= day_j <= 6):
        return None
    d = weeks[week_i][day_j]
    if d == 0:
        return None
    day_iso = date(year, month, d).isoformat()

    z = point.get("z")
    if z is not None:
        try:
            zf = float(z)
        except (TypeError, ValueError):
            return day_iso
        if np.isnan(zf):
            return None
    return day_iso


def build_cumulative_pnl_figure(df: pd.DataFrame, accounts: list[str]) -> go.Figure:
    """One line per account: cumulative net PnL vs exit time (chronological per account)."""
    palette = px.colors.qualitative.Plotly + px.colors.qualitative.Dark2 + px.colors.qualitative.Set2
    fig = go.Figure()
    if df.empty or not accounts:
        fig.update_layout(
            title=dict(text=""),
            xaxis_title="Exit time",
            yaxis_title="Cumulative net PnL",
            height=CHART_HEIGHT,
            margin=dict(l=44, r=28, t=28, b=40),
        )
        _apply_dark_chart_layout(fig)
        fig.update_xaxes(showgrid=True)
        fig.update_yaxes(showgrid=True)
        return fig
    df = df.copy()
    df["account"] = df["account"].astype(str)
    acc_sel = [str(a) for a in accounts]
    df["exit_time"] = pd.to_datetime(df["exit_time"], errors="coerce")
    df["net_pnl"] = pd.to_numeric(df["net_pnl"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["exit_time"])
    for i, acc in enumerate(sorted(a for a in acc_sel if a in set(df["account"].unique()))):
        sub = df[df["account"] == acc].sort_values("exit_time")
        if sub.empty:
            continue
        y = sub["net_pnl"].cumsum()
        color = palette[i % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=sub["exit_time"],
                y=y,
                mode="lines",
                name=str(acc),
                line=dict(width=2, color=color, shape="spline", smoothing=0.8),
                hovertemplate="%{name}<br>%{x|%Y-%m-%d %H:%M:%S}<br>Cum: %{y:,.2f}<extra></extra>",
            )
        )
    # Section title is html.H4 only; layout title text is empty. Legend is vertical on the
    # right so a long horizontal legend does not cover the axes when many accounts are checked.
    fig.update_layout(
        title=dict(text=""),
        xaxis_title="Exit time",
        yaxis_title="Cumulative net PnL",
        hovermode="x unified",
        height=CHART_HEIGHT,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            x=1.01,
            xanchor="left",
            font=dict(size=9, color=THEME_TEXT),
        ),
        margin=dict(l=48, r=100, t=24, b=40),
    )
    _apply_dark_chart_layout(fig)
    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=True)
    return fig


def build_account_comparison_figure(df: pd.DataFrame, accounts: list[str]) -> go.Figure:
    """One bar per account: total net PnL in dollars (filtered trades)."""
    empty_layout = dict(
        title=dict(text=""),
        xaxis_title="Account",
        yaxis_title="Total net PnL ($)",
        height=COMPARISON_CHART_HEIGHT,
        margin=dict(l=48, r=28, t=24, b=40),
    )

    def _zero_line(fig: go.Figure) -> None:
        fig.add_hline(y=0, line_width=1.5, line_color=THEME_BORDER, layer="below")

    fig = go.Figure()
    if df.empty or not accounts:
        fig.update_layout(**empty_layout)
        _zero_line(fig)
        fig.update_yaxes(showgrid=True, zeroline=False)
        fig.update_xaxes(showgrid=False)
        return _apply_dark_chart_layout(fig)

    d = df.copy()
    d["account"] = d["account"].astype(str)
    d["net_pnl"] = pd.to_numeric(d["net_pnl"], errors="coerce").fillna(0.0)
    present = set(d["account"].unique())
    acc_ordered = [str(a) for a in accounts if str(a) in present]
    if not acc_ordered:
        fig.update_layout(**empty_layout)
        _zero_line(fig)
        fig.update_yaxes(showgrid=True, zeroline=False)
        fig.update_xaxes(showgrid=False)
        return _apply_dark_chart_layout(fig)

    totals = [float(d.loc[d["account"] == acc, "net_pnl"].sum()) for acc in acc_ordered]
    colors = [THEME_POS if t >= 0 else THEME_NEG for t in totals]
    text_labels = [f"${t:,.2f}" for t in totals]

    fig.add_trace(
        go.Bar(
            x=acc_ordered,
            y=totals,
            marker_color=colors,
            text=text_labels,
            textposition="auto",
            textfont=dict(color=THEME_TEXT, size=12),
            hovertemplate="<b>%{x}</b><br>Total net PnL: $%{y:,.2f}<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        title=dict(text=""),
        xaxis_title="Account",
        yaxis_title="Total net PnL ($)",
        hovermode="x unified",
        height=COMPARISON_CHART_HEIGHT,
        margin=dict(l=48, r=28, t=24, b=40),
        bargap=0.25,
    )
    _zero_line(fig)
    fig.update_yaxes(showgrid=True, zeroline=False)
    fig.update_xaxes(showgrid=False, type="category")
    return _apply_dark_chart_layout(fig)


def build_instrument_comparison_figure(df: pd.DataFrame) -> go.Figure:
    """One bar per root instrument (ES, NQ, MES, MNQ): total net PnL for filtered trades."""
    def _zero_line(fig: go.Figure) -> None:
        fig.add_hline(y=0, line_width=1.5, line_color=THEME_BORDER, layer="below")

    instruments_order = list(INSTRUMENT_FILTER_OPTIONS)
    fig = go.Figure()

    if df.empty or "net_pnl" not in df.columns or "instrument" not in df.columns:
        totals = [0.0] * len(instruments_order)
    else:
        d = df.copy()
        d["net_pnl"] = pd.to_numeric(d["net_pnl"], errors="coerce").fillna(0.0)
        root = d["instrument"].astype(str).str.strip().str.split().str[0]
        d["_root"] = root
        by_root = d.groupby("_root", as_index=False)["net_pnl"].sum()
        pmap = {str(r["_root"]): float(r["net_pnl"]) for _, r in by_root.iterrows()}
        totals = [float(pmap.get(sym, 0.0)) for sym in instruments_order]

    colors = [THEME_POS if t >= 0 else THEME_NEG for t in totals]
    text_labels = [f"${t:,.2f}" for t in totals]

    fig.add_trace(
        go.Bar(
            x=instruments_order,
            y=totals,
            marker_color=colors,
            text=text_labels,
            textposition="auto",
            textfont=dict(color=THEME_TEXT, size=12),
            hovertemplate="<b>%{x}</b><br>Total net PnL: $%{y:,.2f}<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        title=dict(text=""),
        xaxis_title="Instrument",
        yaxis_title="Total net PnL ($)",
        hovermode="x unified",
        height=COMPARISON_CHART_HEIGHT,
        margin=dict(l=48, r=28, t=24, b=40),
        bargap=0.25,
    )
    _zero_line(fig)
    fig.update_yaxes(showgrid=True, zeroline=False)
    fig.update_xaxes(showgrid=False, type="category", categoryorder="array", categoryarray=instruments_order)
    return _apply_dark_chart_layout(fig)


def build_trade_pnl_figure(df: pd.DataFrame) -> go.Figure:
    """One bar per filtered trade: x = sequential trade number 1…n (by exit time), y = net PnL."""
    empty_layout = dict(
        title=dict(text=""),
        xaxis_title="Trade number",
        yaxis_title="Net profit ($)",
        height=CHART_HEIGHT,
        margin=dict(l=48, r=28, t=24, b=40),
    )

    def _zero_line(fig: go.Figure) -> None:
        fig.add_hline(y=0, line_width=1.5, line_color=THEME_BORDER, layer="below")

    fig = go.Figure()
    if df.empty or "net_pnl" not in df.columns or "exit_time" not in df.columns:
        fig.update_layout(**empty_layout)
        _zero_line(fig)
        fig.update_yaxes(showgrid=True, zeroline=False)
        fig.update_xaxes(showgrid=False)
        return _apply_dark_chart_layout(fig)

    d = df.copy()
    d["exit_time"] = pd.to_datetime(d["exit_time"], errors="coerce")
    d["net_pnl"] = pd.to_numeric(d["net_pnl"], errors="coerce").fillna(0.0)
    d = d.sort_values("exit_time", kind="mergesort").dropna(subset=["exit_time"])
    if d.empty:
        fig.update_layout(**empty_layout)
        _zero_line(fig)
        fig.update_yaxes(showgrid=True, zeroline=False)
        fig.update_xaxes(showgrid=False)
        return _apply_dark_chart_layout(fig)

    n = len(d)
    d = d.reset_index(drop=True)
    d["trade_num"] = np.arange(1, n + 1, dtype=int)

    y = d["net_pnl"].astype(float).tolist()
    x = d["trade_num"].tolist()
    exit_str = d["exit_time"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    colors = [THEME_POS if v >= 0 else THEME_NEG for v in y]
    text = [f"${v:,.2f}" for v in y]

    cdata = np.column_stack([exit_str, d["trade_num"].astype(int)])
    fig.add_trace(
        go.Bar(
            x=x,
            y=y,
            marker_color=colors,
            marker_line=dict(width=0),
            text=text,
            textposition="auto",
            insidetextfont=dict(color=THEME_TEXT, size=10),
            outsidetextfont=dict(color=THEME_TEXT, size=10),
            customdata=cdata,
            hovertemplate=(
                "Trade %{customdata[1]:.0f}<br>"
                "Exit: %{customdata[0]}<br>"
                "Net PnL: $%{y:,.2f}<extra></extra>"
            ),
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(text=""),
        xaxis_title="Trade number",
        yaxis_title="Net profit ($)",
        hovermode="closest",
        height=CHART_HEIGHT,
        margin=dict(l=48, r=28, t=24, b=40),
        bargap=0.12,
    )
    _zero_line(fig)
    fig.update_yaxes(showgrid=True, zeroline=False)
    dtick = max(1, n // 15) if n > 15 else 1
    fig.update_xaxes(
        type="linear",
        showgrid=True,
        tickmode="linear",
        tick0=1,
        dtick=dtick,
        tickformat="d",
        range=[0.5, n + 0.5],
        title="Trade number",
    )
    return _apply_dark_chart_layout(fig)


app = Dash(__name__)
app.title = "Trading Journal · Avg R in summary"

app.index_string = f"""
<!DOCTYPE html>
<html>
    <head>
        {{%metas%}}
        <title>{{%title%}}</title>
        {{%favicon%}}
        {{%css%}}
        <style>
        html, body {{
            background-color: {THEME_PAGE_BG} !important;
            color: {THEME_TEXT};
            margin: 0;
        }}
        .dash-checklist label,
        #account-checklist label,
        #instrument-checklist label {{
            color: {THEME_TEXT} !important;
        }}
        /* Dash 4+ DatePickerSingle (.dash-datepicker uses color:inherit → body text was too faint on white) */
        .dash-datepicker,
        .dash-datepicker-input-wrapper,
        .dash-datepicker-input {{
            color: #000000 !important;
            -webkit-text-fill-color: #000000 !important;
        }}
        .dash-datepicker,
        .dash-datepicker-input-wrapper {{
            background: #ffffff !important;
            background-color: #ffffff !important;
        }}
        .dash-datepicker-input::placeholder {{
            color: #64748b !important;
        }}
        /* Older Dash / react-dates builds */
        .DateInput_input, .SingleDatePickerInput_input {{
            background-color: #ffffff !important;
            color: #000000 !important;
            -webkit-text-fill-color: #000000 !important;
            border: 1px solid {THEME_BORDER} !important;
            border-radius: 6px;
        }}
        .SingleDatePicker_picker, .CalendarMonth, .DayPicker {{
            background-color: {THEME_CARD_BG} !important;
            color: {THEME_TEXT} !important;
        }}
        .CalendarMonth_caption, .DayPicker_weekHeader_li small {{
            color: {THEME_TEXT} !important;
        }}
        .CalendarDay__default {{
            border-color: {THEME_BORDER} !important;
            color: {THEME_TEXT} !important;
        }}
        .CalendarDay__selected, .CalendarDay__selected:hover {{
            background: {THEME_ACCENT} !important;
            border-color: {THEME_ACCENT} !important;
            color: #fff !important;
        }}
        /* dcc.Dropdown (react-select) */
        .Select-control, .css-1pahdxg-control, .css-13cymwt-control {{
            background-color: {THEME_CARD_BG} !important;
            border-color: {THEME_BORDER} !important;
            min-height: 36px;
        }}
        .Select-value-label, .Select-placeholder, .css-1dimb5e-singleValue,
        .css-1jqq78o-placeholder {{
            color: {THEME_TEXT} !important;
        }}
        .Select-menu-outer, .css-26l3qy-menu {{
            background-color: {THEME_CARD_BG} !important;
            border: 1px solid {THEME_BORDER} !important;
        }}
        .Select-option, .css-d7l1ni-option, .css-9gakcf-option {{
            background-color: {THEME_CARD_BG} !important;
            color: {THEME_TEXT} !important;
        }}
        .Select-option.is-focused, .css-d7l1ni-option:active {{
            background-color: {THEME_BORDER} !important;
        }}
        /* Dash 4+ dcc.Dropdown: .dash-dropdown uses color:inherit (same faint text on white) */
        #month-dropdown.dash-dropdown,
        .month-dropdown-calendar.dash-dropdown {{
            color: #000000 !important;
            -webkit-text-fill-color: #000000 !important;
            background: #ffffff !important;
        }}
        #month-dropdown .dash-dropdown-value,
        #month-dropdown .dash-dropdown-value *,
        .month-dropdown-calendar .dash-dropdown-value,
        .month-dropdown-calendar .dash-dropdown-value * {{
            color: #000000 !important;
            -webkit-text-fill-color: #000000 !important;
        }}
        #month-dropdown .dash-dropdown-placeholder {{
            color: #64748b !important;
        }}
        #month-dropdown .dash-dropdown-trigger-icon {{
            color: #334155 !important;
            fill: #334155 !important;
        }}
        /* Older react-select builds */
        #month-dropdown [class*="control"],
        #month-dropdown [class*="Control"],
        .month-dropdown-calendar [class*="control"],
        .month-dropdown-calendar [class*="Control"] {{
            background-color: #ffffff !important;
            border-color: {THEME_BORDER} !important;
        }}
        #month-dropdown [class*="singleValue"],
        #month-dropdown [class*="SingleValue"],
        #month-dropdown [class*="placeholder"],
        #month-dropdown [class*="ValueContainer"],
        #month-dropdown input,
        #month-dropdown [class*="ValueContainer"] *,
        .month-dropdown-calendar [class*="singleValue"],
        .month-dropdown-calendar [class*="SingleValue"],
        .month-dropdown-calendar [class*="placeholder"],
        .month-dropdown-calendar [class*="ValueContainer"],
        .month-dropdown-calendar input,
        .month-dropdown-calendar [class*="ValueContainer"] * {{
            color: #000000 !important;
            -webkit-text-fill-color: #000000 !important;
        }}
        #month-dropdown [class*="indicatorContainer"] svg,
        #month-dropdown [class*="DropdownIndicator"] svg,
        .month-dropdown-calendar [class*="indicatorContainer"] svg,
        .month-dropdown-calendar [class*="DropdownIndicator"] svg {{
            fill: #334155 !important;
        }}
        </style>
    </head>
    <body>
        {{%app_entry%}}
        <footer>
            {{%config%}}
            {{%scripts%}}
            {{%renderer%}}
        </footer>
    </body>
</html>
"""

_CHART_GRAPH_STYLE = {"height": f"{CHART_HEIGHT}px", "minHeight": f"{CHART_HEIGHT}px"}
_COMPARISON_CHART_GRAPH_STYLE = {
    "height": f"{COMPARISON_CHART_HEIGHT}px",
    "minHeight": f"{COMPARISON_CHART_HEIGHT}px",
}
_FILTER_BOX_STYLE = {
    "padding": "8px 10px",
    "border": f"1px solid {THEME_BORDER}",
    "borderRadius": "8px",
    "marginBottom": "8px",
    "flexShrink": 0,
    "backgroundColor": THEME_CARD_BG,
    "color": THEME_TEXT,
}
_CHART_PANEL_STYLE = {
    "padding": "6px 8px",
    "border": f"1px solid {THEME_BORDER}",
    "borderRadius": "8px",
    "backgroundColor": THEME_CARD_BG,
    "minHeight": 0,
    "display": "flex",
    "flexDirection": "column",
    "color": THEME_TEXT,
}
_BUTTON_STYLE = {
    "fontSize": "12px",
    "padding": "4px 10px",
    "backgroundColor": THEME_CARD_BG,
    "color": THEME_TEXT,
    "border": f"1px solid {THEME_BORDER}",
    "borderRadius": "6px",
    "cursor": "pointer",
}

app.layout = html.Div(
    className="app-root",
    style={
        "fontFamily": "system-ui, sans-serif",
        "padding": "10px 12px",
        "boxSizing": "border-box",
        "height": "100vh",
        "maxWidth": "100%",
        "display": "flex",
        "flexDirection": "column",
        "overflow": "hidden",
        "backgroundColor": THEME_PAGE_BG,
        "color": THEME_TEXT,
    },
    children=[
        html.H2(
            "Trading Journal",
            style={
                "margin": "0 0 6px 0",
                "fontSize": "1.35rem",
                "flexShrink": 0,
                "color": THEME_TEXT,
            },
        ),
        html.Div(
            style={
                "display": "flex",
                "flexDirection": "row",
                "flex": "1 1 auto",
                "minHeight": 0,
                "gap": "12px",
                "alignItems": "stretch",
            },
            children=[
                html.Div(
                    style={
                        "flex": "0 0 55%",
                        "maxWidth": "55%",
                        "minWidth": 0,
                        "display": "flex",
                        "flexDirection": "column",
                        "minHeight": 0,
                    },
                    children=[
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Label("Accounts", style={"fontWeight": "600", "color": THEME_TEXT}),
                                        html.Button(
                                            "Select all",
                                            id="account-select-all",
                                            n_clicks=0,
                                            style=_BUTTON_STYLE,
                                        ),
                                        html.Button(
                                            "Clear all",
                                            id="account-clear-all",
                                            n_clicks=0,
                                            style=_BUTTON_STYLE,
                                        ),
                                    ],
                                    style={"display": "flex", "alignItems": "center", "gap": "8px", "flexWrap": "wrap"},
                                ),
                                dcc.Checklist(
                                    id="account-checklist",
                                    options=[],
                                    value=[],
                                    inline=True,
                                    style={"marginTop": "6px", "color": THEME_TEXT},
                                    labelStyle={"color": THEME_TEXT},
                                    inputStyle={"marginRight": "6px", "marginLeft": "10px"},
                                ),
                            ],
                            style=_FILTER_BOX_STYLE,
                        ),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Div(
                                            [
                                                html.Label(
                                                    "From date",
                                                    style={
                                                        "fontWeight": "600",
                                                        "display": "block",
                                                        "marginBottom": "2px",
                                                        "color": THEME_TEXT,
                                                    },
                                                ),
                                                dcc.DatePickerSingle(
                                                    id="date-from",
                                                    date=None,
                                                    display_format="YYYY-MM-DD",
                                                    clearable=True,
                                                ),
                                            ],
                                            style={"display": "inline-block", "marginRight": "16px", "verticalAlign": "top"},
                                        ),
                                        html.Div(
                                            [
                                                html.Label(
                                                    "To date",
                                                    style={
                                                        "fontWeight": "600",
                                                        "display": "block",
                                                        "marginBottom": "2px",
                                                        "color": THEME_TEXT,
                                                    },
                                                ),
                                                dcc.DatePickerSingle(
                                                    id="date-to",
                                                    date=None,
                                                    display_format="YYYY-MM-DD",
                                                    clearable=True,
                                                ),
                                            ],
                                            style={"display": "inline-block", "marginRight": "12px", "verticalAlign": "top"},
                                        ),
                                        html.Button(
                                            "Clear date range",
                                            id="clear-date-range",
                                            n_clicks=0,
                                            style={**_BUTTON_STYLE, "alignSelf": "flex-end", "marginBottom": "2px"},
                                        ),
                                    ],
                                    style={
                                        "display": "flex",
                                        "flexDirection": "row",
                                        "flexWrap": "wrap",
                                        "alignItems": "flex-end",
                                        "gap": "6px",
                                        "minWidth": 0,
                                    },
                                ),
                                html.Div(
                                    [
                                        html.Div(
                                            [
                                                html.Label("Instruments", style={"fontWeight": "600", "color": THEME_TEXT}),
                                                html.Button(
                                                    "Select all",
                                                    id="instrument-select-all",
                                                    n_clicks=0,
                                                    style=_BUTTON_STYLE,
                                                ),
                                                html.Button(
                                                    "Clear all",
                                                    id="instrument-clear-all",
                                                    n_clicks=0,
                                                    style=_BUTTON_STYLE,
                                                ),
                                            ],
                                            style={"display": "flex", "alignItems": "center", "gap": "8px", "flexWrap": "wrap"},
                                        ),
                                        dcc.Checklist(
                                            id="instrument-checklist",
                                            options=[{"label": sym, "value": sym} for sym in INSTRUMENT_FILTER_OPTIONS],
                                            value=list(INSTRUMENT_FILTER_OPTIONS),
                                            inline=True,
                                            style={"marginTop": "6px", "color": THEME_TEXT},
                                            labelStyle={"color": THEME_TEXT},
                                            inputStyle={"marginRight": "6px", "marginLeft": "10px"},
                                        ),
                                    ],
                                    style={
                                        "minWidth": 0,
                                    },
                                ),
                            ],
                            style={
                                "display": "grid",
                                "gridTemplateColumns": "minmax(0, 55fr) minmax(0, 45fr)",
                                "alignItems": "start",
                                "gap": "12px",
                                "padding": "8px 10px",
                                "border": f"1px solid {THEME_BORDER}",
                                "borderRadius": "8px",
                                "marginBottom": "8px",
                                "flexShrink": 0,
                                "backgroundColor": THEME_CARD_BG,
                                "color": THEME_TEXT,
                            },
                        ),
                        html.Div(
                            [
                                html.Label(
                                    "Calendar month",
                                    style={"fontWeight": "600", "marginRight": "8px", "color": THEME_TEXT},
                                ),
                                dcc.Dropdown(
                                    id="month-dropdown",
                                    className="month-dropdown-calendar",
                                    options=[],
                                    value=None,
                                    clearable=False,
                                    style={"width": "min(100%, 200px)", "minWidth": "140px"},
                                ),
                                html.Button(
                                    "Clear day filter",
                                    id="clear-day",
                                    n_clicks=0,
                                    style={**_BUTTON_STYLE, "marginLeft": "8px"},
                                ),
                            ],
                            style={
                                "display": "flex",
                                "alignItems": "center",
                                "flexWrap": "wrap",
                                "gap": "6px",
                                "padding": "8px 10px",
                                "border": f"1px solid {THEME_BORDER}",
                                "borderRadius": "8px",
                                "marginBottom": "8px",
                                "flexShrink": 0,
                                "backgroundColor": THEME_CARD_BG,
                                "color": THEME_TEXT,
                            },
                        ),
                        html.Div(
                            id="trades-section",
                            style={
                                "flex": "1 1 auto",
                                "minHeight": 0,
                                "display": "flex",
                                "flexDirection": "column",
                                "overflow": "hidden",
                                "padding": "8px 10px",
                                "border": f"1px solid {THEME_BORDER}",
                                "borderRadius": "8px",
                                "backgroundColor": THEME_CARD_BG,
                                "color": THEME_TEXT,
                            },
                            children=[
                                html.H4(
                                    "Trades",
                                    style={
                                        "margin": "0 0 6px 0",
                                        "fontSize": "1rem",
                                        "flexShrink": 0,
                                        "color": THEME_TEXT,
                                    },
                                ),
                                html.Div(
                                    [
                                        html.Div(
                                            [
                                                html.H4(
                                                    "Account comparison",
                                                    style={
                                                        "margin": "0 0 4px 0",
                                                        "fontSize": "0.95rem",
                                                        "fontWeight": "600",
                                                        "color": THEME_TEXT,
                                                    },
                                                ),
                                                dcc.Graph(
                                                    id="account-comparison-chart",
                                                    figure=build_account_comparison_figure(pd.DataFrame(), []),
                                                    config={"displayModeBar": False},
                                                    style=_COMPARISON_CHART_GRAPH_STYLE,
                                                ),
                                            ],
                                            style={
                                                **_CHART_PANEL_STYLE,
                                                "flex": "1 1 50%",
                                                "minWidth": 0,
                                            },
                                        ),
                                        html.Div(
                                            [
                                                html.H4(
                                                    "Instrument comparison",
                                                    style={
                                                        "margin": "0 0 4px 0",
                                                        "fontSize": "0.95rem",
                                                        "fontWeight": "600",
                                                        "color": THEME_TEXT,
                                                    },
                                                ),
                                                dcc.Graph(
                                                    id="instrument-comparison-chart",
                                                    figure=build_instrument_comparison_figure(pd.DataFrame()),
                                                    config={"displayModeBar": False},
                                                    style=_COMPARISON_CHART_GRAPH_STYLE,
                                                ),
                                            ],
                                            style={
                                                **_CHART_PANEL_STYLE,
                                                "flex": "1 1 50%",
                                                "minWidth": 0,
                                            },
                                        ),
                                    ],
                                    style={
                                        "display": "flex",
                                        "flexDirection": "row",
                                        "gap": "8px",
                                        "flexShrink": 0,
                                        "marginBottom": "8px",
                                        "minWidth": 0,
                                    },
                                ),
                                html.Div(
                                    style={
                                        "flex": "1 1 auto",
                                        "minHeight": 0,
                                        "maxHeight": f"{TRADE_TABLE_MAX_HEIGHT_PX}px",
                                        "overflow": "auto",
                                    },
                                    children=[
                                        dash_table.DataTable(
                                            id="trades-table",
                                            columns=[{"name": c.replace("_", " ").title(), "id": c} for c in TABLE_COLUMNS],
                                            data=[],
                                            page_size=15,
                                            sort_action="native",
                                            filter_action="none",
                                            style_table={"overflowX": "auto"},
                                            style_cell={
                                                "textAlign": "left",
                                                "padding": "8px",
                                                "minWidth": "80px",
                                                "backgroundColor": THEME_CARD_BG,
                                                "color": THEME_TEXT,
                                                "border": f"1px solid {THEME_BORDER}",
                                            },
                                            style_header={
                                                "fontWeight": "bold",
                                                "backgroundColor": THEME_PAGE_BG,
                                                "color": THEME_TEXT,
                                                "border": f"1px solid {THEME_BORDER}",
                                            },
                                            style_data_conditional=[
                                                {
                                                    "if": {"column_id": "net_pnl", "filter_query": "{net_pnl} > 0"},
                                                    "color": THEME_POS,
                                                    "fontWeight": "500",
                                                },
                                                {
                                                    "if": {"column_id": "net_pnl", "filter_query": "{net_pnl} < 0"},
                                                    "color": THEME_NEG,
                                                    "fontWeight": "500",
                                                },
                                            ],
                                            css=[
                                                {
                                                    "selector": ".previous-next-container button",
                                                    "rule": f"background-color: {THEME_CARD_BG}; color: {THEME_TEXT}; border: 1px solid {THEME_BORDER}; border-radius: 4px;",
                                                },
                                                {
                                                    "selector": ".page-number",
                                                    "rule": f"color: {THEME_TEXT};",
                                                },
                                            ],
                                        ),
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),
                html.Div(
                    style={
                        "flex": "0 0 45%",
                        "maxWidth": "45%",
                        "minWidth": 0,
                        "display": "flex",
                        "flexDirection": "column",
                        "minHeight": 0,
                        "gap": "8px",
                    },
                    children=[
                        html.Div(
                            id="stats-bar",
                            style={"flexShrink": 0, "minHeight": 0},
                        ),
                        html.Div(
                            style={
                                "display": "grid",
                                "gridTemplateColumns": "minmax(0, 55fr) minmax(0, 45fr)",
                                "gridTemplateRows": "auto minmax(0, 1fr)",
                                "gap": "8px",
                                "flex": "1 1 auto",
                                "minHeight": 0,
                            },
                            children=[
                                html.Div(
                                    [
                                        html.H4(
                                            "Trade PnL",
                                            style={
                                                "margin": "0 0 4px 0",
                                                "fontSize": "0.95rem",
                                                "fontWeight": "600",
                                                "color": THEME_TEXT,
                                            },
                                        ),
                                        dcc.Graph(
                                            id="trade-pnl-chart",
                                            figure=build_trade_pnl_figure(pd.DataFrame()),
                                            config={"displayModeBar": False},
                                            style={**_CHART_GRAPH_STYLE, "width": "100%"},
                                        ),
                                    ],
                                    style={**_CHART_PANEL_STYLE, "gridColumn": "1 / -1"},
                                ),
                                html.Div(
                                    [
                                        html.H4(
                                            "Cumulative net PnL by account",
                                            style={
                                                "margin": "0 0 4px 0",
                                                "fontSize": "0.95rem",
                                                "fontWeight": "600",
                                                "color": THEME_TEXT,
                                            },
                                        ),
                                        dcc.Graph(
                                            id="cumulative-pnl-chart",
                                            figure=build_cumulative_pnl_figure(pd.DataFrame(), []),
                                            config={"displayModeBar": False},
                                            style=_CHART_GRAPH_STYLE,
                                        ),
                                    ],
                                    style=_CHART_PANEL_STYLE,
                                ),
                                html.Div(
                                    [
                                        dcc.Graph(
                                            id="calendar-heatmap",
                                            figure=go.Figure(),
                                            config={"displayModeBar": False},
                                            style=_CHART_GRAPH_STYLE,
                                        ),
                                    ],
                                    style=_CHART_PANEL_STYLE,
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        dcc.Store(id="trades-store", data=None),
        dcc.Store(id="account-filter-store", data=None),
        dcc.Store(id="selected-day", data=None),
        dcc.Store(id="clientside-scroll-store", data=None),
        dcc.Interval(id="refresh-interval", interval=5000, n_intervals=0),
    ],
)


app.clientside_callback(
    """
    function(day) {
        if (!day) {
            return window.dash_clientside.no_update;
        }
        const el = document.getElementById('trades-section');
        if (el) {
            setTimeout(function() {
                el.scrollIntoView({behavior: 'smooth', block: 'start'});
            }, 120);
        }
        return window.dash_clientside.no_update;
    }
    """,
    Output("clientside-scroll-store", "data"),
    Input("selected-day", "data"),
)


@callback(
    Output("date-from", "date"),
    Output("date-to", "date"),
    Input("clear-date-range", "n_clicks"),
    prevent_initial_call=True,
)
def clear_exit_date_range(_n: int) -> tuple[None, None]:
    return None, None


@callback(
    Output("account-checklist", "value", allow_duplicate=True),
    Input("account-select-all", "n_clicks"),
    Input("account-clear-all", "n_clicks"),
    State("account-checklist", "options"),
    prevent_initial_call=True,
)
def account_select_clear_all(
    _n_sel: int,
    _n_clr: int,
    options: list[dict[str, str]] | None,
) -> list[str]:
    ctx = dash.callback_context
    if not ctx.triggered:
        return dash.no_update
    tid = ctx.triggered_id
    opts = options or []
    if tid == "account-select-all":
        return [o["value"] for o in opts]
    if tid == "account-clear-all":
        return []
    return dash.no_update


@callback(
    Output("instrument-checklist", "value", allow_duplicate=True),
    Input("instrument-select-all", "n_clicks"),
    Input("instrument-clear-all", "n_clicks"),
    State("instrument-checklist", "options"),
    prevent_initial_call=True,
)
def instrument_select_clear_all(
    _n_sel: int,
    _n_clr: int,
    options: list[dict[str, str]] | None,
) -> list[str]:
    ctx = dash.callback_context
    if not ctx.triggered:
        return dash.no_update
    tid = ctx.triggered_id
    opts = options or []
    if tid == "instrument-select-all":
        return [o["value"] for o in opts]
    if tid == "instrument-clear-all":
        return []
    return dash.no_update


@callback(
    Output("trades-store", "data"),
    Input("refresh-interval", "n_intervals"),
)
def refresh_trades(_n: int) -> list[dict] | None:
    df = load_trades_from_db()
    if df.empty:
        return []
    # dcc.Store must be JSON-serializable; plain to_dict("records") keeps Timestamp/numpy types.
    return json.loads(df.to_json(orient="records", date_format="iso"))


@callback(
    Output("account-checklist", "options"),
    Output("account-checklist", "value"),
    Input("trades-store", "data"),
    State("account-filter-store", "data"),
)
def sync_accounts(
    data: list[dict] | None,
    account_filter_store: list[str] | None,
) -> tuple[list[dict[str, str]], list[str]]:
    """
    Rebuild account options when trades data reloads (e.g. interval). Reads account-filter-store
    as State (not Input) so checklist→persist→store does not form a circular dependency.

    account_filter_store: None = not set yet (default: all accounts), [] = user cleared all,
    non-empty = user selection.
    """
    global _last_account_sync_fingerprint
    if not data:
        _last_account_sync_fingerprint = None
        return [], []
    df = pd.DataFrame(data)
    if "account" not in df.columns:
        logger.warning(
            "sync_accounts: trades-store has no 'account' column; columns=%s",
            list(df.columns),
        )
        return [], []
    # dropna so NaN/NA are not counted as distinct "missing" rows; then normalize every scalar.
    uniq_raw = pd.Series(df["account"]).dropna().unique()
    accounts_set: set[str] = set()
    for x in uniq_raw:
        a = normalize_account_value(x)
        if a:
            accounts_set.add(a)
    accounts = sorted(accounts_set, key=str.lower)
    fp = tuple(accounts)
    if fp != _last_account_sync_fingerprint:
        _last_account_sync_fingerprint = fp
        print(
            "[sync_accounts] unique raw account values from trades-store "
            f"({len(uniq_raw)}): {[repr(x) for x in uniq_raw]}",
            flush=True,
        )
        print(
            "[sync_accounts] normalized distinct accounts "
            f"({len(accounts)}): {accounts}",
            flush=True,
        )
    opts = [{"label": a, "value": a} for a in accounts]
    if account_filter_store is None:
        val = accounts.copy()
    elif account_filter_store == []:
        val = []
    else:
        val = [normalize_account_value(a) for a in account_filter_store]
        val = [a for a in val if a in accounts_set]
    return opts, val


@callback(
    Output("account-filter-store", "data"),
    Input("account-checklist", "value"),
    prevent_initial_call=True,
)
def persist_account_filter_selection(value: list[str] | None) -> list[str] | None:
    """Mirror checklist into store so interval-driven sync_accounts does not lose explicit [] vs default-all."""
    if value is None:
        return []
    return value


@callback(
    Output("month-dropdown", "options"),
    Output("month-dropdown", "value"),
    Input("trades-store", "data"),
    Input("account-checklist", "value"),
    Input("date-from", "date"),
    Input("date-to", "date"),
    Input("instrument-checklist", "value"),
    State("month-dropdown", "value"),
)
def sync_month_dropdown(
    data: list[dict] | None,
    accounts: list[str] | None,
    from_date: object,
    to_date: object,
    instruments: list[str] | None,
    current_month: str | None,
) -> tuple[list[dict[str, str]], str | None]:
    if not data:
        return [], None
    df = apply_trading_filters(pd.DataFrame(data), accounts, from_date, to_date, instruments)
    opts = month_options_from_df(df)
    if not opts:
        # Do not reset month when filters leave no rows (e.g. cleared accounts); preserve user choice.
        return [], current_month
    values = {o["value"] for o in opts}
    if current_month in values:
        return opts, current_month
    return opts, default_month_value(opts)


@callback(
    Output("stats-bar", "children"),
    Input("trades-store", "data"),
    Input("account-checklist", "value"),
    Input("date-from", "date"),
    Input("date-to", "date"),
    Input("instrument-checklist", "value"),
)
def update_stats(
    data: list[dict] | None,
    accounts: list[str] | None,
    from_date: object,
    to_date: object,
    instruments: list[str] | None,
) -> html.Div:
    if not data or not accounts:
        return html.Div(
            "No data — ingest trades or select accounts.",
            style={"color": THEME_MUTED},
        )
    df = apply_trading_filters(pd.DataFrame(data), accounts, from_date, to_date, instruments)
    if df.empty:
        return html.Div("No trades match the current filters.", style={"color": THEME_MUTED})
    m = compute_metrics(df)
    exp = float(m["expectancy"])
    avg_r = float(m.get("avg_r", 0.0))
    head: list[tuple[str, float]] = [
        ("Total trades", float(m["total_trades"])),
        ("Win rate %", float(m["win_rate"])),
        ("Total net PnL", float(m["total_net_pnl"])),
        ("Max drawdown", float(m["max_drawdown"])),
    ]

    parts: list = []
    for i, (label, val) in enumerate(head):
        if i:
            parts.append(
                html.Span(
                    " · ",
                    style={"color": THEME_BORDER, "userSelect": "none", "padding": "0 2px"},
                )
            )
        parts.append(
            html.Span(
                [html.Strong(f"{label}: "), f"{val:,.2f}"],
                style={"whiteSpace": "nowrap"},
            )
        )

    # To the right of Max drawdown on the same row; solid static border (no motion).
    expect_avg_box = html.Div(
        [
            html.Span(
                [
                    html.Strong("Expectancy: "),
                    f"{exp:,.2f}",
                    html.Span("   ", style={"display": "inline-block", "width": "20px"}),
                    html.Strong("Avg R: "),
                    f"{avg_r:,.2f}",
                ],
                style={"whiteSpace": "nowrap"},
            )
        ],
        style={
            "flexShrink": "0",
            "boxSizing": "border-box",
            "fontSize": "17px",
            "padding": "8px 14px",
            "backgroundColor": THEME_CARD_BG,
            "borderStyle": "solid",
            "borderWidth": "2px",
            "borderColor": THEME_ACCENT,
            "borderRadius": "8px",
            "color": THEME_TEXT,
            "transition": "none",
            "animation": "none",
        },
    )

    stats_row = html.Div(
        [
            html.Div(
                parts,
                style={
                    "display": "flex",
                    "flexWrap": "wrap",
                    "alignItems": "baseline",
                    "rowGap": "10px",
                    "lineHeight": "1.65",
                    "color": THEME_TEXT,
                    "flex": "1 1 auto",
                    "minWidth": "0",
                },
            ),
            expect_avg_box,
        ],
        style={
            "display": "flex",
            "flexWrap": "wrap",
            "alignItems": "center",
            "columnGap": "14px",
            "rowGap": "10px",
        },
    )

    return html.Div(
        stats_row,
        style={
            "padding": "12px 14px",
            "background": THEME_CARD_BG,
            "borderRadius": "8px",
            "border": f"1px solid {THEME_BORDER}",
            "color": THEME_TEXT,
        },
    )


@callback(
    Output("trade-pnl-chart", "figure"),
    Input("trades-store", "data"),
    Input("account-checklist", "value"),
    Input("date-from", "date"),
    Input("date-to", "date"),
    Input("instrument-checklist", "value"),
)
def update_trade_pnl_chart(
    data: list[dict] | None,
    accounts: list[str] | None,
    from_date: object,
    to_date: object,
    instruments: list[str] | None,
) -> go.Figure:
    if not data or not accounts:
        return build_trade_pnl_figure(pd.DataFrame())
    df = apply_trading_filters(pd.DataFrame(data), accounts, from_date, to_date, instruments)
    return build_trade_pnl_figure(df)


@callback(
    Output("cumulative-pnl-chart", "figure"),
    Input("trades-store", "data"),
    Input("account-checklist", "value"),
    Input("date-from", "date"),
    Input("date-to", "date"),
    Input("instrument-checklist", "value"),
)
def update_cumulative_pnl_chart(
    data: list[dict] | None,
    accounts: list[str] | None,
    from_date: object,
    to_date: object,
    instruments: list[str] | None,
) -> go.Figure:
    if not data or not accounts:
        return build_cumulative_pnl_figure(pd.DataFrame(), [])
    df = pd.DataFrame(data)
    df["account"] = df["account"].astype(str)
    acc_list = [str(a) for a in accounts]
    df = apply_trading_filters(df, acc_list, from_date, to_date, instruments)
    return build_cumulative_pnl_figure(df, acc_list)


@callback(
    Output("account-comparison-chart", "figure"),
    Input("trades-store", "data"),
    Input("account-checklist", "value"),
    Input("date-from", "date"),
    Input("date-to", "date"),
    Input("instrument-checklist", "value"),
)
def update_account_comparison_chart(
    data: list[dict] | None,
    accounts: list[str] | None,
    from_date: object,
    to_date: object,
    instruments: list[str] | None,
) -> go.Figure:
    if not data or not accounts:
        return build_account_comparison_figure(pd.DataFrame(), [])
    df = pd.DataFrame(data)
    df["account"] = df["account"].astype(str)
    acc_list = [str(a) for a in accounts]
    df = apply_trading_filters(df, acc_list, from_date, to_date, instruments)
    return build_account_comparison_figure(df, acc_list)


@callback(
    Output("instrument-comparison-chart", "figure"),
    Input("trades-store", "data"),
    Input("account-checklist", "value"),
    Input("date-from", "date"),
    Input("date-to", "date"),
    Input("instrument-checklist", "value"),
)
def update_instrument_comparison_chart(
    data: list[dict] | None,
    accounts: list[str] | None,
    from_date: object,
    to_date: object,
    instruments: list[str] | None,
) -> go.Figure:
    if not data or not accounts:
        return build_instrument_comparison_figure(pd.DataFrame())
    df = apply_trading_filters(pd.DataFrame(data), accounts, from_date, to_date, instruments)
    return build_instrument_comparison_figure(df)


@callback(
    Output("calendar-heatmap", "figure"),
    Input("trades-store", "data"),
    Input("account-checklist", "value"),
    Input("date-from", "date"),
    Input("date-to", "date"),
    Input("instrument-checklist", "value"),
    Input("month-dropdown", "value"),
)
def update_heatmap(
    data: list[dict] | None,
    accounts: list[str] | None,
    from_date: object,
    to_date: object,
    instruments: list[str] | None,
    month_val: str | None,
) -> go.Figure:
    if not data or not accounts or not month_val:
        fig = go.Figure()
        fig.update_layout(
            title=dict(text="No data for heatmap", font=dict(color=THEME_TEXT)),
            height=CHART_HEIGHT,
        )
        return _apply_dark_chart_layout(fig)
    df = apply_trading_filters(pd.DataFrame(data), accounts, from_date, to_date, instruments)
    parsed = parse_month(month_val)
    if not parsed:
        fig = go.Figure()
        fig.update_layout(
            title=dict(text="Invalid month", font=dict(color=THEME_TEXT)),
            height=CHART_HEIGHT,
        )
        return _apply_dark_chart_layout(fig)
    y, m = parsed
    return build_calendar_heatmap(df, y, m)


def _triggered_id() -> str | None:
    c = dash.callback_context
    if not c.triggered:
        return None
    tid = getattr(c, "triggered_id", None)
    if tid is not None:
        return str(tid)
    prop = c.triggered[0]["prop_id"]
    return prop.split(".")[0] if prop else None


@callback(
    Output("selected-day", "data"),
    Input("calendar-heatmap", "clickData"),
    Input("clear-day", "n_clicks"),
    State("month-dropdown", "value"),
    prevent_initial_call=True,
)
def day_from_click(
    click_data: dict | None,
    _n_clear: int,
    month_for_parse: str | None,
) -> object:
    tid = _triggered_id()
    if tid == "clear-day":
        return None
    if tid == "calendar-heatmap" and click_data and click_data.get("points"):
        pt = click_data["points"][0]
        iso = _day_iso_from_heatmap_click(pt, month_for_parse)
        if iso:
            return iso
        return dash.no_update
    return dash.no_update


@callback(
    Output("trades-table", "data"),
    Input("trades-store", "data"),
    Input("account-checklist", "value"),
    Input("date-from", "date"),
    Input("date-to", "date"),
    Input("instrument-checklist", "value"),
    Input("selected-day", "data"),
)
def update_table(
    data: list[dict] | None,
    accounts: list[str] | None,
    from_date: object,
    to_date: object,
    instruments: list[str] | None,
    day_iso: str | None,
) -> list[dict]:
    if not data or not accounts:
        return []
    df = apply_trading_filters(pd.DataFrame(data), accounts, from_date, to_date, instruments)
    if df.empty:
        return []
    if day_iso:
        df["_exit_d"] = pd.to_datetime(df["exit_time"], errors="coerce").dt.strftime("%Y-%m-%d")
        df = df[df["_exit_d"] == day_iso].drop(columns=["_exit_d"])
    return trades_to_table_records(df)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _csv_observer = start_import_folder_watcher()
    try:
        # debug reloader + Werkzeug on Windows can raise WinError 10038 (invalid socket fd).
        app.run(debug=True, use_reloader=False)
    finally:
        _csv_observer.stop()
        _csv_observer.join(timeout=5)
