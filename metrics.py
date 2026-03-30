"""Aggregate metrics from a completed-trades DataFrame."""

from __future__ import annotations

import pandas as pd


def _r2(x: float) -> float:
    return round(float(x), 2)


def _sort_chronological(df: pd.DataFrame) -> pd.DataFrame:
    if "exit_time" in df.columns:
        return df.sort_values("exit_time", kind="mergesort")
    if "entry_time" in df.columns:
        return df.sort_values("entry_time", kind="mergesort")
    return df


def _max_drawdown_cumulative_net(net_series: pd.Series) -> float:
    """Largest peak-to-trough drop on cumulative net PnL (same units as net_pnl)."""
    if net_series.empty:
        return 0.0
    cum = net_series.cumsum()
    peak = cum.cummax()
    return float((peak - cum).max())


def compute_metrics(df: pd.DataFrame) -> dict[str, float]:
    """
    Return trading metrics; all values rounded to 2 decimal places.

    Expects columns at minimum: ``net_pnl``. For drawdown ordering, ``exit_time`` or
    ``entry_time`` is used when present. For hold time, ``hold_seconds`` is used when present.

    ``avg_r`` is average winner / abs(average loser); 0 if there are no losing trades.
    """
    if df.empty:
        return {
            "total_trades": 0.0,
            "win_rate": 0.0,
            "avg_winner": 0.0,
            "avg_loser": 0.0,
            "expectancy": 0.0,
            "max_drawdown": 0.0,
            "avg_hold_minutes": 0.0,
            "total_net_pnl": 0.0,
            "avg_r": 0.0,
        }

    if "net_pnl" not in df.columns:
        raise ValueError("DataFrame must contain a 'net_pnl' column")

    d = _sort_chronological(df)
    net = d["net_pnl"].astype(float)

    n = len(d)
    wins = net[net > 0]
    losses = net[net < 0]

    total_net = float(net.sum())
    win_rate_pct = (float((net > 0).sum()) / n) * 100.0 if n else 0.0
    avg_winner = float(wins.mean()) if len(wins) else 0.0
    avg_loser = float(losses.mean()) if len(losses) else 0.0
    aloss_abs = abs(avg_loser)
    avg_r = (avg_winner / aloss_abs) if aloss_abs > 0 else 0.0
    expectancy = total_net / n if n else 0.0
    max_dd = _max_drawdown_cumulative_net(net)

    if "hold_seconds" in d.columns:
        hold_min = float(d["hold_seconds"].astype(float).mean()) / 60.0
    else:
        hold_min = 0.0

    return {
        "total_trades": _r2(n),
        "win_rate": _r2(win_rate_pct),
        "avg_winner": _r2(avg_winner),
        "avg_loser": _r2(avg_loser),
        "expectancy": _r2(expectancy),
        "max_drawdown": _r2(max_dd),
        "avg_hold_minutes": _r2(hold_min),
        "total_net_pnl": _r2(total_net),
        "avg_r": _r2(avg_r),
    }
