"""Shared loading / metric helpers for E78. Read-only w.r.t. the rest of the repo.

E78 asks one question: what blocks Botnet at 0.709? Everything here exists to
make host-level and edge-level numbers *comparable*, because the E76 bug
(0.9957) was exactly a host-level number quoted as an edge-level one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "CICIDS2017_improved"
CACHE = Path(__file__).resolve().parent / "_cache"
CACHE.mkdir(exist_ok=True)

# The columns any host-level candidate needs. Kept explicit so the cache is
# self-documenting and so we never silently depend on an unnamed column.
COLS = [
    "Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol",
    "Timestamp", "Flow Duration", "Total Fwd Packet", "Total Bwd packets",
    "Total Length of Fwd Packet", "Total Length of Bwd Packet",
    "Flow Bytes/s", "Flow Packets/s", "Packet Length Mean",
    "Packet Length Std", "SYN Flag Count", "RST Flag Count", "ACK Flag Count",
    "Active Mean", "Active Std", "Active Max", "Active Min", "Idle Mean",
    "Label", "Attempted Category",
]

BOTNET_LABEL = "Botnet"
WINDOW_S = 60


def load_day(day: str) -> pd.DataFrame:
    """Read one CICIDS day with COLS, cached to pickle (no pyarrow here)."""
    pk = CACHE / f"{day}.pkl"
    if pk.exists():
        return pd.read_pickle(pk)
    d = pd.read_csv(CLEAN / f"{day}.csv", usecols=COLS, low_memory=False)
    d.to_pickle(pk)
    return d


def prep(d: pd.DataFrame, labels: set[str]) -> pd.DataFrame:
    """E43's exact cleaning: drop '- Attempted', record bad source hosts."""
    lab = d["Label"].astype(str).str.strip()
    keep = ~lab.str.endswith("- Attempted")
    d = d[keep].copy()
    lab = lab[keep]
    d["_lab"] = lab.to_numpy()
    d["_bad_src"] = d["Src IP"].isin(set(d["Src IP"][lab.isin(labels)]))
    ts = pd.to_datetime(d["Timestamp"], format="mixed", errors="coerce")
    d["_t"] = (ts - ts.min()).dt.total_seconds()
    d["_win"] = (d["_t"] // WINDOW_S).astype(int)
    return d.sort_values("Timestamp").reset_index(drop=True)


def auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(s, dtype=float)))


def r01(x):
    """E43's within-window rank: double argsort. NOTE it does NOT average ties --
    a constant vector returns 0..n-1 by position. Kept verbatim so our edge
    numbers are comparable; use r01_avg for the tie-safe version."""
    x = np.asarray(x, dtype=float)
    o = np.argsort(np.argsort(x))
    return o / max(len(x) - 1, 1)


def r01_avg(x):
    """Tie-safe within-window rank (average ranks for equal values)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n <= 1:
        return np.zeros(n)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks / (n - 1)


def win_rank(s: pd.Series, win: pd.Series, tie_safe: bool = False) -> pd.Series:
    """Within-window rank of s, returned aligned to s.index."""
    fn = r01_avg if tie_safe else r01
    idx = s.index
    vals = s.to_numpy(dtype=float)
    w = win.to_numpy()
    out = np.empty(len(vals), dtype=float)
    order = np.argsort(w, kind="mergesort")
    ws = w[order]
    i = 0
    n = len(vals)
    while i < n:
        j = i
        while j + 1 < n and ws[j + 1] == ws[i]:
            j += 1
        grp = order[i:j + 1]
        out[grp] = fn(vals[grp])
        i = j + 1
    return pd.Series(out, index=idx)


def edge_level_auc(df: pd.DataFrame, score_col: str, label_col: str = "_lab",
                   labels: set[str] | None = None,
                   win_col: str = "_win") -> tuple[float, int]:
    """E43's production metric, applied to an arbitrary per-flow score column.

    Edge-level = one row per (src,dst) pair per 60s window, y = 1 if the src
    host is one of the bad_src hosts, ranked WITHIN each window, then pooled.
    This is the only metric comparable to the shipped 0.709.
    """
    labels = labels or {BOTNET_LABEL}
    g = (df.groupby([win_col, "Src IP", "Dst IP"], sort=False)
           .agg(s=(score_col, "mean"), y=("_bad_src", "max"))
           .reset_index())
    if g["y"].nunique() < 2:
        return float("nan"), int(g["y"].sum())
    r = g.groupby(win_col)["s"].transform(lambda s: r01(s.to_numpy()))
    return auc(g["y"], r), int(g["y"].sum())


def host_level_auc(df: pd.DataFrame, score_col: str,
                   by: str = "Src IP") -> tuple[float, int]:
    """One row per host, score = mean of the host's flows over the whole day."""
    g = df.groupby(by).agg(s=(score_col, "mean"), y=("_bad_src", "max"))
    if g["y"].nunique() < 2:
        return float("nan"), int(g["y"].sum())
    return auc(g["y"], g["s"]), int(g["y"].sum())


def syspath():
    for sub in ("detection", "experiments", "experiments/E43_fusion_rule"):
        p = ROOT / sub
        if p.is_dir():
            sys.path.insert(0, str(p))