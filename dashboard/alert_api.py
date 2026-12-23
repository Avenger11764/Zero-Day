"""
alert_api.py -- Week 10: live alert API for the dashboard
=========================================================
Role D: Adversarial Eval & Delivery (Person D - Avinash)

Replays a recorded CICIDS2017 day through the production network detector
(`alert_pipeline.score_window`), one 60-second window at a time, and serves the
alerts in the frozen schemas/scored_alert.json shape.

What is real and what is not
----------------------------
* Every score comes from the shipped checkpoints on recorded flows: MEASURED.
* The source is a recording. Live capture needs institutional approval, so the
  gate in capture/live_capture_gate.py is checked at startup.
* Each window raises its TOP_K highest-ranked conversations. That is a ranking,
  so a quiet window raises alerts too. `dataset_label` shows what the recording
  says each one was; the detector never sees it.
* Identity and host scores are not sent. No live identity source is connected,
  and the host model has not passed its gate.

    python dashboard/alert_api.py                 # http://127.0.0.1:8000
    python dashboard/alert_api.py --start-window 55 --interval 2
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT / "legacy", REPO_ROOT / "detection", REPO_ROOT):
    sys.path.insert(0, str(p))

from alert_pipeline import score_window  # noqa: E402
from capture.live_capture_gate import resolve_capture_source  # noqa: E402
from graph_builder import normalize_columns, read_flows  # noqa: E402

FLOWS = REPO_ROOT / "data" / "GeneratedLabelledFlows" / "TrafficLabelling"
DEFAULT_DAY = "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
WEEK9 = REPO_ROOT / "harness" / "results" / "week9_network.json"
WINDOW = 60
TOP_K = 5
KEEP = 500


class Replay:
    """Scores a recorded day window by window on a background thread."""

    def __init__(self, day: str, interval: float, start_window: int):
        self.day, self.interval, self.start_window = day, interval, start_window
        self.alerts: deque[dict] = deque(maxlen=KEEP)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.state = {
            "status": "loading", "error": None, "source": day,
            "capture_mode": resolve_capture_source("auto")["mode"],
            "top_k": TOP_K, "windows_total": 0, "windows_scored": 0,
            "window_start": None, "flows": 0, "hosts": 0, "alerts_total": 0,
        }

    def run(self) -> None:
        try:
            df = normalize_columns(read_flows(FLOWS / self.day))
            when = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
            df = df[when.notna() & df["src_ip"].notna() & df["dst_ip"].notna()]
            when = when.loc[df.index]
            key = ((when - when.min()).dt.total_seconds() // WINDOW).astype(int)
            windows = [(w, f) for w, f in df.groupby(key) if w >= self.start_window]
            with self.lock:
                self.state.update(status="replaying", windows_total=len(windows))
            for _, flows in windows:
                if self.stop.is_set():
                    return
                self.score(flows, when.loc[flows.index].min())
                self.stop.wait(self.interval)
            with self.lock:
                self.state["status"] = "finished"
        except Exception as exc:  # shown on the dashboard instead of dying silently
            with self.lock:
                self.state.update(status="error", error=f"{type(exc).__name__}: {exc}")
            raise

    def score(self, flows: pd.DataFrame, started: pd.Timestamp) -> None:
        raised = [a for a in score_window(flows, top_k=TOP_K) if a["is_anomaly"]]
        labels = flows["label"].astype(str).str.strip()
        for a in raised:
            pair = labels[(flows["src_ip"] == a["src_ip"]) & (flows["dst_ip"] == a["dst_ip"])]
            attacks = sorted(set(pair[pair.str.upper() != "BENIGN"]))
            a["network_score"] = a["anomaly_score"]
            a["badge_text"] = "MEASURED - REPLAY"
            a["data_source_status"] = "MEASURED"
            a["replay_window_start"] = started.isoformat()
            a["dataset_label"] = ", ".join(attacks) or "BENIGN"
        raised.sort(key=lambda a: a["anomaly_score"])
        with self.lock:
            self.alerts.extend(raised)
            self.state["windows_scored"] += 1
            self.state["alerts_total"] += len(raised)
            self.state.update(
                window_start=started.isoformat(), flows=len(flows),
                hosts=int(pd.concat([flows["src_ip"], flows["dst_ip"]]).nunique()))


def create_app(replay: Replay) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        thread = threading.Thread(target=replay.run, daemon=True)
        thread.start()
        yield
        replay.stop.set()

    app = FastAPI(title="Zero-Day alert API", lifespan=lifespan)

    @app.get("/api/status")
    def status() -> dict:
        with replay.lock:
            return dict(replay.state)

    @app.get("/api/alerts")
    def alerts() -> list[dict]:
        """Newest first."""
        with replay.lock:
            return list(replay.alerts)[::-1]

    @app.get("/api/redteam")
    def redteam() -> dict:
        """Measured Week 9 results, straight from the results file."""
        if not WEEK9.exists():
            return {"settings": []}
        data = json.loads(WEEK9.read_text(encoding="utf-8"))
        return {"checkpoint": data["checkpoint"], "settings": data["evasion_gap"]["settings"]}

    app.mount("/", StaticFiles(directory=Path(__file__).resolve().parent, html=True))
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--day", default=DEFAULT_DAY, help="CSV name in TrafficLabelling/")
    ap.add_argument("--interval", type=float, default=5.0, help="seconds between windows")
    ap.add_argument("--start-window", type=int, default=0, help="skip to this minute")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    replay = Replay(args.day, args.interval, args.start_window)
    uvicorn.run(create_app(replay), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
