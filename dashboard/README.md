# ZeroWatch SOC Dashboard

Shows alerts from the live alert API. Everything on the page is measured by the
production network detector on recorded traffic; there is no sample data.

## Run it

```powershell
python dashboard/alert_api.py
```

Then open http://127.0.0.1:8000. Needs the CICIDS2017 `TrafficLabelling` CSVs in
`data/GeneratedLabelledFlows/`. Loading the day takes about a minute. Options:
`--day`, `--interval`, `--start-window`, `--port`.

## How to read it

- **The source is a recording.** Live capture needs institutional approval
  (`capture/live_capture_gate.py`), so the API only replays.
- **Scores are ranks.** Each one-minute window raises its 5 highest-ranked
  conversations, so quiet windows raise alerts too. The "Recording says" column
  shows the dataset's own label. The detector never sees it.
- **Identity and host scores show N/A.** No identity source is connected, and no
  host model has passed its gate.
- **Risk probability shows N/A** until the risk model's output is in the payload.
- `feature_vector` is all zeros: `alert_pipeline.score_window` does not fill it yet.
- CICIDS2017 clock times have no AM/PM, so 02:51 is 14:51.

## API

| Path | Returns |
|---|---|
| `/api/status` | Replay progress and the current window |
| `/api/alerts` | Newest first, in the `schemas/scored_alert.json` shape plus `badge_text`, `data_source_status`, `replay_window_start`, `dataset_label` |
| `/api/redteam` | Week 9 evasion results from `harness/results/week9_network.json` |

The alert drawer also accepts the optional identity, host and risk fields in the
schema. Do not put raw host identifiers, command lines or sensitive paths in them.

`sampleData.js` is the old static snapshot written by
`harness/build_dashboard_snapshot.py`. The page no longer loads it.
