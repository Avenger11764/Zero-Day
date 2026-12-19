# UEBA/Utils

Generator and schema for the synthetic UEBA identity events.

**Owner:** Aditya (C)  ·  **Status:** active

| File | What it is |
|---|---|
| `generate_synthetic_identity_data.py` | Generates fake login/session events with injected anomalies |
| `identity_events_schema.json` | JSON schema for one identity event |

Run `python generate_synthetic_identity_data.py --help` for options (`--users`, `--events`, `--anomaly-ratio`, `--out-dir`).

**See also:** `UEBA/Synthetic_Dataset/`
