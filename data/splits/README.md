# data/splits

ADFA-LD host dataset split definitions and labels for the 128-D host feature vector. The trace data itself is not in git.

**Owner:** Saharsh Singh (A)  ·  **Status:** frozen

| File | What it is |
|---|---|
| `host_splits_manifest.json` | Train / validation / test split manifest |
| `host_feature_names.json` | The 128 host feature names, in order |
| `host_test_labels.json` | Per-trace test labels: trace id, attack flag, family |

**See also:** `roleA_week6/build_host_splits.py`, `schemas/host_feature_vector.json`
