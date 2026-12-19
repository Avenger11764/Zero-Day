# schemas

Frozen JSON schemas: the data contracts between capture, detection and delivery. Do not change without team agreement; `tests/test_schemas_frozen.py` guards them.

**Owner:** Saharsh Singh (A), Deep (B)  ·  **Status:** frozen

| File | What it is |
|---|---|
| `feature_vector.json` | Network flow feature vector |
| `host_feature_vector.json` | 128-D host feature vector |
| `scored_alert.json` | Scored alert emitted by the pipeline |
| `syscall_record.json` | One syscall record from the eBPF collector |

**See also:** `docs/guides/schema_reference.md`
