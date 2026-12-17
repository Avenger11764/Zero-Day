# ATT&CK mapper catalogs

Keep the catalogs separated by telemetry domain. The network autoencoder's SHAP
explainer reads `network_attack_mapper.json`; host syscall explanations should
use `host_syscall_attack_mapper.json`; UEBA explanations use the UEBA catalogs.

| File | Purpose |
|---|---|
| `network_attack_mapper.json` | Active CICIDS/network-flow feature mappings. |
| `host_syscall_attack_mapper.json` | Host syscall and endpoint mappings, with evidence and platform requirements. |
| `ueba_attack_mapper_full.json` | Full identity UEBA anomaly mappings. |
| `ueba_attack_mapper_reference.json` | Existing UEBA reference catalog retained separately. |
| `network_attack_mapper_legacy.json` | Preserved legacy copy; not the default network mapper. |

ATT&CK mappings are hypotheses, not ground-truth classifications. Follow each
profile's required evidence and limitations; syscall presence or an anomaly
score by itself is not sufficient to claim a technique.

## Host mapping seam

`detection/host_syscall_mapper.py` loads the host catalog and returns optional
`host_anomaly_score`, `host_mapping_status`, `host_attack_mappings`, and
`host_explanation` fields compatible with `schemas/scored_alert.json`. The
caller must supply a threshold calibrated on benign validation traffic. A
mapping is always presented as a candidate; `evidence_complete` means the
observable signature was present, not that malicious intent was proven.

```python
from detection.host_syscall_mapper import enrich_scored_alert

result = enrich_scored_alert(
    alert,
    syscall_records,
    host_anomaly_score=score,
    threshold=calibrated_threshold,
    host_features=dict(zip(feature_names, feature_values)),
)
```

Evaluation-only fields such as `is_attack` and `mitre_technique` on a
`SyscallRecord` are deliberately ignored to prevent label leakage.
