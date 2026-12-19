# capture

Data-capture tools for both planes: host syscalls (eBPF) and network flows (pcap, column mapping).

**Owner:** Saharsh Singh (A), Deep (B)  ·  **Status:** active

| File | What it is |
|---|---|
| `ebpf_syscall_watcher.py` | eBPF/BCC watcher for 12 syscalls; emits SyscallRecord JSON (Linux, root) |
| `host_feature_extractor.py` | Turns syscall streams / ADFA-LD / LID-DS traces into host features |
| `benchmark_collector.py` | Benchmarks collector CPU/memory overhead |
| `collector_benchmark_results.json` | Output of the collector benchmark |
| `pcap_to_flows.py` | pcap → flow CSV in `graph_builder`'s column convention |
| `schema_mapper.py` | Identifies columns of an unknown flow dataset by content; renames them |

**See also:** `schemas/`, `detection/graph_builder.py`
