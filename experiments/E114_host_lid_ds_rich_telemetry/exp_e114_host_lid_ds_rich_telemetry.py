"""E114: LID-DS 2021 rich host-telemetry gate under a clean benign-only protocol.

Pre-registered in PREREGISTRATION.md before any feature extraction, fitting,
or scoring on LID-DS 2021.  This is a new rich-telemetry protocol (not an
ADFA-LD epoch/fusion/threshold sweep and not a production promotion).  Prior
LID-DS host experiments E58/E60/E62/E63 used unpaired `.sc` lines as syscall
name tokens only; this script pairs entry/exit logical events and uses the
richer fields and attack-time segmentation.

  * Data: the four smallest official LID-DS 2021 scenario archives
    (CVE-2014-0160, CVE-2012-2122, Bruteforce_CWE-307, CVE-2020-23839).
  * Events: logical syscalls paired entry/exit per (tid, syscall); non-
    overlapping 64-event windows.
  * Baseline: 50-D syscall unigram subspace detector (k=8, MSE).
  * Rich arm: 128-D experimental rich telemetry vector with real process names,
    syscall arguments/paths, return values/errno, thread IDs, and timing
    (k=16, MSE).
  * Gate: rich_128 macro AUROC (mean across scenarios; each scenario's pure
    attack windows vs all pooled benign validation windows) > unigram_50 macro
    AUROC.  Benign-only training/vocabulary/threshold; no attack labels used
    for fitting.

Data files live untracked under data/host_telemetry/lid_ds/ and are never
committed.  Run:
    .\\venv\\Scripts\\python.exe experiments/E114_host_lid_ds_rich_telemetry/exp_e114_host_lid_ds_rich_telemetry.py
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import math
import platform
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from detection.host_held_out_protocol import BenignSubspaceAnomalyDetector

DEFAULT_DATA_DIR = REPO / "data" / "host_telemetry" / "lid_ds"
DEFAULT_OUTPUT = (
    REPO
    / "experiments"
    / "E114_host_lid_ds_rich_telemetry"
    / "exp_e114_host_lid_ds_rich_telemetry.json"
)

SCENARIOS: List[str] = [
    "CVE-2014-0160",
    "CVE-2012-2122",
    "Bruteforce_CWE-307",
    "CVE-2020-23839",
]

WINDOW_EVENTS = 64
UNIGRAM_TOP = 49       # + OOV bin = 50 dims
BIGRAM_TOP = 14        # + OOV bin = 15 dims
COMM_TOP = 11          # + OOV bin = 12 dims
N_COMPONENTS_UNIGRAM = 8
N_COMPONENTS_RICH = 16
CALIBRATION_PERCENTILE = 99.0
DETERMINISTIC_REPEATS = 3

PATH_KEYS = {"name", "path", "filename", "oldpath", "newpath", "exe", "cwd"}
SENSITIVE_SYSTEM_PATHS = ("/etc/shadow", "/etc/passwd", "/etc/sudoers", "/.ssh", "/root")
VOLATILE_PATH_PREFIXES = ("/tmp", "/var/tmp", "/dev/shm")
PROCFS_PATH_PREFIXES = ("/proc", "/sys")

SHELL_TOOL_COMMS = {
    "sh", "bash", "dash", "zsh", "ksh", "csh", "tcsh", "python", "python3",
    "perl", "ruby", "php", "nc", "ncat", "netcat", "socat", "curl", "wget",
    "msfconsole", "meterpreter",
}
MUTATION_SYSCALLS = {
    "unlink", "unlinkat", "rename", "renameat", "renameat2", "chmod", "fchmod",
    "fchmodat", "chown", "fchown", "fchownat", "lchown", "truncate", "ftruncate",
    "creat", "mkdir", "mkdirat", "rmdir", "symlink", "symlinkat", "link",
    "linkat", "setxattr", "lsetxattr", "fsetxattr", "removexattr",
    "lremovexattr", "fremovexattr",
}
PRIVILEGE_SYSCALLS = {
    "setuid", "setgid", "setreuid", "setregid", "setresuid", "setresgid",
    "seteuid", "setegid", "setfsuid", "setfsgid", "capset", "chroot",
    "pivot_root",
}
NETWORK_SYSCALLS = {
    "socket", "socketpair", "connect", "accept", "accept4", "bind", "listen",
    "sendto", "recvfrom", "sendmsg", "recvmsg", "shutdown", "getsockopt",
    "setsockopt", "sendmmsg", "recvmmsg",
}
KERNEL_TAMPER_SYSCALLS = {
    "init_module", "finit_module", "delete_module", "mount", "umount2",
    "pivot_root", "unshare", "setns", "ptrace", "process_vm_readv",
    "process_vm_writev", "kexec_load", "kexec_file_load", "bpf",
    "perf_event_open", "keyctl", "add_key", "request_key",
}
EXEC_SYSCALLS = {"execve", "execveat"}
FIXED_ERRNOS = {"eperm": 1, "enoent": 2, "eacces": 13, "eexist": 17, "econnrefused": 111}

GROUP_SLICES = {
    "unigram_50": (0, 50),
    "bigram_15": (50, 65),
    "process_name_12": (65, 77),
    "process_thread_context_10": (77, 87),
    "arguments_security_15": (87, 102),
    "return_error_12": (102, 114),
    "timing_14": (114, 128),
}
FEATURE_DIM = 128


# ---------------------------------------------------------------------------
# Recording discovery
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RecordingSpec:
    split: str
    record_name: str
    kind: str                 # "zip" or "raw"
    path: str                 # outer zip member for inner zip, or .sc member for raw
    json_path: Optional[str] = None


def _relative_to_split_root(parts: Sequence[str]) -> Tuple[str, ...]:
    roots = {"training", "validation", "test"}
    if parts and parts[0] in roots:
        return tuple(parts)
    if len(parts) > 1 and parts[1] in roots:
        return tuple(parts[1:])
    return tuple(parts)


def _split_from_rel_parts(rel_parts: Sequence[str], drop_components: int) -> str:
    if drop_components <= 0:
        return ""
    prefix = list(rel_parts[:-drop_components]) if drop_components < len(rel_parts) else []
    return "/".join(prefix)


def discover_recordings(zf: zipfile.ZipFile) -> List[RecordingSpec]:
    """Return sorted inner-zip and raw-directory recordings in an outer archive."""
    ignored_name = lambda p: Path(p).name == ".DS_Store" or Path(p).name.startswith("._")
    infos = [
        i for i in zf.infolist()
        if not i.is_dir()
        and not i.filename.startswith("__MACOSX/")
        and not ignored_name(i.filename)
    ]
    specs: List[RecordingSpec] = []
    raw_groups: Dict[str, Dict[str, str]] = collections.defaultdict(dict)

    for info in infos:
        name = info.filename
        posix_parts = tuple(p for p in name.split("/") if p)
        if name.endswith(".zip"):
            rel = _relative_to_split_root(posix_parts)
            split = _split_from_rel_parts(rel, 1)
            rec = Path(name).stem
            specs.append(RecordingSpec(split=split, record_name=rec, kind="zip", path=name))
        elif name.endswith(".sc") or name.endswith(".json"):
            rel = _relative_to_split_root(posix_parts)
            # Raw recording layout: <split...>/<record>/<record>.(sc|json)
            # Strip the filename and record directory to recover the split.
            split = _split_from_rel_parts(rel, 2)
            parent = "/".join(posix_parts[:-1])
            raw_groups[parent][Path(name).suffix] = name
    for parent in sorted(raw_groups):
        fs = raw_groups[parent]
        if ".sc" in fs and ".json" in fs:
            posix_parts = tuple(parent.split("/"))
            rel = _relative_to_split_root(posix_parts)
            split = "/".join(rel[:-1])
            specs.append(
                RecordingSpec(
                    split=split,
                    record_name=Path(parent).name,
                    kind="raw",
                    path=fs[".sc"],
                    json_path=fs[".json"],
                )
            )
    specs.sort(key=lambda s: (s.split, s.record_name, s.path))
    return specs


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Vocabulary fitting (benign training windows only)
# ---------------------------------------------------------------------------

@dataclass
class Vocab:
    syscalls: List[str]
    bigrams: List[Tuple[str, str]]
    comms: List[str]

    def __post_init__(self) -> None:
        self.syscall_index = {s: i for i, s in enumerate(self.syscalls)}
        self.bigram_index = {b: i for i, b in enumerate(self.bigrams)}
        self.comm_index = {c: i for i, c in enumerate(self.comms)}


def _fit_counts_from_sc_lines(file_obj, sys_c: collections.Counter,
                              bi_c: collections.Counter, comm_c: collections.Counter) -> None:
    """Count syscall names/comm names and adjacent pairs over 64-event exit windows."""
    buffer: List[Tuple[str, str]] = []
    for raw_line in file_obj:
        parts = raw_line.split(b" ", 7)
        if len(parts) < 7:
            continue
        if parts[6].strip() != b"<":
            continue
        sc = parts[5].decode("utf-8", "replace")
        comm = parts[3].decode("utf-8", "replace")
        buffer.append((sc, comm))
        if len(buffer) == WINDOW_EVENTS:
            for i, (name, process) in enumerate(buffer):
                sys_c[name] += 1
                comm_c[process] += 1
                if i + 1 < WINDOW_EVENTS:
                    bi_c[(name, buffer[i + 1][0])] += 1
            buffer.clear()


def fit_vocab(data_dir: Path, scenarios: Sequence[str]) -> Tuple[Vocab, Dict[str, int]]:
    sys_c: collections.Counter = collections.Counter()
    bi_c: collections.Counter = collections.Counter()
    comm_c: collections.Counter = collections.Counter()
    files_scanned = 0
    for scenario in scenarios:
        archive = data_dir / f"{scenario}.zip"
        if not archive.exists():
            continue
        with zipfile.ZipFile(archive) as zf:
            specs = discover_recordings(zf)
            for spec in specs:
                if spec.split != "training":
                    continue
                files_scanned += 1
                if spec.kind == "zip":
                    raw = zf.read(spec.path)
                    with zipfile.ZipFile(io.BytesIO(raw)) as iz:
                        sc_members = [n for n in iz.namelist() if n.endswith(".sc")]
                        if not sc_members:
                            continue
                        with iz.open(sc_members[0]) as f:
                            _fit_counts_from_sc_lines(f, sys_c, bi_c, comm_c)
                else:
                    with zf.open(spec.path) as f:
                        _fit_counts_from_sc_lines(f, sys_c, bi_c, comm_c)

    top_sys = [name for name, _ in sorted(sys_c.items(), key=lambda kv: (-kv[1], kv[0]))[:UNIGRAM_TOP]]
    top_bi = [pair for pair, _ in sorted(bi_c.items(), key=lambda kv: (-kv[1], kv[0]))[:BIGRAM_TOP]]
    top_comm = [name for name, _ in sorted(comm_c.items(), key=lambda kv: (-kv[1], kv[0]))[:COMM_TOP]]
    vocab = Vocab(syscalls=top_sys, bigrams=top_bi, comms=top_comm)
    stats = {
        "training_recordings_scanned": files_scanned,
        "distinct_syscalls_in_training_windows": len(sys_c),
        "distinct_bigrams_in_training_windows": len(bi_c),
        "distinct_comms_in_training_windows": len(comm_c),
        "vocab_syscalls": len(top_sys),
        "vocab_bigrams": len(top_bi),
        "vocab_comms": len(top_comm),
    }
    return vocab, stats


# ---------------------------------------------------------------------------
# Event parsing and window features
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Event:
    ts: int
    uid: int
    pid: int
    comm: str
    tid: int
    sc: str
    ret: Optional[int]
    dur_us: float
    params: Dict[str, str]


def parse_params(param_string: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not param_string:
        return out
    for token in param_string.split(" "):
        if "=" in token:
            k, v = token.split("=", 1)
            if k:
                out[k] = v
    return out


def parse_int_prefix(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    s = value.split("(", 1)[0].strip()
    if not s:
        return None
    try:
        return int(s, 0)
    except ValueError:
        try:
            return int(s, 10)
        except ValueError:
            return None


def parse_return(exit_params: Dict[str, str]) -> Optional[int]:
    if "res" in exit_params:
        r = parse_int_prefix(exit_params.get("res"))
        if r is not None:
            return r
    if "fd" in exit_params:
        return parse_int_prefix(exit_params.get("fd"))
    return None


def _clip01(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    if v <= 0.0:
        return 0.0
    if v >= 1.0:
        return 1.0
    return float(v)


def _entropy_norm(counts: Dict[object, int], max_bits: float) -> float:
    total = sum(counts.values())
    if total <= 0 or max_bits <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c:
            p = c / total
            h -= p * math.log2(p)
    return _clip01(h / max_bits)


def _under_prefix(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix.rstrip("/") + "/")


def extract_window_features(window: Sequence[Event], vocab: Vocab) -> np.ndarray:
    """Compute the fixed 128-D vector; first 50 dims are the unigram baseline."""
    n = len(window)
    if n != WINDOW_EVENTS:
        raise ValueError(f"window must have {WINDOW_EVENTS} events, got {n}")
    feats: List[float] = []

    # 1) Unigram syscall profile: top 49 + OOV, counts / 64.
    sys_counts = [0] * (UNIGRAM_TOP + 1)
    sys_map = vocab.syscall_index
    for ev in window:
        idx = sys_map.get(ev.sc, UNIGRAM_TOP)
        sys_counts[idx] += 1
    feats.extend(c / n for c in sys_counts)

    # 2) Bigram profile: top 14 + OOV over 63 adjacent pairs.
    bi_counts = [0] * (BIGRAM_TOP + 1)
    bi_map = vocab.bigram_index
    for i in range(n - 1):
        pair = (window[i].sc, window[i + 1].sc)
        idx = bi_map.get(pair, BIGRAM_TOP)
        bi_counts[idx] += 1
    feats.extend(c / (n - 1) for c in bi_counts)

    # 3) Process-name profile: top 11 + OOV, counts / 64.
    comm_counts = [0] * (COMM_TOP + 1)
    comm_map = vocab.comm_index
    for ev in window:
        idx = comm_map.get(ev.comm, COMM_TOP)
        comm_counts[idx] += 1
    feats.extend(c / n for c in comm_counts)

    # 4) Process/thread context (10 dims).
    comm_dict: Dict[str, int] = collections.Counter(ev.comm for ev in window)
    pid_dict: Dict[int, int] = collections.Counter(ev.pid for ev in window)
    tid_dict: Dict[int, int] = collections.Counter(ev.tid for ev in window)

    process_switches = 0
    tid_switches = 0
    same_pid_tid_switches = 0
    for i in range(1, n):
        if window[i].comm != window[i - 1].comm:
            process_switches += 1
        if window[i].tid != window[i - 1].tid:
            tid_switches += 1
        if window[i].pid == window[i - 1].pid and window[i].tid != window[i - 1].tid:
            same_pid_tid_switches += 1

    feats.extend([
        min(len(comm_dict) / 16.0, 1.0),
        _entropy_norm(comm_dict, math.log2(16.0)),
        process_switches / (n - 1.0),
        max(comm_dict.values()) / n if comm_dict else 0.0,
        min(len(pid_dict) / 32.0, 1.0),
        min(len(tid_dict) / 32.0, 1.0),
        _entropy_norm(tid_dict, math.log2(32.0)),
        tid_switches / (n - 1.0),
        same_pid_tid_switches / (n - 1.0),
        sum(1 for ev in window if ev.uid == 0) / n,
    ])

    # 5) Arguments / security (15 dims).
    arg_presence_events = 0
    all_keys = set()
    value_lengths: List[int] = []
    path_values: List[str] = []
    path_events = 0
    sensitive_events = 0
    volatile_events = 0
    procfs_events = 0
    distinct_paths = set()
    exec_events = 0
    shell_events = 0
    mutation_events = 0
    privilege_events = 0
    network_events = 0
    kernel_events = 0

    for ev in window:
        has_value = False
        event_paths: List[str] = []
        for k, v in ev.params.items():
            all_keys.add(k)
            if v:
                has_value = True
                value_lengths.append(len(v))
            if k in PATH_KEYS and v:
                event_paths.append(v)
        if has_value:
            arg_presence_events += 1
        if event_paths:
            path_events += 1
            path_values.extend(event_paths)
            distinct_paths.update(event_paths)
            if any(any(s in pv for s in SENSITIVE_SYSTEM_PATHS) for pv in event_paths):
                sensitive_events += 1
            if any(any(_under_prefix(pv, pref) for pref in VOLATILE_PATH_PREFIXES) for pv in event_paths):
                volatile_events += 1
            if any(any(_under_prefix(pv, pref) for pref in PROCFS_PATH_PREFIXES) for pv in event_paths):
                procfs_events += 1
        if ev.sc in EXEC_SYSCALLS:
            exec_events += 1
        if ev.comm.lower() in SHELL_TOOL_COMMS:
            shell_events += 1
        if ev.sc in MUTATION_SYSCALLS:
            mutation_events += 1
        if ev.sc in PRIVILEGE_SYSCALLS:
            privilege_events += 1
        if ev.sc in NETWORK_SYSCALLS:
            network_events += 1
        if ev.sc in KERNEL_TAMPER_SYSCALLS:
            kernel_events += 1

    feats.extend([
        arg_presence_events / n,
        min(len(all_keys) / 24.0, 1.0),
        min((sum(value_lengths) / len(value_lengths)) / 64.0, 1.0) if value_lengths else 0.0,
        min((max(value_lengths) if value_lengths else 0) / 256.0, 1.0),
        path_events / n,
        sensitive_events / n,
        volatile_events / n,
        procfs_events / n,
        min(len(distinct_paths) / 64.0, 1.0),
        exec_events / n,
        shell_events / n,
        mutation_events / n,
        privilege_events / n,
        network_events / n,
        kernel_events / n,
    ])

    # 6) Return/error (12 dims).
    rets = [ev.ret for ev in window if ev.ret is not None]
    negative = [-r for r in rets if r < 0]
    errno_dist = collections.Counter(negative)
    errno_entropy = _entropy_norm(errno_dist, math.log2(16.0))
    fixed_set = set(FIXED_ERRNOS.values())
    feats.extend([
        len(rets) / n,
        sum(1 for r in rets if r == 0) / n,
        sum(1 for r in rets if r > 0) / n,
        len(negative) / n,
        errno_entropy,
        min(len(errno_dist) / 8.0, 1.0),
        sum(1 for r in rets if r == -1) / n,
        sum(1 for r in rets if r == -2) / n,
        sum(1 for r in rets if r == -13) / n,
        sum(1 for r in rets if r == -17) / n,
        sum(1 for r in rets if r == -111) / n,
        sum(1 for r in negative if r not in fixed_set) / n,
    ])

    # 7) Timing (14 dims).
    ts = np.asarray([ev.ts for ev in window], dtype=np.float64)
    deltas_us = np.maximum(np.diff(ts), 0.0) / 1000.0
    log_deltas = np.log1p(deltas_us)
    durations_us = np.maximum(
        np.asarray([ev.dur_us for ev in window], dtype=np.float64), 0.0
    )
    log_durations = np.log1p(durations_us)

    if len(deltas_us) > 0:
        d_mean = float(np.mean(deltas_us))
        d_std = float(np.std(deltas_us))
        denom = d_std + d_mean
        burstiness = ((d_std - d_mean) / denom + 1.0) / 2.0 if denom > 0 else 0.5
        hist, _ = np.histogram(
            np.clip(log_deltas, 0.0, 16.0 - 1e-9),
            bins=np.linspace(0.0, 16.0, 9),
        )
        hist_total = int(hist.sum())
        if hist_total > 0:
            p = hist.astype(np.float64) / hist_total
            p = p[p > 0]
            delta_entropy = float(-(p * np.log2(p)).sum() / math.log2(8.0))
        else:
            delta_entropy = 0.0
    else:
        burstiness = 0.5
        delta_entropy = 0.0

    span_s = max(float(ts[-1] - ts[0]), 0.0) / 1e9
    span_us = span_s * 1e6
    event_rate_norm = _clip01(math.log1p(n / span_s) / 12.0) if span_s > 0 else 0.0

    timing_feats = [
        _clip01(float(np.mean(log_deltas)) / 16.0) if len(log_deltas) else 0.0,
        _clip01(float(np.std(log_deltas)) / 16.0) if len(log_deltas) else 0.0,
        _clip01(float(np.median(log_deltas)) / 16.0) if len(log_deltas) else 0.0,
        _clip01(float(np.min(log_deltas)) / 16.0) if len(log_deltas) else 0.0,
        _clip01(float(np.max(log_deltas)) / 16.0) if len(log_deltas) else 0.0,
        _clip01(burstiness),
        event_rate_norm,
        _clip01(delta_entropy),
        _clip01(float(np.mean(log_durations)) / 20.0) if len(log_durations) else 0.0,
        _clip01(float(np.std(log_durations)) / 20.0) if len(log_durations) else 0.0,
        _clip01(float(np.max(log_durations)) / 20.0) if len(log_durations) else 0.0,
        float(np.mean(durations_us > 1000.0)),
        float(np.mean(durations_us > 100000.0)),
        _clip01(math.log1p(span_us) / 20.0),
    ]
    feats.extend(timing_feats)

    arr = np.asarray(feats, dtype=np.float64)
    if arr.shape != (FEATURE_DIM,):
        raise AssertionError(f"feature dim mismatch: {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(arr, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Dataset construction and scoring
# ---------------------------------------------------------------------------

def _empty_data() -> Dict[str, object]:
    return {
        "train": [],
        "val": [],
        "test_benign": [],
        "pre_attack": [],
        "attack": collections.defaultdict(list),
    }


def _friendly_split(split: str) -> str:
    return split if split else "(root)"


def build_dataset(
    data_dir: Path,
    scenarios: Sequence[str],
    vocab: Vocab,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    arrays: Dict[str, object] = _empty_data()
    scenario_stats: Dict[str, object] = {}
    total_stats = collections.Counter()

    for scenario in scenarios:
        archive = data_dir / f"{scenario}.zip"
        if not archive.exists():
            scenario_stats[scenario] = {"present": False, "missing_reason": "archive not found"}
            continue
        sstat = {
            "present": True,
            "archive": f"data/host_telemetry/lid_ds/{archive.name}",
            "archive_bytes": archive.stat().st_size,
            "sha256": _sha256(archive),
            "recordings_by_split": collections.Counter(),
            "recordings_by_kind": collections.Counter(),
            "completed_events": 0,
            "unmatched_exit_events": 0,
            "entry_only_events_dropped": 0,
            "malformed_lines": 0,
            "windows": collections.Counter(),
            "windows_by_split": collections.Counter(),
            "recordings_total": 0,
            "attack_recordings_with_positive_windows": 0,
            "attack_recordings_with_metadata": 0,
            "train_recordings_with_exploit_metadata": 0,
        }
        with zipfile.ZipFile(archive) as zf:
            specs = discover_recordings(zf)
            sstat["recordings_total"] = len(specs)
            for spec in specs:
                sstat["recordings_by_split"][_friendly_split(spec.split)] += 1
                sstat["recordings_by_kind"][spec.kind] += 1

                if spec.kind == "zip":
                    raw_inner = zf.read(spec.path)
                    iz = zipfile.ZipFile(io.BytesIO(raw_inner))
                    json_members = [n for n in iz.namelist() if n.endswith(".json")]
                    sc_members = [n for n in iz.namelist() if n.endswith(".sc")]
                    if not json_members or not sc_members:
                        iz.close()
                        continue
                    meta = json.loads(iz.read(json_members[0]).decode("utf-8", "replace"))
                    sc_file = iz.open(sc_members[0])
                else:
                    if spec.json_path is None:
                        continue
                    meta = json.loads(zf.read(spec.json_path).decode("utf-8", "replace"))
                    iz = None
                    sc_file = zf.open(spec.path)

                exploit = bool(meta.get("exploit", False))
                attack_ns: Optional[int] = None
                if exploit:
                    ex_list = meta.get("time", {}).get("exploit", [])
                    if ex_list and isinstance(ex_list[0], dict) and ex_list[0].get("absolute") is not None:
                        attack_ns = int(round(float(ex_list[0]["absolute"]) * 1e9))
                if spec.split in ("training", "validation") and exploit:
                    sstat["train_recordings_with_exploit_metadata"] += 1
                if spec.split.startswith("test") and attack_ns is not None:
                    sstat["attack_recordings_with_metadata"] += 1

                # Process lines for this recording.
                pending: Dict[Tuple[int, str], collections.deque] = collections.defaultdict(collections.deque)
                window: List[Event] = []
                recording_positive_windows = 0

                for raw_line in sc_file:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    parts = line.split(" ", 7)
                    if len(parts) < 7:
                        sstat["malformed_lines"] += 1
                        continue
                    try:
                        ts = int(parts[0])
                        uid = int(parts[1])
                        pid = int(parts[2])
                    except ValueError:
                        sstat["malformed_lines"] += 1
                        continue
                    comm = parts[3]
                    try:
                        tid = int(parts[4])
                    except ValueError:
                        sstat["malformed_lines"] += 1
                        continue
                    sc_name = parts[5]
                    direction = parts[6]
                    params_text = parts[7] if len(parts) > 7 else ""

                    if direction == ">":
                        pending[(tid, sc_name)].append((ts, parse_params(params_text)))
                    elif direction == "<":
                        sstat["completed_events"] += 1
                        exit_params = parse_params(params_text)
                        dq = pending.get((tid, sc_name))
                        if dq:
                            entry_ts, entry_params = dq.popleft()
                            dur_us = max(0.0, (ts - entry_ts) / 1000.0)
                            if entry_params:
                                combined = dict(entry_params)
                                combined.update(exit_params)
                            else:
                                combined = exit_params
                        else:
                            dur_us = 0.0
                            combined = exit_params
                            sstat["unmatched_exit_events"] += 1
                        ev = Event(
                            ts=ts,
                            uid=uid,
                            pid=pid,
                            comm=comm,
                            tid=tid,
                            sc=sc_name,
                            ret=parse_return(exit_params),
                            dur_us=dur_us,
                            params=combined,
                        )
                        window.append(ev)
                        if len(window) == WINDOW_EVENTS:
                            # Decide destination/label.
                            dest: Optional[str] = None
                            if spec.split == "training":
                                dest = "train"
                            elif spec.split == "validation":
                                dest = "val"
                            elif spec.split in ("test/normal", "test/idle"):
                                dest = "test_benign"
                            elif spec.split.startswith("test"):
                                if attack_ns is not None:
                                    first_ts = window[0].ts
                                    last_ts = window[-1].ts
                                    if last_ts < attack_ns:
                                        dest = "pre_attack"
                                    elif first_ts >= attack_ns:
                                        dest = "attack"
                                    else:
                                        sstat["windows"]["mixed_discarded"] += 1
                                        total_stats["mixed_discarded"] += 1
                                        dest = None
                                else:
                                    dest = "test_benign"
                            else:
                                # Unexpected split name: keep as benign test data.
                                dest = "test_benign"

                            if dest is not None:
                                vec = extract_window_features(window, vocab)
                                if dest == "attack":
                                    arrays["attack"][scenario].append(vec)
                                    recording_positive_windows += 1
                                    sstat["windows_by_split"][spec.split + ":attack"] += 1
                                else:
                                    arrays[dest].append(vec)
                                    sstat["windows_by_split"][spec.split + ":" + dest] += 1
                                sstat["windows"][dest] += 1
                                total_stats["windows_" + dest] += 1
                            window.clear()
                # Count entries left unmatched at recording end.
                entry_only = sum(len(dq) for dq in pending.values())
                sstat["entry_only_events_dropped"] += entry_only
                total_stats["entry_only_events_dropped"] += entry_only
                if recording_positive_windows > 0:
                    sstat["attack_recordings_with_positive_windows"] += 1
                total_stats["recordings"] += 1
                if spec.split in ("training", "validation") or spec.split.startswith("test"):
                    total_stats["recordings_" + _friendly_split(spec.split)] += 1

                if iz is not None:
                    sc_file.close()
                    iz.close()
                else:
                    sc_file.close()

        # Exact completed-event count was accumulated during line parsing above.
        scenario_stats[scenario] = sstat

    # Convert lists to arrays.
    matrices: Dict[str, object] = {}
    for key in ("train", "val", "test_benign", "pre_attack"):
        arrs = arrays[key]
        if not arrs:
            matrices[key] = np.zeros((0, FEATURE_DIM), dtype=np.float64)
        else:
            matrices[key] = np.vstack(arrs).astype(np.float64)
    matrices["attack"] = {
        sc: (np.vstack(v).astype(np.float64) if v else np.zeros((0, FEATURE_DIM), dtype=np.float64))
        for sc, v in arrays["attack"].items()
    }
    return matrices, scenario_stats


def tie_aware_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires both positive and negative samples")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def tie_aware_average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        group_y = y_sorted[i:j]
        tp += int((group_y == 1).sum())
        fp += int((group_y == 0).sum())
        recall = tp / n_pos
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return float(ap)


def _evaluate_once(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test_benign: np.ndarray,
    X_pre_attack: np.ndarray,
    X_attack_by_scenario: Dict[str, np.ndarray],
    scenarios: Sequence[str],
    n_components: int,
) -> Dict[str, object]:
    detector = BenignSubspaceAnomalyDetector(n_components=n_components, metric="mse")
    detector.fit(X_train)
    train_scores = detector.score(X_train)
    val_scores = detector.score(X_val)
    test_scores = detector.score(X_test_benign) if len(X_test_benign) else np.zeros(0, dtype=np.float64)
    pre_scores = detector.score(X_pre_attack) if len(X_pre_attack) else np.zeros(0, dtype=np.float64)
    threshold = float(np.percentile(val_scores, CALIBRATION_PERCENTILE))
    attack_scores = {sc: detector.score(X_attack_by_scenario[sc]) for sc in scenarios}

    per_scenario = {}
    all_attack_scores = []
    for sc in scenarios:
        asc = attack_scores[sc]
        all_attack_scores.append(asc)
        n_pos = len(asc)
        if n_pos == 0:
            per_scenario[sc] = {
                "n_attack_windows": 0,
                "n_negative_val_windows": int(len(val_scores)),
                "auroc": None,
                "average_precision": None,
                "tpr_at_val99": None,
                "auroc_vs_test_benign": None,
            }
            continue
        y = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(len(val_scores), dtype=np.int64)])
        s = np.concatenate([asc, val_scores])
        per_sc = {
            "n_attack_windows": int(n_pos),
            "n_negative_val_windows": int(len(val_scores)),
            "auroc": tie_aware_auroc(y, s),
            "average_precision": tie_aware_average_precision(y, s),
            "tpr_at_val99": float(np.mean(asc >= threshold)),
        }
        if len(test_scores) > 0:
            y2 = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(len(test_scores), dtype=np.int64)])
            s2 = np.concatenate([asc, test_scores])
            per_sc["auroc_vs_test_benign"] = tie_aware_auroc(y2, s2)
        else:
            per_sc["auroc_vs_test_benign"] = None
        per_scenario[sc] = per_sc

    valid_auroc = [per_scenario[sc]["auroc"] for sc in scenarios if per_scenario[sc]["auroc"] is not None]
    valid_ap = [per_scenario[sc]["average_precision"] for sc in scenarios if per_scenario[sc]["average_precision"] is not None]
    valid_tpr = [per_scenario[sc]["tpr_at_val99"] for sc in scenarios if per_scenario[sc]["tpr_at_val99"] is not None]
    all_attack = np.concatenate(all_attack_scores) if all_attack_scores else np.zeros(0)
    return {
        "n_components": n_components,
        "threshold_val99": threshold,
        "val_fpr_at_val99": float(np.mean(val_scores >= threshold)) if len(val_scores) else None,
        "test_benign_fpr_at_val99": float(np.mean(test_scores >= threshold)) if len(test_scores) else None,
        "pre_attack_fpr_at_val99": float(np.mean(pre_scores >= threshold)) if len(pre_scores) else None,
        "overall_attack_tpr_at_val99": float(np.mean(all_attack >= threshold)) if len(all_attack) else None,
        "macro_auroc": float(np.mean(valid_auroc)) if valid_auroc else None,
        "macro_average_precision": float(np.mean(valid_ap)) if valid_ap else None,
        "macro_tpr_at_val99": float(np.mean(valid_tpr)) if valid_tpr else None,
        "per_scenario": per_scenario,
        "_raw": {
            "val_scores": val_scores,
            "test_scores": test_scores,
            "pre_scores": pre_scores,
            "attack_scores": attack_scores,
            "threshold": threshold,
        },
    }


def evaluate_arm(
    name: str,
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test_benign: np.ndarray,
    X_pre_attack: np.ndarray,
    X_attack_by_scenario: Dict[str, np.ndarray],
    scenarios: Sequence[str],
    n_components: int,
    repeats: int,
) -> Dict[str, object]:
    if not scenarios:
        raise ValueError("no scenarios available for evaluation")
    if len(X_val) == 0:
        raise ValueError("no validation windows available")
    runs = []
    for _ in range(max(1, repeats)):
        runs.append(
            _evaluate_once(
                X_train, X_val, X_test_benign, X_pre_attack,
                X_attack_by_scenario, scenarios, n_components,
            )
        )
    base = runs[0]
    # Compare all repeat score arrays and metrics for deterministic repeat check.
    max_diff = 0.0
    for other in runs[1:]:
        for key in ("val_scores", "test_scores", "pre_scores"):
            a = base["_raw"][key]
            b = other["_raw"][key]
            if len(a) != len(b):
                max_diff = float("inf")
            elif len(a):
                max_diff = max(max_diff, float(np.max(np.abs(a - b))))
        for sc in scenarios:
            a = base["_raw"]["attack_scores"][sc]
            b = other["_raw"]["attack_scores"][sc]
            if len(a) != len(b):
                max_diff = float("inf")
            elif len(a):
                max_diff = max(max_diff, float(np.max(np.abs(a - b))))
        max_diff = max(max_diff, abs(float(base["threshold_val99"]) - float(other["threshold_val99"])))
        for metric in ("macro_auroc", "macro_average_precision", "macro_tpr_at_val99"):
            if base.get(metric) is not None and other.get(metric) is not None:
                max_diff = max(max_diff, abs(float(base[metric]) - float(other[metric])))

    clean = {k: v for k, v in base.items() if k != "_raw"}
    clean["arm"] = name
    clean["deterministic_repeats"] = repeats
    clean["repeat_max_abs_diff"] = max_diff
    clean["determinism_bit_identical"] = bool(max_diff == 0.0)
    return clean


def _json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, collections.Counter):
        return {str(k): int(v) for k, v in obj.items()}
    return obj


def run(data_dir: Path, output_path: Path, repeats: int = DETERMINISTIC_REPEATS) -> Dict[str, object]:
    t0 = time.perf_counter()
    print("=" * 80)
    print("E114 — LID-DS 2021 rich host-telemetry gate (pre-registered)")
    print("=" * 80)
    available = [sc for sc in SCENARIOS if (data_dir / f"{sc}.zip").exists()]
    missing = [sc for sc in SCENARIOS if sc not in available]
    print(f"[*] scenarios selected: {SCENARIOS}")
    print(f"[*] present: {available}  missing: {missing}")
    if not available:
        raise SystemExit(f"No LID-DS scenario archives found under {data_dir}")

    t_vocab = time.perf_counter()
    vocab, vocab_stats = fit_vocab(data_dir, available)
    vocab_stats["elapsed_seconds"] = time.perf_counter() - t_vocab
    print(f"[*] fitted benign-training vocab in {vocab_stats['elapsed_seconds']:.1f}s: "
          f"{len(vocab.syscalls)} syscalls, {len(vocab.bigrams)} bigrams, {len(vocab.comms)} comms")

    t_build = time.perf_counter()
    matrices, scenario_stats = build_dataset(data_dir, available, vocab)
    build_seconds = time.perf_counter() - t_build
    print(f"[*] built windows in {build_seconds:.1f}s")

    X_train = matrices["train"]
    X_val = matrices["val"]
    X_test_benign = matrices["test_benign"]
    X_pre_attack = matrices["pre_attack"]
    X_attack_all = matrices["attack"]
    X_attack = {sc: X_attack_all.get(sc, np.zeros((0, FEATURE_DIM), dtype=np.float64)) for sc in available}

    print(f"[*] windows: train={len(X_train)} val={len(X_val)} test_benign={len(X_test_benign)} "
          f"pre_attack={len(X_pre_attack)}")
    for sc in available:
        print(f"    {sc}: attack_windows={len(X_attack[sc])}")
    if len(X_train) == 0 or len(X_val) == 0:
        raise SystemExit("training or validation windows empty; cannot fit detector")

    # Ensure features are finite in [0,1] and the unigram prefix is the baseline.
    for name, arr in [("train", X_train), ("val", X_val), ("test_benign", X_test_benign),
                      ("pre_attack", X_pre_attack)] + [(f"attack:{k}", v) for k, v in X_attack.items()]:
        if len(arr) and (not np.all(np.isfinite(arr)) or arr.min() < 0.0 or arr.max() > 1.0):
            raise AssertionError(f"invalid feature range in {name}")

    X_uni_train = X_train[:, 0:50].copy()
    X_uni_val = X_val[:, 0:50].copy()
    X_uni_test = X_test_benign[:, 0:50].copy()
    X_uni_pre = X_pre_attack[:, 0:50].copy()
    X_uni_attack = {sc: X_attack[sc][:, 0:50].copy() for sc in available}

    print("[*] evaluating unigram_50 (k=8) ...")
    res_uni = evaluate_arm(
        "unigram_50", X_uni_train, X_uni_val, X_uni_test, X_uni_pre, X_uni_attack,
        available, N_COMPONENTS_UNIGRAM, repeats,
    )
    print(f"    macro AUROC={res_uni['macro_auroc']:.6f}")

    print("[*] evaluating rich_128 (k=16) ...")
    res_rich = evaluate_arm(
        "rich_128", X_train, X_val, X_test_benign, X_pre_attack, X_attack,
        available, N_COMPONENTS_RICH, repeats,
    )
    print(f"    macro AUROC={res_rich['macro_auroc']:.6f}")

    # Diagnostic-only non-unigram rich subset (columns 50..127, 78 dims).
    print("[*] evaluating rich_nonunigram_78 diagnostic (k=16) ...")
    X_non = X_train[:, 50:128].copy()
    X_non_val = X_val[:, 50:128].copy()
    X_non_test = X_test_benign[:, 50:128].copy()
    X_non_pre = X_pre_attack[:, 50:128].copy()
    X_non_attack = {sc: X_attack[sc][:, 50:128].copy() for sc in available}
    res_non = evaluate_arm(
        "rich_nonunigram_78_diagnostic", X_non, X_non_val, X_non_test, X_non_pre,
        X_non_attack, available, N_COMPONENTS_RICH, repeats=1,
    )
    print(f"    macro AUROC={res_non['macro_auroc']:.6f} (diagnostic, not gate)")

    rich_auc = res_rich["macro_auroc"]
    uni_auc = res_uni["macro_auroc"]
    gain = float(rich_auc - uni_auc) if rich_auc is not None and uni_auc is not None else None
    passed = bool(rich_auc is not None and uni_auc is not None and rich_auc > uni_auc)
    verdict = "PASS" if passed else "NEGATIVE"

    total_seconds = time.perf_counter() - t0
    result = {
        "experiment": "E114_host_lid_ds_rich_telemetry",
        "title": "LID-DS 2021 rich host-telemetry gate (rich-telemetry protocol; benign-only subspace)",
        "date": "2026-12-18",
        "preregistration": "experiments/E114_host_lid_ds_rich_telemetry/PREREGISTRATION.md",
        "protocol": {
            "dataset": "LID-DS 2021 official Proton Drive public share",
            "source_url": "https://drive.proton.me/urls/BWKRGQK994#fCK9JKL93Sjm",
            "selected_scenarios": SCENARIOS,
            "available_scenarios": available,
            "missing_scenarios": missing,
            "selection_rule": "four smallest official scenario archives by reported archive size, fixed before scoring",
            "window_events": WINDOW_EVENTS,
            "window_rule": "non-overlapping consecutive logical syscalls (exit-paired) per recording; trailing partial dropped",
            "label_rule": "pure benign < attack_ns; pure attack >= attack_ns; mixed windows discarded",
            "negative_pool": "pooled benign validation windows from all available scenarios",
            "threshold_percentile": CALIBRATION_PERCENTILE,
            "threshold_rule": "np.percentile(val_scores, 99); flag if score >= threshold",
            "feature_dim": FEATURE_DIM,
            "feature_groups": {k: v[1] - v[0] for k, v in GROUP_SLICES.items()},
            "detector": "detection.host_held_out_protocol.BenignSubspaceAnomalyDetector(metric='mse')",
            "baseline_n_components": N_COMPONENTS_UNIGRAM,
            "rich_n_components": N_COMPONENTS_RICH,
            "deterministic_repeats_primary": repeats,
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "numpy": np.__version__,
            },
        },
        "data": {
            "vocab": {
                **vocab_stats,
                "top_syscalls": vocab.syscalls,
                "top_bigrams": [list(b) for b in vocab.bigrams],
                "top_comms": vocab.comms,
            },
            "scenarios": scenario_stats,
            "pooled_window_counts": {
                "train": int(len(X_train)),
                "validation": int(len(X_val)),
                "test_benign": int(len(X_test_benign)),
                "pre_attack": int(len(X_pre_attack)),
                "attack": {sc: int(len(X_attack[sc])) for sc in available},
                "attack_total": int(sum(len(X_attack[sc]) for sc in available)),
            },
        },
        "arms": {
            "unigram_50": res_uni,
            "rich_128": res_rich,
            "rich_nonunigram_78_diagnostic": res_non,
        },
        "reference_check": {
            "unigram_is_prefix_of_rich": True,
            "unigram_shape": [int(X_uni_train.shape[0]), 50],
            "rich_shape": [int(X_train.shape[0]), 128],
        },
        "gate": {
            "name": "rich_128_macro_auroc > unigram_50_macro_auroc",
            "metric": "macro AUROC across available scenarios; each scenario pure attack windows vs pooled benign validation windows",
            "rich_macro_auroc": rich_auc,
            "unigram_macro_auroc": uni_auc,
            "gain": gain,
            "passed": passed,
            "gate_passed": passed,
            "verdict": verdict,
            "scope_note": "New LID-DS 2021 rich-telemetry protocol test; not ADFA-LD E104-E113 and not a production/frozen-schema promotion. Prior LID-DS E58/E60/E62/E63 used unpaired syscall-name lines only.",
        },
        "runtime_seconds": total_seconds,
        "vocab_seconds": vocab_stats["elapsed_seconds"],
        "window_build_seconds": build_seconds,
        "evaluation_seconds": total_seconds - build_seconds - vocab_stats["elapsed_seconds"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(_json_ready(result), f, indent=2, sort_keys=False)
    print(f"[*] gate {verdict}: rich={rich_auc:.6f} vs unigram={uni_auc:.6f} (gain={gain:.6f})")
    print(f"[*] wrote {output_path}")
    print(f"[*] total wall {total_seconds:.1f}s")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--repeats", type=int, default=DETERMINISTIC_REPEATS)
    args = ap.parse_args()
    run(args.data_dir, args.out, repeats=args.repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
