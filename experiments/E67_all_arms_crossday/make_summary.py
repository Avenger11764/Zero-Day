"""E67 — build the slim, committable summary from the 370 MB checkpoint.

The raw E67 checkpoint holds per-node scores for every day x seed x arm, which is
370 MB and is correctly refused by GitHub. Everything quotable is a per-day AUC,
a per-family AUC and the fused curve, so those are distilled here into a small
file. The per-node scores stay on disk (gitignored) and are recomputable from the
E65 cache plus the E66 arms.

    python experiments/E67_all_arms_crossday/make_summary.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "E66_arm_bakeoff"))
from exp_e66_bakeoff import roc_auc                      # noqa: E402

RAW = Path(__file__).resolve().parent / "exp_e67_crossday.json"
CACHE = ROOT / "experiments" / "E65_graph_cache" / "cache"
OUT = Path(__file__).resolve().parent / "exp_e67_SUMMARY.json"
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]


def node_families(day):
    b = torch.load(CACHE / f"{day}_w60_v2.pt", weights_only=False)
    # node_fam is graph -> host -> [families]; flatten the host axis to a set so
    # membership tests are cheap and the nesting is not assumed flat twice
    return [[list(hf) for hf in g] for g in b["node_fam"]]


def main():
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    # dedupe before anything is counted: the raw checkpoint holds 60 entries for 30
    # unique cells because the original resume check tested a string against a list
    # of dicts and never matched
    def ckey(c):
        return f"{c['arm']}|{c['kind']}|{c['train_day']}|{c['seed']}"
    seen, uniq = set(), []
    for c in raw["cells"]:
        if ckey(c) in seen:
            continue
        seen.add(ckey(c))
        uniq.append(c)
    if len(uniq) != len(raw["cells"]):
        print(f"  deduped {len(raw['cells'])} -> {len(uniq)} cells")
    cells = [c for c in uniq if not c.get("error")]
    FAM = {d: node_families(d) for d in DAYS}

    out = {"_note": "Slim summary distilled from exp_e67_crossday.json, which is "
                    "gitignored for size (370 MB of per-node scores). Regenerate "
                    "with make_summary.py.",
           "meta": raw["meta"], "per_day": {}, "per_family": {}, "fused": {}}

    # ---- per day ---------------------------------------------------------
    for arm in sorted({c["arm"] for c in cells}):
        rs = [c for c in cells if c["arm"] == arm]
        out["per_day"][arm] = {}
        for d in DAYS:
            v = [c["eval"][d]["ALL"] for c in rs
                 if c["eval"].get(d, {}).get("ALL") is not None]
            if v:
                out["per_day"][arm][d] = {
                    "mean": round(float(np.mean(v)), 4),
                    "sd": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0,
                    "n_seeds": len(v)}
        out["per_day"][arm]["_train_days"] = sorted(
            {c["train_day"] for c in rs})

    # ---- per family, unsupervised arms only -------------------------------
    out["per_family"] = {}
    for arm in ("gnn_ae", "vae"):
        rs = [c for c in cells if c["arm"] == arm]
        acc: dict[str, dict] = {}
        for d in DAYS:
            names = sorted({f for g in FAM[d] for h in g for f in h})
            for fam in names:
                per = []
                for r in rs:
                    sc, lb = [], []
                    for gs, hf in zip(r["scores"][d], FAM[d]):
                        s = np.asarray(gs, dtype=float)
                        pos = np.array([fam in x for x in hf])
                        neg = np.array([not any(x) for x in hf])
                        sc += list(s[pos]) + list(s[neg])
                        lb += [1] * int(pos.sum()) + [0] * int(neg.sum())
                    if 1 in lb and 0 in lb:
                        per.append(roc_auc(sc, lb))
                if per:
                    acc.setdefault(fam, {}).setdefault(d, []).extend(per)
        out["per_family"][arm] = {
            k: {"day": d, "mean": round(float(np.mean(v)), 4), "n": len(v),
                "sd": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0}
            for k, dd in acc.items() for d, v in dd.items()}

    # ---- gaps -------------------------------------------------------------
    gaps, neg = [], 0
    detail = []
    for c in cells:
        td = c["train_day"]
        sd = c["eval"].get(td, {}).get("ALL")
        if sd is None:
            continue
        for d in DAYS:
            if d == td:
                continue
            cd = c["eval"].get(d, {}).get("ALL")
            if cd is None:
                continue
            g_ = round(sd - cd, 4)
            gaps.append(g_)
            neg += g_ < 0
            detail.append({"arm": c["arm"], "train_day": td, "eval_day": d,
                           "same_day": sd, "cross_day": cd, "gap": g_})
    out["gaps"] = {"n_triples": len(gaps),
                   "mean": round(float(np.mean(gaps)), 4) if gaps else None,
                   "min": min(gaps) if gaps else None,
                   "max": max(gaps) if gaps else None,
                   "pairs_where_cross_day_won": neg,
                   "detail": detail}
    for s in (raw.get("fused") or {}):
        out["fused"][s] = raw["fused"][s]

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"  wrote {OUT.name} ({OUT.stat().st_size/1024:.0f} KB)")
    print(f"  gaps: mean {out['gaps']['mean']} over {out['gaps']['n_triples']} "
          f"triples, cross-day won {neg}")
    for arm in ("gnn_ae", "vae"):
        pf = out["per_family"].get(arm) or {}
        if pf:
            m = np.mean([v["mean"] for v in pf.values()])
            print(f"  {arm}: {len(pf)} families, mean {m:.4f}")


if __name__ == "__main__":
    main()