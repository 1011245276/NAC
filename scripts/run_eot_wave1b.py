# -*- coding: utf-8 -*-
"""Research-3 Phase 1 / Wave W1b driver (pre-registered, Appendix D v1.2).

W1b = curve-shape grid: {ttc, nac} x alpha in {eps/2, eps/10} x eps {1,2,4}/255,
CIFAR-10 + STL-10, seed 0. Twelve commands, ~2.5-3 h.

Per D.3 these 2-dataset cells carry NO anchors; only S2 (undefended mean
>10% -> stop) and S4 log validation apply. Curve-shape claims are made on
these cells during analysis; they do not feed the S1/S3 gate.

Resume semantics identical to run_eot_wave1a.py.
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = ROOT / "results" / "phase1"
LAUNCH_LOG = OUT_BASE / "wave1b_launcher.log"

DATASETS = ["cifar10", "STL10"]

# (eps, alpha): alpha in {eps/2, eps/10} per eps
EPS_ALPHA = [(1.0, 0.5), (1.0, 0.1), (2.0, 1.0), (2.0, 0.2), (4.0, 2.0), (4.0, 0.4)]
COMMANDS = [(e, a, m) for (e, a) in EPS_ALPHA for m in ("ttc", "nac")]

TAG = {"ttc": "ttc", "nac": "nac_m0.9"}

CMD_TEMPLATE = (
    "python nac_fair_experiment.py --evaluate True --batch_size 64 "
    "--num_workers 0 --test_set cifar10 STL10 "
    "--test_attack_type pgd --test_eps {E} --test_numsteps 10 "
    "--test_stepsize {A} --method null_patch --root ./data "
    "--dataset cifar10 --seed 0 --num_seeds 1 --tau_thres 0.2 --beta 2.0 "
    "--ttc_eps 4.0 --ttc_numsteps 2 --ttc_stepsize 1.0 "
    "--counterattack {M} --outdir ./results/phase1/2ds_eps{E}_step{A}_seed0"
)

INFO_RE = re.compile(
    r"INFO - (\w+): clean=([0-9.]+) \| adv=([0-9.]+) \| "
    r"adv\+([\w.]+)=([0-9.]+) \| gain=([0-9.-]+)"
)
SUMMARY_RE = re.compile(r"SUMMARY: avg adv=([0-9.]+) \| avg def=([0-9.]+) \| avg gain=([0-9.-]+)")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LAUNCH_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_seed_log(path, tag):
    if not path.exists():
        return None, None
    per_ds, summary = {}, None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = INFO_RE.search(line)
        if m and m.group(4) == tag:
            per_ds[m.group(1)] = {
                "clean": float(m.group(2)),
                "adv": float(m.group(3)),
                "def": float(m.group(5)),
                "gain": float(m.group(6)),
            }
        m = SUMMARY_RE.search(line)
        if m:
            summary = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    complete = summary is not None and all(ds in per_ds for ds in DATASETS)
    return (per_ds, summary) if complete else (None, None)


def log_dir(eps, step, method):
    return OUT_BASE / f"2ds_eps{eps}_step{step}_seed0" / f"pgd_eps_{eps}" / TAG[method]


def check(results):
    verdict = {"units": results, "s2": [], "stop_triggered": False}

    # S2: undefended 2-dataset mean > 10% (hard, D.4)
    for unit, r in results.items():
        if r["summary"] and r["summary"][0] > 10.0:
            verdict["s2"].append({"unit": unit, "avg_adv": r["summary"][0]})

    verdict["stop_triggered"] = (
        bool(verdict["s2"])
        or any(not r["s4_pass"] for r in results.values())
    )
    return verdict


def main():
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    log("=== W1b launch: 12 commands, {ttc,nac} x alpha{eps/2,eps/10} x eps{1,2,4}/255, cifar10+STL10, seed 0 ===")

    results = {}
    for i, (eps, step, method) in enumerate(COMMANDS, 1):
        tag = TAG[method]
        d = log_dir(eps, step, method)
        unit = f"eps{eps}/alpha{step}/{tag}"
        log(f"--- command {i}/12 [{unit}] ---")

        per_ds, summary = parse_seed_log(d / "seed_0.log", tag)
        if per_ds is not None:
            log(f"SKIP (already complete): {d / 'seed_0.log'}")
        else:
            cmd = CMD_TEMPLATE.format(E=eps, A=step, M=method)
            log(f"RUN: {cmd}")
            t0 = time.time()
            proc = subprocess.run(
                cmd, cwd=ROOT, shell=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            dur = (time.time() - t0) / 60
            tail = proc.stdout.strip().splitlines()[-3:] if proc.stdout else []
            for t in tail:
                log(f"  stdout| {t.strip()}")
            log(f"rc={proc.returncode} elapsed={dur:.1f} min")
            per_ds, summary = parse_seed_log(d / "seed_0.log", tag)

        results[unit] = {"outdir": str(d), "per_dataset": per_ds,
                         "summary": summary, "s4_pass": per_ds is not None}
        if per_ds is None:
            log(f"S4 FAILED: {unit} -- log missing/incomplete, must fix and re-run")
        else:
            log(f"S4 OK: SUMMARY avg def={summary[1]:.2f} | per-dataset def="
                + ",".join(f"{ds}:{per_ds[ds]['def']:.2f}" for ds in DATASETS))

    verdict = check(results)
    out = OUT_BASE / "wave1b_verdict.json"
    out.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    log(f"verdict written: {out}")
    log("W1b done. No anchors for 2-dataset cells (D.3); S2/S4 only.")
    return 2 if verdict["stop_triggered"] else 0


if __name__ == "__main__":
    sys.exit(main())
