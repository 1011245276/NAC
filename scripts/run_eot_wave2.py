# -*- coding: utf-8 -*-
"""Research-3 Phase 1 / Wave W2 driver (pre-registered, Appendix D v1.2).

W2 = three-seed caliber: {ttc, nac} x alpha=eps/4 x eps {1,2}/255, seeds 1-2,
five datasets. Eight commands, ~3-4 h. (Seed 0 is already supplied by W1a.)

Checks: S2 (undefended mean >10% -> stop), S4 log validation, and a cross-seed
S1 direction check: def(alpha=eps/4, seed s) must NOT exceed the seed-0
def(alpha=eps) reference from W1c at the same eps (D.4 S1 wording covers "any"
alpha=eps/4 unit; the alpha=eps reference exists only at seed 0, so the
comparison for seeds 1-2 is necessarily cross-seed).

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
LAUNCH_LOG = OUT_BASE / "wave2_launcher.log"

DATASETS = ["cifar10", "cifar100", "STL10", "flowers102", "DTD"]

# (eps, alpha=eps/4, method, seed)
COMMANDS = [
    (1.0, 0.25, "ttc", 1),
    (1.0, 0.25, "nac", 1),
    (1.0, 0.25, "ttc", 2),
    (1.0, 0.25, "nac", 2),
    (2.0, 0.5, "ttc", 1),
    (2.0, 0.5, "nac", 1),
    (2.0, 0.5, "ttc", 2),
    (2.0, 0.5, "nac", 2),
]

TAG = {"ttc": "ttc", "nac": "nac_m0.9"}

# Seed-0 alpha=eps references from W1c (for cross-seed S1)
S1_REF = {  # eps -> {tag: outdir-relative log path}
    1.0: OUT_BASE / "eps1.0_step1.0_seed0" / "pgd_eps_1.0",
    2.0: OUT_BASE / "eps2.0_step2.0_seed0" / "pgd_eps_2.0",
}

CMD_TEMPLATE = (
    "python nac_fair_experiment.py --evaluate True --batch_size 64 "
    "--num_workers 0 --test_set cifar10 cifar100 STL10 flowers102 DTD "
    "--test_attack_type pgd --test_eps {E} --test_numsteps 10 "
    "--test_stepsize {A} --method null_patch --root ./data "
    "--dataset cifar10 --seed {S} --num_seeds 1 --tau_thres 0.2 --beta 2.0 "
    "--ttc_eps 4.0 --ttc_numsteps 2 --ttc_stepsize 1.0 "
    "--counterattack {M} --outdir ./results/phase1/eps{E}_step{A}_seed{S}"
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


def log_dir(eps, step, method, seed):
    return OUT_BASE / f"eps{eps}_step{step}_seed{seed}" / f"pgd_eps_{eps}" / TAG[method]


def check(results):
    verdict = {"units": results, "s1": [], "s2": [], "stop_triggered": False}

    # S2: undefended five-dataset mean > 10%
    for unit, r in results.items():
        if r["summary"] and r["summary"][0] > 10.0:
            verdict["s2"].append({"unit": unit, "avg_adv": r["summary"][0]})

    # Cross-seed S1: def(alpha=eps/4, seed s) > def(alpha=eps, seed 0) -> stop
    for unit, r in results.items():
        if not r["summary"]:
            continue
        eps_s, step_s, tag_seed = unit.split("/")
        tag, seed = tag_seed.rsplit("_seed", 1)
        eps = float(eps_s[3:])
        ref_base = S1_REF.get(eps)
        if ref_base is None:
            continue
        _, ref_summary = parse_seed_log(ref_base / tag / "seed_0.log", tag)
        if ref_summary is None:
            log(f"S1 REF MISSING: {ref_base / tag / 'seed_0.log'}")
            verdict["stop_triggered"] = True
            continue
        entry = {"unit": unit, "def_step_quarter": r["summary"][1],
                 "def_eps_seed0": ref_summary[1],
                 "reversed": r["summary"][1] > ref_summary[1]}
        verdict["s1"].append(entry)
        if entry["reversed"]:
            log(f"S1 REVERSAL (cross-seed): {unit} def={r['summary'][1]:.2f} "
                f"> seed0 alpha=eps def={ref_summary[1]:.2f}")

    verdict["stop_triggered"] = (
        verdict["stop_triggered"]
        or bool(verdict["s2"])
        or any(e["reversed"] for e in verdict["s1"])
        or any(not r["s4_pass"] for r in results.values())
    )
    return verdict


def main():
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    log("=== W2 launch: 8 commands, {ttc,nac} x alpha=eps/4 x eps{1,2}/255 x seeds{1,2}, 5 datasets ===")

    results = {}
    for i, (eps, step, method, seed) in enumerate(COMMANDS, 1):
        tag = TAG[method]
        d = log_dir(eps, step, method, seed)
        unit = f"eps{eps}/alpha{step}/{tag}_seed{seed}"
        log(f"--- command {i}/8 [{unit}] ---")

        log_file = d / f"seed_{seed}.log"
        per_ds, summary = parse_seed_log(log_file, tag)
        if per_ds is not None:
            log(f"SKIP (already complete): {log_file}")
        else:
            cmd = CMD_TEMPLATE.format(E=eps, A=step, M=method, S=seed)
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
            per_ds, summary = parse_seed_log(log_file, tag)

        results[unit] = {"outdir": str(d), "per_dataset": per_ds,
                         "summary": summary, "s4_pass": per_ds is not None}
        if per_ds is None:
            log(f"S4 FAILED: {unit} -- log missing/incomplete, must fix and re-run")
        else:
            log(f"S4 OK: SUMMARY avg def={summary[1]:.2f} | per-dataset def="
                + ",".join(f"{ds}:{per_ds[ds]['def']:.2f}" for ds in DATASETS))

    verdict = check(results)
    out = OUT_BASE / "wave2_verdict.json"
    out.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    log(f"verdict written: {out}")
    log("W2 done. Three-seed caliber for alpha=eps/4 cells complete (seed 0 from W1a).")
    return 2 if verdict["stop_triggered"] else 0


if __name__ == "__main__":
    sys.exit(main())
