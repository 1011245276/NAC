# -*- coding: utf-8 -*-
"""Research-3 Phase 1 / Wave W1c driver (pre-registered, Appendix D v1.2).

W1c = normal-caliber control: {ttc, nac} x alpha=eps x eps {1,2}/255,
seed 0, five datasets. Four commands, ~1.8-2 h.

W1c supplies the alpha=eps decision endpoint that the S1 direction-reversal
check needs; on completion this driver runs the JOINT S1 check against the
W1a alpha=eps/4 units, plus S2/S3 (anchors +/-2pp, five-dataset means) and
S4 log validation, writing results/phase1/wave1c_verdict.json.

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
LAUNCH_LOG = OUT_BASE / "wave1c_launcher.log"

DATASETS = ["cifar10", "cifar100", "STL10", "flowers102", "DTD"]

COMMANDS = [
    (1.0, 1.0, "ttc"),
    (1.0, 1.0, "nac"),
    (2.0, 2.0, "ttc"),
    (2.0, 2.0, "nac"),
]

ANCHORS = {
    (1.0, 1.0): {"ttc": 37.24, "nac_m0.9": 40.79},
    (2.0, 2.0): {"ttc": 26.21, "nac_m0.9": 35.22},
}

TAG = {"ttc": "ttc", "nac": "nac_m0.9"}

CMD_TEMPLATE = (
    "python nac_fair_experiment.py --evaluate True --batch_size 64 "
    "--num_workers 0 --test_set cifar10 cifar100 STL10 flowers102 DTD "
    "--test_attack_type pgd --test_eps {E} --test_numsteps 10 "
    "--test_stepsize {A} --method null_patch --root ./data "
    "--dataset cifar10 --seed 0 --num_seeds 1 --tau_thres 0.2 --beta 2.0 "
    "--ttc_eps 4.0 --ttc_numsteps 2 --ttc_stepsize 1.0 "
    "--counterattack {M} --outdir ./results/phase1/eps{E}_step{A}_seed0"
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


def load_units(wave_commands, launcher_name):
    """Parse existing logs for a command list; used for W1a (S1 joint check)."""
    units = {}
    for eps, step, method in wave_commands:
        tag = TAG[method]
        d = OUT_BASE / f"eps{eps}_step{step}_seed0" / f"pgd_eps_{eps}" / tag
        per_ds, summary = parse_seed_log(d / "seed_0.log", tag)
        unit = f"eps{eps}/alpha{step}/{tag}"
        units[unit] = {"outdir": str(d), "per_dataset": per_ds,
                       "summary": summary, "s4_pass": per_ds is not None}
    return units


def check(results):
    verdict = {"units": results, "s1": [], "s2": [], "s3": [], "stop_triggered": False}

    means = {}
    for unit, r in results.items():
        if r["per_dataset"]:
            eps, step, tag = unit.split("/")
            means[(float(eps[3:]), float(step[5:]), tag)] = r["summary"][1]

    # S2: undefended five-dataset mean > 10%
    for unit, r in results.items():
        if r["summary"] and r["summary"][0] > 10.0:
            verdict["s2"].append({"unit": unit, "avg_adv": r["summary"][0]})

    # S3: anchor deviation > 2pp (five-dataset means only)
    for unit, r in results.items():
        if not r["summary"]:
            continue
        eps, step, tag = unit.split("/")
        anchor = ANCHORS.get((float(eps[3:]), float(step[5:])), {}).get(tag)
        if anchor is not None:
            dev = r["summary"][1] - anchor
            entry = {"unit": unit, "def": r["summary"][1], "anchor": anchor,
                     "dev_pp": round(dev, 2), "pass": abs(dev) <= 2.0}
            verdict["s3"].append(entry)
            if not entry["pass"]:
                log(f"S3 DEVIATION: {unit} def={entry['def']:.2f} anchor={anchor} dev={dev:+.2f}pp")

    # JOINT S1 (W1a + W1c): def(alpha=eps/4) above def(alpha=eps) at same eps -> stop
    w1a = load_units([(1.0, 0.25, "ttc"), (1.0, 0.25, "nac"),
                      (2.0, 0.5, "ttc"), (2.0, 0.5, "nac")], "wave1a")
    for unit, r in w1a.items():
        if r["per_dataset"]:
            eps, step, tag = unit.split("/")
            means[(float(eps[3:]), float(step[5:]), tag)] = r["summary"][1]
    for (eps, step, tag), m in sorted(means.items()):
        if abs(step - eps / 4) < 1e-9:
            base = means.get((eps, eps, tag))
            if base is not None:
                entry = {"eps": eps, "tag": tag, "def_step_quarter": m,
                         "def_eps": base, "reversed": m > base}
                verdict["s1"].append(entry)
                if entry["reversed"]:
                    log(f"S1 REVERSAL: eps={eps} {tag} def(alpha=eps/4)={m:.2f} > def(alpha=eps)={base:.2f}")

    verdict["stop_triggered"] = (
        bool(verdict["s2"]) or any(not e["pass"] for e in verdict["s3"])
        or any(e["reversed"] for e in verdict["s1"])
        or any(not r["s4_pass"] for r in results.values())
    )
    return verdict


def main():
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    log("=== W1c launch: 4 commands, {ttc,nac} x alpha=eps x eps{1,2}/255, seed 0, 5 datasets ===")

    results = {}
    for i, (eps, step, method) in enumerate(COMMANDS, 1):
        tag = TAG[method]
        d = OUT_BASE / f"eps{eps}_step{step}_seed0" / f"pgd_eps_{eps}" / tag
        unit = f"eps{eps}/alpha{step}/{tag}"
        log(f"--- command {i}/4 [{unit}] ---")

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
    out = OUT_BASE / "wave1c_verdict.json"
    out.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    log(f"verdict written: {out}")
    log("W1c done. Joint S1 computed over W1a+W1c; W1b/W1d/W2/W3 await the manual gate.")
    return 2 if verdict["stop_triggered"] else 0


if __name__ == "__main__":
    sys.exit(main())
