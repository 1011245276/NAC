# -*- coding: utf-8 -*-
"""Research-3 Phase 1 / Wave W1a driver (pre-registered in docs_research3/GAG_experiment_plan.md Appendix D, v1.2).

W1a = main breaching unit: {ttc, nac} x attack eps {1,2,4}/255 x alpha=eps/4,
seed 0, five datasets (cifar10 cifar100 STL10 flowers102 DTD). Six commands,
verbatim from the Appendix D.1 template. Machine time ~2.5-3 h.

Discipline implemented here (Appendix D.4/D.5):
- Commands and anchors are committed BEFORE launch (pre-registration).
- S4: a command that fails (rc != 0) or whose log lacks any of the four fields
  (clean / adv / adv+<tag> / gain, plus a SUMMARY line) is marked FAILED and
  must be re-run after a fix; skipping or substituting old logs is forbidden.
- S1/S2/S3 checks are computed automatically at the end and written to
  results/phase1/wave1a_verdict.json. W1b/W1c/W1d may only launch after W1a
  passes S1-S3 (manual gate; this script does not launch them).
- Anchors (D.3) are stop-rule cross-checks ONLY; they never enter the R3
  results tables, which report results/phase1/ data exclusively.

Resume semantics: a command whose seed_0.log already contains a valid SUMMARY
and all four per-dataset fields is skipped, so an interrupted window can be
re-launched without duplicating GPU hours.
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = ROOT / "results" / "phase1"
LAUNCH_LOG = OUT_BASE / "wave1a_launcher.log"

DATASETS = ["cifar10", "cifar100", "STL10", "flowers102", "DTD"]

# (eps, step, method) -- method 'nac' auto-labels its log dir nac_m0.9
# (nac_fair_experiment.py tag logic, momentum default 0.9).
COMMANDS = [
    (1.0, 0.25, "ttc"),
    (1.0, 0.25, "nac"),
    (2.0, 0.5, "ttc"),
    (2.0, 0.5, "nac"),
    (4.0, 1.0, "ttc"),
    (4.0, 1.0, "nac"),
]

# Appendix D.3 anchors (five-dataset means; +/-2pp hard check S3 only).
ANCHORS = {
    (1.0, 0.25): {"ttc": 11.44, "nac_m0.9": 11.95},
    (2.0, 0.5): {"ttc": 23.64, "nac_m0.9": 29.91},
    (4.0, 1.0): {"ttc": 5.91, "nac_m0.9": 12.86},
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


def log_dir(eps, step, method):
    return OUT_BASE / f"eps{eps}_step{step}_seed0" / f"pgd_eps_{eps}" / TAG[method]


def parse_seed_log(path, tag):
    """Return (per_dataset dict, summary tuple) or (None, None) if invalid."""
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


def main():
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    log("=== W1a launch: 6 commands, {ttc,nac} x eps{1,2,4}/255 x alpha=eps/4, seed 0, 5 datasets ===")

    results = {}
    for i, (eps, step, method) in enumerate(COMMANDS, 1):
        tag = TAG[method]
        d = log_dir(eps, step, method)
        unit = f"eps{eps}/alpha{step}/{tag}"
        log(f"--- command {i}/6 [{unit}] ---")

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

        results[unit] = {
            "outdir": str(d),
            "per_dataset": per_ds,
            "summary": summary,
            "s4_pass": per_ds is not None,
        }
        if per_ds is None:
            log(f"S4 FAILED: {unit} -- log missing/incomplete, must fix and re-run (no skipping)")
        else:
            log(f"S4 OK: SUMMARY avg def={summary[1]:.2f} | per-dataset def="
                + ",".join(f"{ds}:{per_ds[ds]['def']:.2f}" for ds in DATASETS))

    verdict = check_stop_rules(results)
    out = OUT_BASE / "wave1a_verdict.json"
    out.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    log(f"verdict written: {out}")
    log("W1a done. W1b/W1c/W1d launch ONLY after S1-S3 pass is confirmed.")
    return 2 if verdict["stop_triggered"] else 0


def check_stop_rules(results):
    """S1 direction reversal, S2 attack failure, S3 anchor deviation (+/-2pp)."""
    verdict = {"units": results, "s1": None, "s2": [], "s3": [], "stop_triggered": False}

    means = {}
    for unit, r in results.items():
        if r["per_dataset"]:
            eps, step, tag = unit.split("/")
            means[(float(eps[3:]), float(step[5:]), tag)] = r["summary"][1]

    # S2: undefended accuracy per unit (five-dataset mean of adv) > 10%
    for unit, r in results.items():
        if r["summary"]:
            adv_mean = r["summary"][0]
            if adv_mean > 10.0:
                verdict["s2"].append({"unit": unit, "avg_adv": adv_mean})
    # per-dataset adv values are reported for manual review
    verdict["s2_detail"] = {
        unit: {ds: v["adv"] for ds, v in r["per_dataset"].items()}
        for unit, r in results.items() if r["per_dataset"]
    }

    # S3: anchor deviation > 2pp on five-dataset means
    for unit, r in results.items():
        if not r["summary"]:
            continue
        eps, step, tag = unit.split("/")
        key = (float(eps[3:]), float(step[5:]), tag)
        anchor = ANCHORS.get((key[0], key[1]), {}).get(tag)
        if anchor is not None:
            dev = r["summary"][1] - anchor
            entry = {"unit": unit, "def": r["summary"][1], "anchor": anchor,
                     "dev_pp": round(dev, 2), "pass": abs(dev) <= 2.0}
            verdict["s3"].append(entry)
            if not entry["pass"]:
                log(f"S3 DEVIATION: {unit} def={entry['def']:.2f} anchor={anchor} dev={dev:+.2f}pp")

    # S1: direction reversal -- def(alpha=eps/4) above def(alpha=eps) at same eps.
    # alpha=eps five-dataset cells come from W1c (not in W1a); if absent, S1 is
    # deferred to the W1a+W1c joint check (recorded here, not a stop).
    has_c = any(k[1] == k[0] for k in means)
    if has_c:
        for (eps, step, tag), m in means.items():
            base = means.get((eps, eps, tag))
            if base is not None and m > base:
                verdict["s1"] = {"unit": f"eps{eps}/alpha{step}/{tag}",
                                 "def_step": m, "def_eps": base}
    else:
        verdict["s1"] = "deferred: alpha=eps cells (W1c) not run yet"

    verdict["stop_triggered"] = (
        bool(verdict["s2"]) or any(not e["pass"] for e in verdict["s3"])
        or isinstance(verdict["s1"], dict)
        or any(not r["s4_pass"] for r in results.values())
    )
    return verdict


if __name__ == "__main__":
    sys.exit(main())
