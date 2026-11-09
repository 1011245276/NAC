# -*- coding: utf-8 -*-
"""R3 figure: per-dataset s distributions on Split B (clean / adversarial /
harmless), with tau=0.2 and the Split-A Youden threshold marked.

Pure plotting over results/phase1_5/raw_{dataset}.json (produced by
phase15_separability.py, prereg Appendix E). No GPU, no new numbers: every
statistic shown (AUC, thresholds) is already in separability_verdict.json.

Outputs: results/phase1_5/fig_s_distributions.pdf (vector, paper candidate)
         results/phase1_5/fig_s_distributions.png (preview)
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RAW = os.path.join(ROOT, "results", "phase1_5")
DATASETS = ["cifar10", "cifar100", "STL10", "flowers102", "DTD"]
B0, B1 = 256, 768
TAU = 0.2

verdict = json.load(open(os.path.join(RAW, "separability_verdict.json"), encoding="utf-8"))

fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
bins = np.linspace(0.0, 1.6, 65)
for ax, name in zip(axes, DATASETS):
    r = json.load(open(os.path.join(RAW, f"raw_{name}.json"), encoding="utf-8"))
    sc = np.array(r["s_clean"][B0:B1])
    sa = np.array(r["s_adv"][B0:B1])
    sh = np.array(r["s_harmless"][B0:B1])
    tau_y = verdict["per_dataset"][name]["split_a"]["youden_thr"]
    a = verdict["per_dataset"][name]["split_b"]["pairs"]["adv_vs_clean"]
    ax.hist(sc, bins=bins, density=True, alpha=0.55, color="#4477AA", label="clean")
    ax.hist(sa, bins=bins, density=True, alpha=0.55, color="#EE6677", label="adversarial")
    ax.hist(sh, bins=bins, density=True, histtype="step", lw=1.6,
            color="#228833", label="harmless")
    ax.axvline(TAU, color="k", ls="--", lw=1.2)
    ax.axvline(tau_y, color="k", ls=":", lw=1.4)
    verdict_lbl = verdict["per_dataset"][name]["verdict"]
    verdict_en = {"反向可分": "Direction-reversed", "不可分成立": "Non-separable",
                  "证据不足": "Inconclusive", "较强可分": "Separable"}.get(verdict_lbl, verdict_lbl)
    ax.set_title(f"{name}\nAUC={a['auc']:.3f} [{a['ci_lo']:.3f},{a['ci_hi']:.3f}]  {verdict_en}",
                 fontsize=10)
    ax.set_xlabel("s(x)", fontsize=10)
    ax.set_xlim(0.0, 1.6)
axes[0].set_ylabel("density", fontsize=10)

handles = [
    plt.Rectangle((0, 0), 1, 1, fc="#4477AA", alpha=0.55, label="clean"),
    plt.Rectangle((0, 0), 1, 1, fc="#EE6677", alpha=0.55, label="adversarial"),
    Line2D([0], [0], color="#228833", lw=1.6, label="harmless"),
    Line2D([0], [0], color="k", ls="--", lw=1.2, label=r"$\tau$=0.2 (runtime)"),
    Line2D([0], [0], color="k", ls=":", lw=1.4, label="Split-A Youden"),
]
fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=10,
           frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=[0, 0.04, 1, 1])

for ext in ("pdf", "png"):
    p = os.path.join(RAW, f"fig_s_distributions.{ext}")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    print("saved ->", p)
