# -*- coding: utf-8 -*-
"""Research-3 Phase 1.5: single-scalar gating separability statistics.

Pre-registered in docs_research3/GAG_experiment_plan.md Appendix E (v1.1).
This script only implements E.1-E.4; it selects nothing that E does not specify.

PRE-REGISTERED DEFINITIONS (frozen before launch, see Appendix E.1/E.2):
  - s(x) = ||f(x+d0) - f(x)|| / ||f(x)||, d0 ~ U(-eps_def, eps_def), eps_def = 4/255
    (runtime convention, clip_img_preprocessing), 2 probe draws, seeds 9100/9101,
    d0 drawn ONCE for the whole stack then applied in chunks (matches a single
    gate() call on the full set).
  - Clean         : unperturbed test images.
  - Adversarial   : PGD l_inf, eps_att = 1/255, alpha = eps/4 (10 steps, random
                    init per attacks.py:attack_pgd -- the runner's protocol),
                    i.e. the W1a eps=1 alpha=eps/4 unit.
  - Adv-success   : adversarial samples whose undefended prediction is wrong.
  - Harmless      : random uniform noise in [-eps, +eps] with eps = 1/255, same
                    budget as the adversarial samples; reported with clean-acc
                    delta (E.1 requires <= 2pp for the class to be meaningful).
  - Split A = first 256 images of the deterministic loader order (threshold
    selection + distribution display); Split B = next 512, non-overlapping
    (ALL reported AUC / TPR / FPR come from Split B only).
  - Threshold transfer: Youden optimum picked on CIFAR-10 Split A, frozen, then
    applied to Split B of the other four datasets. No re-selection per dataset.

Outputs: results/phase1_5/raw_{dataset}.json (per-sample s + masks) and
results/phase1_5/separability_verdict.json (statistics + E.4 verdicts).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np
import torch
import torch.nn.functional as F

from replace import clip
from models.prompters import TokenPrompter, NullPrompter
from attacks import attack_pgd
from nac_fair_experiment import (load_val_dataset, get_text_prompts_val,
                                 clip_img_preprocessing, multiGPU_CLIP,
                                 parse_options)
from utils import convert_models_to_fp32

# ---------------------------------------------------------------- frozen config
DATASETS = ["cifar10", "cifar100", "STL10", "flowers102", "DTD"]
N_TOTAL = 768
N_A = 256                      # Split A
SPLIT_B = (256, 768)           # Split B
EPS_ATT = 1.0                  # 1/255, the W1a eps=1 unit
ALPHA_ATT = 0.25              # eps/4
ATT_STEPS = 10
EPS_DEF = 4.0                  # gating probe budget (4/255)
PROBE_SEEDS = (9100, 9101)
PROBE_DRAWS = 2
TAU_ORIG = 0.2
BOOT_B = 10000
BOOT_SEED = 20261107
CHUNK_ENC = 128
CHUNK_ATK = 64
OUT_DIR = os.path.join("results", "phase1_5")

device = "cuda"

sys.argv = [
    "nac_fair_experiment.py", "--evaluate", "True", "--batch_size", "32",
    "--test_set", "cifar10", "--test_attack_type", "pgd",
    "--test_eps", str(EPS_ATT), "--test_numsteps", str(ATT_STEPS),
    "--test_stepsize", str(ALPHA_ATT), "--method", "null_patch",
    "--root", "./data", "--dataset", "cifar10", "--seed", "0", "--num_seeds", "1",
    "--tau_thres", str(TAU_ORIG), "--beta", "2.0",
    "--ttc_eps", str(EPS_DEF), "--ttc_numsteps", "2", "--ttc_stepsize", "1.0",
    "--counterattack", "ttc", "--outdir", os.path.join("results", "_phase1_5_tmp"),
]
args = parse_options()
args.ttc_eps = args.ttc_eps / 255.
args.ttc_stepsize = args.ttc_stepsize / 255.
args.test_eps = args.test_eps / 255.
args.test_stepsize = args.test_stepsize / 255.
args.imagenet_root = os.path.join(args.root, "imagenet-100", "imagenet_folder")
args.tinyimagenet_root = os.path.join(args.root, "tiny-imagenet-200", "tiny-imagenet-200")

model, _ = clip.load("ViT-B/32", device, jit=False, prompt_len=0)
for p in model.parameters():
    p.requires_grad = False
convert_models_to_fp32(model)
model = torch.nn.DataParallel(model)
model.eval()
prompter = torch.nn.DataParallel(NullPrompter()).cuda()
add_prompter = torch.nn.DataParallel(TokenPrompter(0)).cuda()
criterion = torch.nn.CrossEntropyLoss()


def load_images(name, n=N_TOTAL):
    val_dataset, val_loader = load_val_dataset(args, name)
    ims, tgs = [], []
    seen = 0
    for im, tg in val_loader:
        ims.append(im)
        tgs.append(tg)
        seen += im.shape[0]
        if seen >= n:
            break
    x = torch.cat(ims)[:n].to(device)
    y = torch.cat(tgs)[:n].to(device)
    texts = get_text_prompts_val([val_dataset], [name])[0]
    tt = clip.tokenize(texts).to(device)
    return x, y, tt


def predict(x, tt, name):
    outs = []
    with torch.no_grad():
        for i in range(0, x.shape[0], CHUNK_ENC):
            xc = x[i:i + CHUNK_ENC]
            out = multiGPU_CLIP(None, None, None, model,
                                prompter(clip_img_preprocessing(xc)),
                                text_tokens=tt, prompt_token=None,
                                dataset_name=name)[0]
            outs.append(out.argmax(1))
    return torch.cat(outs)


def s_of(x, name):
    """Per-sample s; probe d0 drawn once for the whole stack on CPU (one draw
    per probe), then moved to GPU chunk-wise to stay inside 8 GB."""
    eps = args.ttc_eps
    acc = torch.zeros(x.shape[0], device=x.device)
    for j in range(PROBE_DRAWS):
        torch.manual_seed(PROBE_SEEDS[j])
        d0 = torch.empty(x.shape, dtype=x.dtype).uniform_(-eps, eps)
        for i in range(0, x.shape[0], CHUNK_ENC):
            xc = x[i:i + CHUNK_ENC]
            dc = d0[i:i + CHUNK_ENC].to(x.device)
            with torch.no_grad():
                f = model.module.encode_image
                pt = add_prompter()
                ori = f(prompter(clip_img_preprocessing(xc)), pt)
                on = ori.norm(dim=-1)
                at = f(prompter(clip_img_preprocessing(torch.clamp(xc + dc, 0, 1))), pt)
                acc[i:i + CHUNK_ENC] += (at - ori).norm(dim=-1) / on
    return (acc / PROBE_DRAWS).cpu().numpy()


def adv_of(x, y, tt, name):
    """Runner-protocol PGD (attacks.py:attack_pgd, random init, fixed seed)."""
    outs = []
    for i in range(0, x.shape[0], CHUNK_ATK):
        xc, yc = x[i:i + CHUNK_ATK], y[i:i + CHUNK_ATK]
        torch.manual_seed(4242 + i)
        delta = attack_pgd(None, prompter, model, None, None, add_prompter,
                           criterion, xc, yc, args.test_stepsize, ATT_STEPS,
                           "l_inf", text_tokens=tt, epsilon=args.test_eps,
                           dataset_name=name)
        outs.append(torch.clamp(xc + delta, 0, 1))
    return torch.cat(outs)


def harmless_of(x):
    torch.manual_seed(7777)
    n = torch.empty_like(x).uniform_(-args.test_eps, args.test_eps)
    return torch.clamp(x + n, 0, 1)


# ---------------------------------------------------------------- statistics
def auc_score(pos, neg):
    """Rank-based AUC (ties get average ranks)."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    all_v = np.concatenate([pos, neg])
    order = all_v.argsort()
    ranks = np.empty(len(all_v), dtype=np.float64)
    ranks[order] = np.arange(1, len(all_v) + 1, dtype=np.float64)
    # average ranks for ties
    _, inv, counts = np.unique(all_v, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    start = cum - counts
    avg_rank = (start + cum + 1) / 2.0
    ranks = avg_rank[inv]
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def bootstrap_ci(pos, neg, b=BOOT_B, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    n_p, n_n = len(pos), len(neg)
    if n_p == 0 or n_n == 0:
        return float("nan"), float("nan")
    vals = np.empty(b)
    for i in range(b):
        ip = rng.integers(0, n_p, n_p)
        iN = rng.integers(0, n_n, n_n)
        vals[i] = auc_score_ranks(pos[ip], neg[iN])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def auc_score_ranks(pos, neg):
    """Faster path for bootstrap: pos/neg already sampled, compute via ranks."""
    all_v = np.concatenate([pos, neg])
    order = all_v.argsort()
    ranks = np.empty(len(all_v), dtype=np.float64)
    ranks[order] = np.arange(1, len(all_v) + 1, dtype=np.float64)
    _, inv, counts = np.unique(all_v, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    start = cum - counts
    avg_rank = (start + cum + 1) / 2.0
    ranks = avg_rank[inv]
    r_pos = ranks[: len(pos)].sum()
    return (r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def tpr_fpr(score_pos, score_neg, thr):
    return (float((score_pos > thr).mean()) if len(score_pos) else float("nan"),
            float((score_neg > thr).mean()) if len(score_neg) else float("nan"))


def youden(s_adv, s_clean):
    """Max TPR-FPR over candidate thresholds (midpoints of the pooled sorted s)."""
    vals = np.unique(np.sort(np.concatenate([s_adv, s_clean])))
    if len(vals) == 1:
        return float(vals[0])
    cands = (vals[:-1] + vals[1:]) / 2.0
    best, best_t = -np.inf, float(cands[0])
    for t in cands:
        tpr, fpr = tpr_fpr(s_adv, s_clean, t)
        j = tpr - fpr
        if j > best:
            best, best_t = j, float(t)
    return best_t


# ---------------------------------------------------------------- verdict rule
def decide(auc, lo, hi):
    """E.4 rows, applied to Split B only."""
    if auc >= 0.9 and lo > 0.85:
        return "较强可分", "撤回该数据集的'单标量门控不可分'主张（击穿现象不受影响）"
    if 0.6 <= auc < 0.9:
        return "证据不足", "不得下任何方向结论，扩充样本后重估"
    if auc < 0.6 and hi >= 0.5:
        return "不可分成立", "单标量门控无法同时保护对抗样本与保留干净样本"
    if hi < 0.5:
        return "反向可分", "排除单阈值门控，但机理论述须按'方向性反转'重写"
    return "证据不足", "点估计落在 0.6-0.9 之外但 CI 跨越 0.6，按 E.4 第 2 行处理"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    raw_paths = {}
    for name in DATASETS:
        p = os.path.join(OUT_DIR, f"raw_{name}.json")
        if os.path.exists(p):
            print(f"[skip] raw exists: {p}", flush=True)
            raw_paths[name] = p
            continue
        print(f"[collect] {name}", flush=True)
        x, y, tt = load_images(name)
        clean_pred = predict(x, tt, name)
        s_clean = s_of(x, name)
        xa = adv_of(x, y, tt, name)
        adv_pred = predict(xa, tt, name)
        s_adv = s_of(xa, name)
        del xa
        torch.cuda.empty_cache()
        xh = harmless_of(x)
        harm_pred = predict(xh, tt, name)
        s_harm = s_of(xh, name)
        del xh
        torch.cuda.empty_cache()
        rec = dict(
            dataset=name, n_total=int(x.shape[0]),
            split_a=[0, N_A], split_b=list(SPLIT_B),
            eps_att=EPS_ATT, alpha_att=ALPHA_ATT, att_steps=ATT_STEPS,
            eps_def=EPS_DEF, probe_seeds=list(PROBE_SEEDS), probe_draws=PROBE_DRAWS,
            attack_init="random (attacks.py:attack_pgd, seed 4242+chunk_index)",
            clean_correct=[int(v) for v in (clean_pred == y).tolist()],
            adv_correct=[int(v) for v in (adv_pred == y).tolist()],
            harm_correct=[int(v) for v in (harm_pred == y).tolist()],
            s_clean=s_clean.tolist(),
            s_adv=s_adv.tolist(),
            s_harmless=s_harm.tolist(),
        )
        rec["clean_acc"] = float(np.mean(rec["clean_correct"]) * 100)
        rec["adv_acc"] = float(np.mean(rec["adv_correct"]) * 100)
        rec["harm_acc"] = float(np.mean(rec["harm_correct"]) * 100)
        rec["n_adv_success"] = int(sum(1 - v for v in rec["adv_correct"]))
        with open(p, "w", encoding="utf-8") as f:
            json.dump(rec, f)
        print(f"[collect] {name}: clean={rec['clean_acc']:.2f} adv={rec['adv_acc']:.2f} "
              f"harm={rec['harm_acc']:.2f} adv_success={rec['n_adv_success']}", flush=True)
        raw_paths[name] = p

    # ------------------------------------------------------------- analysis
    raws = {}
    for name, p in raw_paths.items():
        with open(p, encoding="utf-8") as f:
            raws[name] = json.load(f)

    b0, b1 = SPLIT_B
    per_ds, transfer = {}, {}
    cifar_youden = None

    for name in DATASETS:
        r = raws[name]
        s_clean = np.array(r["s_clean"][b0:b1])
        s_adv = np.array(r["s_adv"][b0:b1])
        s_harm = np.array(r["s_harmless"][b0:b1])
        adv_ok = np.array(r["adv_correct"][b0:b1]) == 1
        s_adv_succ = s_adv[~adv_ok]
        s_adv_all = s_adv

        pairs = {}
        for label, pos in (("adv_vs_clean", s_adv_all),
                           ("advsucc_vs_clean", s_adv_succ),
                           ("adv_vs_harmless", s_adv_all)):
            neg = s_harm if label == "adv_vs_harmless" else s_clean
            a = auc_score(pos, neg)
            lo, hi = bootstrap_ci(pos, neg)
            pairs[label] = dict(auc=a, ci_lo=lo, ci_hi=hi,
                                n_pos=int(len(pos)), n_neg=int(len(neg)))

        # Split A: distributions + thresholds (selection only)
        a_clean = np.array(r["s_clean"][:N_A])
        a_adv = np.array(r["s_adv"][:N_A])
        tau_you = youden(a_adv, a_clean)
        if name == "cifar10":
            cifar_youden = tau_you

        # Split B: TPR/FPR at tau=0.2 and at the Split-A Youden threshold
        t02, f02 = tpr_fpr(s_adv_all, s_clean, TAU_ORIG)
        tY, fY = tpr_fpr(s_adv_all, s_clean, tau_you)

        primary = pairs["adv_vs_clean"]
        verdict, wording = decide(primary["auc"], primary["ci_lo"], primary["ci_hi"])

        per_ds[name] = dict(
            n_split_a=int(N_A), n_split_b=int(len(s_adv)),
            clean_acc=r["clean_acc"], adv_acc=r["adv_acc"], harm_acc=r["harm_acc"],
            harm_delta_pp=round(r["clean_acc"] - r["harm_acc"], 2),
            n_adv_success=int(r["n_adv_success"]),
            split_a=dict(
                s_clean_mean=float(a_clean.mean()),
                s_adv_mean=float(a_adv.mean()),
                frac_gt_tau_adv=float((a_adv > TAU_ORIG).mean()),
                frac_gt_tau_clean=float((a_clean > TAU_ORIG).mean()),
                youden_thr=tau_you,
            ),
            split_b=dict(
                s_clean_mean=float(s_clean.mean()),
                s_adv_mean=float(s_adv.mean()),
                s_harmless_mean=float(s_harm.mean()),
                pairs=pairs,
                tpr_at_tau02=t02, fpr_at_tau02=f02,
                tpr_at_youden=tY, fpr_at_youden=fY,
            ),
            verdict=verdict, verdict_wording=wording,
        )

    # cross-dataset threshold transfer, frozen CIFAR-10 Split-A Youden
    for name in DATASETS:
        if name == "cifar10":
            continue
        r = raws[name]
        s_clean = np.array(r["s_clean"][b0:b1])
        s_adv = np.array(r["s_adv"][b0:b1])
        t_tr, f_tr = tpr_fpr(s_adv, s_clean, cifar_youden)
        native = per_ds[name]["split_b"]["tpr_at_youden"]
        transfer[name] = dict(
            thr_from_cifar_a=cifar_youden,
            tpr_transferred=t_tr, fpr_transferred=f_tr,
            tpr_native_youden=native,
            tpr_drop_vs_native=(None if native is None else t_tr - native),
        )

    out = dict(
        prereg="docs_research3/GAG_experiment_plan.md Appendix E (v1.1)",
        config=dict(datasets=DATASETS, n_total=N_TOTAL, split_a=[0, N_A],
                    split_b=list(SPLIT_B), eps_att=EPS_ATT, alpha_att=ALPHA_ATT,
                    att_steps=ATT_STEPS, eps_def=EPS_DEF, tau_orig=TAU_ORIG,
                    probe_seeds=list(PROBE_SEEDS), boot_b=BOOT_B, boot_seed=BOOT_SEED),
        per_dataset=per_ds,
        threshold_transfer=transfer,
        transfer_metric_note=(
            "E.4 第 5 行原文为'跨数据集迁移后 AUC 下降 > 0.15'，但 AUC 是阈值无关量，"
            "阈值迁移不会改变 AUC；本报告改用'迁移 TPR 相对该数据集自选 Youden TPR 的降幅'"
            "作为可操作代理量，需在回填时明确说明该口径改写。"
        ),
    )
    p = os.path.join(OUT_DIR, "separability_verdict.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved ->", p)
    for name in DATASETS:
        d = per_ds[name]
        a = d["split_b"]["pairs"]["adv_vs_clean"]
        print(f"{name:<11} AUC={a['auc']:.3f} [{a['ci_lo']:.3f},{a['ci_hi']:.3f}] "
              f"-> {d['verdict']} | TPR@0.2={d['split_b']['tpr_at_tau02']:.3f} "
              f"FPR@0.2={d['split_b']['fpr_at_tau02']:.3f} | "
              f"Youden(trA)={d['split_a']['youden_thr']:.3f}")


if __name__ == "__main__":
    main()
