# -*- coding: utf-8 -*-
"""R3 Phase 2 supplementary ablation: RG-4 SINGLE arm (K=1 calibrated probe).

STATUS: POST-HOC EXPLORATORY -- not part of Appendix F preregistration. The
F.1 prereg routing prescribed the RG-2+RG-4 combination arm only (no dataset
reached "strongly separable" in Appendix E), and F-G2 prescribed no full
ablation. This unit exists solely to answer the natural reviewer question
"how much does the multi-probe rule (RG-2) contribute over a calibrated
single probe (RG-4)?" It must be labeled post-hoc/exploratory wherever used
and does NOT alter any F.2 verdict.

FROZEN IMPLEMENTATION (inherits phase2_rg24.py exactly, commit 70bf30e):
  - Same CIFAR-10 data order, attack streams (seeds 4242+chunk), probe draws
    (seeds 9100-9104, CPU draw per probe), defense RNG (1234+chunk), chunks,
    replica with V1 bitwise check, V2 stream consistency vs Phase 1.5.
  - Single-probe arm: K=1 probe (seed 9100, the first of the frozen probe
    seeds); tau* = 5th percentile of Split A clean s under that probe
    (RG-4 calibration); fire (full counterattack) when s <= tau* -- mirrors
    original TTC scheme_sign semantics with calibrated threshold only, no
    RG-2 multi-probe rule.
  - Arms run here: RG-4 single only (clean + 4 attack inputs, Split B).
    Original-TTC / always-on / RG-2+RG-4 reference numbers are loaded from
    results/phase2/rg24_verdict.json for side-by-side reporting.
  - For context (zero extra GPU beyond probe encoding, already computed):
    per-probe Split-B fire rates under the single-probe rule for all 5 probe
    seeds are reported as statistics only (no defense runs).

Output: results/phase2/rg4_single_verdict.json
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np
import torch

from replace import clip
from models.prompters import TokenPrompter, NullPrompter
from attacks import attack_pgd
from test_time_counterattack import tau_thres_weighted_counterattacks as ttc_counterattack
from nac_fair_experiment import (load_val_dataset, get_text_prompts_val,
                                 clip_img_preprocessing, multiGPU_CLIP,
                                 parse_options)
from utils import convert_models_to_fp32

# ---------------------------------------------------------------- frozen config (inherits phase2_rg24.py)
DATASET = "cifar10"
N_TOTAL = 768
N_A = 256
SPLIT_B = (256, 768)
ATT_STEPS = 10
ATTACKS = [("e1_aq", 1.0, 0.25), ("e1_ae", 1.0, 1.0),
           ("e2_aq", 2.0, 0.50), ("e2_ae", 2.0, 2.0)]
TAU_ORIG = 0.2
BETA = 2.0
EPS_DEF = 4.0 / 255.0
DEF_STEPS = 2
DEF_ALPHA = 1.0 / 255.0
RG_SEEDS = (9100, 9101, 9102, 9103, 9104)
SINGLE_SEED = 9100                       # K=1 arm probe
RG_QUANTILE = 5.0
DEF_SEED_BASE = 1234
CHUNK_ENC = 128
CHUNK_ATK = 64
CHUNK_DEF = 64
OUT_DIR = os.path.join("results", "phase2")
PHASE15_RAW = os.path.join("results", "phase1_5", "raw_cifar10.json")
PHASE2_REF = os.path.join("results", "phase2", "rg24_verdict.json")

device = "cuda"

sys.argv = [
    "nac_fair_experiment.py", "--evaluate", "True", "--batch_size", "32",
    "--test_set", DATASET, "--test_attack_type", "pgd",
    "--test_eps", "1.0", "--test_numsteps", str(ATT_STEPS),
    "--test_stepsize", "0.25", "--method", "null_patch",
    "--root", "./data", "--dataset", DATASET, "--seed", "0", "--num_seeds", "1",
    "--tau_thres", str(TAU_ORIG), "--beta", str(BETA),
    "--ttc_eps", "4.0", "--ttc_numsteps", str(DEF_STEPS), "--ttc_stepsize", "1.0",
    "--counterattack", "ttc", "--outdir", os.path.join("results", "_phase2_tmp"),
]
args = parse_options()
args.ttc_eps = args.ttc_eps / 255.
args.ttc_stepsize = args.ttc_stepsize / 255.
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


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_images(n=N_TOTAL):
    val_dataset, val_loader = load_val_dataset(args, DATASET)
    ims, tgs, seen = [], [], 0
    for im, tg in val_loader:
        ims.append(im); tgs.append(tg)
        seen += im.shape[0]
        if seen >= n:
            break
    x = torch.cat(ims)[:n].to(device)
    y = torch.cat(tgs)[:n].to(device)
    texts = get_text_prompts_val([val_dataset], [DATASET])[0]
    tt = clip.tokenize(texts).to(device)
    return x, y, tt


def predict(x, tt):
    outs = []
    with torch.no_grad():
        for i in range(0, x.shape[0], CHUNK_ENC):
            xc = x[i:i + CHUNK_ENC]
            out = multiGPU_CLIP(None, None, None, model,
                                prompter(clip_img_preprocessing(xc)),
                                text_tokens=tt, prompt_token=None,
                                dataset_name=DATASET)[0]
            outs.append(out.argmax(1))
    return torch.cat(outs)


def probe_s(x):
    K = len(RG_SEEDS)
    out = np.zeros((K, x.shape[0]), dtype=np.float64)
    f = model.module.encode_image
    pt = add_prompter()
    for k, seed in enumerate(RG_SEEDS):
        torch.manual_seed(seed)
        d0 = torch.empty(x.shape, dtype=x.dtype).uniform_(-EPS_DEF, EPS_DEF)
        for i in range(0, x.shape[0], CHUNK_ENC):
            xc = x[i:i + CHUNK_ENC]
            dc = d0[i:i + CHUNK_ENC].to(device)
            with torch.no_grad():
                ori = f(prompter(clip_img_preprocessing(xc)), pt)
                at = f(prompter(clip_img_preprocessing(torch.clamp(xc + dc, 0, 1))), pt)
                out[k, i:i + CHUNK_ENC] = ((at - ori).norm(dim=-1)
                                           / ori.norm(dim=-1)).cpu().numpy()
        del d0
    return out


def attack_all(x, y, tt, eps255, alpha255):
    eps, alpha = eps255 / 255., alpha255 / 255.
    outs = []
    for i in range(0, x.shape[0], CHUNK_ATK):
        xc, yc = x[i:i + CHUNK_ATK], y[i:i + CHUNK_ATK]
        torch.manual_seed(4242 + i)
        delta = attack_pgd(None, prompter, model, None, None, add_prompter,
                           criterion, xc, yc, alpha, ATT_STEPS, "l_inf",
                           text_tokens=tt, epsilon=eps, dataset_name=DATASET)
        outs.append(torch.clamp(xc + delta, 0, 1).detach())
    return torch.cat(outs)


def ttc_replica(x, mode, fire_mask=None):
    delta = torch.zeros_like(x)
    delta.uniform_(-EPS_DEF, EPS_DEF)
    delta = torch.clamp(delta, 0.0 - x, 1.0 - x)
    delta.requires_grad = True
    prompt_token = add_prompter()
    with torch.no_grad():
        X_ori = model.module.encode_image(
            prompter(clip_img_preprocessing(x)), prompt_token)
        X_ori_norm = torch.norm(X_ori, dim=-1)
    deltas = [delta.data.clone()]
    s0 = None
    for step in range(DEF_STEPS):
        prompted = prompter(clip_img_preprocessing(x + delta))
        X_att = model.module.encode_image(prompted, prompt_token)
        if step == 0:
            s0 = torch.norm(X_att - X_ori, dim=-1) / X_ori_norm
        if mode == "orig":
            scheme_sign = (TAU_ORIG - s0).sign()
        elif mode == "on":
            scheme_sign = torch.ones_like(s0)
        else:
            fm = fire_mask.to(s0.device)
            scheme_sign = torch.where(fm, torch.ones_like(s0), -torch.ones_like(s0))
        l2_loss = (((X_att - X_ori) ** 2).sum(1)).sum()
        grad = torch.autograd.grad(l2_loss, delta)[0]
        d = torch.clamp(delta + DEF_ALPHA * torch.sign(grad), min=-EPS_DEF, max=EPS_DEF)
        d = torch.clamp(d, 0.0 - x, 1.0 - x)
        delta.data[:, :, :, :] = d
        deltas.append(delta.data.clone())
    Delta = torch.stack(deltas, dim=1)
    weights = torch.arange(DEF_STEPS + 1).unsqueeze(0).expand(x.size(0), -1).to(device)
    weights = torch.exp(scheme_sign.view(-1, 1) * weights * BETA)
    weights /= weights.sum(dim=1, keepdim=True)
    weights_hard = torch.zeros_like(weights)
    weights_hard[:, 0] = 1.
    weights = torch.where(scheme_sign.unsqueeze(1) > 0, weights, weights_hard)
    weights = weights.view(x.size(0), DEF_STEPS + 1, 1, 1, 1)
    Delta = (weights * Delta).sum(dim=1)
    return Delta.detach(), s0.detach()


def run_defense(xb, yb, tt, fire_mask):
    n = xb.shape[0]
    corr = torch.zeros(n, dtype=torch.bool)
    dmag = torch.zeros(n)
    for i in range(0, n, CHUNK_DEF):
        xc, yc = xb[i:i + CHUNK_DEF], yb[i:i + CHUNK_DEF]
        torch.manual_seed(DEF_SEED_BASE + i)
        torch.cuda.manual_seed_all(DEF_SEED_BASE + i)
        fm = fire_mask[i:i + CHUNK_DEF]
        Delta, _ = ttc_replica(xc, "rg", fire_mask=fm)
        dmag[i:i + CHUNK_DEF] = Delta.abs().mean(dim=(1, 2, 3)).cpu() * 255.0
        xd = torch.clamp(xc + Delta, 0, 1)
        with torch.no_grad():
            for j in range(0, xd.shape[0], CHUNK_ENC):
                out = multiGPU_CLIP(None, None, None, model,
                                    prompter(clip_img_preprocessing(xd[j:j + CHUNK_ENC])),
                                    text_tokens=tt, prompt_token=None,
                                    dataset_name=DATASET)[0]
                corr[i + j:i + j + out.shape[0]] = (out.argmax(1) == yc[j:j + CHUNK_ENC]).cpu()
        del Delta, xd
    return corr, dmag


def acc_ci(corr):
    n = int(corr.numel()); k = int(corr.sum())
    return dict(n=n, k=k, acc=round(100.0 * k / n, 2))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    log("=== Phase 2 supplementary: RG-4 single-probe arm (POST-HOC EXPLORATORY) ===")

    x, y, tt = load_images()
    b0, b1 = SPLIT_B
    yb = y[b0:b1]

    clean_corr_full = (predict(x, tt) == y)
    with open(PHASE15_RAW, encoding="utf-8") as f:
        raw15 = json.load(f)
    mism_clean = sum(1 for a, b in zip(clean_corr_full.tolist(), raw15["clean_correct"]) if bool(a) != bool(b))

    log("[probe] clean x768, K=5")
    s_clean = probe_s(x)
    k1 = RG_SEEDS.index(SINGLE_SEED)
    tau_star = float(np.percentile(s_clean[k1, :N_A], RG_QUANTILE))
    log(f"tau* (probe seed {SINGLE_SEED}, Split A clean q={RG_QUANTILE:g}) = {tau_star:.4f}")

    # V1 replica bitwise check
    x0 = x[b0:b0 + CHUNK_DEF]
    torch.manual_seed(DEF_SEED_BASE); torch.cuda.manual_seed_all(DEF_SEED_BASE)
    d_orig = ttc_counterattack(model, x0, prompter, add_prompter, alpha=DEF_ALPHA,
                               attack_iters=DEF_STEPS, norm="l_inf", epsilon=EPS_DEF,
                               tau_thres=TAU_ORIG, beta=BETA, clip_visual=None)
    torch.manual_seed(DEF_SEED_BASE); torch.cuda.manual_seed_all(DEF_SEED_BASE)
    d_rep, _ = ttc_replica(x0, "orig")
    v1_diff = float((d_orig - d_rep).abs().max())
    log(f"V1 max|dDelta| = {v1_diff:.3e}")
    del d_orig, d_rep, x0
    torch.cuda.empty_cache()
    if v1_diff > 1e-6:
        log("V1 FAILED -> implementation failure, aborting (not reportable)")
        sys.exit(2)

    attacks, adv_corr, s_adv = {}, {}, {}
    for key, e255, a255 in ATTACKS:
        log(f"[attack] {key}")
        xa = attack_all(x, y, tt, e255, a255)
        attacks[key] = xa
        adv_corr[key] = (predict(xa, tt) == y)
        s_adv[key] = probe_s(xa)
        log(f"  undefended adv acc = {adv_corr[key].float().mean()*100:.2f}%")
    mism_adv = sum(1 for a, b in zip(adv_corr["e1_aq"].tolist(), raw15["adv_correct"]) if bool(a) != bool(b))
    log(f"V2 mismatches: clean={mism_clean} adv={mism_adv}")
    if mism_clean > 2 or mism_adv > 2:
        log("V2 FAILED -> stream mismatch vs Phase 1.5, aborting")
        sys.exit(2)

    # single-probe fire rates under K=1 rule, all 5 probe seeds, stats only
    per_probe_fire = {}
    for k, seed in enumerate(RG_SEEDS):
        tk = float(np.percentile(s_clean[k, :N_A], RG_QUANTILE))
        rates = {}
        for key in attacks:
            rates[key] = round(float((s_adv[key][k][b0:b1] <= tk).mean()) * 100, 2)
        rates["clean"] = round(float((s_clean[k][b0:b1] <= tk).mean()) * 100, 2)
        per_probe_fire[f"seed{seed}_tau{tk:.4f}"] = rates

    # defense runs: single-probe arm only
    inputs = {"clean": x[b0:b1].detach()}
    s_map = {"clean": s_clean[k1:k1 + 1, b0:b1]}
    for key, _, _ in ATTACKS:
        inputs[key] = attacks[key][b0:b1].detach()
        s_map[key] = s_adv[key][k1:k1 + 1, b0:b1]

    results = {}
    for name, xin in inputs.items():
        fire = (s_map[name][0] <= tau_star)
        corr, dmag = run_defense(xin, yb, tt, torch.from_numpy(fire))
        results[name] = acc_ci(corr)
        results[name]["fire_rate"] = round(float(fire.mean()) * 100, 2)
        results[name]["dmag255"] = round(float(dmag.mean()), 3)
        log(f"[rg4-single] {name}: acc={results[name]['acc']:.2f}% fire={results[name]['fire_rate']:.2f}%")
        torch.cuda.empty_cache()

    with open(PHASE2_REF, encoding="utf-8") as f:
        ref = json.load(f)
    comparison = {}
    for name in results:
        comparison[name] = dict(
            rg4_single=results[name]["acc"],
            rg24_combo=ref["results"][name]["rg"]["acc"],
            orig_ttc=ref["results"][name]["orig"]["acc"],
            always_on=ref["results"][name]["on"]["acc"],
            undefended=(ref["split_b_clean_undef"]["acc"] if name == "clean" else None),
        )

    out = dict(
        status="POST-HOC EXPLORATORY (not preregistered; answers RG-2-vs-RG-4 ablation question only; does not alter F.2 verdicts)",
        config=dict(single_probe_seed=SINGLE_SEED, tau_star=tau_star,
                    rg_quantile_percentile=RG_QUANTILE,
                    inherits="phase2_rg24.py @70bf30e streams unchanged",
                    attacks=[dict(key=k, eps255=e, alpha255=a) for k, e, a in ATTACKS]),
        validation=dict(v1_replica_maxdiff=v1_diff, v2_clean_mismatch=int(mism_clean),
                        v2_adv_mismatch=int(mism_adv)),
        results=results,
        per_probe_single_rule_fire_rates=per_probe_fire,
        comparison_with_phase2=comparison,
        elapsed_min=round((time.time() - t0) / 60.0, 1),
    )
    p = os.path.join(OUT_DIR, "rg4_single_verdict.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    log(f"saved -> {p}")
    for name, c in comparison.items():
        log(f"{name}: rg4_single={c['rg4_single']} vs combo={c['rg24_combo']} "
            f"(orig={c['orig_ttc']}, on={c['always_on']})")


if __name__ == "__main__":
    main()
