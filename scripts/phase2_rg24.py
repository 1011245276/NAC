# -*- coding: utf-8 -*-
"""Research-3 Phase 2 minimal single point: RG-2 + RG-4 gated TTC on CIFAR-10.

Pre-registered in docs_research3/GAG_experiment_plan.md Appendix F (v1.2).
Routing: Appendix E.4 verdict = no dataset strongly separable (4 direction-
reversed + 1 non-separable) -> RG-2 + RG-4 combination arm per the Appendix F
preamble. F.3 discipline: every implementation detail is frozen in this header
and committed BEFORE launch; any post-hoc change voids the unit (F-G4).

FROZEN CONFIG (Appendix F.1 + implementation choices registered here):
  Data        : CIFAR-10, first 768 images of the deterministic loader order
                (identical to Phase 1.5). Split A = [0,256) calibration only;
                Split B = [256,768) evaluation only. Non-overlapping.
  Model       : ViT-B/32 zero-shot CLIP, fp32, same harness as Phase 1/1.5.
  Base defense: TTC (tau=0.2, beta=2.0, eps_def=4/255, 2 steps, alpha=1/255).
                Arm (a) reported numbers come from the ORIGINAL
                test_time_counterattack.tau_thres_weighted_counterattacks.
  Attacks     : PGD l_inf, 10 steps, random init (attacks.py:attack_pgd,
                seeds 4242+chunk_start, chunk 64 -- Phase 1.5 convention),
                target = undefended model (W1a protocol):
                  eps=1/255: alpha=eps/4 (0.25/255, main) | alpha=eps (1/255, baseline)
                  eps=2/255: alpha=eps/4 (0.50/255, main) | alpha=eps (2/255, baseline)
  Arms        : (a) original TTC gate (internal probe = own init delta, tau=0.2)
                (b) always-on counterattack (scheme_sign forced +1)
                (c) RG-2 + RG-4: suppress counterattack only if ALL K=5
                    independent probes have s_k > tau_k; tau_k = 5th percentile
                    (q=0.05) of Split A clean s_k (RG-4), frozen after Split A.
  Probes      : s_k(x) = ||f(x+d0_k)-f(x)||/||f(x)||, d0_k ~ U(-4/255,4/255),
                seeds 9100..9104 (one CPU draw per probe for the full 768-stack,
                chunk-wise encode -- Phase 1.5 convention; probes 0-1 identical
                to the Phase 1.5 draws). Independent of defense RNG.
  Defense RNG : per-chunk torch.manual_seed(1234+chunk_start) before every
                counterattack call in every arm -> identical init-delta streams
                across arms (same samples, same random stream).
  Metrics     : robust acc, clean acc, Split B clean FPR (RG fire rate on
                clean), frac>tau, mean|Delta_def|*255 vs mean|delta_init|*255,
                recovery rate per eps
                RR = (RG_def(a=e/4) - origTTC_def(a=e/4)) /
                     (origTTC_def(a=e) - origTTC_def(a=e/4)),
                Wilson 95% CI for accuracies.
  F.2 verdicts (applied per eps; cross-eps aggregation was not pre-specified,
                both rows are reported separately):
    F-G1 GO    : RR>=50% AND clean cost vs orig TTC < 2pp AND Split B FPR <= 5%
    F-G3 NO-GO : RR<30% OR RG clean cost (vs undefended) >= measured always-on
                 cost (same harness) OR FPR > 10%
    F-G2       : everything in between -> descriptive "partial + boundary"
    F-G4       : implementation failure (checks below) -> fix and rerun, never
                 reportable as a scientific NO-GO.
  Validation checks (abort => F-G4):
    V1 replica bitwise: ttc_replica(mode="orig") vs original
       ttc_counterattack on Split B clean chunk 0, same seed ->
       max|Delta diff| <= 1e-6 (else abort).
    V2 Phase 1.5 stream consistency: clean_correct and adv_correct(eps=1,
       alpha=eps/4) on Split B must match results/phase1_5/raw_cifar10.json
       (same loader order / seeds); >2 flipped samples -> abort, 1-2 flips
       disclosed in the output.
    V3 Split A/B index disjointness by construction ([0,256) vs [256,768)).
  NAC second arm: F.1 marks it optional / non-blocking -> NOT run in this unit.

Output: results/phase2/rg24_verdict.json (config, thresholds, per-arm
per-sample vectors, metrics, recovery rates, verdicts).
"""

import json
import math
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

# ---------------------------------------------------------------- frozen config
DATASET = "cifar10"
N_TOTAL = 768
N_A = 256
SPLIT_B = (256, 768)
ATT_STEPS = 10
# (key, eps/255, alpha/255, role)
ATTACKS = [
    ("e1_aq", 1.0, 0.25, "main"),
    ("e1_ae", 1.0, 1.0, "baseline"),
    ("e2_aq", 2.0, 0.50, "main"),
    ("e2_ae", 2.0, 2.0, "baseline"),
]
TAU_ORIG = 0.2
BETA = 2.0
EPS_DEF = 4.0 / 255.0
DEF_STEPS = 2
DEF_ALPHA = 1.0 / 255.0
RG_SEEDS = (9100, 9101, 9102, 9103, 9104)   # K=5 independent probes
RG_QUANTILE = 5.0                            # per-probe 5th percentile (q=0.05)
DEF_SEED_BASE = 1234
CHUNK_ENC = 128
CHUNK_ATK = 64
CHUNK_DEF = 64
OUT_DIR = os.path.join("results", "phase2")
PHASE15_RAW = os.path.join("results", "phase1_5", "raw_cifar10.json")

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
    """K=5 independent single-draw probes; per-probe s for every image."""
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
    """Bitwise replica of tau_thres_weighted_counterattacks (clip_visual=None
    branch) with externally controlled scheme_sign for modes "on"/"rg".
    Caller seeds the RNG (identical init-delta stream across arms)."""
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


def s0_of(xb):
    """Original-TTC internal gate statistic (probe = own init delta), aligned
    with the per-chunk defense seeds (1234+chunk_start, CHUNK_DEF chunks)."""
    out = torch.zeros(xb.shape[0])
    f = model.module.encode_image
    pt = add_prompter()
    for i in range(0, xb.shape[0], CHUNK_DEF):
        xc = xb[i:i + CHUNK_DEF]
        torch.manual_seed(DEF_SEED_BASE + i)
        torch.cuda.manual_seed_all(DEF_SEED_BASE + i)
        d0 = torch.zeros_like(xc).uniform_(-EPS_DEF, EPS_DEF)
        d0 = torch.clamp(d0, 0.0 - xc, 1.0 - xc)
        with torch.no_grad():
            ori = f(prompter(clip_img_preprocessing(xc)), pt)
            at = f(prompter(clip_img_preprocessing(xc + d0)), pt)
        out[i:i + CHUNK_DEF] = ((at - ori).norm(dim=-1) / ori.norm(dim=-1)).cpu()
    return out


def run_defense(xb, yb, tt, arm, fire_mask=None):
    """Returns per-sample correct flags and |Delta| (x255) for one arm."""
    n = xb.shape[0]
    corr = torch.zeros(n, dtype=torch.bool)
    dmag = torch.zeros(n)
    for i in range(0, n, CHUNK_DEF):
        xc, yc = xb[i:i + CHUNK_DEF], yb[i:i + CHUNK_DEF]
        torch.manual_seed(DEF_SEED_BASE + i)
        torch.cuda.manual_seed_all(DEF_SEED_BASE + i)
        if arm == "orig":
            Delta = ttc_counterattack(
                model, xc, prompter, add_prompter, alpha=DEF_ALPHA,
                attack_iters=DEF_STEPS, norm="l_inf", epsilon=EPS_DEF,
                tau_thres=TAU_ORIG, beta=BETA, clip_visual=None)
        else:
            fm = fire_mask[i:i + CHUNK_DEF] if fire_mask is not None else None
            Delta, _ = ttc_replica(xc, arm, fire_mask=fm)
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


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h) * 100, 2), round(min(1.0, c + h) * 100, 2))


def acc_ci(corr):
    n = int(corr.numel())
    k = int(corr.sum())
    lo, hi = wilson(k, n)
    return dict(n=n, k=k, acc=round(100.0 * k / n, 2), ci_lo=lo, ci_hi=hi)


def f_verdict(rr, cost_rel, fpr_b, rg_cost, ao_cost):
    """F.2 rows applied per eps. rr in %, costs in pp, fpr_b in %."""
    if rr is not None and not math.isnan(rr) and rr >= 50.0 and cost_rel < 2.0 and fpr_b <= 5.0:
        return "F-G1"
    if (rr is None or math.isnan(rr) or rr < 30.0) or rg_cost >= ao_cost or fpr_b > 10.0:
        return "F-G3"
    return "F-G2"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()
    log("=== Phase 2 minimal single point: RG-2+RG-4 on CIFAR-10 (Appendix F) ===")

    x, y, tt = load_images()
    b0, b1 = SPLIT_B
    yb = y[b0:b1]

    # ---- undefended clean + V2 consistency with Phase 1.5 raw
    clean_corr_full = (predict(x, tt) == y)
    with open(PHASE15_RAW, encoding="utf-8") as f:
        raw15 = json.load(f)
    mism_clean = sum(1 for a, b in zip(clean_corr_full.tolist(), raw15["clean_correct"]) if bool(a) != bool(b))
    log(f"clean acc (768) = {clean_corr_full.float().mean()*100:.2f}% | V2 clean mismatch vs phase1_5: {mism_clean}")

    # ---- probes on clean + RG-4 calibration on Split A
    log("[probe] clean x768, K=5")
    s_clean = probe_s(x)
    tau_k = np.percentile(s_clean[:, :N_A], RG_QUANTILE, axis=1)
    supp_A = np.all(s_clean[:, :N_A] > tau_k[:, None], axis=0)  # suppressed on clean A
    fpr_A = float(1.0 - supp_A.mean())
    log(f"tau_k (Split A clean q=0.05): {[round(float(v),4) for v in tau_k]} | Split A AND-rule FPR={fpr_A*100:.2f}%")

    # ---- V1 replica bitwise check (Split B clean chunk 0)
    x0 = x[b0:b0 + CHUNK_DEF]
    torch.manual_seed(DEF_SEED_BASE); torch.cuda.manual_seed_all(DEF_SEED_BASE)
    d_orig = ttc_counterattack(model, x0, prompter, add_prompter, alpha=DEF_ALPHA,
                               attack_iters=DEF_STEPS, norm="l_inf", epsilon=EPS_DEF,
                               tau_thres=TAU_ORIG, beta=BETA, clip_visual=None)
    torch.manual_seed(DEF_SEED_BASE); torch.cuda.manual_seed_all(DEF_SEED_BASE)
    d_rep, _ = ttc_replica(x0, "orig")
    v1_diff = float((d_orig - d_rep).abs().max())
    log(f"V1 replica-vs-original max|dDelta| = {v1_diff:.3e}")
    del d_orig, d_rep, x0
    torch.cuda.empty_cache()
    if v1_diff > 1e-6:
        log("V1 FAILED -> F-G4 implementation failure, aborting before any result")
        sys.exit(2)

    # ---- attacks on all 768 (Phase 1.5 stream convention)
    adv, adv_corr, s_adv = {}, {}, {}
    for key, e255, a255, role in ATTACKS:
        log(f"[attack] {key}: eps={e255}/255 alpha={a255}/255 x768")
        xa = attack_all(x, y, tt, e255, a255)
        adv[key] = xa
        adv_corr[key] = (predict(xa, tt) == y)
        s_adv[key] = probe_s(xa)
        log(f"  undefended adv acc (768) = {adv_corr[key].float().mean()*100:.2f}%")
    mism_adv = sum(1 for a, b in zip(adv_corr["e1_aq"].tolist(), raw15["adv_correct"]) if bool(a) != bool(b))
    log(f"V2 adv(e1,a/4) mismatch vs phase1_5: {mism_adv}")
    if mism_clean > 2 or mism_adv > 2:
        log("V2 FAILED -> stream mismatch vs Phase 1.5, aborting (F-G4)")
        sys.exit(2)

    # ---- defense runs on Split B
    inputs = {"clean": x[b0:b1].detach()}
    s_map = {"clean": s_clean[:, b0:b1]}
    for key, _, _, _ in ATTACKS:
        inputs[key] = adv[key][b0:b1].detach()
        s_map[key] = s_adv[key][:, b0:b1]

    results = {}
    for name, xin in inputs.items():
        s_in = s_map[name]                                    # [K, 512]
        fire_rg = np.any(s_in <= tau_k[:, None], axis=0)      # RG-2 AND rule
        fire_t = torch.from_numpy(fire_rg)
        log(f"[defend] {name}: RG fire rate = {fire_rg.mean()*100:.2f}%")
        entry = {"rg_fire_rate": round(float(fire_rg.mean()) * 100, 2),
                 "frac_gt_tau_per_probe": [round(float((s_in[k] > tau_k[k]).mean()), 4)
                                           for k in range(len(RG_SEEDS))]}
        # arm (a) original TTC
        c_a, d_a = run_defense(xin, yb, tt, "orig")
        s0 = s0_of(xin)
        entry["orig"] = acc_ci(c_a)
        entry["orig"]["dmag255"] = round(float(d_a.mean()), 3)
        entry["orig"]["frac_gt_tau02"] = round(float((s0 > TAU_ORIG).float().mean()), 4)
        entry["orig"]["correct"] = [int(v) for v in c_a.tolist()]
        log(f"  orig TTC: acc={entry['orig']['acc']:.2f}% frac(s0>0.2)={entry['orig']['frac_gt_tau02']:.3f}")
        # arm (b) always-on
        c_b, d_b = run_defense(xin, yb, tt, "on")
        entry["on"] = acc_ci(c_b)
        entry["on"]["dmag255"] = round(float(d_b.mean()), 3)
        entry["on"]["correct"] = [int(v) for v in c_b.tolist()]
        log(f"  always-on: acc={entry['on']['acc']:.2f}%")
        # arm (c) RG-2 + RG-4
        c_c, d_c = run_defense(xin, yb, tt, "rg", fire_mask=fire_t)
        entry["rg"] = acc_ci(c_c)
        entry["rg"]["dmag255"] = round(float(d_c.mean()), 3)
        entry["rg"]["fire_mask"] = [int(v) for v in fire_rg.tolist()]
        entry["rg"]["correct"] = [int(v) for v in c_c.tolist()]
        log(f"  RG-2+RG-4: acc={entry['rg']['acc']:.2f}%")
        results[name] = entry
        torch.cuda.empty_cache()

    # ---- metrics: clean cost, FPR, recovery rate, verdicts
    clean_undef = acc_ci(clean_corr_full[b0:b1].cpu())
    ao_cost = clean_undef["acc"] - results["clean"]["on"]["acc"]      # always-on cost (pp)
    rg_cost = clean_undef["acc"] - results["clean"]["rg"]["acc"]      # RG cost vs undefended
    cost_rel = results["clean"]["orig"]["acc"] - results["clean"]["rg"]["acc"]  # vs orig TTC
    fpr_b = float(np.mean(np.array(results["clean"]["rg"]["fire_mask"])) * 100.0)

    recovery, verdicts = {}, {}
    for eps_key, base_key in (("e1", "e1_ae"), ("e2", "e2_ae")):
        main_key = f"{eps_key}_aq"
        d_orig_main = results[main_key]["orig"]["acc"]
        d_rg_main = results[main_key]["rg"]["acc"]
        d_orig_base = results[base_key]["orig"]["acc"]
        denom = d_orig_base - d_orig_main
        rr = float("nan") if abs(denom) < 1e-9 else 100.0 * (d_rg_main - d_orig_main) / denom
        recovery[eps_key] = dict(
            orig_def_main=d_orig_main, rg_def_main=d_rg_main,
            orig_def_alpha_eps=d_orig_base, denominator=round(denom, 2),
            rr_percent=(None if math.isnan(rr) else round(rr, 2)),
        )
        verdicts[eps_key] = f_verdict(rr, cost_rel, fpr_b, rg_cost, ao_cost)

    out = dict(
        prereg="docs_research3/GAG_experiment_plan.md Appendix F (v1.2); routing: E.4 no-strongly-separable -> RG-2+RG-4",
        config=dict(dataset=DATASET, n_total=N_TOTAL, split_a=[0, N_A], split_b=list(SPLIT_B),
                    att_steps=ATT_STEPS,
                    attacks=[dict(key=k, eps255=e, alpha255=a, role=r) for k, e, a, r in ATTACKS],
                    tau_orig=TAU_ORIG, beta=BETA, eps_def255=4.0, def_steps=DEF_STEPS,
                    def_alpha255=1.0, rg_seeds=list(RG_SEEDS), rg_quantile_percentile=RG_QUANTILE,
                    def_seed_base=DEF_SEED_BASE, nac_arm="skipped (optional per F.1)"),
        tau_k=[round(float(v), 6) for v in tau_k],
        split_a=dict(clean_fpr_and_rule=round(fpr_A * 100, 2),
                     per_probe_frac_gt_tau=[round(float((s_clean[k, :N_A] > tau_k[k]).mean()), 4)
                                            for k in range(len(RG_SEEDS))]),
        validation=dict(v1_replica_maxdiff=v1_diff, v2_clean_mismatch=int(mism_clean),
                        v2_adv_mismatch=int(mism_adv)),
        split_b_clean_undef=clean_undef,
        results=results,
        clean_costs=dict(always_on_cost_pp=round(ao_cost, 2), rg_cost_pp=round(rg_cost, 2),
                         rg_cost_vs_orig_pp=round(cost_rel, 2), split_b_clean_fpr_rg=round(fpr_b, 2)),
        recovery=recovery,
        verdicts=verdicts,
        verdict_rule="F.2 per eps: G1 RR>=50 & cost_vs_orig<2pp & FPR<=5; G3 RR<30 or rg_cost>=always_on or FPR>10; else G2",
        elapsed_min=round((time.time() - t_start) / 60.0, 1),
    )
    p = os.path.join(OUT_DIR, "rg24_verdict.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    log(f"saved -> {p}")
    log(f"clean: undef={clean_undef['acc']:.2f} orig={results['clean']['orig']['acc']:.2f} "
        f"on={results['clean']['on']['acc']:.2f} rg={results['clean']['rg']['acc']:.2f} | "
        f"FPR_B={fpr_b:.2f}% ao_cost={ao_cost:.2f}pp rg_cost={rg_cost:.2f}pp")
    for eps_key in ("e1", "e2"):
        r = recovery[eps_key]
        log(f"{eps_key}: RR={r['rr_percent']}% (orig_main={r['orig_def_main']}, rg_main={r['rg_def_main']}, "
            f"orig_a=e={r['orig_def_alpha_eps']}) -> {verdicts[eps_key]}")


if __name__ == "__main__":
    main()
