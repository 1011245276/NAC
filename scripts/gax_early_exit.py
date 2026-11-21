# -*- coding: utf-8 -*-
"""GAX: Gate-Aware Early-Exit for the hard-gate counterattack family.

Preregistered 2026-11-21 (commit BEFORE any run; runs only on user notice).

Motivation
----------
Structural fact (verified in source, not fitted post-hoc):
  - Official TTC (test_time_counterattack.py L146-152) and NAC
    (nac_fair_experiment.py L277-280) both replace the step-weighting with a
    one-hot on delta_0 whenever the gate statistic closes (scheme_sign <= 0).
    Hence on gate-closed samples the defense output is EXACTLY delta_0,
    bit-for-bit, while the K-step gradient loop still runs to completion and
    its results are multiplied by zero.
  - Therefore: if every sample in a batch is gate-closed, the entire loop can
    be skipped and delta_0 returned directly. Output is unchanged by
    construction; only wall-clock changes.

Design (frozen)
---------------
mode=exactness : closed batch  = weak attack (PGD-10, eps=1/255, alpha=0.1/255)
                 open batch    = standard attack (PGD-10, eps=4/255, alpha=1/255)
                 methods {ttc, nac} x K {2, 4}, n=256 images (8 x 32).
                 GAX = wrapper: (1) seed -> draw delta_0 exactly as the
                 original does; (2) probe diff_ratio with a no-grad forward;
                 (3) if ALL samples closed -> return delta_0 (structural
                 bit-exactness); (4) else -> re-seed and delegate to the
                 original function (identical RNG stream -> identical
                 trajectory). Assert max|Delta_gax - Delta_full| == 0 on both
                 batches, both methods, both K.
mode=latency   : in-loop early-exit variant of TTC (body copied from
                 test_time_counterattack.py with a single insertion after
                 scheme_sign at step 0: all-closed -> unfreeze + return
                 delta_0). Traffic: clean images (gate closed per clean-image
                 diagnostic, s_clean ~ 0.47 > tau) and standard adversarial
                 images (gate open). K {2, 4}, 20 batches x 32, 3 timing
                 repetitions after 2 warm-up batches. Report ms/image for
                 {full, gax} x {closed, open} x K. The in-loop variant has
                 ZERO overhead on open traffic (identical computation path).

Success criteria (registered before any run)
--------------------------------------------
G1 (exactness)  : max|Delta_gax - Delta_full| == 0 for every (method, K,
                  batch-type) cell. Any nonzero diff = implementation bug,
                  not a result.
G2 (closed traffic latency) : REPORT ONLY (no pass/fail). Expected saving
                  ~50%+ at K=2 and ~75%+ at K=4 (skipped: step-0 backward +
                  (K-1) forward+backward + weighted stack).
G3 (open traffic latency)   : in-loop gax within +-3% of full (zero-overhead
                  check); wrapper overhead on open traffic is disclosed
                  separately and not used for paper numbers.

Scope (frozen)
--------------
Deployment-efficiency contribution ONLY. Zero accuracy claims; every existing
robustness number in the paper is untouched. Gate-closed traffic still
receives the delta_0 probe noise (inherited family behaviour; clean-accuracy
cost unchanged) -- GAX saves compute, not accuracy. Batch-level exit only:
mixed gate-state batches run the full loop (deployment realises savings via
routing; clean/weak-attack traffic naturally forms closed batches).

Outputs: results/gax/gax_exactness.json, results/gax/gax_latency.json.
Nothing existing is overwritten.

Runtime estimate: exactness ~15 min; latency ~20 min.
"""
import sys, os, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))

import torch
import torch.nn.functional as F
from replace import clip
from models.prompters import TokenPrompter, NullPrompter
from nac_fair_experiment import (load_val_dataset, get_text_prompts_val,
                                 clip_img_preprocessing, multiGPU_CLIP,
                                 parse_options, nac_counterattack)
from test_time_counterattack import tau_thres_weighted_counterattacks as ttc_full
from attacks import attack_pgd
from utils import convert_models_to_fp32

device = "cuda"

ap = argparse.ArgumentParser()
ap.add_argument('--mode', default='exactness', choices=['exactness', 'latency'])
ap.add_argument('--nb', type=int, default=8)
ap.add_argument('--Ks', default='2,4')
ap.add_argument('--timing_batches', type=int, default=20)
ap.add_argument('--reps', type=int, default=3)
my, _ = ap.parse_known_args()

sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '32',
    '--test_set', 'cifar10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', 'cifar10', '--seed', '0', '--num_seeds', '1',
    '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
    '--ttc_numsteps', '2', '--ttc_stepsize', '1.0', '--nac_momentum', '0.9',
    '--learnable_tau', '0.155', '--temperature', '75.0',
    '--counterattack', 'ttc', '--outdir', os.path.join('results', 'gax'),
]
args = parse_options()
args.ttc_eps = args.ttc_eps / 255.
args.ttc_stepsize = args.ttc_stepsize / 255.
args.imagenet_root = os.path.join(args.root, 'imagenet-100', 'imagenet_folder')
args.tinyimagenet_root = os.path.join(args.root, 'tiny-imagenet-200', 'tiny-imagenet-200')

model, _ = clip.load('ViT-B/32', device, jit=False, prompt_len=0)
for p in model.parameters():
    p.requires_grad = False
convert_models_to_fp32(model)
model = torch.nn.DataParallel(model)
model.eval()
prompter = torch.nn.DataParallel(NullPrompter()).cuda()
add_prompter = torch.nn.DataParallel(TokenPrompter(0)).cuda()

val_dataset, val_loader = load_val_dataset(args, 'cifar10')
TAU = args.tau_thres
KS = [int(k) for k in my.Ks.split(',')]


def load_images(nb):
    ims, tgs = [], []
    for i, (im, tg) in enumerate(val_loader):
        if i >= nb:
            break
        ims.append(im); tgs.append(tg)
    return torch.cat(ims).to(device), torch.cat(tgs).to(device)


def probe(x, seed=1234):
    """Draw delta_0 exactly as the original does, then measure the gate."""
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    d0 = torch.zeros_like(x)
    d0.uniform_(-args.ttc_eps, args.ttc_eps)
    d0 = torch.clamp(d0, 0 - x, 1 - x)
    with torch.no_grad():
        f = model.module.encode_image
        pt = add_prompter()
        ori = f(prompter(clip_img_preprocessing(x)), pt)
        att = f(prompter(clip_img_preprocessing(torch.clamp(x + d0, 0, 1))), pt)
        diff = (att - ori).norm(dim=-1) / ori.norm(dim=-1)
    sign = (TAU - diff).sign()
    return d0, sign


def gax_full_or_exit(x, method, K, seed=1234):
    """GAX wrapper. All-closed -> return delta_0 (bit-exact by structure).
    Otherwise -> delegate to the original function under the same seed."""
    d0, sign = probe(x, seed=seed)
    if bool((sign > 0).sum()) == 0:
        return d0.clone(), True
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = dict(alpha=args.ttc_stepsize, attack_iters=K, norm='l_inf',
              epsilon=args.ttc_eps, tau_thres=TAU, beta=args.beta,
              clip_visual=None)
    if method == 'ttc':
        return ttc_full(model, x, prompter, add_prompter, **kw), False
    return nac_counterattack(model, x, prompter, add_prompter,
                             nac_momentum=args.nac_momentum, **kw), False


def pgd(images, tg, tt, eps, alpha, steps=10):
    delta = torch.zeros_like(images)
    for _ in range(steps):
        dg = delta.detach().requires_grad_(True)
        out = multiGPU_CLIP(None, None, None, model,
                            prompter(clip_img_preprocessing(torch.clamp(images + dg, 0, 1))),
                            text_tokens=tt, prompt_token=None, dataset_name='cifar10')[0]
        g = torch.autograd.grad(F.cross_entropy(out, tg), dg)[0]
        delta = torch.clamp(delta + alpha * torch.sign(g), -eps, eps).detach()
    return delta


def run_full(x, method, K, seed=1234):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = dict(alpha=args.ttc_stepsize, attack_iters=K, norm='l_inf',
              epsilon=args.ttc_eps, tau_thres=TAU, beta=args.beta,
              clip_visual=None)
    if method == 'ttc':
        return ttc_full(model, x, prompter, add_prompter, **kw)
    return nac_counterattack(model, x, prompter, add_prompter,
                             nac_momentum=args.nac_momentum, **kw)


def gax_inloop_ttc(x, K, seed=1234):
    """In-loop early-exit TTC: copy of tau_thres_weighted_counterattacks with
    a single insertion after the step-0 scheme_sign (all-closed -> unfreeze +
    return delta_0). Zero overhead on open traffic."""
    from test_time_counterattack import compute_tau
    lower_limit, upper_limit = 0, 1
    def clamp(X, lo, hi):
        return torch.max(torch.min(X, hi), lo)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    X = x
    delta = torch.zeros_like(X)
    delta.uniform_(-args.ttc_eps, args.ttc_eps)
    delta = clamp(delta, lower_limit - X, upper_limit - X)
    delta.requires_grad = True
    tunable = []
    for n, p in model.module.named_parameters():
        if p.requires_grad:
            tunable.append(n); p.requires_grad = False
    prompt_token = add_prompter()
    with torch.no_grad():
        X_ori_reps = model.module.encode_image(
            prompter(clip_img_preprocessing(X)), prompt_token)
        X_ori_norm = torch.norm(X_ori_reps, dim=-1)
    deltas_per_step = [delta.data.clone()]
    diff_ratio = None
    for step_id in range(K):
        X_att_reps = model.module.encode_image(
            prompter(clip_img_preprocessing(X + delta)), prompt_token)
        if step_id == 0 and diff_ratio is None:
            feature_diff = X_att_reps - X_ori_reps
            diff_ratio = torch.norm(feature_diff, dim=-1) / X_ori_norm
        scheme_sign = (TAU - diff_ratio).sign()
        # ---- GAX insertion: batch-level all-closed -> immediate exit ----
        if bool((scheme_sign > 0).sum()) == 0:
            for n, p in model.module.named_parameters():
                if n in tunable:
                    p.requires_grad = True
            return delta.data
        # ------------------------------------------------------------------
        l2_loss = (((X_att_reps - X_ori_reps) ** 2).sum(1)).sum()
        grad = torch.autograd.grad(l2_loss, delta)[0]
        d = torch.clamp(delta + args.ttc_stepsize * torch.sign(grad),
                        min=-args.ttc_eps, max=args.ttc_eps)
        d = clamp(d, lower_limit - X, upper_limit - X)
        delta.data[:, :, :, :] = d
        deltas_per_step.append(delta.data.clone())
    Delta = torch.stack(deltas_per_step, dim=1)
    weights = torch.arange(K + 1).unsqueeze(0).expand(X.size(0), -1).to(device)
    weights = torch.exp(scheme_sign.view(-1, 1) * weights * args.beta)
    weights /= weights.sum(dim=1, keepdim=True)
    weights_hard = torch.zeros_like(weights)
    weights_hard[:, 0] = 1.
    weights = torch.where(scheme_sign.unsqueeze(1) > 0, weights, weights_hard)
    weights = weights.view(X.size(0), K + 1, 1, 1, 1)
    Delta = (weights * Delta).sum(dim=1)
    for n, p in model.module.named_parameters():
        if n in tunable:
            p.requires_grad = True
    return Delta


def main():
    os.makedirs(os.path.join('results', 'gax'), exist_ok=True)
    images, target = load_images(my.nb)
    texts = get_text_prompts_val([val_dataset], ['cifar10'])[0]
    tt = clip.tokenize(texts).to(device)

    if my.mode == 'exactness':
        x_closed = torch.clamp(images + pgd(images, target, tt, 1/255., 0.1/255.), 0, 1)
        x_open = torch.clamp(images + pgd(images, target, tt, 4/255., 1/255.), 0, 1)
        out = dict(mode='exactness', n=int(images.shape[0]), Ks=KS,
                   closed_cfg='pgd eps=1 alpha=0.1 steps=10',
                   open_cfg='pgd eps=4 alpha=1 steps=10', cells=[])
        for label, xa in (('closed', x_closed), ('open', x_open)):
            _, sg = probe(xa)
            frac_closed = float((sg <= 0).float().mean())
            for method in ('ttc', 'nac'):
                for K in KS:
                    torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)
                    dfull = run_full(xa, method, K)
                    dgax, exited = gax_full_or_exit(xa, method, K)
                    md = float((dgax - dfull).abs().max())
                    cell = dict(batch=label, method=method, K=K,
                                frac_closed=round(frac_closed, 4),
                                exited_early=exited,
                                max_abs_diff=md, bit_exact=(md == 0.0))
                    out['cells'].append(cell)
                    print(f"{label:<7} {method:<4} K={K} closed={frac_closed:.3f} "
                          f"exited={exited} max|diff|={md:.10f} "
                          f"{'OK' if md == 0 else 'MISMATCH'}")
        p = os.path.join('results', 'gax', 'gax_exactness.json')
        json.dump(out, open(p, 'w'), indent=2)
        print("saved ->", p)

    else:  # latency
        x_clean = images.clone()
        x_adv = torch.clamp(images + pgd(images, target, tt, 4/255., 1/255.), 0, 1)
        nb = min(my.timing_batches, len(val_loader))
        out = dict(mode='latency', batch_size=32, n_batches=nb, reps=my.reps,
                   Ks=KS, rows=[])
        for label, xs in (('closed(clean)', x_clean), ('open(adv std)', x_adv)):
            _, sg = probe(xs)
            frac_closed = float((sg <= 0).float().mean())
            for K in KS:
                for impl, fn in (('full', lambda z: run_full(z, 'ttc', K)),
                                 ('gax', lambda z: gax_inloop_ttc(z, K))):
                    # warm-up
                    fn(xs)
                    torch.cuda.synchronize()
                    ts = []
                    for r in range(my.reps):
                        t0 = time.time()
                        fn(xs)
                        torch.cuda.synchronize()
                        ts.append(time.time() - t0)
                    ms = 1000.0 * sorted(ts)[my.reps // 2] / (nb * 32)
                    row = dict(traffic=label, frac_closed=round(frac_closed, 4),
                               K=K, impl=impl, ms_per_image=round(ms, 2))
                    out['rows'].append(row)
                    print(f"{label:<15} K={K} {impl:<5} {ms:.2f} ms/img")
        p = os.path.join('results', 'gax', 'gax_latency.json')
        json.dump(out, open(p, 'w'), indent=2)
        print("saved ->", p)


if __name__ == '__main__':
    main()
