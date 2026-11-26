# -*- coding: utf-8 -*-
"""GAX latency v2 (preregistered 2026-11-26, BEFORE any run).

Purpose
-------
Replaces results/gax/gax_latency.json, whose per-image values are INVALID:
the old script divided wall-clock by (timing_batches x 32 = 640) while each
timed pass processed only 256 images, so every absolute ms/img in the old
json is 2.5x too low. Ratios (full vs gax, closed vs open) are unaffected
because all rows shared the same wrong denominator. The old file is kept
untouched for the audit trail; all paper numbers must come from THIS script.

Design (frozen before any run)
------------------------------
* Traffic types (CIFAR-10 test, batch size 32, seed 0, loader order fixed):
    closed : 8 clean batches           (256 images; s < tau on clean traffic)
    open   : 8 adversarial batches     (256 images; PGD-10 eps=4 alpha=1)
    mixed  : 16 batches alternating clean/adv batch-wise (512 images) --
             deployment-realistic stream; savings arrive via batch-level exit
             on clean batches (routing assumption disclosed in the paper).
* Implementations: full (tau_thres_weighted_counterattacks) vs gax
  (in-loop early exit, identical insertion as gax_early_exit.py).
* K in {2, 4}; per (traffic, K, impl): 1 warm-up pass + 3 timed passes,
  median. ms/img = 1000 * median_seconds / n_images_in_stream (CORRECT
  denominator). torch.cuda.synchronize around every timed pass.
* Also records frac_closed per traffic type.
* Output: results/gax/gax_latency_v2.json. Nothing existing is overwritten.

Success criteria (registered in advance)
----------------------------------------
G2 (closed/mixed savings) : report-only. Mixed savings expected between the
  closed and open bounds, scaled by the closed-batch fraction.
G3 (open zero-overhead)   : gax within +-3% of full on open traffic at both K.
Note: absolute ms/img WILL differ from the old json by the 2.5x denominator
factor; this is a measurement fix, not a result change.

Runtime estimate: ~25-40 min (dominated by full-loop K=4 passes).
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
from utils import convert_models_to_fp32

device = "cuda"

ap = argparse.ArgumentParser()
ap.add_argument('--nb', type=int, default=8)
ap.add_argument('--Ks', default='2,4')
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
BS = 32


def load_images(nb):
    ims, tgs = [], []
    for i, (im, tg) in enumerate(val_loader):
        if i >= nb:
            break
        ims.append(im); tgs.append(tg)
    return torch.cat(ims).to(device), torch.cat(tgs).to(device)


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


def run_full(x, K, seed=1234):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = dict(alpha=args.ttc_stepsize, attack_iters=K, norm='l_inf',
              epsilon=args.ttc_eps, tau_thres=TAU, beta=args.beta,
              clip_visual=None)
    return ttc_full(model, x, prompter, add_prompter, **kw)


def gax_inloop_ttc(x, K, seed=1234):
    """Copy of tau_thres_weighted_counterattacks with a single insertion after
    the step-0 scheme_sign (all-closed -> unfreeze + return delta_0)."""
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


def probe_sign(x, seed=1234):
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
    return (TAU - diff).sign()


def time_stream(batches, fn):
    ts = []
    for _ in range(my.reps):
        t0 = time.time()
        for b in batches:
            fn(b)
        torch.cuda.synchronize()
        ts.append(time.time() - t0)
    return sorted(ts)[my.reps // 2]


def main():
    os.makedirs(os.path.join('results', 'gax'), exist_ok=True)
    images, target = load_images(my.nb)
    texts = get_text_prompts_val([val_dataset], ['cifar10'])[0]
    tt = clip.tokenize(texts).to(device)
    x_adv = torch.clamp(images + pgd(images, target, tt, 4 / 255., 1 / 255.), 0, 1)

    clean_batches = list(torch.chunk(images, my.nb))
    adv_batches = list(torch.chunk(x_adv, my.nb))
    mixed_batches = []
    for cb, ab in zip(clean_batches, adv_batches):
        mixed_batches.append(cb); mixed_batches.append(ab)

    streams = {
        'closed(clean)': clean_batches,
        'open(adv std)': adv_batches,
        'mixed(alt)': mixed_batches,
    }

    out = dict(mode='latency_v2', batch_size=BS, reps=my.reps, Ks=KS,
               note='prereg 2026-11-26: fixes the 2.5x denominator bug of '
                    'gax_latency.json (640 vs 256 images per timed pass); '
                    'old ratios valid, old absolute values invalid',
               rows=[])
    for label, batches in streams.items():
        n_img = sum(b.shape[0] for b in batches)
        frac_closed = float((probe_sign(torch.cat(batches)) <= 0).float().mean())
        for K in KS:
            for impl in ('full', 'gax'):
                fn = (lambda b: run_full(b, K)) if impl == 'full' else \
                     (lambda b: gax_inloop_ttc(b, K))
                fn(batches[0])  # warm-up
                torch.cuda.synchronize()
                sec = time_stream(batches, fn)
                ms = 1000.0 * sec / n_img
                out['rows'].append(dict(traffic=label, frac_closed=round(frac_closed, 4),
                                        K=K, impl=impl, n_images=n_img,
                                        median_seconds=round(sec, 3),
                                        ms_per_image=round(ms, 2)))
                print(f"{label:<15} K={K} {impl:<5} {ms:8.2f} ms/img "
                      f"(closed={frac_closed:.3f})")
    p = os.path.join('results', 'gax', 'gax_latency_v2.json')
    with open(p, 'w') as fh:
        json.dump(out, fh, indent=2)
    print("saved ->", p)


if __name__ == '__main__':
    main()
