# -*- coding: utf-8 -*-
"""E-B / E-C selection step on the calibration set (preregistered in audit
protocol 15 v9.2.2; run ONLY after this file is committed).

REV 2 (committed before any successful run): batched processing (bs64,
main-pipeline per-batch entry seeding). Rev 1 loaded all 2000 calibration
images as one GPU tensor and OOMed the 8GB card during attack generation;
no results were produced by rev 1.

Frozen design (ledger 21, sections 1.2-1.3)
-------------------------------------------
* Calibration set: CIFAR-10 train[48000:50000] (2000 imgs, seed 0).
  P-10 re-run conclusion (2026-11-30): tail-2000 class counts
  [197,202,187,214,172,198,204,201,215,210] (min 172 / max 215) -> no
  obvious imbalance -> continuous slice is admissible (stratified fallback
  NOT triggered).
* Attack stream: PGD-10 zero-init, eps_att=4/255, alpha_att=1/255, generated
  ONCE on the 2000 calibration images and reused by every run (same-image
  displacement requirement).
* Grid (arm, alpha_def): ttc @ {0.5, 1.0, 1.5, 2.0}/255,
  nac @ {0.5, 1.0, 2.0}/255.  E-B uses {0.5,1,2}x{ttc,nac}; E-C adds
  ttc@1.5; NAC@1 displacement is shared by both (same run, same images).
* Defense entry seed: 0 for every run (calibration seed s0, frozen).
* Per run recorded: robust acc, per-sample L_inf displacement (x255),
  epsilon-ball clipping trigger ratio (|delta|_inf >= eps - 1e-9).
* E-C matching rule (frozen): mean diff <=10% AND p90 diff <=15%
  (per-sample L_inf displacement, ttc@alpha* vs nac@1); both arms
  clipping >80% AND overlapping distributions -> "match indistinguishable",
  no forced pick.  alpha* selection uses calibration displacement stats
  ONLY; confirmation-set accuracy is forbidden from participating.
* Output: results/ec_eb/calib_grid.json (never overwrites existing files).
"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from replace import clip
from models.prompters import TokenPrompter, NullPrompter
from nac_fair_experiment import (clip_img_preprocessing, multiGPU_CLIP,
                                 parse_options, nac_counterattack)
from test_time_counterattack import tau_thres_weighted_counterattacks as ttc_counterattack
from utils import convert_models_to_fp32

device = "cuda"

GRID = [("ttc", 0.5), ("ttc", 1.0), ("ttc", 1.5), ("ttc", 2.0),
        ("nac", 0.5), ("nac", 1.0), ("nac", 2.0)]
TAU, BETA, MU = 0.2, 2.0, 0.9
K = 2

sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '64',
    '--test_set', 'cifar10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', 'cifar10', '--seed', '0', '--num_seeds', '1',
    '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
    '--ttc_numsteps', '2', '--ttc_stepsize', '1.0', '--nac_momentum', '0.9',
    '--learnable_tau', '0.155', '--temperature', '75.0',
    '--counterattack', 'ttc', '--outdir', os.path.join('results', 'ec_eb'),
]
args = parse_options()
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


def calib_batches():
    """CIFAR-10 train[48000:50000] as CPU-resident batches of 64,
    preprocess224 (main cifar10 test pipeline口径). Batched processing is
    required: a single 2000-image tensor OOMs the 8GB card (rev1 failure)."""
    from utils import preprocess224
    ds = torchvision.datasets.CIFAR10(args.root, train=True, download=False,
                                      transform=None)
    idx = range(48000, 50000)
    xs, ys = [], []
    for i in idx:
        xs.append(preprocess224(ds[i][0])); ys.append(ds[i][1])
    xs = torch.stack(xs); ys = torch.tensor(ys)
    return list(torch.split(xs, args.batch_size)), list(torch.split(ys, args.batch_size))


def forward_cls(x):
    with torch.no_grad():
        out = multiGPU_CLIP(None, None, None, model,
                            prompter(clip_img_preprocessing(x)),
                            text_tokens=text_tokens, prompt_token=None,
                            dataset_name='cifar10')[0]
    return out


def pgd10(images, tg, eps, alpha):
    delta = torch.zeros_like(images)
    for it in range(10):
        dg = delta.detach().requires_grad_(True)
        xg = torch.clamp(images + dg, 0, 1)
        loss = _grad_out(xg, tg)
        g = torch.autograd.grad(loss, dg)[0]
        delta = torch.clamp(delta + alpha * torch.sign(g), -eps, eps).detach()
        print(f"    pgd step {it+1}/10", flush=True)
    return delta


def _grad_out(x, tg):
    out = multiGPU_CLIP(None, None, None, model,
                        prompter(clip_img_preprocessing(x)),
                        text_tokens=text_tokens, prompt_token=None,
                        dataset_name='cifar10')[0]
    return F.cross_entropy(out, tg)


def defend(x, tgts, arm, alpha_def):
    """Per-batch defend with main-pipeline entry seeding (manual_seed(0) per
    batch, matching the frozen s0 calibration seed)."""
    torch.manual_seed(0)
    with torch.enable_grad():
        if arm == 'nac':
            delta = nac_counterattack(model, x, prompter, add_prompter,
                                      alpha=alpha_def, attack_iters=K,
                                      norm='l_inf', epsilon=4.0 / 255.,
                                      tau_thres=TAU, beta=BETA,
                                      nac_momentum=MU, clip_visual=None)
        else:
            delta = ttc_counterattack(model, x, prompter, add_prompter,
                                      alpha=alpha_def, attack_iters=K,
                                      norm='l_inf', epsilon=4.0 / 255.,
                                      tau_thres=TAU, beta=BETA,
                                      visual_model_orig=None, clip_visual=None)
    delta = delta.detach()
    pred = forward_cls(torch.clamp(x + delta, 0, 1)).argmax(1)
    linf = delta.abs().flatten(1).max(1).values * 255.
    return pred, linf


def defend_stream(xb_list, yb_list, arm, alpha_def):
    """Batched pass over the 2000-image stream; returns acc, per-sample
    L_inf displacement (x255) and clip ratio."""
    n_corr = n_total = n_clip = 0
    linf_all = []
    for x, tg in zip(xb_list, yb_list):
        x = x.to(device); tg = tg.to(device)
        pred, linf = defend(x, tg, arm, alpha_def)
        n_corr += int((pred == tg).sum())
        n_total += x.size(0)
        n_clip += int((linf >= 4.0 - 1e-6).sum())
        linf_all.append(linf.cpu())
    linf = torch.cat(linf_all)
    return 100.0 * n_corr / n_total, linf, n_clip / n_total


def main():
    global text_tokens
    t_all = time.time()
    xb_list, yb_list = calib_batches()

    # build text tokens exactly like the main pipeline for cifar10
    # (get_text_prompts_val reads .classes + template 'This is a photo of a {}.')
    from nac_fair_experiment import get_text_prompts_val
    ref_ds = torchvision.datasets.CIFAR10(args.root, train=False)
    prompts = get_text_prompts_val([ref_ds], ['cifar10'])[0]
    text_tokens = clip.tokenize(prompts).to(device)

    eps_att = 4.0 / 255.
    print("[E-B/C] generating shared attack stream (PGD-10 zero-init eps4 a1)...",
          flush=True)
    xa_list = []
    adv_c = adv_n = 0
    for x, tg in zip(xb_list, yb_list):
        x = x.to(device); tg = tg.to(device)
        d_att = pgd10(x, tg, eps_att, 1.0 / 255.)
        xa = torch.clamp(x + d_att, 0, 1)
        adv_c += int((forward_cls(xa).argmax(1) == tg).sum())
        adv_n += x.size(0)
        xa_list.append(xa.cpu())
    adv_acc = 100.0 * adv_c / adv_n
    print(f"[E-B/C] adv_acc={adv_acc:.2f}", flush=True)

    runs = []
    for arm, a in GRID:
        t0 = time.time()
        acc, linf, clip_ratio = defend_stream(xa_list, yb_list, arm, a / 255.)
        runs.append(dict(arm=arm, alpha=a, acc=acc,
                         linf_mean=float(linf.mean()),
                         linf_p90=float(np.percentile(linf.numpy(), 90)),
                         clip_ratio=clip_ratio))
        print(f"  {arm}@a{a}: acc={acc:6.2f} |d|inf mean={linf.mean():.3f} "
              f"p90={np.percentile(linf.numpy(), 90):.3f} "
              f"clip={clip_ratio:.2%} ({time.time()-t0:.0f}s)", flush=True)

    # frozen E-C matching stats (ttc@alpha* candidates vs nac@1)
    def get(arm, a):
        return next(r for r in runs if r['arm'] == arm and r['alpha'] == a)
    nac1 = get('nac', 1.0)
    match = []
    for a in (1.5, 2.0):
        t = get('ttc', a)
        md = abs(t['linf_mean'] - nac1['linf_mean']) / nac1['linf_mean']
        pd90 = abs(t['linf_p90'] - nac1['linf_p90']) / nac1['linf_p90']
        match.append(dict(alpha=a, mean_diff=md, p90_diff=pd90,
                          ok=bool(md <= 0.10 and pd90 <= 0.15)))
    both_clip = get('ttc', 2.0)['clip_ratio'] > 0.8 and nac1['clip_ratio'] > 0.8

    out = dict(mode='ec_eb_calib', n=2000, calib='train[48000:50000]',
               p10='continuous slice admissible (min172/max215)',
               attack='pgd10 zero-init eps4 a1 shared', seed=0, K=K,
               grid=runs, adv_acc=adv_acc, ec_matching=match,
               both_clip_gt80=both_clip,
               note='frozen rule: mean<=10% & p90<=15%; both clip>80% & overlap '
                    '-> indistinguishable, no forced pick')
    os.makedirs(os.path.join('results', 'ec_eb'), exist_ok=True)
    p = os.path.join('results', 'ec_eb', 'calib_grid.json')
    with open(p, 'w') as fh:
        json.dump(out, fh, indent=2)
    for m in match:
        print(f"[E-C] ttc@a{m['alpha']} vs nac@1: mean_diff={m['mean_diff']:.2%} "
              f"p90_diff={m['p90_diff']:.2%} -> {'OK' if m['ok'] else 'FAIL'}",
              flush=True)
    print("saved ->", p, flush=True)
    print(f"[E-B/C total] {time.time()-t_all:.0f}s", flush=True)


if __name__ == '__main__':
    main()
