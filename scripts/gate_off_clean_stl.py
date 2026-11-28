# -*- coding: utf-8 -*-
"""Cross-dataset descriptive check (preregistered 2026-11-28, BEFORE any run).

Purpose
-------
The gate-off probe (gate_off_probe_main.json, 2026-11-28) showed the tau-gate's
measured value is benign-traffic protection: on CIFAR-10 clean images, removing
the gate collapses accuracy 80.47 -> 41.41 (ttc) / 39.45 (nac). This claim
currently rests on ONE dataset, n=256, seed 0. A reviewer can dismiss it as a
CIFAR-10 idiosyncrasy. This script repeats ONLY the clean row (no attack) on
STL-10 with the same protocol.

Design (frozen before any run)
------------------------------
* STL-10 clean images, n=256 (8 batches x 32, seed 0, identical loader order).
* Four arms, K=2, eps_def=4/255, alpha_def=1/255, beta=2.0, mu=0.9:
  ttc / ttc_ng / nac / nac_ng (tau_thres=0.2 vs 1e9, single-variable control).
* Also records s_mean / frac_gt_tau (2-draw diagnostic) for the clean row.
* Output: results/_diag_grid/gate_off_clean_stl.json. Nothing overwritten.

Status: descriptive robustness check of an already-registered probe result.
No claim upgrades; either outcome strengthens the Probe-stage narrative
(protection generalizes) or must be disclosed as dataset-dependent.

Runtime estimate: ~3-4 min (no PGD, 4 arms x K=2).
"""
import sys, os, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))

import torch
from replace import clip
from models.prompters import TokenPrompter, NullPrompter
from nac_fair_experiment import (load_val_dataset, get_text_prompts_val,
                                 clip_img_preprocessing, multiGPU_CLIP,
                                 parse_options, ttc_counterattack,
                                 nac_counterattack)
from utils import convert_models_to_fp32

device = "cuda"

ap = argparse.ArgumentParser()
ap.add_argument('--nb', type=int, default=8)
my, _ = ap.parse_known_args()

sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '32',
    '--test_set', 'stl10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', 'stl10', '--seed', '0', '--num_seeds', '1',
    '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
    '--ttc_numsteps', '2', '--ttc_stepsize', '1.0', '--nac_momentum', '0.9',
    '--learnable_tau', '0.155', '--temperature', '75.0', '--num_workers', '0',
    '--counterattack', 'ttc', '--outdir', os.path.join('results', '_diag_grid'),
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

val_dataset, val_loader = load_val_dataset(args, 'STL10')
TAU = args.tau_thres
NG = 1e9

ims, tgs = [], []
for i, (im, tg) in enumerate(val_loader):
    if i >= my.nb:
        break
    ims.append(im); tgs.append(tg)
images = torch.cat(ims).to(device)
targets = torch.cat(tgs).to(device)
print(f"images: {images.shape}", flush=True)

texts = get_text_prompts_val([val_dataset], ['STL10'])[0]
tt = clip.tokenize(texts).to(device)


def acc_of(x):
    with torch.no_grad():
        out = multiGPU_CLIP(None, None, None, model, prompter(clip_img_preprocessing(x)),
                            text_tokens=tt, prompt_token=None, dataset_name='STL10')[0]
    return float((out.argmax(1) == targets).float().mean() * 100)


def gate(x, draws=2, seed_base=9100):
    ss = []
    with torch.no_grad():
        f = model.module.encode_image
        pt = add_prompter()
        ori = f(prompter(clip_img_preprocessing(x)), pt)
        on = ori.norm(dim=-1)
        for j in range(draws):
            torch.manual_seed(seed_base + j)
            d0 = torch.zeros_like(x).uniform_(-args.ttc_eps, args.ttc_eps)
            d0 = torch.clamp(x + d0, 0, 1) - x
            at = f(prompter(clip_img_preprocessing(torch.clamp(x + d0, 0, 1))), pt)
            ss.append(((at - ori).norm(dim=-1) / on))
    s = torch.stack(ss).mean(0)
    return float(s.mean()), float((s > TAU).float().mean())


def defend(x, method, seed=1234):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = dict(alpha=args.ttc_stepsize, attack_iters=2, norm='l_inf',
              epsilon=args.ttc_eps, beta=args.beta, clip_visual=None)
    with torch.enable_grad():
        if method == 'ttc':
            d = ttc_counterattack(model, x, prompter, add_prompter, tau_thres=TAU, **kw)
        elif method == 'ttc_ng':
            d = ttc_counterattack(model, x, prompter, add_prompter, tau_thres=NG, **kw)
        elif method == 'nac':
            d = nac_counterattack(model, x, prompter, add_prompter, tau_thres=TAU,
                                  nac_momentum=args.nac_momentum, **kw)
        else:
            d = nac_counterattack(model, x, prompter, add_prompter, tau_thres=NG,
                                  nac_momentum=args.nac_momentum, **kw)
    d = d.detach()
    return acc_of(torch.clamp(x + d, 0, 1)), float(d.abs().mean() * 255)


row = {}
row['clean_acc'] = acc_of(images)
print(f"clean_acc={row['clean_acc']:.2f}", flush=True)
s_mu, f_tau = gate(images)
row.update(s_mean=s_mu, frac_gt_tau=f_tau)
print(f"s_mean={s_mu:.3f} frac_gt_tau={f_tau:.3f}", flush=True)
for m in ('ttc', 'ttc_ng', 'nac', 'nac_ng'):
    t0 = time.time()
    a, dm = defend(images, m)
    row[f'def_{m}'] = a
    row[f'ddef_{m}'] = dm
    print(f"  arm={m:<7} acc={a:6.2f} |d|={dm:.3f} ({time.time()-t0:.1f}s)", flush=True)

out = os.path.join('results', '_diag_grid', 'gate_off_clean_stl.json')
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, 'w') as f:
    json.dump(row, f, indent=2)
print(f"saved {out}", flush=True)
print(json.dumps(row, indent=2), flush=True)
