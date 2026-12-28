# -*- coding: utf-8 -*-
"""P1-B: clean-traffic per-sample probe statistics + probe timing.
Owner-authorized 2026-12-05 (P1). Closes evidence gap (2):
Pr(0.15<=s<=0.25 | clean) and Pr(0.20<s<=0.25 | clean), i.e. the fraction
of clean images a fail-open policy would NEWLY open relative to TTC tau=0.2.
Also records clean gate N_flip across 20 entry seeds and probe forward
timing (arb2's extra cost = one probe forward per batch).

Setup mirrors eg_gate_policy.py (same model/dataset/probe_s protocol).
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
                                 parse_options)
from utils import convert_models_to_fp32

device = "cuda"

ap = argparse.ArgumentParser()
ap.add_argument('--n_batches', type=int, default=32)
ap.add_argument('--n_seeds', type=int, default=20)
cli = ap.parse_args()

sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '32',
    '--num_workers', '0',
    '--test_set', 'cifar10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', 'cifar10', '--seed', '0', '--num_seeds', '1',
    '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
    '--ttc_numsteps', '2', '--ttc_stepsize', '1.0', '--nac_momentum', '0.9',
    '--learnable_tau', '0.155', '--temperature', '75.0',
    '--counterattack', 'ttc', '--outdir', os.path.join('results', 'eg_gate_policy'),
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
text_tokens = clip.tokenize(get_text_prompts_val([val_dataset], ['cifar10'])[0]).to(device)


def probe_s(x, d):
    torch.manual_seed(d)
    delta = torch.zeros_like(x)
    delta.uniform_(-args.ttc_eps, args.ttc_eps)
    delta = torch.max(torch.min(delta, 1 - x), -x)
    with torch.no_grad():
        f = model.module.encode_image
        pt = add_prompter()
        ori = f(prompter(clip_img_preprocessing(x)), pt)
        at = f(prompter(clip_img_preprocessing(torch.clamp(x + delta, 0, 1))), pt)
        s = (at - ori).norm(dim=-1) / ori.norm(dim=-1)
    return s


TAU, LO, HI = 0.2, 0.15, 0.25
SEEDS = list(range(cli.n_seeds))
batches = []
for i, (im, tg) in enumerate(val_loader):
    if i >= cli.n_batches:
        break
    batches.append(im)

n_total = sum(b.shape[0] for b in batches)
print(f"[P1-B] clean stream n={n_total}, seeds={SEEDS[0]}..{SEEDS[-1]}")

s_all = [[] for _ in batches]          # per batch, per seed
t_probe = []
t0 = time.time()
for bi, x in enumerate(batches):
    x = x.to(device)
    tb = time.time()
    for d in SEEDS:
        s = probe_s(x, d)
        s_all[bi].append([round(float(v), 6) for v in s.cpu()])
    t_probe.append((time.time() - tb) / len(SEEDS) * 1000)
s_per_seed = []
for k in range(len(SEEDS)):
    vec = []
    for bi in range(len(batches)):
        vec.extend(s_all[bi][k])
    s_per_seed.append(vec)
total_s = time.time() - t0

# aggregate (per-seed open masks vs tau, band probabilities)
masks = [[v < TAU for v in vec] for vec in s_per_seed]
N = n_total
n_flip = sum(1 for i in range(N) if any(masks[k][i] != masks[0][i]
                                        for k in range(1, len(masks))))
flip_total = sum(sum(1 for k in range(1, len(masks)) if masks[k][i] != masks[0][i])
                 for i in range(N))
all_flat = [v for vec in s_per_seed for v in vec]
import statistics as st
out = dict(
    mode='p1_clean_s', n=N, seeds=SEEDS, tau=TAU, band=[LO, HI],
    s_mean=st.mean(all_flat), s_min=min(all_flat), s_max=max(all_flat),
    s_p10=sorted(all_flat)[int(0.10 * len(all_flat))],
    s_p50=sorted(all_flat)[int(0.50 * len(all_flat))],
    s_p90=sorted(all_flat)[int(0.90 * len(all_flat))],
    frac_gt_tau_per_seed=[st.mean([v >= TAU for v in vec]) for vec in s_per_seed],
    frac_in_band_0p15_0p25_per_seed=[st.mean([LO <= v <= HI for v in vec]) for vec in s_per_seed],
    frac_newly_open_0p20_0p25_per_seed=[st.mean([TAU < v <= HI for v in vec]) for vec in s_per_seed],
    open_rate_per_seed=[st.mean([v < TAU for v in vec]) for vec in s_per_seed],
    clean_gate_flip_images_gt0=n_flip,
    clean_gate_flip_total=flip_total,
    flip_pair_definition='reference seed 0; pairs (0,k), k=1..19',
    probe_ms_per_batch_mean=st.mean(t_probe),
    probe_ms_per_batch_min=min(t_probe), probe_ms_per_batch_max=max(t_probe),
    wall_seconds=total_s,
    status='P1 owner-authorized; closes clean-traffic evidence gap (2)',
    image_id_note='image_id = index within clean stream, batch-major, official test order',
)
print("s: mean=%.4f min=%.4f p50=%.4f p90=%.4f max=%.4f"
      % (out['s_mean'], out['s_min'], out['s_p50'], out['s_p90'], out['s_max']))
print("Pr(s>=0.20|clean) per seed: %s" % ['%.4f' % v for v in out['frac_gt_tau_per_seed'][:5]], "...")
print("Pr(0.20<s<=0.25|clean) NEWLY-OPEN mean = %.4f (per-seed range %.4f-%.4f)"
      % (st.mean(out['frac_newly_open_0p20_0p25_per_seed']),
         min(out['frac_newly_open_0p20_0p25_per_seed']),
         max(out['frac_newly_open_0p20_0p25_per_seed'])))
print("Pr(0.15<=s<=0.25|clean) band mean = %.4f"
      % st.mean(out['frac_in_band_0p15_0p25_per_seed']))
print("clean gate: N_flip=%d/%d flip_total=%d | open rate per seed mean=%.4f"
      % (n_flip, N, flip_total, st.mean(out['open_rate_per_seed'])))
print("probe timing: %.1f ms/batch (min %.1f max %.1f)" %
      (out['probe_ms_per_batch_mean'], out['probe_ms_per_batch_min'],
       out['probe_ms_per_batch_max']))

p = os.path.join('results', 'eg_gate_policy', 'p1_clean_s.json')
with open(p, 'w', encoding='utf-8') as fh:
    json.dump(out, fh)
print("saved -> " + p)
