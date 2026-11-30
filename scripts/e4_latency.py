# -*- coding: utf-8 -*-
"""E4: latency / memory per-batch benchmark (protocol 15 v9.2.2 E4 section;
ledger 21 P0 block; commit BEFORE any run).

Supersedes gax_latency_v2.json as the paper-cited source (protocol: "论文延迟
统一引本 JSON"). gax_latency_v2 (bs32, full/gax only) and the INVALID v1 stay
untouched for the audit trail.

Design (frozen)
---------------
* Streams (CIFAR-10 test, loader order fixed, seed 0):
    closed(clean) : 8 clean batches
    open(adv)     : 8 adversarial batches (PGD-10 eps=4/255 alpha=1/255,
                    zero-init, generated once)
    mixed(alt)    : 16 batches alternating clean/adv (deployment-realistic;
                    batch-level routing assumption disclosed in the paper)
* Implementations (protocol {TTC, NAC, GAX}):
    ttc : tau_thres_weighted_counterattacks (full loop, no exit)
    nac : nac_counterattack (full loop, no exit)
    gax : in-loop early-exit copy of the TTC loop with the single insertion
          after the step-0 scheme_sign (all-closed -> return delta_0) -- the
          insertion whose bitwise equivalence to the full loop was verified
          in gax_early_exit.py / P0 checks.
* K in {2, 4}; per (traffic, K, impl): 2 warm-up batches + 3 timed reps of
  the 8-batch stream, median; PER-BATCH ms recorded; torch.cuda.synchronize
  around every timed rep; torch.cuda.max_memory_allocated reset + recorded
  per config.
* Batch size: smoke first at bs128 (K=4, nac, mixed, 1 pass, records peak
  memory). Peak <= 6.5-7GB -> main run at bs256 (protocol nominal); over the
  line or OOM -> main run at bs128 (registered fallback, disclosed).
* Output: results/e4/e4_latency_<bs>.json (+ smoke JSON). Nothing existing
  is overwritten.

Registered readings
-------------------
T1 (closed/mixed savings), T2 (open zero-overhead: gax within +-3% of ttc on
open traffic) are report-only readings; no claim upgrades.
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
ap.add_argument('--bs', type=int, default=0, help='0 = smoke mode (bs128)')
ap.add_argument('--mode', default='smoke', choices=['smoke', 'main'])
ap.add_argument('--Ks', default='2,4')
ap.add_argument('--reps', type=int, default=3)
my, _ = ap.parse_known_args()

BS = my.bs if my.bs else 128
SMOKE = (my.mode == 'smoke')

sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', str(BS),
    '--test_set', 'cifar10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', 'cifar10', '--seed', '0', '--num_seeds', '1',
    '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
    '--ttc_numsteps', '2', '--ttc_stepsize', '1.0', '--nac_momentum', '0.9',
    '--learnable_tau', '0.155', '--temperature', '75.0',
    '--counterattack', 'ttc', '--outdir', os.path.join('results', 'e4'),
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
N_BATCH = 8 if not SMOKE else 1


def load_batches(nb):
    ims = []
    for i, (im, tg) in enumerate(val_loader):
        ims.append(im.to(device))
        if i >= nb:
            break
    return ims


def main():
    os.makedirs(os.path.join('results', 'e4'), exist_ok=True)
    texts = get_text_prompts_val([val_dataset], ['cifar10'])[0]
    tt = clip.tokenize(texts).to(device)

    clean_batches = load_batches(N_BATCH)

    # adversarial stream: PGD-10 zero-init eps=4/255 alpha=1/255, per batch,
    # labels = true labels of the loader order (need targets too)
    targets = []
    for i, (im, tg) in enumerate(val_loader):
        targets.append(tg.to(device))
        if i >= N_BATCH:
            break

    def make_adv(x, tg):
        delta = torch.zeros_like(x)
        for _ in range(10):
            dg = delta.detach().requires_grad_(True)
            out = multiGPU_CLIP(None, None, None, model,
                                prompter(clip_img_preprocessing(torch.clamp(x + dg, 0, 1))),
                                text_tokens=tt, prompt_token=None,
                                dataset_name='cifar10')[0]
            g = torch.autograd.grad(F.cross_entropy(out, tg), dg)[0]
            delta = torch.clamp(delta + (1 / 255.) * torch.sign(g),
                                -4 / 255., 4 / 255.).detach()
        return torch.clamp(x + delta, 0, 1)

    adv_batches = [make_adv(x, tg) for x, tg in zip(clean_batches, targets)]
    mixed_batches = []
    for cb, ab in zip(clean_batches, adv_batches):
        mixed_batches.append(cb); mixed_batches.append(ab)
    streams = {'closed(clean)': clean_batches,
               'open(adv)': adv_batches,
               'mixed(alt)': mixed_batches}

    # ---- implementations ----
    def impl_ttc(x, K):
        torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)
        return ttc_full(model, x, prompter, add_prompter,
                        alpha=args.ttc_stepsize, attack_iters=K, norm='l_inf',
                        epsilon=args.ttc_eps, tau_thres=TAU, beta=args.beta,
                        clip_visual=None)

    def impl_nac(x, K):
        torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)
        return nac_counterattack(model, x, prompter, add_prompter,
                                 tau_thres=TAU, nac_momentum=args.nac_momentum,
                                 alpha=args.ttc_stepsize, attack_iters=K,
                                 norm='l_inf', epsilon=args.ttc_eps,
                                 beta=args.beta, clip_visual=None)

    def impl_gax(x, K):
        # copy of the TTC full loop with the single verified insertion
        lower_limit, upper_limit = 0, 1
        torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)
        X = x
        delta = torch.zeros_like(X)
        delta.uniform_(-args.ttc_eps, args.ttc_eps)
        delta = torch.max(torch.min(delta, upper_limit - X), lower_limit - X)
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
        for _step in range(K):
            X_att_reps = model.module.encode_image(
                prompter(clip_img_preprocessing(X + delta)), prompt_token)
            if _step == 0 and diff_ratio is None:
                feature_diff = X_att_reps - X_ori_reps
                diff_ratio = torch.norm(feature_diff, dim=-1) / X_ori_norm
            scheme_sign = (TAU - diff_ratio).sign()
            # ---- verified insertion: all-closed -> immediate exit ----
            if bool((scheme_sign > 0).sum()) == 0:
                for n, p in model.module.named_parameters():
                    if n in tunable:
                        p.requires_grad = True
                return delta.data
            l2_loss = (((X_att_reps - X_ori_reps) ** 2).sum(1)).sum()
            grad = torch.autograd.grad(l2_loss, delta)[0]
            d = torch.clamp(delta + args.ttc_stepsize * torch.sign(grad),
                            min=-args.ttc_eps, max=args.ttc_eps)
            d = torch.max(torch.min(d, upper_limit - X), lower_limit - X)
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

    IMPLS = {'ttc': impl_ttc, 'nac': impl_nac, 'gax': impl_gax}

    # ---- smoke mode: single worst-case pass + peak memory ----
    if SMOKE:
        torch.cuda.reset_peak_memory_stats()
        x = mixed_batches[0]
        impl_nac(x, 4)   # warm-up
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        impl_nac(mixed_batches[0] if len(mixed_batches) == 1 else mixed_batches[0], 4)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2 ** 20
        sec = time.time() - t0
        out = dict(mode='e4_smoke', bs=BS, K=4, impl='nac', traffic='mixed',
                   peak_mib=round(peak, 1),
                   peak_gb=round(peak / 1024, 3),
                   pass_seconds=round(sec, 2),
                   safety_line_gb=6.5,
                   verdict=('bs256-ok' if peak / 1024 <= 6.5 else 'fallback-bs128'))
        p = os.path.join('results', 'e4', 'e4_smoke_bs128.json')
        with open(p, 'w') as fh:
            json.dump(out, fh, indent=2)
        print(f"[E4 smoke] bs={BS} K=4 nac mixed peak={peak/1024:.2f}GB "
              f"({sec:.1f}s) -> {out['verdict']}", flush=True)
        print("saved ->", p, flush=True)
        return

    # ---- main mode ----
    out = dict(mode='e4_latency', bs=BS, reps=my.reps, Ks=KS, n_batch=N_BATCH,
               note='protocol 15 E4: paper latency source; supersedes '
                    'gax_latency_v2 (bs32) for paper citations',
               impls=list(IMPLS), rows=[])
    for label, batches in streams.items():
        n_img = sum(b.shape[0] for b in batches)
        for K in KS:
            for name, fn in IMPLS.items():
                for b in batches[:2]:
                    fn(b, K)                       # 2 warm-up batches
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                per_batch_ms = []
                for _ in range(my.reps):
                    t0 = time.time()
                    for b in batches:
                        fn(b, K)
                    torch.cuda.synchronize()
                    per_batch_ms.append(1000.0 * (time.time() - t0) / len(batches))
                peak_gb = torch.cuda.max_memory_allocated() / 2 ** 30
                # per_batch_ms is already in ms; ms/img = ms_per_batch *
                # n_batches / n_images (rev2 fixes the x1000 bug of the
                # interrupted first main run, whose partial log is void)
                ms_img = (sum(per_batch_ms) / my.reps) * len(batches) / n_img
                out['rows'].append(dict(
                    traffic=label, K=K, impl=name, n_images=n_img,
                    per_batch_ms=[round(v, 2) for v in per_batch_ms],
                    ms_per_image=round(ms_img, 2),
                    peak_gb=round(peak_gb, 3)))
                print(f"{label:<12} K={K} {name:<4} {ms_img:8.2f} ms/img "
                      f"peak={peak_gb:.2f}GB", flush=True)
    p = os.path.join('results', 'e4', f'e4_latency_bs{BS}.json')
    with open(p, 'w') as fh:
        json.dump(out, fh, indent=2)
    print("saved ->", p, flush=True)


if __name__ == '__main__':
    main()
