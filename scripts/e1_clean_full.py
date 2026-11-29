# -*- coding: utf-8 -*-
"""E1: benign-cost clean-flow full evaluation (prereg protocol 15 v9.2.2 /
ledger 21 P0 block; commit BEFORE any run).

Purpose
-------
G4 screening gate: measure the benign (clean-image) cost of the full gate-on
defense pipeline vs. undefended zero-shot CLIP, per dataset, over 3 seeds.

Design (frozen)
---------------
* 6 paper datasets: cifar10, cifar100, STL10, ImageNet (=imagenet-100),
  flowers102, dtd -- official load_val_dataset loaders (preprocess224),
  full test split, bs64, shuffle=False, deterministic order.
* seeds {0,1,2}: per batch, torch.manual_seed(seed) before each arm entry,
  exactly like the main pipeline's per-arm entry seeding.
* Arms (K=2 main config, eps_def=4/255, alpha_def=1/255, tau=0.2, beta=2.0,
  mu=0.9):
    - undefended zero-shot clean accuracy (seed-independent -> seed 0 only);
    - NAC defended clean accuracy  (nac_counterattack, gate-on full pipeline);
    - TTC defended clean accuracy  (ttc_counterattack, same protocol).
* GAX early-exit rate: the step-0 gate decision (scheme_sign > 0 = open /
  counterattack; <= 0 = closed / output = delta_0 path). RNG audit (E-G):
  both arms consume the same single RNG draw (delta.uniform_) before the
  step-0 diff_ratio, and the look-ahead point at step 0 (velocity=0) is
  identical, so ONE replicated gate vector per (batch, seed) describes both
  arms. Replication follows the E-G replicate_gate procedure.
* Per-image latency: wall time of defend+predict per arm, first 2 batches
  skipped as warmup; ms/img recorded per (dataset, seed).
* Output: results/e1/clean_full.json. Nothing existing is overwritten.

Frozen judgment (G4 screening, ledger 21 part 5)
------------------------------------------------
mean degradation (undefended - NAC defended) across the 6 datasets <= 3pp AND
worst single dataset <= 8pp -> G4 pass (screening only, not a usability
claim); >3pp mean or >8pp single -> escalate to ledger-17 re-judgement.
"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))

import torch
from replace import clip
from models.prompters import TokenPrompter, NullPrompter
from nac_fair_experiment import (load_val_dataset, get_text_prompts_val,
                                 clip_img_preprocessing, multiGPU_CLIP,
                                 parse_options, nac_counterattack,
                                 ttc_counterattack)
from utils import convert_models_to_fp32

device = "cuda"

SEEDS = [0, 1, 2]
TAU = 0.2
DATASETS = ['cifar10', 'cifar100', 'STL10', 'ImageNet', 'flowers102', 'dtd']
WARMUP_BATCHES = 2

sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '64',
    '--test_set', 'cifar10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', 'cifar10', '--seed', '0', '--num_seeds', '1',
    '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
    '--ttc_numsteps', '2', '--ttc_stepsize', '1.0', '--nac_momentum', '0.9',
    '--learnable_tau', '0.155', '--temperature', '75.0',
    '--counterattack', 'ttc', '--outdir', os.path.join('results', 'e1'),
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


def predict(x, text_tokens, ds_name):
    with torch.no_grad():
        out = multiGPU_CLIP(None, None, None, model,
                            prompter(clip_img_preprocessing(x)),
                            text_tokens=text_tokens, prompt_token=None,
                            dataset_name=ds_name)[0]
    return out.argmax(1)


def replicate_gate(x, seed):
    """Step-0 gate decision for entry seed (E-G procedure; serves both arms
    because their RNG stream and step-0 look-ahead computation coincide)."""
    torch.manual_seed(seed)
    delta = torch.zeros_like(x)
    delta.uniform_(-args.ttc_eps, args.ttc_eps)
    delta = torch.max(torch.min(delta, 1 - x), -x)
    with torch.no_grad():
        f = model.module.encode_image
        pt = add_prompter()
        ori = f(prompter(clip_img_preprocessing(x)), pt)
        n = ori.norm(dim=-1)
        la = x + delta                                     # velocity = 0
        at = f(prompter(clip_img_preprocessing(torch.clamp(la, 0, 1))), pt)
        diff_ratio = (at - ori).norm(dim=-1) / n
    return (TAU - diff_ratio).sign()                        # >0 = open


def defend_nac(x, seed):
    torch.manual_seed(seed)
    with torch.enable_grad():
        delta = nac_counterattack(model, x, prompter, add_prompter,
                                  tau_thres=TAU, nac_momentum=args.nac_momentum,
                                  alpha=args.ttc_stepsize, attack_iters=2,
                                  norm='l_inf', epsilon=args.ttc_eps,
                                  beta=args.beta, clip_visual=None)
    return delta.detach()


def defend_ttc(x, seed):
    torch.manual_seed(seed)
    with torch.enable_grad():
        delta = ttc_counterattack(model, x, prompter, add_prompter,
                                  alpha=args.ttc_stepsize, attack_iters=2,
                                  norm='l_inf', epsilon=args.ttc_eps,
                                  tau_thres=TAU, beta=args.beta,
                                  clip_visual=None)
    return delta.detach()


def run_dataset(ds_name):
    val_dataset, val_loader = load_val_dataset(args, ds_name)
    texts = get_text_prompts_val([val_dataset], [ds_name])[0]
    text_tokens = clip.tokenize(texts).to(device)
    n_classes = len(texts)
    print(f"[E1] {ds_name}: {len(val_dataset)} imgs, {n_classes} classes",
          flush=True)

    per_seed = {}
    acc_undef = None
    for seed in SEEDS:
        n_corr_undef = n_corr_nac = n_corr_ttc = 0
        n_open = n_seen = 0
        lat_nac = lat_ttc = 0.0
        lat_imgs = 0
        t_ds = time.time()
        for bi, (x, tg) in enumerate(val_loader):
            x, tg = x.to(device), tg.to(device)
            # undefended (seed-independent -> seed 0 pass only)
            if seed == 0:
                pred0 = predict(x, text_tokens, ds_name)
                n_corr_undef += int((pred0 == tg).sum())
            # gate decision (serves both arms)
            scheme_sign = replicate_gate(x, seed)
            n_open += int((scheme_sign > 0).sum())
            n_seen += x.size(0)
            # NAC arm
            t0 = time.time()
            d_nac = defend_nac(x, seed)
            pred_nac = predict(torch.clamp(x + d_nac, 0, 1), text_tokens, ds_name)
            if bi >= WARMUP_BATCHES:
                lat_nac += time.time() - t0
            n_corr_nac += int((pred_nac == tg).sum())
            # TTC arm
            t0 = time.time()
            d_ttc = defend_ttc(x, seed)
            pred_ttc = predict(torch.clamp(x + d_ttc, 0, 1), text_tokens, ds_name)
            if bi >= WARMUP_BATCHES:
                lat_ttc += time.time() - t0
                lat_imgs += x.size(0)
            n_corr_ttc += int((pred_ttc == tg).sum())
            if (bi + 1) % 20 == 0:
                print(f"    {ds_name} s{seed} batch {bi+1} "
                      f"({time.time()-t_ds:.0f}s)", flush=True)

        acc0 = 100.0 * n_corr_undef / n_seen if seed == 0 else None
        rec = dict(
            seed=seed, n=n_seen,
            acc_undef=acc0,
            acc_nac=100.0 * n_corr_nac / n_seen,
            acc_ttc=100.0 * n_corr_ttc / n_seen,
            exit_rate_closed=1.0 - n_open / n_seen,
            lat_nac_ms=1000.0 * lat_nac / max(lat_imgs, 1),
            lat_ttc_ms=1000.0 * lat_ttc / max(lat_imgs, 1),
        )
        per_seed[seed] = rec
        print(f"  {ds_name} s{seed}: undef={rec['acc_undef']} nac={rec['acc_nac']:.2f} "
              f"ttc={rec['acc_ttc']:.2f} exit={rec['exit_rate_closed']:.3f} "
              f"lat_nac={rec['lat_nac_ms']:.1f}ms ({time.time()-t_ds:.0f}s)",
              flush=True)
    return dict(n_classes=n_classes, per_seed=per_seed)


def main():
    out = dict(mode='e1_clean_full', datasets=DATASETS, seeds=SEEDS, K=2,
               eps_def_255=4, alpha_def_255=1, tau=TAU, beta=2.0, mu=0.9,
               bs=args.batch_size, per_dataset={})
    t_all = time.time()
    for ds in DATASETS:
        out['per_dataset'][ds] = run_dataset(ds)

    # ---- G4 frozen screening statistics ----
    deg = []
    for ds in DATASETS:
        ps = out['per_dataset'][ds]['per_seed']
        acc0 = ps[0]['acc_undef']
        d_nac = acc0 - sum(ps[s]['acc_nac'] for s in SEEDS) / len(SEEDS)
        d_ttc = acc0 - sum(ps[s]['acc_ttc'] for s in SEEDS) / len(SEEDS)
        deg.append((ds, acc0, d_nac, d_ttc))
    g4 = dict(
        per_dataset=[dict(ds=d, acc_undef=a, deg_nac=dn, deg_ttc=dt)
                     for d, a, dn, dt in deg],
        mean_deg_nac=sum(x[2] for x in deg) / len(deg),
        mean_deg_ttc=sum(x[3] for x in deg) / len(deg),
        max_single_deg_nac=max(x[2] for x in deg),
    )
    g4['pass'] = bool(g4['mean_deg_nac'] <= 3.0 and g4['max_single_deg_nac'] <= 8.0)
    out['g4'] = g4

    os.makedirs(os.path.join('results', 'e1'), exist_ok=True)
    p = os.path.join('results', 'e1', 'clean_full.json')
    with open(p, 'w') as fh:
        json.dump(out, fh, indent=2)
    print(f"[E1 G4] mean_deg_nac={g4['mean_deg_nac']:.2f}pp "
          f"max_single={g4['max_single_deg_nac']:.2f}pp -> "
          f"{'PASS' if g4['pass'] else 'ESCALATE (ledger 17)'}", flush=True)
    for r in g4['per_dataset']:
        print(f"    {r['ds']:>10}: undef={r['acc_undef']:.2f} deg_nac={r['deg_nac']:.2f} "
              f"deg_ttc={r['deg_ttc']:.2f}", flush=True)
    print("saved ->", p, flush=True)
    print(f"[E1 total] {time.time()-t_all:.0f}s", flush=True)


if __name__ == '__main__':
    main()
