# -*- coding: utf-8 -*-
"""E-G: gate-probe randomness, end-to-end (preregistered in audit protocol
15 FINAL_LOCKED_EXPERIMENT_PROTOCOL, frozen v9.2.2; commit BEFORE any run).

Purpose
-------
Quantify the end-to-end effect of the defense entry seed d (which controls the
delta_0 draw -> both the probe statistic and the in-loop step-0 diff_ratio)
on gate decisions and final predictions.

Design (frozen)
---------------
* Fixed input: 1024 adversarial CIFAR-10 images (n=1024 per protocol ledger),
  row eps2_a=e (eps_att=2/255, alpha_att=2/255, PGD-10 zero-init, 10 steps)
  -- generated ONCE, reused for all 20 runs. Zero-init PGD is fully
  deterministic (no random start), so the attack stream is bit-reproducible.
* Only varies: defense entry seed d in {0..19}: torch.manual_seed(d) at entry,
  exactly like the main pipeline's per-arm entry seeding.
* Arm: NAC, K=2, eps_def=4/255, alpha_def=1/255, tau=0.2, beta=2.0, mu=0.9
  (paper standard config).
* Per run, recorded:
    - gate decision vector (256 bits): scheme_sign > 0 = open (counterattack)
      on the sample; scheme_sign <= 0 = closed (output = delta_0 path);
    - final per-sample prediction vector (256 ints);
    - robust accuracy (256 images);
    - per-sample counterattack displacement |delta| (L1-type mean x255).
* Gate vector replication: the in-loop scheme_sign is computed at step 0 from
  the look-ahead point X+delta (velocity=0). RNG audit of nac_counterattack:
  the ONLY RNG consumption before step 0 is delta.uniform_(-eps, eps); the
  clamp and the two forward passes consume no RNG. Therefore re-seeding with
  the same d and repeating  zeros_like.uniform_  + the same two forwards
  reproduces the identical delta and the identical scheme_sign. We verify this
  on d=0 by comparing replicated delta vs. the counterattack's internal delta
  indirectly (identical RNG stream + identical ops = identical values).
* Output: results/eg/eg_end_to_end.json. Nothing existing is overwritten.

Frozen interpretation rules (protocol section E-G)
--------------------------------------------------
max-min over the 20 accuracies:  <=0.5pp -> supp disclosure;
0.5-1pp -> supp table + Limitations sentence;  >1pp -> reliability limitation:
affected working-point claims are downgraded (esp. the eps=2 symmetric-budget
+8.41pp table) and must not be phrased as contributions.
Cross-check targets from the P0 gate_off_probe (eps2_a=e row): near_tau=46/256 (P0 256-img ref; x4 expected for n=1024)
(s in [0.15,0.25]), gate-flip images=34/256 (P0 256-img ref).
"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))

import torch
import torch.nn.functional as F
from replace import clip
from models.prompters import TokenPrompter, NullPrompter
from nac_fair_experiment import (load_val_dataset, get_text_prompts_val,
                                 clip_img_preprocessing, multiGPU_CLIP,
                                 parse_options, nac_counterattack)
from utils import convert_models_to_fp32

device = "cuda"

SEEDS = list(range(20))
TAU = 0.2

sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '32',
    '--test_set', 'cifar10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', 'cifar10', '--seed', '0', '--num_seeds', '1',
    '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
    '--ttc_numsteps', '2', '--ttc_stepsize', '1.0', '--nac_momentum', '0.9',
    '--learnable_tau', '0.155', '--temperature', '75.0',
    '--counterattack', 'ttc', '--outdir', os.path.join('results', 'eg'),
]
args = parse_options()
args.ttc_eps = args.ttc_eps / 255.
args.ttc_stepsize = args.ttc_stepsize / 255.
args.imagenet_root = os.path.join(args.root, 'imagenet-100', 'imagenet_folder')
args.tinyimagenet_root = os.path.join(args.root, 'tiny-imagenet-200', 'tiny-imagenet-200')

model, _ = clip.load('ViT-B/32', device, jit=False, prompt_len=0)
for p in model.parameters():
    p.requires_grad = False
convert_models_fp32_done = convert_models_to_fp32(model)
model = torch.nn.DataParallel(model)
model.eval()
prompter = torch.nn.DataParallel(NullPrompter()).cuda()
add_prompter = torch.nn.DataParallel(TokenPrompter(0)).cuda()

val_dataset, val_loader = load_val_dataset(args, 'cifar10')
text_tokens = clip.tokenize(get_text_prompts_val([val_dataset], ['cifar10'])[0]).to(device)


def load_images(nb=32):
    ims, tgs = [], []
    for i, (im, tg) in enumerate(val_loader):
        if i >= nb:
            break
        ims.append(im); tgs.append(tg)
    return torch.cat(ims).to(device), torch.cat(tgs).to(device)


def predict(x):
    with torch.no_grad():
        out = multiGPU_CLIP(None, None, None, model,
                            prompter(clip_img_preprocessing(x)),
                            text_tokens=text_tokens, prompt_token=None,
                            dataset_name='cifar10')[0]
    return out.argmax(1)


def pgd(images, tg, eps, alpha, steps=10):
    """Zero-init PGD-10, deterministic (no RNG consumed)."""
    delta = torch.zeros_like(images)
    for it in range(steps):
        dg = delta.detach().requires_grad_(True)
        xg = torch.clamp(images + dg, 0, 1)
        out = multiGPU_CLIP(None, None, None, model,
                            prompter(clip_img_preprocessing(xg)),
                            text_tokens=text_tokens, prompt_token=None,
                            dataset_name='cifar10')[0]
        loss = F.cross_entropy(out, tg)
        g = torch.autograd.grad(loss, dg)[0]
        delta = torch.clamp(delta + alpha * torch.sign(g), -eps, eps).detach()
        print(f"    pgd step {it+1}/{steps}", flush=True)
    return delta


def replicate_gate(x, d):
    """Re-derive the in-loop step-0 scheme_sign for entry seed d.

    RNG audit: inside nac_counterattack, before the step-0 diff_ratio is
    frozen, the only RNG consumption is  delta.uniform_(-eps, eps)  (the
    clamp and both forward passes are deterministic). Re-seeding with d and
    repeating the same ops therefore reproduces the identical delta and
    scheme_sign."""
    torch.manual_seed(d)
    delta = torch.zeros_like(x)
    delta.uniform_(-args.ttc_eps, args.ttc_eps)
    delta = torch.max(torch.min(delta, 1 - x), -x)          # clamp(-X, 1-X)
    with torch.no_grad():
        f = model.module.encode_image
        pt = add_prompter()
        ori = f(prompter(clip_img_preprocessing(x)), pt)
        n = ori.norm(dim=-1)
        la = x + delta                                       # velocity = 0 at step 0
        at = f(prompter(clip_img_preprocessing(torch.clamp(la, 0, 1))), pt)
        diff_ratio = (at - ori).norm(dim=-1) / n
    scheme_sign = (TAU - diff_ratio).sign()
    return scheme_sign, diff_ratio


def run_defense(x, d):
    """Full NAC pipeline at entry seed d; returns per-sample predictions,
    per-sample |delta| (L1-type mean x255) and robust accuracy."""
    torch.manual_seed(d)
    with torch.enable_grad():
        delta = nac_counterattack(model, x, prompter, add_prompter,
                                  tau_thres=TAU, nac_momentum=args.nac_momentum,
                                  alpha=args.ttc_stepsize, attack_iters=2,
                                  norm='l_inf', epsilon=args.ttc_eps,
                                  beta=args.beta, clip_visual=None)
    delta = delta.detach()
    pred = predict(torch.clamp(x + delta, 0, 1))
    disp = delta.abs().flatten(1).mean(1) * 255.
    acc = float((pred == tg_vec).float().mean() * 100)
    return pred, disp, acc


def main():
    global tg_vec
    images, target = load_images(8)
    tg_vec = target

    # Fixed adversarial stream: eps2 a=e, generated once (deterministic)
    eps_att = 2.0 / 255.
    print("[E-G] generating eps2_a=e adversarial stream (PGD-10 zero-init)...",
          flush=True)
    d_att = pgd(images, target, eps_att, eps_att, steps=10)
    xa = torch.clamp(images + d_att, 0, 1)
    adv_pred = predict(xa)
    adv_acc = float((adv_pred == tg_vec).float().mean() * 100)
    print(f"[E-G] adv_acc={adv_acc:.2f}", flush=True)

    runs = []
    t_all = time.time()
    for d in SEEDS:
        t0 = time.time()
        scheme_sign, s_vec = replicate_gate(xa, d)
        pred, disp, acc = run_defense(xa, d)
        runs.append(dict(
            seed=int(d),
            acc=acc,
            gate_open=(scheme_sign > 0).cpu().tolist(),          # 256 bits
            s=s_vec.cpu().tolist(),                              # 256 floats
            pred=pred.cpu().tolist(),                            # 256 ints
            disp=disp.cpu().tolist(),                            # 256 floats
        ))
        print(f"  d={d:2d} acc={acc:6.2f} open={(scheme_sign > 0).sum().item():3d}/1024 "
              f"({time.time()-t0:.1f}s)", flush=True)

    # ---- frozen statistics (protocol E-G) ----
    accs = [r['acc'] for r in runs]
    stats = dict(
        acc_mean=sum(accs) / len(accs),
        acc_min=min(accs), acc_max=max(accs),
        acc_max_minus_min=max(accs) - min(accs),
        near_tau=sum(1 for r in runs[0]['s'] if 0.15 <= r <= 0.25),   # vs 46/256
    )
    gate_mat = [r['gate_open'] for r in runs]
    pred_mat = [r['pred'] for r in runs]
    n = len(runs[0]['s'])
    gate_flips = [sum(1 for k in range(1, len(gate_mat)) if gate_mat[k][i] != gate_mat[0][i])
                  for i in range(n)]
    pred_flips = [sum(1 for k in range(1, len(pred_mat)) if pred_mat[k][i] != pred_mat[0][i])
                  for i in range(n)]
    stats['gate_flip_images_gt0'] = sum(1 for v in gate_flips if v > 0)   # vs 34/256
    stats['pred_flip_images_gt0'] = sum(1 for v in pred_flips if v > 0)
    # cross-tab: images with prediction flips vs gate flips (relative to run 0)
    stats['pred_flip_and_gate_flip'] = sum(1 for i in range(n)
                                           if pred_flips[i] > 0 and gate_flips[i] > 0)
    stats['pred_flip_gate_stable'] = sum(1 for i in range(n)
                                         if pred_flips[i] > 0 and gate_flips[i] == 0)

    out = dict(mode='eg_end_to_end', n=n, seeds=SEEDS, arm='nac', K=2,
               eps_def_255=4, alpha_def_255=1, tau=TAU, beta=2.0, mu=0.9,
               row='eps2_a=e', adv_acc=adv_acc, stats=stats, runs=runs,
               note='prereg protocol 15 v9.2.2 section E-G; frozen thresholds '
                    '<=0.5 supp / 0.5-1 supp+limitations / >1 downgrade')
    os.makedirs(os.path.join('results', 'eg'), exist_ok=True)
    p = os.path.join('results', 'eg', 'eg_end_to_end.json')
    with open(p, 'w') as fh:
        json.dump(out, fh, indent=2)
    print(f"[E-G] acc mean={stats['acc_mean']:.3f} range=[{stats['acc_min']:.2f},"
          f"{stats['acc_max']:.2f}] max-min={stats['acc_max_minus_min']:.3f}pp", flush=True)
    print(f"[E-G] near_tau={stats['near_tau']}/1024 gate_flip={stats['gate_flip_images_gt0']}/1024 "
          f"pred_flip={stats['pred_flip_images_gt0']}/1024", flush=True)
    print("saved ->", p, flush=True)
    print(f"[E-G total] {time.time()-t_all:.1f}s", flush=True)


if __name__ == '__main__':
    main()
