# -*- coding: utf-8 -*-
"""E-G: gate-probe randomness, end-to-end (prereg protocol 15 v9.2.2;
commit BEFORE any run). REV 2 -- fixes the n-scale bug of rev 1.

Rev 1 post-mortem (kept as results/eg/eg_end_to_end_n256_INVALID.json)
---------------------------------------------------------------------
Rev 1 called load_images(8) at loader bs32 = 256 images while its labels
claimed n=1024 (hardcoded denominators). Protocol requires n=1024 x 20.
Rev 2 processes 32 batches x 32 images = 1024 images.

Semantics change (rev 2, committed BEFORE the rerun): rev 1 issued ONE
manual_seed(d) + ONE nac_counterattack call over the whole image tensor.
The main pipeline seeds per BATCH (manual_seed(seed) before each batch's
counterattack call), so rev 2 follows the per-batch entry seeding -- this
is the operationalization the design note "exactly like the main pipeline's
per-arm entry seeding" refers to. The adversarial stream is unchanged:
PGD-10 zero-init eps_att=2/255 alpha_att=2/255 is deterministic and
generated per batch once, reused across all 20 runs.

Purpose
-------
Quantify the end-to-end effect of the defense entry seed d (which controls
the delta_0 draw -> both the probe statistic and the in-loop step-0
diff_ratio) on gate decisions and final predictions.

Design (frozen)
---------------
* Fixed input: 1024 adversarial CIFAR-10 images (protocol n=1024),
  row eps2_a=e (eps_att=2/255, alpha_att=2/255, PGD-10 zero-init, 10 steps)
  -- generated ONCE per batch (deterministic, no RNG), reused for all runs.
* Only varies: defense entry seed d in {0..19}, applied per batch.
* Arm: NAC, K=2, eps_def=4/255, alpha_def=1/255, tau=0.2, beta=2.0, mu=0.9.
* Per run, recorded (1024-long vectors):
    - gate decision vector: scheme_sign > 0 = open (counterattack);
      scheme_sign <= 0 = closed (output = delta_0 path);
    - final per-sample prediction vector;
    - robust accuracy;
    - per-sample counterattack displacement |delta| (L1-type mean x255).
* Gate replication: RNG audit of nac_counterattack -- the ONLY RNG
  consumption before step 0 is delta.uniform_(-eps, eps); clamp and both
  forwards are deterministic. Re-seeding per batch and repeating the same
  ops reproduces the identical scheme_sign.
* Output: results/eg/eg_end_to_end.json (overwrites the rev-1 name; the
  invalid rev-1 JSON is preserved under _n256_INVALID).

Frozen interpretation rules (protocol E-G)
------------------------------------------
acc max-min over 20 runs: <=0.5pp -> supp; 0.5-1pp -> supp + Limitations;
>1pp -> reliability limitation: affected working-point claims downgraded.
Cross-check targets from P0 gate_off_probe (eps2_a=e, n=256 ref): near_tau
=46/256, gate-flip images=34/256 (report-only references, not thresholds).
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
NB = 32          # 32 batches x 32 = 1024 images (protocol n=1024)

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
convert_models_to_fp32(model)
model = torch.nn.DataParallel(model)
model.eval()
prompter = torch.nn.DataParallel(NullPrompter()).cuda()
add_prompter = torch.nn.DataParallel(TokenPrompter(0)).cuda()

val_dataset, val_loader = load_val_dataset(args, 'cifar10')
text_tokens = clip.tokenize(get_text_prompts_val([val_dataset], ['cifar10'])[0]).to(device)


def load_batches(nb):
    """Clean test batches, CPU-resident (VRAM safety: full-stream tensors of
    1024 images would need ~5GB). Loader order fixed, shuffle=False."""
    ims, tgs = [], []
    for i, (im, tg) in enumerate(val_loader):
        if i >= nb:
            break
        ims.append(im); tgs.append(tg)
    return ims, tgs


def predict(x):
    with torch.no_grad():
        out = multiGPU_CLIP(None, None, None, model,
                            prompter(clip_img_preprocessing(x)),
                            text_tokens=text_tokens, prompt_token=None,
                            dataset_name='cifar10')[0]
    return out.argmax(1)


def pgd(x, tg, eps, alpha, steps=10):
    """Zero-init PGD-10, deterministic (no RNG consumed)."""
    delta = torch.zeros_like(x)
    for it in range(steps):
        dg = delta.detach().requires_grad_(True)
        xg = torch.clamp(x + dg, 0, 1)
        out = multiGPU_CLIP(None, None, None, model,
                            prompter(clip_img_preprocessing(xg)),
                            text_tokens=text_tokens, prompt_token=None,
                            dataset_name='cifar10')[0]
        loss = F.cross_entropy(out, tg)
        g = torch.autograd.grad(loss, dg)[0]
        delta = torch.clamp(delta + alpha * torch.sign(g), -eps, eps).detach()
    return delta


def replicate_gate(x, d):
    """Re-derive the in-loop step-0 scheme_sign for entry seed d (E-G RNG
    audit: uniform draw -> clamp -> two forwards, no other RNG)."""
    torch.manual_seed(d)
    delta = torch.zeros_like(x)
    delta.uniform_(-args.ttc_eps, args.ttc_eps)
    delta = torch.max(torch.min(delta, 1 - x), -x)
    with torch.no_grad():
        f = model.module.encode_image
        pt = add_prompter()
        ori = f(prompter(clip_img_preprocessing(x)), pt)
        n = ori.norm(dim=-1)
        la = x + delta                                   # velocity = 0
        at = f(prompter(clip_img_preprocessing(torch.clamp(la, 0, 1))), pt)
        diff_ratio = (at - ori).norm(dim=-1) / n
    return (TAU - diff_ratio).sign()


def defend_batch(x, d):
    """NAC counterattack for one batch at entry seed d (main-pipeline
    per-batch seeding)."""
    torch.manual_seed(d)
    with torch.enable_grad():
        delta = nac_counterattack(model, x, prompter, add_prompter,
                                  tau_thres=TAU, nac_momentum=args.nac_momentum,
                                  alpha=args.ttc_stepsize, attack_iters=2,
                                  norm='l_inf', epsilon=args.ttc_eps,
                                  beta=args.beta, clip_visual=None)
    return delta.detach()


def run_defense_stream(batches, d):
    """Full pass over the 1024-image stream at entry seed d; returns the
    concatenated gate / prediction / displacement vectors and accuracy."""
    gate_vec, pred_vec, disp_vec = [], [], []
    n_corr = 0
    for x, tg in batches:
        x = x.to(device); tg = tg.to(device)
        scheme_sign = replicate_gate(x, d)
        delta = defend_batch(x, d)
        pred = predict(torch.clamp(x + delta, 0, 1))
        gate_vec.extend((scheme_sign > 0).cpu().tolist())
        pred_vec.extend(pred.cpu().tolist())
        disp_vec.extend((delta.abs().flatten(1).mean(1) * 255.).cpu().tolist())
        n_corr += int((pred == tg).sum())
    return gate_vec, pred_vec, disp_vec, 100.0 * n_corr / len(gate_vec)


def main():
    ims, tgs = load_batches(NB)
    batches = list(zip(ims, tgs))
    n_total = sum(b.shape[0] for b, _ in batches)

    # Fixed adversarial stream: eps2 a=e, generated once per batch (deterministic)
    print(f"[E-G] generating eps2_a=e adversarial stream, n={n_total}...",
          flush=True)
    eps_att = 2.0 / 255.
    adv_batches = []
    adv_acc_n = adv_acc_c = 0
    for x, tg in batches:
        x = x.to(device); tg = tg.to(device)
        d_att = pgd(x, tg, eps_att, eps_att, steps=10)
        xa = torch.clamp(x + d_att, 0, 1)
        adv_pred = predict(xa)
        adv_acc_n += x.size(0); adv_acc_c += int((adv_pred == tg).sum())
        adv_batches.append((xa.cpu(), tg.cpu()))
    adv_acc = 100.0 * adv_acc_c / adv_acc_n
    print(f"[E-G] adv_acc={adv_acc:.2f}", flush=True)

    runs = []
    t_all = time.time()
    for d in SEEDS:
        t0 = time.time()
        gate_vec, pred_vec, disp_vec, acc = run_defense_stream(adv_batches, d)
        runs.append(dict(seed=int(d), acc=acc, gate_open=gate_vec,
                         pred=pred_vec, disp=disp_vec))
        print(f"  d={d:2d} acc={acc:6.2f} open={sum(gate_vec)}/{n_total} "
              f"({time.time()-t0:.1f}s)", flush=True)

    # ---- frozen statistics (protocol E-G) ----
    accs = [r['acc'] for r in runs]
    stats = dict(
        acc_mean=sum(accs) / len(accs),
        acc_min=min(accs), acc_max=max(accs),
        acc_max_minus_min=max(accs) - min(accs),
    )
    # near_tau (report-only reference vs 46/256): s-distribution at entry
    # seed 0, one extra gate-replicate pass over the stream.
    s_list = []
    for x, tg in adv_batches:
        x = x.to(device)
        torch.manual_seed(0)
        d0 = torch.zeros_like(x)
        d0.uniform_(-args.ttc_eps, args.ttc_eps)
        d0 = torch.max(torch.min(d0, 1 - x), -x)
        with torch.no_grad():
            f = model.module.encode_image
            pt = add_prompter()
            ori = f(prompter(clip_img_preprocessing(x)), pt)
            at = f(prompter(clip_img_preprocessing(torch.clamp(x + d0, 0, 1))), pt)
            s = (at - ori).norm(dim=-1) / ori.norm(dim=-1)
        s_list.extend(s.cpu().tolist())
    stats['near_tau'] = sum(1 for s in s_list if 0.15 <= s <= 0.25)

    gate_mat = [r['gate_open'] for r in runs]
    pred_mat = [r['pred'] for r in runs]
    n = len(runs[0]['gate_open'])
    gate_flips = [sum(1 for k in range(1, len(gate_mat)) if gate_mat[k][i] != gate_mat[0][i])
                  for i in range(n)]
    pred_flips = [sum(1 for k in range(1, len(pred_mat)) if pred_mat[k][i] != pred_mat[0][i])
                  for i in range(n)]
    stats['gate_flip_images_gt0'] = sum(1 for v in gate_flips if v > 0)
    stats['pred_flip_images_gt0'] = sum(1 for v in pred_flips if v > 0)
    stats['pred_flip_and_gate_flip'] = sum(1 for i in range(n)
                                           if pred_flips[i] > 0 and gate_flips[i] > 0)
    stats['pred_flip_gate_stable'] = sum(1 for i in range(n)
                                         if pred_flips[i] > 0 and gate_flips[i] == 0)

    out = dict(mode='eg_end_to_end', rev=2, n=n, seeds=SEEDS, arm='nac', K=2,
               eps_def_255=4, alpha_def_255=1, tau=TAU, beta=2.0, mu=0.9,
               row='eps2_a=e', adv_acc=adv_acc, stats=stats, runs=runs,
               seeding='per-batch manual_seed(d), main-pipeline faithful',
               note='rev2: fixes rev1 n-scale bug (256 vs 1024); prereg '
                    'protocol 15 v9.2.2 section E-G; frozen thresholds '
                    '<=0.5 supp / 0.5-1 supp+limitations / >1 downgrade')
    os.makedirs(os.path.join('results', 'eg'), exist_ok=True)
    p = os.path.join('results', 'eg', 'eg_end_to_end.json')
    with open(p, 'w') as fh:
        json.dump(out, fh, indent=2)
    print(f"[E-G] acc mean={stats['acc_mean']:.3f} range=[{stats['acc_min']:.2f},"
          f"{stats['acc_max']:.2f}] max-min={stats['acc_max_minus_min']:.3f}pp", flush=True)
    print(f"[E-G] near_tau={stats['near_tau']}/{n} "
          f"gate_flip={stats['gate_flip_images_gt0']}/{n} "
          f"pred_flip={stats['pred_flip_images_gt0']}/{n}", flush=True)
    print("saved ->", p, flush=True)
    print(f"[E-G total] {time.time()-t_all:.1f}s", flush=True)


if __name__ == '__main__':
    main()
