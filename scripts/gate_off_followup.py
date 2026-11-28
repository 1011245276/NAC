# -*- coding: utf-8 -*-
"""Follow-up probe pack (preregistered 2026-11-28 BEFORE any run; commit first).

Tasks (run via --task g|d|f, one process per task):

G. Gate-statistic draw sensitivity (CIFAR-10, n=256, rows: eps4 a=e, eps4 a=e/2,
   eps2 a=e). Motivation: in grid_e4 rows the 2-draw external diagnostic says
   the gate is fully closed, yet NAC's output displacement suggests in-loop
   opening. Code inspection shows BOTH ttc_counterattack and nac_counterattack
   freeze diff_ratio once at step 0 at the seed-1234 delta, while the external
   diagnostic draws seeds 9100/9101. Hypothesis: the discrepancy is delta_0
   draw variance around tau=0.2, not an implementation bug.
   Protocol: for each row and each of 10 delta_0 seeds (0..9), draw delta_0,
   compute s per sample, record frac_gt_tau. Also record per-sample
   mean/std of s across draws and the near-tau band mass (s in [0.15, 0.25]).
   Output: results/_diag_grid/gate_draw_sensitivity.json.
   Interpretation rule (frozen): if frac_gt_tau varies materially across draws,
   the grid's eps=4 gate-closed rows must be reported as draw-dependent and the
   near-tau band becomes part of the failure analysis; no claim upgrades.

D. Cross-dataset attack-row gate check (STL-10, n=256, K=2, seed 0; rows:
   eps4 a=e, eps4 a=e/2, eps2 a=e). Extends the C1 finding (attack traffic:
   gate is compute-only, gated-vs-ungated <=0.4pp on 3/4 rows) to a second
   dataset. Six arms per row (ttc/ttc_ng/nac/nac_ng/doc/doc_ng).
   Output: results/_diag_grid/gate_off_attack_stl.json.

F. K=4 gate check (CIFAR-10, n=256, seed 0; rows: clean, eps4 a=e, eps4 a=e/4).
   Extends the gate-off probe from K=2 to K=4 so the Probe/Exit narrative is
   not K=2-only (Exit's latency saving is largest at K=4). Six arms per row.
   Output: results/_diag_grid/gate_off_k4.json.

No results overwrite earlier files; all outputs are new JSONs. Descriptive
probes only - no claim upgrades beyond the frozen interpretation rules.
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
                                 parse_options, ttc_counterattack,
                                 nac_counterattack, doc_counterattack)
from utils import convert_models_to_fp32

device = "cuda"
TAU = 0.2
NG = 1e9
ARMS = ('ttc', 'ttc_ng', 'nac', 'nac_ng', 'doc', 'doc_ng')

ap = argparse.ArgumentParser()
ap.add_argument('--task', required=True, choices=['g', 'd', 'f'])
my, _ = ap.parse_known_args()

DS = 'cifar10' if my.task in ('g', 'f') else 'STL10'

sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '32',
    '--test_set', DS.lower(), '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', DS, '--seed', '0', '--num_seeds', '1',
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

val_dataset, val_loader = load_val_dataset(args, DS)
ims, tgs = [], []
for i, (im, tg) in enumerate(val_loader):
    if i >= 8:
        break
    ims.append(im); tgs.append(tg)
images = torch.cat(ims).to(device)
targets = torch.cat(tgs).to(device)
texts = get_text_prompts_val([val_dataset], [DS])[0]
tt = clip.tokenize(texts).to(device)
print(f"task={my.task} ds={DS} images={tuple(images.shape)}", flush=True)


def acc_of(x):
    with torch.no_grad():
        out = multiGPU_CLIP(None, None, None, model, prompter(clip_img_preprocessing(x)),
                            text_tokens=tt, prompt_token=None, dataset_name=DS)[0]
    return float((out.argmax(1) == targets).float().mean() * 100)


def pgd(x, tg, eps, alpha, steps=10):
    delta = torch.zeros_like(x)
    for it in range(steps):
        dg = delta.detach().requires_grad_(True)
        xg = torch.clamp(x + dg, 0, 1)
        out = multiGPU_CLIP(None, None, None, model, prompter(clip_img_preprocessing(xg)),
                            text_tokens=tt, prompt_token=None, dataset_name=DS)[0]
        loss = F.cross_entropy(out, tg)
        g = torch.autograd.grad(loss, dg)[0]
        delta = torch.clamp(delta + alpha * torch.sign(g), -eps, eps).detach()
    return delta


def s_of(x, seed):
    """Feature-drift ratio s per sample for one delta_0 draw (seeded)."""
    with torch.no_grad():
        f = model.module.encode_image
        pt = add_prompter()
        ori = f(prompter(clip_img_preprocessing(x)), pt)
        on = ori.norm(dim=-1)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        d0 = torch.zeros_like(x).uniform_(-args.ttc_eps, args.ttc_eps)
        d0 = torch.clamp(x + d0, 0, 1) - x
        at = f(prompter(clip_img_preprocessing(torch.clamp(x + d0, 0, 1))), pt)
        return (at - ori).norm(dim=-1) / on


def defend(x, method, K=2, seed=1234):
    eps = args.ttc_eps
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = dict(alpha=args.ttc_stepsize, attack_iters=K, norm='l_inf',
              epsilon=eps, beta=args.beta, clip_visual=None)
    with torch.enable_grad():
        if method == 'ttc':
            d = ttc_counterattack(model, x, prompter, add_prompter, tau_thres=TAU, **kw)
        elif method == 'ttc_ng':
            d = ttc_counterattack(model, x, prompter, add_prompter, tau_thres=NG, **kw)
        elif method == 'nac':
            d = nac_counterattack(model, x, prompter, add_prompter, tau_thres=TAU,
                                  nac_momentum=args.nac_momentum, **kw)
        elif method == 'nac_ng':
            d = nac_counterattack(model, x, prompter, add_prompter, tau_thres=NG,
                                  nac_momentum=args.nac_momentum, **kw)
        elif method == 'doc':
            d = doc_counterattack(args, model, x, prompter, add_prompter, **kw)
        else:  # doc_ng
            saved_tau = args.learnable_tau
            args.learnable_tau = NG
            d = doc_counterattack(args, model, x, prompter, add_prompter, **kw)
            args.learnable_tau = saved_tau
    d = d.detach()
    return acc_of(torch.clamp(x + d, 0, 1)), float(d.abs().mean() * 255)


ROWS = {
    'g': [('eps4_ae', 4.0, 4.0), ('eps4_ahalf', 4.0, 2.0), ('eps2_ae', 2.0, 2.0)],
    'd': [('eps4_ae', 4.0, 4.0), ('eps4_ahalf', 4.0, 2.0), ('eps2_ae', 2.0, 2.0)],
    'f': [('clean', None, None), ('eps4_ae', 4.0, 4.0), ('eps4_aq', 4.0, 1.0)],
}

out = dict(task=my.task, ds=DS, n=int(images.shape[0]), tau=TAU, K=4 if my.task == 'f' else 2,
           rows={})
K = 4 if my.task == 'f' else 2

for tag, eps4, a4 in ROWS[my.task]:
    row = {}
    t0 = time.time()
    if eps4 is None:
        x_in = images
        row['clean_acc'] = acc_of(x_in)
        print(f"[{tag}] clean_acc={row['clean_acc']:.2f}", flush=True)
    else:
        eps = eps4 / 255.
        al = a4 / 255.
        x_adv = pgd(images, targets, eps, al)
        row['adv_acc'] = acc_of(torch.clamp(images + x_adv, 0, 1))
        x_in = torch.clamp(images + x_adv, 0, 1)
        print(f"[{tag}] adv_acc={row['adv_acc']:.2f} ({time.time()-t0:.0f}s)", flush=True)

    if my.task == 'g':
        # s computed on the ADVERSARIAL input (pipeline convention: X = x_in),
        # delta_0 ~ U(+-eps_def) with 10 seeds; pipeline's own draw is seed 1234.
        sm = torch.stack([s_of(x_in, sd) for sd in range(10)])
        fr = [float((sm[i] > TAU).float().mean()) for i in range(10)]
        row['frac_gt_tau_per_draw'] = fr
        row['s_mean_of_means'] = float(sm.mean())
        row['s_p90'] = float(torch.quantile(sm.mean(0), 0.9))
        row['s_near_tau_mass'] = float(((sm.mean(0) >= 0.15) & (sm.mean(0) <= 0.25)).float().mean())
        row['flip_rate'] = float(((sm > TAU).float().std(0) > 0).float().mean())
        print(f"[{tag}] frac_gt_tau per draw={['%.3f' % v for v in fr]}", flush=True)
        print(f"[{tag}] s_mean={row['s_mean_of_means']:.3f} p90={row['s_p90']:.3f} "
              f"near_tau={row['s_near_tau_mass']:.3f} flip_rate={row['flip_rate']:.3f}", flush=True)
    else:
        for m in ARMS:
            t1 = time.time()
            a, dm = defend(x_in, m, K=K)
            row[f'def_{m}'] = a
            row[f'ddef_{m}'] = dm
            print(f"  [{tag}] arm={m:<7} acc={a:6.2f} |d|={dm:.3f} ({time.time()-t1:.0f}s)", flush=True)
    out['rows'][tag] = row
    print(f"[{tag}] done ({time.time()-t0:.0f}s)", flush=True)

fn = {'g': 'gate_draw_sensitivity.json', 'd': 'gate_off_attack_stl.json', 'f': 'gate_off_k4.json'}[my.task]
path = os.path.join('results', '_diag_grid', fn)
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, 'w') as fh:
    json.dump(out, fh, indent=2)
print(f"saved {path}", flush=True)
