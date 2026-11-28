# -*- coding: utf-8 -*-
"""Gate-off probe (preregistered 2026-11-26, BEFORE any run).

Purpose
-------
Framework justification probe for the Probe/Correct/Exit framing. The three
stages must each earn their place. Probe's tau-gate is inherited from TTC, so
its value must be MEASURED, not assumed: what happens if the gate is removed
entirely (counterattack always runs)?

Design (frozen before any run)
------------------------------
* Rows (5): clean images (no attack) + 4 gate-closed-dominant adversarial rows
  from the doc_grid convention: eps=4 a=e/4 (paper standard config),
  eps=4 a=e, eps=4 a=e/2, eps=2 a=e. All with PGD-10 zero-init, n=256
  CIFAR-10 images (8 batches x 32, identical loader order, seed 0).
* Six arms re-run in THIS script, one shared batch stream, K=2, eps_def=4/255,
  alpha_def=1/255, beta=2.0, mu=0.9:
    ttc / nac / doc            (tau_thres=0.2 / soft gate tau_s=0.155, T=75)
    ttc_ng / nac_ng / doc_ng   (gate OFF: tau_thres=1e9 -> scheme_sign=+1 for
                                every sample; doc_ng sets learnable_tau=1e9 so
                                sigmoid((tau_s - s)*T) = 1 for every sample)
  Gate-off removes ONLY the gating decision; the optimizer, budget, and
  weighting machinery are untouched (single-variable control).
* Per row: adv_acc, s_mean/frac_gt_tau/s_max (2-draw diagnostic), doc_sw stats,
  defended accuracy and mean |delta|x255 for all six arms.
* Output: results/_diag_grid/gate_off_probe.json. Nothing existing is
  overwritten.

Success criteria (registered in advance)
----------------------------------------
C1 (compute-only gate) : |def_X_ng - def_X| <= 1.5pp on >=3 of the 4 adversarial
   rows for both ttc and nac -> the closed gate wastes compute without accuracy
   effect; strengthens the Exit stage's reason to exist.
C2 (protective gate)   : def_X_ng worse by >1.5pp on the majority of adversarial
   rows -> the gate protects accuracy; strengthens the Probe stage.
C3 (harmful gate)      : def_X_ng better by >1.5pp on the majority of rows ->
   the gate costs accuracy under strong attacks; must be disclosed as a gate
   cost regardless of framing.
Clean row is descriptive only (how much accuracy the gate's delta_0 noise costs
on benign traffic vs. an ungated counterattack).
Any of C1-C3 is a publishable outcome; no claim upgrades from this probe.

Runtime estimate: ~15-20 min (5 rows x [PGD-10 + 6 arms x K=2]).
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
                                 nac_counterattack, doc_counterattack,
                                 compute_scheme_weight)
from utils import convert_models_to_fp32

device = "cuda"

ap = argparse.ArgumentParser()
ap.add_argument('--nb', type=int, default=8)
ap.add_argument('--steps', type=int, default=10)
ap.add_argument('--tag', default='main')
my, _ = ap.parse_known_args()

sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '32',
    '--test_set', 'cifar10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', 'cifar10', '--seed', '0', '--num_seeds', '1',
    '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
    '--ttc_numsteps', '2', '--ttc_stepsize', '1.0', '--nac_momentum', '0.9',
    '--learnable_tau', '0.155', '--temperature', '75.0',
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

val_dataset, val_loader = load_val_dataset(args, 'cifar10')
TAU = args.tau_thres
NG = 1e9  # gate-off sentinel: tau so large that scheme_sign = +1 for all

ARMS = ('ttc', 'nac', 'doc', 'ttc_ng', 'nac_ng', 'doc_ng')


def load_images(nb):
    ims, tgs = [], []
    for i, (im, tg) in enumerate(val_loader):
        if i >= nb:
            break
        ims.append(im); tgs.append(tg)
    return torch.cat(ims).to(device), torch.cat(tgs).to(device)


def make_text():
    texts = get_text_prompts_val([val_dataset], ['cifar10'])[0]
    return clip.tokenize(texts).to(device)


def acc_of(x, tt, tg):
    with torch.no_grad():
        out = multiGPU_CLIP(None, None, None, model, prompter(clip_img_preprocessing(x)),
                            text_tokens=tt, prompt_token=None, dataset_name='cifar10')[0]
    return float((out.argmax(1) == tg).float().mean() * 100)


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
    return float(s.mean()), float((s > TAU).float().mean()), float(s.max())

def doc_gate(x, seed_base=7700):
    with torch.no_grad():
        f = model.module.encode_image
        pt = add_prompter()
        ori = f(prompter(clip_img_preprocessing(x)), pt)
        on = ori.norm(dim=-1)
        torch.manual_seed(seed_base)
        d0 = torch.zeros_like(x).uniform_(-args.ttc_eps, args.ttc_eps)
        d0 = torch.clamp(x + d0, 0, 1) - x
        at = f(prompter(clip_img_preprocessing(torch.clamp(x + d0, 0, 1))), pt)
        diff_ratio = (at - ori).norm(dim=-1) / on
    sw = compute_scheme_weight(diff_ratio, learnable_tau=args.learnable_tau,
                               temperature=args.temperature).clamp(0., 1.)
    return float(sw.mean()), float((sw > 0.5).float().mean())


def defend(x, tt, tg, method, seed=1234):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = dict(alpha=args.ttc_stepsize, attack_iters=2, norm='l_inf',
              epsilon=args.ttc_eps, beta=args.beta, clip_visual=None)
    saved_tau = args.learnable_tau
    with torch.enable_grad():
        if method == 'ttc':
            d = ttc_counterattack(model, x, prompter, add_prompter,
                                  tau_thres=TAU, **kw)
        elif method == 'ttc_ng':
            d = ttc_counterattack(model, x, prompter, add_prompter,
                                  tau_thres=NG, **kw)
        elif method == 'nac':
            d = nac_counterattack(model, x, prompter, add_prompter,
                                  tau_thres=TAU, nac_momentum=args.nac_momentum, **kw)
        elif method == 'nac_ng':
            d = nac_counterattack(model, x, prompter, add_prompter,
                                  tau_thres=NG, nac_momentum=args.nac_momentum, **kw)
        elif method == 'doc':
            d = doc_counterattack(args, model, x, prompter, add_prompter, **kw)
        else:  # doc_ng
            args.learnable_tau = NG
            d = doc_counterattack(args, model, x, prompter, add_prompter, **kw)
            args.learnable_tau = saved_tau
    d = d.detach()
    return acc_of(torch.clamp(x + d, 0, 1), tt, tg), float(d.abs().mean() * 255)


def pgd(images, tg, tt, eps, alpha, steps):
    delta = torch.zeros_like(images)
    for it in range(steps):
        dg = delta.detach().requires_grad_(True)
        xg = torch.clamp(images + dg, 0, 1)
        out = multiGPU_CLIP(None, None, None, model, prompter(clip_img_preprocessing(xg)),
                            text_tokens=tt, prompt_token=None, dataset_name='cifar10')[0]
        loss = F.cross_entropy(out, tg)
        g = torch.autograd.grad(loss, dg)[0]
        delta = torch.clamp(delta + alpha * torch.sign(g), -eps, eps).detach()
        print(f"    pgd step {it+1}/{steps}", flush=True)
    return delta


def report(tag, x_in, x_base, tt, tg, row):
    print(f"[row {tag}] start, adv_acc...", flush=True)
    row['adv_acc'] = acc_of(x_in, tt, tg) if x_base is not None else row.get('adv_acc')
    print(f"[row {tag}] adv_acc={row['adv_acc']:.2f}, gate probe...", flush=True)
    s_mu, f_tau, s_max = gate(x_in)
    print(f"[row {tag}] s_mean={s_mu:.3f}, doc gate...", flush=True)
    row.update(s_mean=s_mu, frac_gt_tau=f_tau, s_max=s_max)
    sw_mu, sw_open = doc_gate(x_in)
    row.update(doc_sw_mean=sw_mu, doc_sw_open=sw_open)
    for m in ARMS:
        t0 = time.time()
        a, dm = defend(x_in, tt, tg, m)
        row[f'def_{m}'] = a
        row[f'ddef_{m}'] = dm
        print(f"  [{tag}] arm={m:<7} acc={a:6.2f} |d|={dm:.3f} ({time.time()-t0:.1f}s)",
              flush=True)
    print(f"{tag:<22} adv={row['adv_acc']:6.2f}%  >tau={f_tau:.3f} sw_open={sw_open:.3f}  "
          f"ttc={row['def_ttc']:.2f}/{row['def_ttc_ng']:.2f}  "
          f"nac={row['def_nac']:.2f}/{row['def_nac_ng']:.2f}  "
          f"doc={row['def_doc']:.2f}/{row['def_doc_ng']:.2f}", flush=True)
    return row


def main():
    images, target = load_images(my.nb)
    tt = make_text()
    out = dict(mode='gate_off_probe', tag=my.tag, n=int(images.shape[0]), tau=TAU,
               steps=my.steps, K=2, eps_def_255=4, alpha_def_255=1,
               arms=list(ARMS), gate_off='tau_thres=1e9 (ttc/nac); learnable_tau=1e9 (doc)',
               note='prereg 2026-11-26: gate-off single-variable control; criteria '
                    'C1 compute-only / C2 protective / C3 harmful in file header',
               rows=[])
    print(f"[gate_off] N={images.shape[0]} K=2 def budget=4/255 step=1/255 arms={ARMS}")

    # Row 1: clean images (descriptive: gate cost on benign traffic)
    row = dict(eps=0.0, alpha_255=0.0, family='clean', extra={})
    row['adv_acc'] = acc_of(images, tt, target)
    row = report('clean', images, None, tt, target, row)
    out['rows'].append(row)

    # Rows 2-5: gate-closed-dominant adversarial rows (doc_grid convention)
    for eps255, lbl in [('4', 'a=e/4'), ('4', 'a=e'), ('4', 'a=e/2'), ('2', 'a=e')]:
        eps = float(eps255) / 255.
        alpha = {'a=e': eps, 'a=e/2': eps / 2, 'a=e/4': eps / 4, 'a=e/10': eps / 10.}[lbl]
        d = pgd(images, target, tt, eps, alpha, my.steps)
        xa = torch.clamp(images + d, 0, 1)
        row = dict(eps=float(eps255), alpha_255=alpha * 255, family=lbl, extra={})
        row = report(f"eps={eps*255:g} {lbl}", xa, images, tt, target, row)
        out['rows'].append(row)

    os.makedirs(os.path.join('results', '_diag_grid'), exist_ok=True)
    p = os.path.join('results', '_diag_grid', f"gate_off_probe_{my.tag}.json")
    with open(p, 'w') as fh:
        json.dump(out, fh, indent=2)
    print("saved ->", p)


if __name__ == '__main__':
    main()
