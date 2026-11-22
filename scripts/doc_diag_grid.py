# -*- coding: utf-8 -*-
"""DOC gate-diagnostic grid (preregistered 2026-11-21, NOT yet run).

Purpose
-------
Family-level gate boundary probe. The existing grid_e12/grid_e4 logs show the
TTC-style hard gate (tau=0.2) closing under small attack step sizes, where the
TTC and NAC arms collapse to bit-identical outputs (gain == 0). Question here:
does DOC's SOFT gate (directional sensitivity score, sigmoid((tau_s - s) * T))
show the same failure regime, and where?

Design (frozen before any run)
------------------------------
* Same grid as grid_e12/grid_e4: eps in {1,2,4}/255 x alpha in
  {a=e, a=e/2, a=e/4, a=e/10}, PGD-10 zero-init, n=256 CIFAR-10 images
  (8 batches x 32, identical loader order and seeds).
* All three defense arms (ttc, nac, doc) re-run in THIS script so the three
  arms share one batch stream and are directly comparable; no numbers are
  mixed with grid_e12/grid_e4 or any other batch.
* DOC config: README default temperature=75, learnable_tau=0.155 (identical to
  every DOC number in the paper: compare/, rerun_docB/). Overridable via CLI
  for a secondary variant only if explicitly requested.
* For each row we record:
    - s_mean / frac_gt_tau / s_max   (TTC-style hard-gate statistic, 2 draws,
      runtime convention)
    - doc_sw_mean / doc_sw_open      (DOC's own soft-gate activation: one
      U(-eps,eps) probe, diff_ratio = ||f(x+d0)-f(x)||/||f(x)||,
      sw = sigmoid((tau_s - diff_ratio) * T); doc_sw_open = fraction sw > 0.5)
    - def_ttc / def_nac / def_doc    (defended accuracy, K=2)
    - ddef_*                         (mean |delta| x 255 of each arm's output)
* Output: results/_diag_grid/doc_grid_<tag>.json. Nothing existing is
  overwritten.

Success criteria (registered in advance)
----------------------------------------
* If doc's gain also vanishes as doc_sw_open -> 0, the gate boundary is
  family-level including soft gating; the paper may then state "measured on
  TTC and DOC" instead of "TTC only, DOC deferred".
* If DOC retains gains where sw -> 0, that is a genuine soft-gate advantage
  over the hard gate and must be reported as such (favorable to a competitor;
  disclose regardless).
* No claim upgrades from this probe alone; it feeds Section 4.4 / Discussion
  wording only.

Runtime estimate: ~30-45 min on the project GPU (12 rows x [PGD-10 + 3 arms
x K=2]).
"""
import sys, os, json, argparse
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
ap.add_argument('--eps', default='1,2,4')
ap.add_argument('--nb', type=int, default=8)          # 8 x 32 = 256 images
ap.add_argument('--steps', type=int, default=10)
ap.add_argument('--tag', default='main')
ap.add_argument('--doc_temp', type=float, default=75.0)
ap.add_argument('--doc_tau', type=float, default=0.155)
my, _ = ap.parse_known_args()

sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '32',
    '--test_set', 'cifar10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', 'cifar10', '--seed', '0', '--num_seeds', '1',
    '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
    '--ttc_numsteps', '2', '--ttc_stepsize', '1.0', '--nac_momentum', '0.9',
    '--learnable_tau', str(my.doc_tau), '--temperature', str(my.doc_temp),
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
    """TTC-style s = ||f(x+d0)-f(x)||/||f(x)||, runtime convention."""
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
    """DOC's own soft-gate statistic, replicating doc_counterattack internals:
    one U(-eps,eps) probe (clamped to image range), diff_ratio -> sigmoid gate."""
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
    with torch.enable_grad():
        if method == 'ttc':
            d = ttc_counterattack(model, x, prompter, add_prompter,
                                  tau_thres=TAU, **kw)
        elif method == 'nac':
            d = nac_counterattack(model, x, prompter, add_prompter,
                                  tau_thres=TAU, nac_momentum=args.nac_momentum, **kw)
        else:
            d = doc_counterattack(args, model, x, prompter, add_prompter, **kw)
    d = d.detach()
    return acc_of(torch.clamp(x + d, 0, 1), tt, tg), float(d.abs().mean() * 255)


def pgd(images, tg, tt, eps, alpha, steps, init='zero'):
    delta = torch.zeros_like(images)
    if init == 'random':
        delta = torch.zeros_like(delta).uniform_(-eps, eps)
    for _ in range(steps):
        dg = delta.detach().requires_grad_(True)
        xg = torch.clamp(images + dg, 0, 1)
        out = multiGPU_CLIP(None, None, None, model, prompter(clip_img_preprocessing(xg)),
                            text_tokens=tt, prompt_token=None, dataset_name='cifar10')[0]
        loss = F.cross_entropy(out, tg)
        g = torch.autograd.grad(loss, dg)[0]
        delta = torch.clamp(delta + alpha * torch.sign(g), -eps, eps).detach()
    return delta


def report(tag, x_adv, x_base, tt, tg, row):
    row.update(adv_acc=acc_of(x_adv, tt, tg),
               delta_linf=float((x_adv - x_base).abs().max() * 255),
               delta_absmean=float((x_adv - x_base).abs().mean() * 255))
    s_mu, f_tau, s_max = gate(x_adv)
    row.update(s_mean=s_mu, frac_gt_tau=f_tau, s_max=s_max)
    sw_mu, sw_open = doc_gate(x_adv)
    row.update(doc_sw_mean=sw_mu, doc_sw_open=sw_open)
    for m in ('ttc', 'nac', 'doc'):
        a, dm = defend(x_adv, tt, tg, m)
        row[f'def_{m}'] = a
        row[f'ddef_{m}'] = dm
    print(f"{tag:<30} adv={row['adv_acc']:6.2f}%  s={s_mu:.3f} >tau={f_tau:.3f}  "
          f"sw={sw_mu:.3f} open={sw_open:.3f}  "
          f"ttc={row['def_ttc']:.2f} nac={row['def_nac']:.2f} doc={row['def_doc']:.2f}")
    return row


def main():
    images, target = load_images(my.nb)
    tt = make_text()
    out = dict(mode='doc_grid', tag=my.tag, n=int(images.shape[0]), tau=TAU,
               steps=my.steps, doc_temp=args.temperature, doc_tau_s=args.learnable_tau,
               note='prereg 2026-11-21: family-level soft-gate probe; all three '
                    'arms re-run in one batch stream', rows=[])
    print(f"[doc_grid] N={images.shape[0]} tau={TAU} K=2 "
          f"def budget={args.ttc_eps*255:.0f}/255 step={args.ttc_stepsize*255:.0f}/255 "
          f"doc(T={args.temperature},tau_s={args.learnable_tau})")

    for eps255 in [float(v) for v in my.eps.split(',')]:
        eps = eps255 / 255.
        for lbl, alpha in [('a=e', eps), ('a=e/2', eps / 2), ('a=e/4', eps / 4),
                           ('a=e/10', eps / 10.)]:
            d = pgd(images, target, tt, eps, alpha, my.steps)
            xa = torch.clamp(images + d, 0, 1)
            row = report(f"eps={eps255:g} {lbl}", xa, images, tt, target,
                         dict(eps=eps255, alpha_255=alpha * 255, family=lbl, extra={}))
            out['rows'].append(row)

    os.makedirs(os.path.join('results', '_diag_grid'), exist_ok=True)
    p = os.path.join('results', '_diag_grid', f"doc_grid_{my.tag}.json")
    with open(p, 'w') as fh:
        json.dump(out, fh, indent=2)
    print("saved ->", p)


if __name__ == '__main__':
    main()
