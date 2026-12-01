# -*- coding: utf-8 -*-
"""E-B fresh-eval runs (prereg: ledger 21 §1.3; commit BEFORE any run).

Purpose
-------
Branch-B main caliber for E-B (G1b): the official CIFAR-10 test set has
participated in historical tuning (mu=0.9 was adopted with the official-test
mu comparison table in hand -- 25 号报告核查 4 证据补强), so the tuned-vs-tuned
confirmation runs on the official test set are labelled
"historically-tuned-eval" and a fresh evaluation subset is added as the
PRIMARY caliber, exactly as registered in ledger 21 §1.3:

    "fresh-eval 子集 = CIFAR-10 train[0:9999]（从未参与任何历史调参），E-B
     确认步在 fresh-eval 上加跑双方 winner（+6 SUB 类 FULL run ≈ +45min）
     作为 tuned-vs-tuned 主口径；官方 test 口径并行报告但标注
     'historically-tuned-eval'"

Design (frozen; mirrors the main pipeline's per-run semantics)
--------------------------------------------------------------
* Subset: CIFAR-10 train indices [0:9999] (9999 images; slice literal as
  registered), transform = preprocess224 (same as the main cifar10 test
  pipeline), batch_size 64, shuffle=False, deterministic order.
* Runs: both selection-step winners {nac@alpha2, ttc@alpha2} x seeds {0,1,2}
  = 6 runs. Winner alpha_def = 2/255 (calib grid: ttc 15.60@2, nac 24.70@2).
* Per-run semantics mirrored from nac_fair_experiment.py validate()
  (published behavior, --deterministic_batch_seed OFF):
  - run-start seeding: random.seed(s); np.random.seed(s);
    torch.manual_seed(s); torch.cuda.manual_seed_all(s);
    cudnn.deterministic=True; cudnn.benchmark=False;
  - single RNG stream per run; per batch, in order:
    clean acc (no RNG) -> attack_pgd (RANDOM-INIT PGD-10, eps_att=4/255,
    alpha_att=1/255, 10 steps -- the RNG consumer) -> adv acc (no RNG) ->
    counterattack (nac/ttc, K=2, eps_def=4/255, alpha_def=2/255, tau=0.2,
    beta=2.0, mu=0.9; delta_0 uniform draw) -> defended classify (no RNG).
  - call kwargs copied verbatim from the main dispatch (L1298-1341),
    visual_model_orig=None, clamp_lookahead=False.
* Output: results/eb_confirm_fresh/{nac_m0.9,ttc}/seed_{s}.json per run
  (acc_adv, acc_defended, n, config, seed). Nothing existing is overwritten.
* Frozen judgment (G1b): fresh-eval 均值差 >=1pp 且 3/3 种子同号 (PRIMARY);
  official-test caliber (results/eb_confirm) reported in parallel, labelled
  "historically-tuned-eval". bootstrap 仅为附加报告量，不参与判定。
* Stop condition: 6 runs done -> judge -> stop. No additions.
"""
import sys, os, json, time, random, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))

import torch
from torchvision.datasets import CIFAR10
from torch.utils.data import Subset
from replace import clip
from models.prompters import TokenPrompter, NullPrompter
from nac_fair_experiment import (parse_options, clip_img_preprocessing,
                                 multiGPU_CLIP, nac_counterattack,
                                 ttc_counterattack, get_text_prompts_val)
from attacks import attack_pgd
from utils import convert_models_to_fp32

device = "cuda"
SEEDS = [0, 1, 2]
ARMS = ['nac', 'ttc']           # both winners, alpha_def = 2/255
ALPHA_DEF = 2.0                 # /255, selection-step winner on both arms

sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '64',
    '--test_set', 'cifar10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', 'cifar10', '--seed', '0', '--num_seeds', '1',
    '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
    '--ttc_numsteps', '2', '--ttc_stepsize', str(ALPHA_DEF),
    '--nac_momentum', '0.9',
    '--counterattack', 'nac', '--outdir', os.path.join('results', 'eb_confirm_fresh'),
]
args = parse_options()
# eps/stepsize conversion mirror of nac_fair_experiment.py main() L1389-1392:
# parse_options() returns CLI-raw values, so all four params used here must
# be divided EXACTLY ONCE. A previous version divided only ttc_eps/ttc_stepsize
# and let test_eps=4.0 / test_stepsize=1.0 reach attack_pgd raw (28 号 defect #1).
args.test_eps = args.test_eps / 255.
args.test_stepsize = args.test_stepsize / 255.
args.ttc_stepsize = args.ttc_stepsize / 255.
args.ttc_eps = args.ttc_eps / 255.
args.imagenet_root = os.path.join(args.root, 'imagenet-100', 'imagenet_folder')
args.tinyimagenet_root = os.path.join(args.root, 'tiny-imagenet-200', 'tiny-imagenet-200')

# code provenance for the JSON audit trail (30 号 closeout item IV.8)
try:
    CODE_COMMIT = subprocess.check_output(
        ['git', 'rev-parse', '--short', 'HEAD'],
        cwd=os.path.join(HERE, '..'), stderr=subprocess.DEVNULL,
        timeout=10).decode().strip()
except Exception:
    CODE_COMMIT = 'unknown'

model, _ = clip.load('ViT-B/32', device, jit=False, prompt_len=0)
for p in model.parameters():
    p.requires_grad = False
convert_models_to_fp32(model)
model = torch.nn.DataParallel(model)
model.eval()
prompter = torch.nn.DataParallel(NullPrompter()).cuda()
add_prompter = torch.nn.DataParallel(TokenPrompter(0)).cuda()
criterion = torch.nn.CrossEntropyLoss(reduction='sum').to(device)

# fresh subset: CIFAR-10 train indices [0:9999], preprocess224 (main口径)
train_full = CIFAR10(args.root, train=True, download=False,
                     transform=__import__('utils').preprocess224)
fresh = Subset(train_full, list(range(0, 9999)))
loader = torch.utils.data.DataLoader(fresh, batch_size=args.batch_size,
                                     shuffle=False, num_workers=4)
print(f"[E-B fresh] subset={len(fresh)} images, bs={args.batch_size}, "
      f"batches={len(loader)}", flush=True)

# text tokens exactly like the main pipeline for cifar10
ref_ds = CIFAR10(args.root, train=False, download=False)
text_tokens = clip.tokenize(get_text_prompts_val([ref_ds], ['cifar10'])[0]).to(device)


def run_one(arm, seed):
    """One run: arm x seed over the fresh subset, main-pipeline semantics."""
    tag = 'nac_m0.9' if arm == 'nac' else 'ttc'
    # run-start seeding (mirror L1410-1417)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    n = n_clean = n_adv = n_def = 0
    pos = 0            # subset position == train index (shuffle=False, Subset order)
    idx_all, pred_clean, pred_adv, pred_def = [], [], [], []
    t0 = time.time()
    for bi, (images, target) in enumerate(loader):
        images = images.to(device)
        target = target.to(device)
        with torch.amp.autocast('cuda'):
            # clean acc (no RNG; parity with main validate)
            torch.cuda.empty_cache()
            with torch.no_grad():
                clean_output, _, _, _ = multiGPU_CLIP(
                    None, None, None, model,
                    prompter(clip_img_preprocessing(images)),
                    text_tokens=text_tokens, prompt_token=None,
                    dataset_name='cifar10')
                # denominator = total evaluated samples in this batch
                # (28 号 defect #2 fix; was clean-correct count, wrong denominator)
                n += int(target.size(0))
                clean_pred = clean_output.argmax(1)
                n_clean += int((clean_pred == target).sum())
                idx_all.extend(range(pos, pos + int(target.size(0))))
                pos += int(target.size(0))
                pred_clean.extend(clean_pred.tolist())
            # attack: random-init PGD-10 (RNG consumer), mirror L1155-1161
            delta_atk = attack_pgd(args, prompter, model, None, None,
                                   add_prompter, criterion, images, target,
                                   args.test_stepsize, args.test_numsteps,
                                   'l_inf', text_tokens=text_tokens,
                                   epsilon=args.test_eps,
                                   dataset_name='cifar10')
            attacked = images + delta_atk
            # adv acc (no RNG), mirror L1177-1184
            with torch.no_grad():
                adv_output, _, _, _ = multiGPU_CLIP(
                    None, None, None, model,
                    prompter(clip_img_preprocessing(attacked)),
                    text_tokens=text_tokens, prompt_token=None,
                    dataset_name='cifar10')
                adv_pred = adv_output.argmax(1)
                n_adv += int((adv_pred == target).sum())
                pred_adv.extend(adv_pred.tolist())
            # counterattack, mirror L1298-1341 (kwargs verbatim)
            if arm == 'nac':
                delta_def = nac_counterattack(
                    model, attacked.data, prompter, add_prompter,
                    alpha=args.ttc_stepsize, attack_iters=args.ttc_numsteps,
                    norm='l_inf', epsilon=args.ttc_eps,
                    visual_model_orig=None,
                    tau_thres=args.tau_thres, beta=args.beta,
                    clip_visual=None,
                    nac_momentum=args.nac_momentum,
                    clamp_lookahead=False)
            else:
                delta_def = ttc_counterattack(
                    model, attacked.data, prompter, add_prompter,
                    alpha=args.ttc_stepsize, attack_iters=args.ttc_numsteps,
                    norm='l_inf', epsilon=args.ttc_eps,
                    visual_model_orig=None,
                    tau_thres=args.tau_thres, beta=args.beta,
                    clip_visual=None)
            # defended acc, mirror L1343-1350
            with torch.no_grad():
                def_output, _, _, _ = multiGPU_CLIP(
                    None, None, None, model,
                    prompter(clip_img_preprocessing(attacked + delta_def)),
                    text_tokens=text_tokens, prompt_token=None,
                    dataset_name='cifar10')
                def_pred = def_output.argmax(1)
                n_def += int((def_pred == target).sum())
                pred_def.extend(def_pred.tolist())
        if (bi + 1) % 10 == 0:
            print(f"  [{tag} s{seed}] batch {bi+1}/{len(loader)} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    rec = dict(mode='eb_fresh_eval', arm=arm, tag=tag, seed=seed, K=2,
               alpha_def_255=ALPHA_DEF, eps_def_255=4, eps_att_255=4,
               tau=0.2, beta=2.0, mu=0.9, bs=args.batch_size,
               n=n, acc_adv=100.0 * n_adv / n, acc_defended=100.0 * n_def / n,
               n_total=n, n_clean_correct=n_clean, n_adv_correct=n_adv,
               n_def_correct=n_def,
               eps_att_final=args.test_eps, alpha_att_final=args.test_stepsize,
               eps_def_final=args.ttc_eps, alpha_def_final=args.ttc_stepsize,
               code_commit=CODE_COMMIT,
               index=idx_all, pred_clean=pred_clean, pred_adv=pred_adv,
               pred_def=pred_def,
               seconds=round(time.time() - t0, 1),
               note='fresh subset train[0:9999], main-pipeline per-run '
                    'semantics (single RNG stream, deterministic_batch_seed '
                    'OFF), prereg ledger 21 §1.3 branch-B caliber')
    outdir = os.path.join('results', 'eb_confirm_fresh', 'pgd_eps_4.0', tag)
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, f'seed_{seed}.json')
    with open(p, 'w') as fh:
        json.dump(rec, fh, indent=2)
    print(f"[E-B fresh] {tag} s{seed}: adv={rec['acc_adv']:.2f} "
          f"defended={rec['acc_defended']:.2f} ({rec['seconds']}s) -> {p}",
          flush=True)


def main():
    print("[E-B fresh] 6 runs: {nac,ttc}@alpha2 x seeds{0,1,2} on "
          "train[0:9999]; stop when 6 JSONs are written.", flush=True)
    t_all = time.time()
    for arm in ARMS:
        for seed in SEEDS:
            run_one(arm, seed)
    print(f"[E-B fresh] all 6 runs done in {time.time()-t_all:.0f}s. "
          "STOP (no additions). Judgment (G1b primary caliber) is a "
          "CPU-only step on these 6 JSONs.", flush=True)


if __name__ == '__main__':
    main()
