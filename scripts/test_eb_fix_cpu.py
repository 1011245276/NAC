# -*- coding: utf-8 -*-
"""CPU-only unit checks for scripts/eb_fresh_eval.py fixes (28 号 defects).

Verifies, without any GPU / model load / download:
  1) static: each of the four eps/stepsize params is divided by 255 EXACTLY
     ONCE in the script (no double division, none missing);
  2) static: denominator accumulates target.size(0), the clean-correct
     accumulator is gone, attack_pgd receives the converted values, and the
     JSON accuracies use the total-count denominator;
  3) dynamic: the real parse_options() output driven through the script's
     own conversion block (extracted verbatim from source) yields
     test_eps=4/255, test_stepsize=1/255, ttc_eps=4/255, ttc_stepsize=2/255;
  4) DataLoader over CIFAR-10 train[0:9999] yields 157 batches
     (156 x 64 + 1 x 15 = 9999), CPU tensor iteration only.

Run from the repo root:  python scripts/test_eb_fix_cpu.py
                         (set CUDA_VISIBLE_DEVICES= to prove CPU-only)
"""
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, ROOT)

SCRIPT = os.path.join(HERE, 'eb_fresh_eval.py')
with open(SCRIPT, encoding='utf-8') as fh:
    src = fh.read()

failures = []


def check(name, cond):
    print(('PASS' if cond else 'FAIL') + ' - ' + name)
    if not cond:
        failures.append(name)


print('== 1) static: eps conversion (mirror of main() L1389-1392) ==')
for var in ('test_eps', 'test_stepsize', 'ttc_eps', 'ttc_stepsize'):
    pat = f'args.{var} = args.{var} / 255.'
    check(f'exactly one division for args.{var}', src.count(pat) == 1)

print('== 2) static: denominator and call-site wiring ==')
check('n accumulates target.size(0)', 'n += int(target.size(0))' in src)
check('clean-correct denominator removed',
      'n += int((clean_output.argmax(1) == target).sum())' not in src)
check('attack_pgd receives epsilon=args.test_eps', 'epsilon=args.test_eps' in src)
check('attack_pgd step-size arg is args.test_stepsize',
      'args.test_stepsize, args.test_numsteps' in src)
check('JSON acc_adv uses total-count denominator', 'acc_adv=100.0 * n_adv / n' in src)
check('JSON acc_defended uses total-count denominator',
      'acc_defended=100.0 * n_def / n' in src)

print('== 2b) static: 30 号 closeout JSON schema (item IV.8/IV.9) ==')
check('clean-correct kept as named diagnostic counter',
      'n_clean += int((clean_pred == target).sum())' in src)
check('JSON stores n_total/n_clean_correct/n_adv_correct/n_def_correct',
      all(k in src for k in ('n_total=n,', 'n_clean_correct=n_clean,',
                             'n_adv_correct=n_adv,', 'n_def_correct=n_def,')))
check('JSON stores final attack params (post-conversion)',
      'eps_att_final=args.test_eps' in src and 'alpha_att_final=args.test_stepsize' in src)
check('JSON stores final defense params (post-conversion)',
      'eps_def_final=args.ttc_eps' in src and 'alpha_def_final=args.ttc_stepsize' in src)
check('JSON stores code commit', 'code_commit=CODE_COMMIT' in src)
check('JSON stores per-sample index + clean/adv/def predictions',
      all(k in src for k in ('index=idx_all', 'pred_clean=pred_clean',
                             'pred_adv=pred_adv', 'pred_def=pred_def')))

print('== 3) dynamic: real parse_options + script conversion block ==')
sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '64',
    '--test_set', 'cifar10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', 'cifar10', '--seed', '0', '--num_seeds', '1',
    '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
    '--ttc_numsteps', '2', '--ttc_stepsize', '2.0',
    '--nac_momentum', '0.9',
    '--counterattack', 'nac', '--outdir', os.path.join('results', 'eb_confirm_fresh'),
]
from nac_fair_experiment import parse_options

args = parse_options()
block = re.search(
    r'args\.test_eps = args\.test_eps / 255\..*?args\.ttc_eps = args\.ttc_eps / 255\.',
    src, re.S).group(0)
print('  conversion block extracted verbatim from script:')
for line in block.strip().splitlines():
    print('    ' + line.strip())
exec(block, {'args': args})
for var, want in (('test_eps', 4 / 255), ('test_stepsize', 1 / 255),
                  ('ttc_eps', 4 / 255), ('ttc_stepsize', 2 / 255)):
    got = getattr(args, var)
    check(f'args.{var} == {want:.8f} (got {got:.8f})',
          math.isclose(got, want, rel_tol=0.0, abs_tol=1e-15))

print('== 4) DataLoader count over train[0:9999] (CPU tensors only) ==')
from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.data import DataLoader, Subset

train_full = CIFAR10(os.path.join(ROOT, 'data'), train=True, download=False,
                     transform=transforms.ToTensor())
fresh = Subset(train_full, list(range(0, 9999)))
loader = DataLoader(fresh, batch_size=64, shuffle=False, num_workers=0)
sizes = [im.size(0) for im, _ in loader]
total = sum(sizes)
check(f'batches == 157 (got {len(sizes)})', len(sizes) == 157)
check(f'first 156 batches all 64 (got {sorted(set(sizes[:156]))})',
      len(sizes) == 157 and set(sizes[:156]) == {64})
check(f'last batch == 15 (got {sizes[-1] if sizes else None})',
      sizes and sizes[-1] == 15)
check(f'total == 9999 (got {total})', total == 9999)

print()
if failures:
    print(f'RESULT: {len(failures)} FAILED: {failures}')
    sys.exit(1)
print('RESULT: ALL CHECKS PASSED (CPU-only, no GPU touched)')
