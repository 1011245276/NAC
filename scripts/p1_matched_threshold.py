# -*- coding: utf-8 -*-
"""P1-A offline analysis (zero GPU): matched-open-rate threshold and
TTC-score mean aggregation, derived from gate_policy_rev3.json per-sample
records. Owner-authorized 2026-12-05 (P1).

Design
------
Matched-open-rate threshold: calibration/evaluation SPLIT to avoid
selecting tau' on the same data used for comparison (owner's P1 standard).
  - calibration half: images 0..511 -> choose tau' from a fixed grid
    minimizing |open_rate(tau') - open_rate(arb2)| on that half; FREEZE.
  - evaluation half: images 512..1023 -> compare frozen matched-threshold
    arm vs arb2 vs fail_open vs mean2 on accuracy (paired per seed),
    N_flip, flip_total, open rates.
TTC-score mean aggregation (M=2): open iff (s1+s2)/2 < tau. Same two-probe
budget as arb2. Named per r3 ruling: motivated by DOC's multi-probe
averaging principle, NOT a DOC reproduction.
Full-set sweep is also reported but labeled exploratory (post-hoc).
"""
import json, statistics as st

D = json.load(open(r'F:\codex\NAC\nac_project\results\eg_gate_policy\gate_policy_rev3.json', encoding='utf-8'))
TAU = D['tau']; N = D['n']; runs = D['runs_branch']
S1 = [r['s1'] for r in runs]; S2 = [r['s2'] for r in runs]
CAL, EV = range(0, 512), range(512, 1024)

def mask_single(s1, t):   return [v < t for v in s1]
def mask_mean2(s1, s2, t): return [(a + b) / 2.0 < t for a, b in zip(s1, s2)]
def mask_arb2(s1, s2, t):  return [a < t or b < t for a, b in zip(s1, s2)]

def arm_stats(mask_per_seed, imgs):
    """acc per seed / N_flip / flip_total restricted to image set imgs."""
    accs, opens = [], []
    for m, r in zip(mask_per_seed, runs):
        sel = [i for i in imgs]
        accs.append(100.0 * sum(r['correct_open'][i] if m[i] else r['correct_closed'][i]
                                for i in sel) / len(sel))
        opens.append(sum(m[i] for i in sel))
    ref = mask_per_seed[0]
    nf = sum(1 for i in imgs if any(mask_per_seed[k][i] != ref[i] for k in range(1, len(mask_per_seed))))
    ft = sum(sum(1 for k in range(1, len(mask_per_seed)) if mask_per_seed[k][i] != ref[i])
             for i in imgs)
    return accs, opens, nf, ft

# ---- calibration half: freeze tau' ----
arb2_cal_open = [sum(S1[k][i] < TAU or S2[k][i] < TAU for i in CAL) for k in range(len(runs))]
target = st.mean(arb2_cal_open)
grid = [round(0.20 + 0.005 * j, 3) for j in range(0, 21)]   # 0.20 .. 0.30
cand = []
for t in grid:
    op = [sum(S1[k][i] < t for i in CAL) for k in range(len(runs))]
    cand.append((abs(st.mean(op) - target), t, st.mean(op)))
cand.sort()
gap, tau_star, tau_op = cand[0]
print('=== 校准半区（图 0-511）冻结匹配阈值 ===')
print('arb2 校准半区开门数/种子 均值 = %.1f / 512' % target)
print('grid 扫描最优: tau* = %.3f (开门数均值 %.1f, |gap| = %.1f)' % (tau_star, tau_op, gap))
for g, t, o in cand[:3]:
    print('  top%d: tau=%.3f open=%.1f gap=%.1f' % (cand.index((g, t, o)) + 1, t, o, g))
print('冻结 tau* = %.3f（未使用评估半区数据）' % tau_star)

# ---- evaluation half: compare ----
print()
print('=== 评估半区（图 512-1023）五臂对比（配对 vs baseline） ===')
bl_m = [mask_single(s1, TAU) for s1 in S1]
fo_m = [mask_single(s1, 0.25) for s1 in S1]
mt_m = [mask_single(s1, tau_star) for s1 in S1]
ab_m = [mask_arb2(s1, S2[k], TAU) for k, s1 in enumerate(S1)]
mn_m = [mask_mean2(s1, S2[k], TAU) for k, s1 in enumerate(S1)]

arms = dict(baseline=bl_m, fail_open_eq025=fo_m, matched_thr=mt_m,
            arb2=ab_m, mean2_M2=mn_m)
res = {}
for name, m in arms.items():
    accs, opens, nf, ft = arm_stats(m, list(EV))
    res[name] = dict(accs=accs, opens=opens, nf=nf, ft=ft)
    print('%-16s acc=%.3f±%.3f [%0.2f,%0.2f] | N_flip=%d flip_total=%d open=%d-%d'
          % (name, st.mean(accs), st.stdev(accs), min(accs), max(accs),
             nf, ft, min(opens), max(opens)))

print()
print('--- 配对差（评估半区，vs baseline，20 种子） ---')
bl = res['baseline']['accs']
for name in ['fail_open_eq025', 'matched_thr', 'arb2', 'mean2_M2']:
    dd = [a - b for a, b in zip(res[name]['accs'], bl)]
    print('%-16s %+.3f±%.3f  win/tie/loss = %d/%d/%d'
          % (name, st.mean(dd), st.stdev(dd),
             sum(1 for x in dd if x > 0), sum(1 for x in dd if x == 0),
             sum(1 for x in dd if x < 0)))

print()
print('--- 关键对比：匹配阈值 vs arb2（开门率近似相同预算下单抽签） ---')
dd = [a - b for a, b in zip(res['matched_thr']['accs'], res['arb2']['accs'])]
print('matched_thr − arb2: %+.3f±%.3f pp, win/tie/loss = %d/%d/%d'
      % (st.mean(dd), st.stdev(dd), sum(1 for x in dd if x > 0),
         sum(1 for x in dd if x == 0), sum(1 for x in dd if x < 0)))
print('N_flip: matched_thr=%d vs arb2=%d | flip_total: %d vs %d'
      % (res['matched_thr']['nf'], res['arb2']['nf'],
         res['matched_thr']['ft'], res['arb2']['ft']))

# ---- full-set exploratory sweep (post-hoc, labeled) ----
print()
print('=== 全量 1024 图探索性扫描（post-hoc，非独立验证） ===')
for t in [0.20, 0.25, tau_star]:
    accs, opens, nf, ft = arm_stats([mask_single(s1, t) for s1 in S1], range(N))
    print('tau=%.3f: acc=%.3f N_flip=%d flip_total=%d open=%.1f'
          % (t, st.mean(accs), nf, ft, st.mean(opens)))
accs, opens, nf, ft = arm_stats(mn_m, range(N))
print('mean2 (tau=0.2): acc=%.3f N_flip=%d flip_total=%d open=%.1f'
      % (st.mean(accs), nf, ft, st.mean(opens)))

out = dict(mode='p1_matched_threshold', tau_frozen=tau_star,
           calibration=dict(images='0-511', arb2_open_mean=target,
                            grid='0.20..0.30 step 0.005', chosen_open=tau_op),
           evaluation=dict(images='512-1023',
                           arms={k: dict(acc_mean=st.mean(v['accs']),
                                         acc_std=st.stdev(v['accs']),
                                         accs=[round(a, 4) for a in v['accs']],
                                         n_flip=v['nf'], flip_total=v['ft'],
                                         open_per_seed=v['opens'])
                                 for k, v in res.items()}),
           status='P1 owner-authorized; matched-threshold via calibration/'
                  'evaluation split; full-set sweep is post-hoc exploratory')
p = r'F:\codex\NAC\nac_project\results\eg_gate_policy\p1_matched_threshold.json'
json.dump(out, open(p, 'w', encoding='utf-8'))
print()
print('saved -> ' + p)
