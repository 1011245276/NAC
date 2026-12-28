# -*- coding: utf-8 -*-
"""E-GP rev3 (branch decomposition): gate-policy validation with per-sample
persistence (r4 P0, owner-authorized 2026-12-05; P1 NOT authorized).

POST-HOC exploratory diagnostic -- NOT preregistered; results must not
upgrade any preregistered claim. Not a third contribution of NAC+GAX.

Design (r4 constraints 1-4)
---------------------------
The K-step counterattack trajectory is gate-INDEPENDENT (the loop runs on
the full batch); the gate only selects the final output between the
soft step-weighted delta (open branch) and delta_0 (closed branch).
Therefore ONE pass per seed records complete sufficient statistics for
ANY mask policy:
  per image: s1 (entry seed d), s2 (seed d+1000), five policy masks
  computed on RAW floats, pred/correct of BOTH branches
  (counterattack path, delta_0 path).
Final per-arm predictions are derived offline as
  pred_arm = mask_arm ? pred_open : pred_closed,
which is bit-identical to running the arm separately (same clamp/predict
inputs, deterministic eval). This satisfies:
  (1) both branch predictions persisted;
  (2) mask assertions on RAW floats (s rounded to 6dp only for disk);
  (3) flip-count formulas fixed in the JSON (see flip_pair_definition);
  (4) acceptance recomputes every aggregate from per-sample records.

Arms (policies over s)
  baseline   : open iff s1 < tau
  fail_open  : open iff (s1 < tau) or (0.15 <= s1 <= 0.25)   [= s1 <= 0.25]
  fail_closed: open iff s1 < 0.15
  arb2       : open iff (s1 < tau) or (s2 < tau)             [= min < tau]
  AND2       : open iff (s1 < tau) and (s2 < tau)            [r4 P1 control,
              same two-probe budget as arb2, opposite fusion rule]
Unit test (in-run, raw floats): fail_open mask vs TTC-with-threshold-0.25
(inclusive s<=0.25) per-sample mask equality + boundary sample count.

Frozen interpretation intent (exploratory): H1 flip suppression; H2 acc
not lower; H3 fail-closed direction. Negative results reported as-is.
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
                                 parse_options)
from utils import convert_models_to_fp32

device = "cuda"

ap = argparse.ArgumentParser()
ap.add_argument('--n_batches', type=int, default=32)   # 32 x 32 = 1024 images
ap.add_argument('--n_seeds', type=int, default=20)
ap.add_argument('--tag', type=str, default='')
cli = ap.parse_args()

SEEDS = list(range(cli.n_seeds))
TAU = 0.2
BAND_LO, BAND_HI = 0.15, 0.25
POLICIES = ['baseline', 'fail_open', 'fail_closed', 'arb2', 'AND2']

sys.argv = [
    'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '32',
    '--num_workers', '0',
    '--test_set', 'cifar10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
    '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
    '--root', './data', '--dataset', 'cifar10', '--seed', '0', '--num_seeds', '1',
    '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
    '--ttc_numsteps', '2', '--ttc_stepsize', '1.0', '--nac_momentum', '0.9',
    '--learnable_tau', '0.155', '--temperature', '75.0',
    '--counterattack', 'ttc', '--outdir', os.path.join('results', 'eg_gate_policy'),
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

# ---- P0 provenance (source/script hash, commit, env) ----
import hashlib, subprocess

def _sha16(p):
    try:
        with open(p, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except Exception:
        return None

def _git_commit():
    try:
        return subprocess.check_output(
            ['git', 'log', '-1', '--format=%H'], cwd=os.path.join(HERE, '..'),
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None

PROVENANCE = dict(
    script_sha256_16=_sha16(os.path.abspath(__file__)),
    nac_fair_experiment_sha256_16=_sha16(
        os.path.join(HERE, '..', 'nac_fair_experiment.py')),
    code_commit=_git_commit(),
    python=sys.version.split()[0],
    torch=torch.__version__,
    cuda=torch.version.cuda,
    gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
    model='CLIP ViT-B/32 (openai weights, ~/.cache/clip)',
)

LOG_PATH = None

def log(msg):
    print(msg, flush=True)
    if LOG_PATH is not None:
        with open(LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')


def load_batches(nb):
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


def probe_s(x, d):
    """Probe statistic s under entry seed d (E-G RNG audit: the ONLY RNG
    before step 0 is delta.uniform_; look-ahead at velocity=0 -> X+delta).
    Re-seeds manual_seed(d) each call -> does not perturb other streams."""
    torch.manual_seed(d)
    delta = torch.zeros_like(x)
    delta.uniform_(-args.ttc_eps, args.ttc_eps)
    delta = torch.max(torch.min(delta, 1 - x), -x)
    with torch.no_grad():
        f = model.module.encode_image
        pt = add_prompter()
        ori = f(prompter(clip_img_preprocessing(x)), pt)
        at = f(prompter(clip_img_preprocessing(torch.clamp(x + delta, 0, 1))), pt)
        s = (at - ori).norm(dim=-1) / ori.norm(dim=-1)
    return s


def counterattack_branches(model_m, X):
    """NAC counterattack, RNG stream and trajectory identical to
    nac_counterattack (E-G defend_batch): manual_seed(d) -> delta.uniform_
    -> K=2 NAG steps (callers re-seed manual_seed(d) first). Returns BOTH
    output branches: Delta_soft (all-open soft step weighting, identical to
    the standard open path with scheme_sign=+1) and Delta0 (the initial
    draw, identical to the closed path / weights_hard)."""
    eps, alpha, iters = args.ttc_eps, args.ttc_stepsize, 2
    beta, mu = args.beta, args.nac_momentum
    lower, upper = 0, 1

    def clamp(T, lo, hi):
        return torch.max(torch.min(T, hi), lo)

    delta = torch.zeros_like(X)
    delta.uniform_(-eps, eps)
    delta = clamp(delta, lower - X, upper - X)
    delta.requires_grad = True

    prompt_token = add_prompter()
    with torch.no_grad():
        ori_reps = model_m.module.encode_image(
            prompter(clip_img_preprocessing(X)), prompt_token)

    deltas = [delta.data.clone()]
    velocity = torch.zeros_like(delta)
    for _ in range(iters):
        look_ahead = X + delta + mu * velocity      # published behaviour
        att_reps = model_m.module.encode_image(
            prompter(clip_img_preprocessing(look_ahead)), prompt_token)
        l2 = (((att_reps - ori_reps) ** 2).sum(1)).sum()
        grad = torch.autograd.grad(l2, delta)[0]
        velocity = mu * velocity + alpha * torch.sign(grad)
        d = delta + velocity
        d = torch.clamp(d, min=-eps, max=eps)
        d = clamp(d, lower - X, upper - X)
        delta.data = d
        deltas.append(delta.data.clone())

    Delta_stack = torch.stack(deltas, dim=1)        # [B, K+1, C, H, W]
    T = iters + 1
    w = torch.arange(T, device=device).unsqueeze(0).expand(X.size(0), -1).float()
    soft_w = torch.exp(w * beta)
    soft_w = soft_w / soft_w.sum(dim=1, keepdim=True)
    Delta_soft = (soft_w.view(X.size(0), T, 1, 1, 1) * Delta_stack).sum(dim=1)
    Delta0 = Delta_stack[:, 0]
    return Delta_soft.detach(), Delta0.detach()


UNIT_TEST = dict(threshold025_disagree=0, boundary_samples_0p25=0,
                 note='fail_open mask vs TTC threshold-0.25 (inclusive '
                      's<=0.25), per-sample mask equality on RAW floats; '
                      'boundary = s within 1e-6 of 0.25')


def r6(vec):
    return [round(float(v), 6) for v in vec]


def run_branch_record(batches, d):
    """One pass per seed. image_id = index within the stream (batch-major,
    official test order). All masks computed on RAW float s values."""
    s1_all, s2_all = [], []
    masks = {p: [] for p in POLICIES}
    p_open_v, p_closed_v, ok_open_v, ok_closed_v = [], [], [], []
    n_open_open = 0
    for x, tg in batches:
        x = x.to(device); tg = tg.to(device)
        s1 = probe_s(x, d)
        s2 = probe_s(x, d + 1000)
        m_base = s1 < TAU
        m_fo = (s1 < TAU) | ((s1 >= BAND_LO) & (s1 <= BAND_HI))
        thr025 = s1 <= 0.25
        UNIT_TEST['threshold025_disagree'] += int((m_fo ^ thr025).sum())
        UNIT_TEST['boundary_samples_0p25'] += int(
            ((s1 >= 0.25 - 1e-6) & (s1 <= 0.25 + 1e-6)).sum())
        m_fc = s1 < BAND_LO
        m_arb = (s1 < TAU) | (s2 < TAU)
        m_and = (s1 < TAU) & (s2 < TAU)
        torch.manual_seed(d)   # E-G defend_batch: per-batch entry seeding
        Delta_soft, Delta0 = counterattack_branches(model, x)
        p_open = predict(torch.clamp(x + Delta_soft, 0, 1))
        p_closed = predict(torch.clamp(x + Delta0, 0, 1))
        ok_o = p_open == tg
        ok_c = p_closed == tg
        s1_all.extend(r6(s1.cpu()))
        s2_all.extend(r6(s2.cpu()))
        for m, p in ((m_base, 'baseline'), (m_fo, 'fail_open'),
                     (m_fc, 'fail_closed'), (m_arb, 'arb2'), (m_and, 'AND2')):
            masks[p].extend(m.cpu().tolist())
        p_open_v.extend(p_open.cpu().tolist())
        p_closed_v.extend(p_closed.cpu().tolist())
        ok_open_v.extend(ok_o.cpu().tolist())
        ok_closed_v.extend(ok_c.cpu().tolist())
        n_open_open += int(ok_o.sum())
    rec = dict(seed=int(d), s1=s1_all, s2=s2_all, masks=masks,
               pred_open=p_open_v, pred_closed=p_closed_v,
               correct_open=ok_open_v, correct_closed=ok_closed_v)
    return rec


def derive_arm(runs, policy, n):
    """Offline derivation of one arm's aggregates from per-sample records
    (constraint 4: every aggregate recomputable from per-sample data)."""
    accs, opens, preds = [], [], []
    for r in runs:
        m = r['masks'][policy]
        accs.append(100.0 * sum(o if mk else c for mk, o, c in
                                zip(m, r['correct_open'], r['correct_closed'])) / n)
        opens.append(sum(m))
        preds.append([po if mk else pc for mk, po, pc in
                      zip(m, r['pred_open'], r['pred_closed'])])
    gm = [r['masks'][policy] for r in runs]
    # flip_pair_definition: reference seed = index 0 (d=0); pairs = (0,k) for
    # k=1..19. flip_total = sum_i #{k in 1..19 : G[i,k] != G[i,0]};
    # N_flip = #{i : exists k in 1..19 with G[i,k] != G[i,0]}.
    gate_flips = [sum(1 for k in range(1, len(gm)) if gm[k][i] != gm[0][i])
                  for i in range(n)]
    pm = preds
    pred_flips = [sum(1 for k in range(1, len(pm)) if pm[k][i] != pm[0][i])
                  for i in range(n)]
    dis_per_seed = [sum(1 for i in range(n)
                        if (r['s1'][i] < TAU) ^ (r['s2'][i] < TAU))
                    for r in runs]
    st = dict(
        acc_mean=sum(accs) / len(accs),
        acc_min=min(accs), acc_max=max(accs),
        acc_max_minus_min=max(accs) - min(accs),
        acc_std=(sum((a - sum(accs)/len(accs))**2 for a in accs)
                 / (len(accs) - 1)) ** 0.5,
        gate_flip_images_gt0=sum(1 for v in gate_flips if v > 0),
        gate_flip_total=sum(gate_flips),
        pred_flip_images_gt0=sum(1 for v in pred_flips if v > 0),
        open_per_seed=opens,
        disagree_per_seed=dis_per_seed,
        flip_pair_definition='reference seed 0; pairs (0,k), k=1..19; '
                             'flip_total counts per-image differing pairs; '
                             'gate_flip_images_gt0 counts images flipped >=1 time',
    )
    return dict(stats=st, accs=[round(a, 4) for a in accs]), accs


def main():
    global LOG_PATH
    os.makedirs(os.path.join('results', 'eg_gate_policy'), exist_ok=True)
    LOG_PATH = os.path.join(
        'results', 'eg_gate_policy',
        'eg_gate_policy_rev3%s.log' % (('_' + cli.tag) if cli.tag else ''))

    ims, tgs = load_batches(cli.n_batches)
    batches = list(zip(ims, tgs))
    n_total = sum(b.shape[0] for b, _ in batches)

    log(f"[E-GP rev3] generating eps2_a=e adversarial stream, n={n_total}...")
    eps_att = 2.0 / 255.
    adv_batches = []
    adv_acc_c = 0
    for x, tg in batches:
        x = x.to(device); tg = tg.to(device)
        d_att = pgd(x, tg, eps_att, eps_att, steps=10)
        adv_batches.append((torch.clamp(x + d_att, 0, 1).cpu(), tg.cpu()))
    for xa, tg in adv_batches:
        p = predict(xa.to(device))
        adv_acc_c += int((p == tg.to(device)).sum())
    adv_acc = 100.0 * adv_acc_c / n_total
    log(f"[E-GP rev3] adv_acc={adv_acc:.2f}")

    out = dict(mode='eg_gate_policy', rev=3, variant='branch_decomposition',
               n=n_total, seeds=SEEDS, policies=POLICIES,
               K=2, eps_def_255=4, alpha_def_255=1, tau=TAU, beta=2.0, mu=0.9,
               band=[BAND_LO, BAND_HI], row='eps2_a=e', adv_acc=adv_acc,
               status='POST-HOC exploratory diagnostic (not preregistered)',
               image_id_note='image_id = index within stream, batch-major, '
                             'official test order; per-run arrays are '
                             'image-indexed in that order',
               provenance=PROVENANCE, unit_test=UNIT_TEST,
               branch_note='pred_open = predict(clamp(x+Delta_soft)); '
                           'pred_closed = predict(clamp(x+Delta0)); arm '
                           'preds derived as mask ? pred_open : pred_closed '
                           '(bit-identical to separate arm runs)',
               arms_out={}, runs_branch=[])
    t_all = time.time()
    runs = []
    for d in SEEDS:
        t0 = time.time()
        rec = run_branch_record(adv_batches, d)
        runs.append(rec)
        out['runs_branch'].append(rec)
        acc_open = 100.0 * sum(rec['correct_open']) / n_total
        acc_closed = 100.0 * sum(rec['correct_closed']) / n_total
        log(f"  [branch] d={d:2d} acc_open={acc_open:6.2f} "
            f"acc_closed={acc_closed:6.2f} ({time.time()-t0:.1f}s)")
    n = len(runs[0]['pred_open'])
    log(f"[E-GP rev3] branch records done ({time.time()-t_all:.1f}s); "
        f"deriving {len(POLICIES)} arms offline...")

    for policy in POLICIES:
        arms_out, accs = derive_arm(runs, policy, n)
        out['arms_out'][policy] = arms_out
        st = arms_out['stats']
        log(f"[E-GP rev3] {policy}: acc mean={st['acc_mean']:.3f} "
            f"range=[{st['acc_min']:.2f},{st['acc_max']:.2f}] "
            f"max-min={st['acc_max_minus_min']:.3f}pp "
            f"gate_flip={st['gate_flip_images_gt0']}/{n} "
            f"flip_total={st['gate_flip_total']} "
            f"open={min(st['open_per_seed'])}-{max(st['open_per_seed'])}")

    # crosschecks vs archived rev1 results (bit-identity of derivation)
    try:
        old = json.load(open(os.path.join(
            'results', 'eg_gate_policy', 'gate_policy.json')))
        cc = {}
        for arm, oldkey in (('baseline', 'baseline'), ('fail_open', 'fail_open'),
                            ('fail_closed', 'fail_closed'), ('arb2', 'arb2')):
            if oldkey in old.get('arms_out', {}):
                o = old['arms_out'][oldkey]['accs']
                c = out['arms_out'][arm]['accs']
                cc[arm] = dict(rev1_accs=o, rev3_accs=c,
                               match_4dp=all(abs(a - b) < 5e-5
                                             for a, b in zip(c, o)))
        out['crosscheck_rev1'] = cc
        log("[E-GP rev3] crosscheck vs rev1 (4dp): "
            + ', '.join(f"{k}={v['match_4dp']}" for k, v in cc.items()))
    except Exception as e:
        log(f"[E-GP rev3] rev1 crosscheck skipped: {e}")

    if n_total == 1024:
        try:
            eg = json.load(open(os.path.join('results', 'eg',
                                             'eg_end_to_end.json')))
            eg_accs = [round(r['acc'], 4) for r in eg['runs'][:len(SEEDS)]]
            out['baseline_crosscheck_eg'] = dict(
                eg_accs=eg_accs, gp_accs=out['arms_out']['baseline']['accs'],
                match_4dp=all(abs(a - b) < 5e-5 for a, b in
                              zip(out['arms_out']['baseline']['accs'], eg_accs)))
            log(f"[E-GP rev3] baseline vs E-G match_4dp: "
                f"{out['baseline_crosscheck_eg']['match_4dp']}")
        except Exception as e:
            log(f"[E-GP rev3] E-G crosscheck skipped: {e}")

    log(f"[E-GP rev3] unit_test: {UNIT_TEST}")
    fname = 'gate_policy_rev3%s.json' % (('_' + cli.tag) if cli.tag else '')
    p = os.path.join('results', 'eg_gate_policy', fname)
    with open(p, 'w', encoding='utf-8') as fh:
        json.dump(out, fh)
    log("saved -> " + p)
    log(f"[E-GP rev3 total] {time.time()-t_all:.1f}s")


if __name__ == '__main__':
    main()
