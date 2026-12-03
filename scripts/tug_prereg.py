# -*- coding: utf-8 -*-
"""TUG prereg implementation (41.3 final, signed by owner 2026-12-03; commit BEFORE any run).

Framework: TUG (trajectory-utility gate) + NAC + GAX active-set execution.
Variant B (stacked): the original s-gate routes first (closed -> delta_0,
bit-exact, unchanged); TUG allocates the per-sample iteration budget of
gate-OPEN samples only. K=4 is the only efficiency configuration (h=2
implies zero savings at K=2).

Frozen design (prereg 41.3; NAC_audit_20261128/41.3_TUG_PREREG_FINAL.md)
---------------------------------------------------------------------------
* Trajectory: p^t = the ACTUAL QUERY POINT of the NAC loop
  (p^t = X + delta_t + mu*m_t, the look-ahead position); anchor p^1 =
  x+delta_0 (m_1=0). Embedding trajectory: z^1 = f(p^1)-f(x);
  z^t = f(p^t)-f(p^{t-1}) for t>=2. NOTATION: optimizer momentum = m_t,
  feature trajectory difference = z^t (no symbol collision).
* J^t = per-sample ||f(p^t)-f(x)||^2 -- free by-product of the loop loss
  (the loop loss is the batch sum of exactly this per-sample quantity).
* Utility (normalized marginal optimization utility):
    u^t = s_J * (J^t - J^{t-1}) / (sqrt(D) * max(d_RMS^t, d_min)),
    d_RMS^t = ||p^t - p^{t-1}||_2 / sqrt(D),  D = 3*224*224 = 150528,
    d_min = alpha_def = 1/255 (raw-pixel RMS floor), s_J = +1 (ascent,
    verified from nac_fair_experiment.py L253-266).
  The denominator floor is a REGULARIZER only -- small displacement does
  NOT imply stopping; stopping is decided by the actual Q value vs the
  preregistered threshold. Q is a normalized marginal OPTIMIZATION
  utility, not a per-computation-cost measure; whether it converts to
  real compute savings is answered empirically by G-T4.
* Consistency: c^t = cos(z^t, z^{t-1}); Q^t = u^t * relu(c^t)
  (arm gate_u: Q := u).
* Timing: first valid Q at t=2 (two-step warm-up t=1,2); stop requires
  h=2 consecutive sub-threshold valid observations -> earliest stop
  after t=3. K=2: zero savings by construction -> excluded from
  efficiency claims.
* Stopped-sample output: TRUNCATED tau-weighted renormalized sum over
  delta_0..delta_{t_stop} (original TTC exponential step weights; gate
  one-hot semantics preserved for closed samples). NOT identical to the
  full-K output by design; robustness effect judged by G-T1.
* Four arms (variant B only; variant A withdrawn; no A/B comparison may
  be claimed):
    fixedK   : no s-gate (all-open exponential weighting), fixed K=4
    gate     : s-gate + fixed K=4            (primary baseline B)
    gate_u   : s-gate + u-only stopping
    gate_tug : s-gate + full TUG (u x c)     (candidate method)
* Efficiency timing groups: B (no early exit), B+GAX (batch-level exit),
  D-mask (stop decisions, no compaction), D-compact (per-sample active
  set; INCLUDES the batch-level all-closed exit as its degenerate case,
  so D-compact vs B+GAX is a same-implementation incremental comparison).
  Total efficiency = D-compact vs B; incremental = D-compact vs B+GAX;
  reported separately, never pooled.
  S_target = 0.5 * S_cal per caliber, locked ONLY if the paired bootstrap
  (B=2000, batch-level resampling) 95% CI lower bound > 0; otherwise that
  caliber is "not evaluable" (reported as such, never claimed).
* Compact correctness (implementation, not adaptation): same stop mask +
  same RNG, compacted vs non-compacted outputs max|Delta| <= 1e-6 and
  100% prediction agreement; violations are implementation bugs.
* Thresholds (theta_u / theta_2 / theta_3, T_s,t = IQR(Q^t)/10) calibrated
  ONLY on CIFAR-10 train[0:9999] (existing E-B fresh-eval history,
  disclosed in the ledger; NOT virgin data), frozen into
  results/tug/tug_thresholds.json + commit BEFORE any official-test run.
* G-T2 evaluability: >=20% TUG-entered -> GO evidence; 5-20% ->
  limited-evidence (report only); <5% -> TUG inactive. GO requires at
  least one >=20% config with non-inferiority.
* Modes: cpu_test / functional (n=32) / smoke (n=256) / calibrate /
  gt1 / gt2 / gt3 / gt4. G-T5 (attack A/B) is a SEPARATE script,
  committed before its runs.

Judgments (owner-locked): G-T1 non-inferiority Delta >= -1.0pp (3-seed
mean, 2/3 seeds not worse) vs arm 'gate'; G-T2 same per config (only
>=20% configs count); G-T3 clean (full official test) Delta >= -0.5pp
(sanity: variant B leaves clean traffic gate-closed -> arms expected to
coincide); G-T4 S >= S_target with paired CI > 0 per caliber; G-T5 hard
NO-GO on failure. NO-GO -> TUG does not enter the paper (fallback: NAC +
GAX, audit report 40 scheme C).
"""
import sys, os, json, math, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))

import torch
import torch.nn.functional as F

SQ_D = math.sqrt(3 * 224 * 224)
D_MIN = 1 / 255.
TUG_DIR = os.path.join('results', 'tug')
TEST_ONLY_THETA = 0.0   # used ONLY by functional/smoke (never a result)

# ================================================================ CPU tests
def _u(J_t, J_prev, p_t, p_prev, d_min=D_MIN):
    D = p_t[0].numel()
    d_rms = torch.norm((p_t - p_prev).flatten(1), dim=1) / math.sqrt(D)
    return (J_t - J_prev) / (math.sqrt(D) * torch.clamp(d_rms, min=d_min)), d_rms

def _cos(z_t, z_p):
    return (z_t * z_p).sum(1) / (z_t.norm(dim=1) * z_p.norm(dim=1) + 1e-12)

def _trunc_w(scheme_sign, t_stop, K, beta):
    j = torch.arange(K + 1, dtype=torch.float64).unsqueeze(0).expand(scheme_sign.shape[0], -1)
    w = torch.exp(scheme_sign.double().unsqueeze(1) * j * beta)
    w = w * (j <= t_stop.double().unsqueeze(1)).double()
    hard = torch.zeros_like(w); hard[:, 0] = 1.0
    w = torch.where((scheme_sign <= 0).unsqueeze(1), hard, w)
    return w / w.sum(dim=1, keepdim=True)

def run_cpu_test():
    torch.manual_seed(0)
    res = []
    D = 3 * 2 * 2
    p_prev = torch.zeros(1, 3, 2, 2)
    p_t = p_prev + 1/255.
    u, d_rms = _u(torch.tensor([2.0]), torch.tensor([1.0]), p_t, p_prev)
    res.append(("u_scale_at_floor", abs(float(u[0]) - 1.0/(math.sqrt(D)*D_MIN)) < 1e-6))
    res.append(("d_rms_scale", abs(float(d_rms[0]) - D_MIN) < 1e-9))
    p_t2 = p_prev + 1e-9
    u2, _ = _u(torch.tensor([2.0]), torch.tensor([1.0]), p_t2, p_prev)
    res.append(("u_regularized_finite", torch.isfinite(u2).all()
                and abs(float(u2[0]) - 1.0/(math.sqrt(D)*D_MIN)) < 1e-3))
    z1 = torch.tensor([[1.0, 0.0]])
    res.append(("c_parallel", abs(float(_cos(torch.tensor([[2.0, 0.0]]), z1)[0]) - 1.0) < 1e-6))
    res.append(("c_antiparallel_relu0", float(torch.relu(_cos(torch.tensor([[-3.0, 0.0]]), z1)[0])) == 0.0))
    def machine(Q_by_t, K=4):
        cnt, t_stop = 0, K
        for t in range(2, K + 1):
            cnt = cnt + 1 if Q_by_t.get(t, 1e9) < 0.0 else 0
            if cnt >= 2:
                t_stop = t; break
        return t_stop
    res.append(("stop_after_t3", machine({2: -1.0, 3: -2.0, 4: 5.0}) == 3))
    res.append(("stop_reset_no_stop", machine({2: -1.0, 3: 5.0, 4: -1.0}) == 4))
    res.append(("no_stop_all_pass", machine({2: 1.0, 3: 1.0}) == 4))
    s = torch.tensor([1.0, -1.0]); ts = torch.tensor([2, 4])
    w = _trunc_w(s, ts, 4, 2.0)
    res.append(("w_rows_sum1", bool(torch.allclose(w.sum(1), torch.ones(2, dtype=torch.float64)))))
    res.append(("w_truncated_tail0", float(w[0, 3]) == 0.0 and float(w[0, 4]) == 0.0 and float(w[0, 2]) > 0.0))
    res.append(("w_closed_onehot", float(w[1, 0]) == 1.0 and float(w[1, 2]) == 0.0))
    S = lambda Q2, Q3: float(torch.sigmoid(torch.tensor((0.0 - Q2)/1.0))
                             * torch.sigmoid(torch.tensor((0.0 - Q3)/1.0)))
    res.append(("S_stop_high_lowQ", float(S(-5.0, -5.0)) > 0.98))
    res.append(("S_stop_low_highQ", float(S(5.0, 5.0)) < 0.02))
    npass = sum(1 for _, p in res if p)
    for n, p in res:
        print(f"  [{'PASS' if p else 'FAIL'}] {n}")
    print(f"cpu_test: {npass}/{len(res)} passed")
    return all(p for _, p in res)

# ================================================================ setup
def build_args(outdir):
    sys.argv = [
        'nac_fair_experiment.py', '--evaluate', 'True', '--batch_size', '32',
        '--test_set', 'cifar10', '--test_attack_type', 'pgd', '--test_eps', '4.0',
        '--test_numsteps', '10', '--test_stepsize', '1.0', '--method', 'null_patch',
        '--root', './data', '--dataset', 'cifar10', '--seed', '0', '--num_seeds', '1',
        '--tau_thres', '0.2', '--beta', '2.0', '--ttc_eps', '4.0',
        '--ttc_numsteps', '2', '--ttc_stepsize', '1.0', '--nac_momentum', '0.9',
        '--learnable_tau', '0.155', '--temperature', '75.0',
        '--counterattack', 'ttc', '--outdir', outdir,
    ]
    from nac_fair_experiment import parse_options
    args = parse_options()
    args.ttc_eps = args.ttc_eps / 255.
    args.ttc_stepsize = args.ttc_stepsize / 255.
    args.imagenet_root = os.path.join(args.root, 'imagenet-100', 'imagenet_folder')
    args.tinyimagenet_root = os.path.join(args.root, 'tiny-imagenet-200', 'tiny-imagenet-200')
    return args

def setup_model(args):
    from replace import clip
    from models.prompters import TokenPrompter, NullPrompter
    from utils import convert_models_to_fp32
    device = "cuda"
    model, _ = clip.load('ViT-B/32', device, jit=False, prompt_len=0)
    for p in model.parameters():
        p.requires_grad = False
    convert_models_to_fp32(model)
    model = torch.nn.DataParallel(model)
    model.eval()
    prompter = torch.nn.DataParallel(NullPrompter()).cuda()
    add_prompter = torch.nn.DataParallel(TokenPrompter(0)).cuda()
    return model, prompter, add_prompter, device

def CIFAR10_train(root):
    from torchvision.datasets import CIFAR10
    from utils import preprocess224
    return CIFAR10(root, train=True, download=False, transform=preprocess224)

def get_images(args, split, nb):
    """Returns (images, targets, text_tokens). split: 'test' | 'calib'
    (calib = CIFAR-10 train[0:9999], same preprocess224, deterministic
    order; provenance: existing E-B fresh-eval history, disclosed)."""
    from torch.utils.data import DataLoader, Subset
    from nac_fair_experiment import load_val_dataset, get_text_prompts_val
    from replace import clip
    if split == 'test':
        dataset, loader = load_val_dataset(args, 'cifar10')
    else:
        loader = DataLoader(Subset(CIFAR10_train(args.root), list(range(0, 9999))),
                            batch_size=32, shuffle=False, num_workers=2,
                            pin_memory=True)
    ims, tgs = [], []
    for i, (im, tg) in enumerate(loader):
        if nb is not None and i >= nb:
            break
        ims.append(im); tgs.append(tg)
    # CPU-resident full sets (224x224 float32: 10000 imgs ~ 6GB -- must NOT
    # live on the 8GB GPU); callers move bs=32 chunks to CUDA on demand
    X, y = torch.cat(ims), torch.cat(tgs)
    test_dataset, _ = load_val_dataset(args, 'cifar10')
    texts = get_text_prompts_val([test_dataset], ['cifar10'])[0]
    tt = __import__('replace').clip.tokenize(texts).cuda()
    return X, y, tt

def pgd_attack(model, images, targets, prompter, add_prompter, tt, eps, alpha, steps=10):
    """Zero-init PGD (deterministic; same convention as the audited gax scripts)."""
    from nac_fair_experiment import multiGPU_CLIP, clip_img_preprocessing
    delta = torch.zeros_like(images)
    for _ in range(steps):
        dg = delta.detach().requires_grad_(True)
        out = multiGPU_CLIP(None, None, None, model,
                            prompter(clip_img_preprocessing(torch.clamp(images + dg, 0, 1))),
                            text_tokens=tt, prompt_token=None, dataset_name='cifar10')[0]
        g = torch.autograd.grad(F.cross_entropy(out, targets), dg)[0]
        delta = torch.clamp(delta + alpha * torch.sign(g), -eps, eps).detach()
    return delta

def defended_acc(model, X, prompter, add_prompter, tt, targets, Delta):
    from nac_fair_experiment import multiGPU_CLIP, clip_img_preprocessing
    with torch.no_grad():
        out = multiGPU_CLIP(None, None, None, model,
                            prompter(clip_img_preprocessing(torch.clamp(X + Delta, 0, 1))),
                            text_tokens=tt, prompt_token=None, dataset_name='cifar10')[0]
        pred = out.argmax(dim=1)
        return (pred == targets).float().mean().item() * 100., pred

# ================================================================ TUG loop
def _freeze(model):
    tunable = []
    for n, p in model.module.named_parameters():
        if p.requires_grad:
            tunable.append(n); p.requires_grad = False
    return tunable

def _unfreeze(model, tunable):
    for n, p in model.module.named_parameters():
        if n in tunable:
            p.requires_grad = True

def _encode(model, prompter, add_prompter, prompt_token, imgs):
    from nac_fair_experiment import clip_img_preprocessing
    return model.module.encode_image(prompter(clip_img_preprocessing(imgs)), prompt_token)

def tug_loop(model, X, prompter, add_prompter, K=4, alpha=None, eps=None,
             tau=0.2, beta=2.0, mu=0.9, arm='gate_tug',
             theta_u=0.0, theta_q=0.0, theta_3=None, h=2, d_min=D_MIN,
             compact=False, force_stop=None, batch_gax=False, seed=0):
    """One TUG/NAC counterattack call.

    arm in {fixedK, gate, gate_u, gate_tug}:
      fixedK   : no s-gate (all-open exponential weighting), fixed K steps.
      gate     : s-gate + fixed K steps (baseline B).
      gate_u   : s-gate + u-only stopping.
      gate_tug : s-gate + full TUG (u x c).
    compact=True -> per-sample active-set execution: step 1 always runs on
    the full batch (gate decision); steps 2..K run on the shrinking open
    subset; the batch-level all-closed exit (old GAX) is included via
    batch_gax=True as the degenerate case of the per-sample logic.
    force_stop=(t_stop_tensor,) disables online stopping and replays the
    given per-sample stop step (compact-correctness protocol).

    Returns (Delta, info)."""
    device = X.device
    bs = X.shape[0]
    lo, hi = 0., 1.
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    delta = torch.zeros_like(X)
    delta.uniform_(-eps, eps)
    delta = torch.max(torch.min(delta, hi - X), lo - X)

    tunable = _freeze(model)
    prompt_token = add_prompter()
    with torch.no_grad():
        X_ori = _encode(model, prompter, add_prompter, prompt_token, X)
        X_ori_n = X_ori.norm(dim=-1)

    deltas = torch.zeros(bs, K + 1, *X.shape[1:], device=device)
    deltas[:, 0] = delta
    vel = torch.zeros_like(delta)
    scheme_sign = None
    J_prev = None; emb_prev = None; z_prev = None; p_prev = None
    cnt = None; stopped = None
    t_stop = torch.full((bs,), float(K), device=device)
    if force_stop is not None:
        # forced-mask protocol: online decisions disabled; the truncation
        # weighting replays the given stop step for every sample
        t_stop = force_stop[0].clone().to(device).float()
    u_rec = {}; c_rec = {}
    batch_exited = False
    # subset-local state (compact path, aligned with idx)
    idx = None; ds = None; vel_s = None; emb_s = None; z_s = None
    Jp_s = None; pp_s = None; cnt_s = None; tstop_s = None

    for t in range(1, K + 1):
        use_sub = compact and (t >= 2)
        if use_sub and idx.numel() == 0:
            break
        # ---- forward at the queried point p^t ----
        if use_sub:
            ds = delta_s.detach().requires_grad_(True)
            Xs = X.index_select(0, idx)
            look = Xs + ds + mu * vel_s
            ori = X_ori[idx]
        else:
            dl = delta.detach().requires_grad_(True)
            look = X + dl + mu * vel
            ori = X_ori
        att = _encode(model, prompter, add_prompter, prompt_token, look)
        J = ((att - ori) ** 2).sum(1)

        if t == 1:
            diff = torch.norm(att - ori, dim=-1) / ori.norm(dim=-1)
            scheme_sign = (tau - diff).sign()
            if arm == 'fixedK':
                scheme_sign = torch.ones_like(scheme_sign)
            if batch_gax and bool((scheme_sign > 0).sum()) == 0:
                # batch-level all-closed exit (old GAX; degenerate case of
                # the per-sample active-set logic)
                _unfreeze(model, tunable)
                return deltas[:, 0].clone(), dict(
                    batch_exited=True, frac_closed=1.0, open_frac=0.0,
                    entered_frac=0.0, stop_frac=1.0,
                    saved_iters=float(bs * K), t_stop=[0] * bs,
                    u_log={}, c_log={}, mean_iters_open=None)
            if compact:
                idx = torch.nonzero(scheme_sign > 0).flatten()
                # NOTE: subset-local delta/velocity state is captured AFTER
                # the step-1 update (post-update delta^1 / velocity), see
                # the update branch below; the anchor quantities captured
                # here are the step-1 QUERY quantities (pre-update), which
                # is the correct z^1 / J^1 / p^1 anchor semantics.
        else:
            # subset state advances are written after the update below
            pass

        # ---- TUG bookkeeping (valid from t=2) ----
        z_t = None
        over_keep = None
        if force_stop is not None and not use_sub:
            # forced-mask protocol: online decisions disabled; the truncated
            # output weighting below replays the given stop mask
            pass
        elif arm in ('gate_u', 'gate_tug') and t >= 2:
            if use_sub:
                z_t = att - emb_s
                dp = look - pp_s
                dJ = J - Jp_s
            else:
                z_t = att - emb_prev
                dp = look - p_prev
                dJ = J - J_prev
            d_rms = torch.norm(dp.flatten(1), dim=1) / SQ_D
            u = dJ / (SQ_D * torch.clamp(d_rms, min=d_min))
            # subset path: z_prev is the full-batch anchor from step 1; the
            # subset-local z^1 anchor is z_s (captured post-query at t=1)
            zp = z_s if use_sub else z_prev
            c = (z_t * zp).sum(1) / (z_t.norm(dim=1) * zp.norm(dim=1) + 1e-12)
            u_rec.setdefault(t, []).append(u.detach().tolist())
            c_rec.setdefault(t, []).append(c.detach().tolist())
            Q = u if arm == 'gate_u' else u * torch.relu(c)
            th = theta_u if arm == 'gate_u' else (theta_q if (theta_3 is None or t == 2) else theta_3)
            if use_sub:
                if force_stop is None:
                    cnt_s = cnt_s + (Q < th).float()
                    ov_s = (cnt_s >= h)
                    tstop_s = torch.where(ov_s, torch.full_like(tstop_s, float(t)), tstop_s)
                    t_stop[idx] = tstop_s
                    over_keep = ov_s
                # force_stop: online decisions disabled; the forced mask is
                # applied via `keep` in the update branch below
            else:
                if cnt is None:
                    cnt = torch.zeros(bs, device=device)
                if stopped is None:
                    stopped = torch.zeros(bs, dtype=torch.bool, device=device)
                open_active = (scheme_sign > 0) & (~stopped)
                newly = open_active & (Q < th)
                cnt = torch.where(open_active, cnt + newly.float(), torch.zeros_like(cnt))
                over = (cnt >= h) & open_active
                t_stop = torch.where(over, torch.full_like(t_stop, float(t)), t_stop)
                stopped = stopped | over
                over_keep = over
        else:
            over_keep = None

        # ---- anchors for the next step ----
        if use_sub:
            emb_s = att.detach(); z_s = z_t.detach(); Jp_s = J.detach(); pp_s = look.detach()
        else:
            emb_prev = att.detach(); J_prev = J.detach(); p_prev = look.detach()
            if t == 1:
                z_prev = (att - ori).detach()
            elif z_t is not None:
                z_prev = z_t.detach()

        # ---- NAC update (per-step fresh leaf; math identical to the
        #      published single-leaf pattern) ----
        if use_sub:
            l2 = J.sum()
            grad = torch.autograd.grad(l2, ds)[0]
            vel_s = mu * vel_s + alpha * torch.sign(grad)
            d_s = torch.clamp(ds + vel_s, min=-eps, max=eps)
            d_s = torch.max(torch.min(d_s, hi - Xs), lo - Xs)
            delta[idx] = d_s
            vel[idx] = vel_s
            deltas[idx, t] = d_s
            # shrink the active set
            if force_stop is not None:
                keep = t < force_stop[0].index_select(0, idx)
            elif over_keep is not None:
                keep = ~over_keep
            else:
                keep = torch.ones(idx.numel(), dtype=torch.bool, device=device)
            if keep.sum().item() < idx.numel():
                idx = idx[keep]
                delta_s = delta_s[keep]; vel_s = vel_s[keep]
                emb_s = emb_s[keep]; z_s = z_s[keep]; Jp_s = Jp_s[keep]
                pp_s = pp_s[keep]; cnt_s = cnt_s[keep]; tstop_s = tstop_s[keep]
            else:
                delta_s = d_s; vel_s = vel_s
        else:
            l2 = J.sum()
            grad = torch.autograd.grad(l2, dl)[0]
            vel = mu * vel + alpha * torch.sign(grad)
            d = torch.clamp(dl + vel, min=-eps, max=eps)
            delta = torch.max(torch.min(d, hi - X), lo - X)
            deltas[:, t] = delta
            if compact and t == 1:
                # capture the subset-local state AFTER the step-1 update:
                # delta_s = delta^1 (post-update), vel_s = m_1 (post-update);
                # anchor quantities (z^1, J^1, p^1) are the step-1 QUERY
                # quantities captured before the update.
                delta_s = delta[idx]
                vel_s = vel[idx]
                emb_s = att.detach()[idx]
                z_s = (att - X_ori).detach()[idx]
                Jp_s = J.detach()[idx]
                pp_s = look.detach()[idx]
                cnt_s = torch.zeros(idx.numel(), device=device)
                tstop_s = torch.full((idx.numel(),), float(K), device=device)
            # full-batch stop bookkeeping (reference path)
            if arm in ('gate_u', 'gate_tug') and t >= 2:
                pass  # handled above via over_keep (t_stop already updated)

    _unfreeze(model, tunable)

    # ---- truncated tau-weighted renormalized output ----
    if scheme_sign is None:
        scheme_sign = torch.full((bs,), -1.0, device=device)
    j = torch.arange(K + 1, device=device).float().view(1, -1)
    w = torch.exp(scheme_sign.view(-1, 1).detach() * j * beta)
    w = w * (j <= t_stop.view(-1, 1)).float()
    hard = torch.zeros_like(w); hard[:, 0] = 1.
    w = torch.where((scheme_sign.view(-1) <= 0).view(-1, 1), hard, w)
    w = w / w.sum(dim=1, keepdim=True)
    Delta = (w.view(bs, K + 1, 1, 1, 1) * deltas).sum(dim=1)
    open_mask = scheme_sign > 0
    return Delta, dict(batch_exited=batch_exited,
                       frac_closed=1.0 - float(open_mask.float().mean()),
                       open_frac=float(open_mask.float().mean()),
                       entered_frac=float(open_mask.float().mean()),
                       stop_frac=float((t_stop < K).float().mean()),
                       saved_iters=float(torch.clamp(K - t_stop, min=0).sum().item()),
                       t_stop=t_stop.tolist(),
                       mean_iters_open=(float(t_stop[open_mask].float().mean())
                                        if bool(open_mask.any()) else None),
                       u_log=u_rec, c_log=c_rec)

# ================================================================ modes
def load_thresholds():
    p = os.path.join(TUG_DIR, 'tug_thresholds.json')
    if not os.path.exists(p):
        raise FileNotFoundError('results/tug/tug_thresholds.json not found -- '
                                'run calibrate, freeze thresholds, commit, then retry.')
    return json.load(open(p))

def mode_functional(args, model, prompter, add_prompter):
    """n=32; compact-correctness with a forced stop mask (TEST-ONLY theta=0)."""
    X, y, tt = get_images(args, 'test', nb=1)
    X, y = X[:32].cuda(), y[:32].cuda()
    X_adv = torch.clamp(X + pgd_attack(model, X, y, prompter, add_prompter, tt,
                                       4/255., 1/255.), 0, 1)
    ref, info = tug_loop(model, X_adv, prompter, add_prompter, K=4,
                         alpha=1/255., eps=4/255., arm='gate_tug',
                         theta_u=TEST_ONLY_THETA, theta_q=TEST_ONLY_THETA,
                         compact=False, seed=0)
    comp, _ = tug_loop(model, X_adv, prompter, add_prompter, K=4,
                       alpha=1/255., eps=4/255., arm='gate_tug',
                       theta_u=TEST_ONLY_THETA, theta_q=TEST_ONLY_THETA,
                       compact=True, force_stop=(torch.tensor(info['t_stop']).cuda(),),
                       seed=0)
    md = float((comp - ref).abs().max())
    _, pr = defended_acc(model, X_adv, prompter, add_prompter, tt, y, ref)
    _, pc = defended_acc(model, X_adv, prompter, add_prompter, tt, y, comp)
    # anchor: arm 'gate' must reproduce the published nac_counterattack bit-exactly
    from nac_fair_experiment import nac_counterattack
    gate_d, _ = tug_loop(model, X_adv, prompter, add_prompter, K=4,
                         alpha=1/255., eps=4/255., arm='gate', compact=False, seed=0)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    refnac = nac_counterattack(model, X_adv, prompter, add_prompter,
                               nac_momentum=0.9, alpha=1/255., attack_iters=4,
                               norm='l_inf', epsilon=4/255., tau_thres=0.2,
                               beta=2.0, clip_visual=None)
    anchor = float((gate_d - refnac).abs().max())
    out = dict(mode='functional', n=32, theta=TEST_ONLY_THETA,
               compact_max_diff=md, pred_agree=bool((pr == pc).all()),
               anchor_max_diff=anchor, anchor_ok=(anchor == 0.0),
               stop_frac=info['stop_frac'],
               ok=bool(md <= 1e-6 and (pr == pc).all().item() and anchor == 0.0))
    # forced non-trivial stop mask (every sample stops after t=3): verifies
    # the TUG-stopped trajectory compaction, not just gate-closed removal
    forced = torch.full((X_adv.shape[0],), 3.0).cuda()
    ref_f, _ = tug_loop(model, X_adv, prompter, add_prompter, K=4,
                        alpha=1/255., eps=4/255., arm='gate_tug',
                        theta_u=TEST_ONLY_THETA, theta_q=TEST_ONLY_THETA,
                        compact=False, force_stop=(forced,), seed=0)
    comp_f, _ = tug_loop(model, X_adv, prompter, add_prompter, K=4,
                         alpha=1/255., eps=4/255., arm='gate_tug',
                         theta_u=TEST_ONLY_THETA, theta_q=TEST_ONLY_THETA,
                         compact=True, force_stop=(forced,), seed=0)
    md_f = float((comp_f - ref_f).abs().max())
    _, prf = defended_acc(model, X_adv, prompter, add_prompter, tt, y, ref_f)
    _, pcf = defended_acc(model, X_adv, prompter, add_prompter, tt, y, comp_f)
    out['forced_t3_max_diff'] = md_f
    out['forced_t3_pred_agree'] = bool((prf == pcf).all().item())
    out['ok'] = bool(out['ok'] and md_f <= 1e-6 and out['forced_t3_pred_agree'])
    os.makedirs(TUG_DIR, exist_ok=True)
    json.dump(out, open(os.path.join(TUG_DIR, 'functional.json'), 'w'), indent=2)
    print(json.dumps(out, indent=2))
    return out['ok']

def mode_smoke(args, model, prompter, add_prompter):
    """n=256 in bs=32 chunks (same batching as calibrate); four arms, stop
    stats, per-batch peak VRAM, compact check (TEST-ONLY theta=0)."""
    bs = 32
    X, y, tt = get_images(args, 'test', nb=8)
    adv_chunks = []
    for i in range(0, X.shape[0], bs):
        xc, yc = X[i:i+bs].cuda(), y[i:i+bs].cuda()
        adv_chunks.append(torch.clamp(xc + pgd_attack(model, xc, yc, prompter,
                                                      add_prompter, tt,
                                                      4/255., 1/255.), 0, 1).cpu())
    X_adv = torch.cat(adv_chunks, 0)
    n = int(X.shape[0])
    out = dict(mode='smoke', n=n, batch_size=bs, theta=TEST_ONLY_THETA, K=4,
               attack='zero-init PGD-10 eps=4/255 alpha=1/255 (paired across arms)',
               arms={}, vram_mb=0.)
    for arm in ['fixedK', 'gate', 'gate_u', 'gate_tug']:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        acc_sum = 0.; saved = 0.; stop_sum = 0.; open_sum = 0.; mios = []
        for i in range(0, n, bs):
            xb, yb = X_adv[i:i+bs].cuda(), y[i:i+bs].cuda()
            d, info = tug_loop(model, xb, prompter, add_prompter, K=4,
                               alpha=1/255., eps=4/255., arm=arm,
                               theta_u=TEST_ONLY_THETA, theta_q=TEST_ONLY_THETA,
                               compact=False, seed=0)
            acc, _ = defended_acc(model, xb, prompter, add_prompter, tt, yb, d)
            acc_sum += acc * xb.shape[0]
            saved += info['saved_iters']
            stop_sum += info['stop_frac'] * xb.shape[0]
            open_sum += info['open_frac'] * xb.shape[0]
            if info['mean_iters_open'] is not None:
                mios.append(info['mean_iters_open'])
        acc = acc_sum / n
        vram = torch.cuda.max_memory_allocated() / 1024**2
        out['arms'][arm] = dict(acc=round(acc, 2), open_frac=round(open_sum / n, 4),
                                stop_frac=round(stop_sum / n, 4),
                                saved_iters=saved,
                                mean_iters_open=(sum(mios) / len(mios)) if mios else None,
                                vram_mb=round(vram, 1), secs=round(time.time()-t0, 1))
        out['vram_mb'] = max(out['vram_mb'], vram)
        print(f"  {arm:<9} acc={acc:.2f} stop={stop_sum / n:.3f} "
              f"saved={saved:.0f} vram={vram:.0f}MB", flush=True)
    # compact correctness check, chunked identically (per-chunk forced mask)
    md = 0.; agree = True
    for i in range(0, n, bs):
        xb, yb = X_adv[i:i+bs].cuda(), y[i:i+bs].cuda()
        ref, info = tug_loop(model, xb, prompter, add_prompter, K=4,
                             alpha=1/255., eps=4/255., arm='gate_tug',
                             theta_u=TEST_ONLY_THETA, theta_q=TEST_ONLY_THETA,
                             compact=False, seed=0)
        comp, _ = tug_loop(model, xb, prompter, add_prompter, K=4,
                           alpha=1/255., eps=4/255., arm='gate_tug',
                           theta_u=TEST_ONLY_THETA, theta_q=TEST_ONLY_THETA,
                           compact=True, force_stop=(torch.tensor(info['t_stop']).cuda(),),
                           seed=0)
        md = max(md, float((comp - ref).abs().max()))
        _, pr = defended_acc(model, xb, prompter, add_prompter, tt, yb, ref)
        _, pc = defended_acc(model, xb, prompter, add_prompter, tt, yb, comp)
        agree = agree and bool((pr == pc).all().item())
    out['compact_max_diff'] = md
    out['compact_pred_agree'] = agree
    out['ok'] = bool(md <= 1e-6 and agree and out['vram_mb'] < 6500)
    os.makedirs(TUG_DIR, exist_ok=True)
    json.dump(out, open(os.path.join(TUG_DIR, 'smoke.json'), 'w'), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != 'arms'}, indent=2))
    return out['ok']

def mode_calibrate(args, model, prompter, add_prompter):
    """Calibration on train[0:9999] (existing E-B fresh-eval history, disclosed).
    Distribution pass (no stopping) -> theta decision -> timing pass with the
    proposed theta -> S_cal with paired bootstrap CI. Freezing is manual:
    the owner commits results/tug/tug_thresholds.json."""
    K = 4
    X, y, tt = get_images(args, 'calib', nb=None)
    # chunked adversarial generation: pgd_attack on the full 9999-image tensor
    # OOMs on the 8GB card (224x224 float32 x 9999 ~ 6GB); pgd_attack is
    # zero-init deterministic, so bs=32 chunks are per-sample identical to the
    # single-batch computation. X_adv is filled in place on CPU (peak RAM
    # ~12GB: X + X_adv), then X is freed.
    n_calib = int(X.shape[0])
    X_adv = torch.empty(n_calib, *X.shape[1:])
    for i in range(0, n_calib, 32):
        xc, yc = X[i:i+32].cuda(), y[i:i+32].cuda()
        X_adv[i:i+32] = torch.clamp(xc + pgd_attack(model, xc, yc, prompter,
                                                    add_prompter, tt,
                                                    4/255., 1/255.), 0, 1).cpu()
    del X, y
    # ---- distribution pass (theta=-1e9: no stopping) ----
    u_by_t, c_by_t = {2: [], 3: []}, {2: [], 3: []}
    bs = 32
    for i in range(0, X_adv.shape[0], bs):
        d, info = tug_loop(model, X_adv[i:i+bs].cuda(), prompter, add_prompter,
                           K=K, alpha=1/255., eps=4/255., arm='gate_tug',
                           theta_u=-1e9, theta_q=-1e9, compact=False, seed=0)
        for t in (2, 3):
            # u_log/c_log are per-step lists of per-batch value lists -> flatten
            for uvals, cvals in zip(info['u_log'].get(t, []),
                                    info['c_log'].get(t, [])):
                u_by_t[t].extend(uvals)
                c_by_t[t].extend(cvals)
    Q2 = torch.tensor([u * max(0., c) for u, c in zip(u_by_t[2], c_by_t[2])])
    Q3 = torch.tensor([u * max(0., c) for u, c in zip(u_by_t[3], c_by_t[3])])
    grid = [0.2, 0.3, 0.4, 0.5]
    q = lambda v, p: float(torch.quantile(v, p))
    med_diff = abs(float(Q2.median()) - float(Q3.median()))
    pooled_iqr = float(torch.quantile(torch.cat([Q2, Q3]), .75) -
                       torch.quantile(torch.cat([Q2, Q3]), .25))
    use_independent = bool(med_diff > 0.5 * pooled_iqr)
    theta_2 = q(Q2, 0.3); theta_3 = q(Q3, 0.3); theta_Q = q(torch.cat([Q2, Q3]), 0.3)
    # ---- timing pass with the PROPOSED theta (realistic stop rates) ----
    # batches pre-uploaded to CUDA so H2D transfer is outside the timed window
    Xs = [X_adv[i:i+bs].cuda() for i in range(0, 256, bs)]
    kw_tug = (dict(theta_u=0.0, theta_q=theta_2, theta_3=theta_3)
              if use_independent else dict(theta_u=0.0, theta_q=theta_Q))
    groups = {}
    for gname, kw in [('B', dict(arm='gate', compact=False, batch_gax=False)),
                      ('B+GAX', dict(arm='gate', compact=False, batch_gax=True)),
                      ('D-mask', dict(arm='gate_tug', compact=False, batch_gax=True)),
                      ('D-compact', dict(arm='gate_tug', compact=True, batch_gax=True))]:
        per_batch = []
        for r in range(3):
            for xb in Xs:
                torch.cuda.synchronize(); t0 = time.time()
                tug_loop(model, xb, prompter, add_prompter, K=K,
                         alpha=1/255., eps=4/255., seed=0, **kw_tug, **kw)
                torch.cuda.synchronize()
                per_batch.append(time.time() - t0)
        reps = [per_batch[r*8:(r+1)*8] for r in range(3)]
        groups[gname] = [sorted(v)[1] for v in zip(*reps)]
    def saving(num, den):
        stats = [1 - a/b for a, b in zip(num, den)]
        g = torch.Generator().manual_seed(0)
        n = len(stats); boots = []
        for _ in range(2000):
            ii = torch.randint(0, n, (n,), generator=g).tolist()
            boots.append(sum(stats[i] for i in ii)/n)
        return dict(mean=round(sum(stats)/n, 4), ci_lo=round(sorted(boots)[50], 4),
                    measurable=bool(sorted(boots)[50] > 0))
    out = dict(mode='calibrate', n_calib=n_calib, K=K,
               provenance='CIFAR-10 train[0:9999]; existing E-B fresh-eval history, disclosed',
               Q2_median=float(Q2.median()), Q3_median=float(Q3.median()),
               median_diff=round(med_diff, 6), pooled_iqr=round(pooled_iqr, 6),
               use_independent_thresholds=use_independent,
               proposed=dict(theta_Q=theta_Q, theta_2=theta_2, theta_3=theta_3,
                             T_s2=float((torch.quantile(Q2, .75)-torch.quantile(Q2, .25))/10),
                             T_s3=float((torch.quantile(Q3, .75)-torch.quantile(Q3, .25))/10),
                             d_min=D_MIN, h=2),
               timing_groups={k: [round(x, 3) for x in v] for k, v in groups.items()},
               S_cal_total=saving(groups['D-compact'], groups['B']),
               S_cal_incremental=saving(groups['D-compact'], groups['B+GAX']),
               note='freezing is manual: owner commits tug_thresholds.json')
    os.makedirs(TUG_DIR, exist_ok=True)
    json.dump(out, open(os.path.join(TUG_DIR, 'tug_calibration.json'), 'w'), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != 'timing_groups'}, indent=2))
    return True

def mode_gt(args, model, prompter, add_prompter, which):
    """Official-test gates. Requires the frozen thresholds file."""
    th = load_thresholds()
    K = 4
    os.makedirs(TUG_DIR, exist_ok=True)
    results = dict(mode=which, K=K, thresholds=th, arms={})

    # CPU-resident test set (224x224 float32 x 10000 ~ 6GB: must not be a GPU
    # tensor); streamed to CUDA in bs=32 chunks everywhere below
    X, y, tt = get_images(args, 'test', nb=None)

    adv_cache = {}
    def adv_cache_get(eps_att, alpha_att):
        """Chunked zero-init PGD generation, cached by (eps, alpha) on CPU.
        The attack is zero-init deterministic, so bs=32 chunks are per-sample
        identical to the single-batch computation and reusable across
        arms/seeds. Caller should pop the entry once a config is finished
        (RAM budget: 23.8GB total)."""
        key = (eps_att, alpha_att)
        if key not in adv_cache:
            chunks = []
            for i in range(0, X.shape[0], 32):
                xc, yc = X[i:i+32].cuda(), y[i:i+32].cuda()
                chunks.append(torch.clamp(
                    xc + pgd_attack(model, xc, yc, prompter, add_prompter, tt,
                                    eps_att, alpha_att), 0, 1).cpu())
            adv_cache[key] = torch.cat(chunks, 0)
        return adv_cache[key]

    def theta_kwargs(arm):
        if arm == 'gate_u':
            return dict(theta_u=th['theta_u'], theta_q=0.0, theta_3=None)
        if th.get('use_independent_thresholds'):
            return dict(theta_u=0.0, theta_q=th['theta_2'], theta_3=th['theta_3'])
        return dict(theta_u=0.0, theta_q=th['theta_Q'], theta_3=None)

    def run_arm(arm, seed, eps_att, alpha_att, clean=False):
        X_adv = X if clean else adv_cache_get(eps_att, alpha_att)
        kw = theta_kwargs(arm) if arm in ('gate_u', 'gate_tug') else dict(
            theta_u=0.0, theta_q=0.0, theta_3=None)
        accs, cov = [], dict(frac_closed=0., entered_frac=0., stop_frac=0.,
                             saved_iters=0., mean_iters_open=None)
        open_iters, n_open = [], 0
        for i in range(0, X_adv.shape[0], 32):
            xb, yb = X_adv[i:i+32].cuda(), y[i:i+32].cuda()
            d, info = tug_loop(model, xb, prompter, add_prompter,
                               K=K, alpha=1/255., eps=4/255., arm=arm, seed=seed, **kw)
            acc, _ = defended_acc(model, xb, prompter, add_prompter, tt, yb, d)
            accs.append(acc)
            cov['frac_closed'] += info['frac_closed']
            cov['entered_frac'] += info['entered_frac']
            cov['stop_frac'] += info['stop_frac']
            cov['saved_iters'] += info['saved_iters']
            if info['mean_iters_open'] is not None:
                open_iters.append(info['mean_iters_open']); n_open += 1
        n_b = len(accs)
        cov = {k: round(v/n_b, 4) for k, v in cov.items() if isinstance(v, float)}
        cov['mean_iters_open'] = round(sum(open_iters)/n_open, 3) if n_open else None
        return dict(acc=round(sum(accs)/n_b, 2), accs=[round(a, 2) for a in accs],
                    coverage=cov, n=int(X_adv.shape[0]))

    if which == 'gt1':
        for seed in (0, 1, 2):
            for arm in ['fixedK', 'gate', 'gate_u', 'gate_tug']:
                r = run_arm(arm, seed, 4/255., 1/255.)
                results['arms'].setdefault(arm, {})[f'seed{seed}'] = r
                print(f"  gt1 seed{seed} {arm:<9} acc={r['acc']:.2f} "
                      f"stop={r['coverage']['stop_frac']:.3f}", flush=True)
        adv_cache.pop((4/255., 1/255.), None)   # release ~6GB CPU cache
    elif which == 'gt2':
        for eps_att, alpha_att, name in [(1/255., 1/255., 'eps1_ttcproto'),
                                         (2/255., 1/255., 'eps2_ttcproto'),
                                         (1/255., 1/255./4, 'eps1_std'),
                                         (2/255., 2/255./4, 'eps2_std')]:
            for arm in ['gate', 'gate_tug']:
                r = run_arm(arm, 0, eps_att, alpha_att)
                results['arms'].setdefault(arm, {})[name] = r
                print(f"  gt2 {name} {arm:<9} acc={r['acc']:.2f} "
                      f"entered={r['coverage']['entered_frac']:.3f}", flush=True)
            adv_cache.pop((eps_att, alpha_att), None)   # one config cached at a time
    elif which == 'gt3':
        for seed in (0, 1, 2):
            for arm in ['gate', 'gate_tug']:
                r = run_arm(arm, seed, None, None, clean=True)
                results['arms'].setdefault(arm, {})[f'seed{seed}'] = r
                print(f"  gt3 seed{seed} {arm:<9} clean_defended={r['acc']:.2f}",
                      flush=True)
    elif which == 'gt4':
        # 256-image timing set, pre-uploaded in CUDA chunks (H2D outside the
        # timed window)
        adv_chunks = []
        for i in range(0, 256, 32):
            xc, yc = X[i:i+32].cuda(), y[i:i+32].cuda()
            adv_chunks.append(torch.clamp(xc + pgd_attack(model, xc, yc, prompter,
                                                          add_prompter, tt,
                                                          4/255., 1/255.), 0, 1))
        Xs = adv_chunks
        groups = {}
        for gname, kw in [('B', dict(arm='gate', compact=False, batch_gax=False)),
                          ('B+GAX', dict(arm='gate', compact=False, batch_gax=True)),
                          ('D-mask', dict(arm='gate_tug', compact=False, batch_gax=True)),
                          ('D-compact', dict(arm='gate_tug', compact=True, batch_gax=True))]:
            per_batch = []
            for r in range(3):
                for xb in Xs:
                    torch.cuda.synchronize(); t0 = time.time()
                    tug_loop(model, xb, prompter, add_prompter, K=K,
                             alpha=1/255., eps=4/255., seed=0, **theta_kwargs('gate_tug'), **kw)
                    torch.cuda.synchronize()
                    per_batch.append(time.time() - t0)
            reps = [per_batch[r*8:(r+1)*8] for r in range(3)]
            groups[gname] = [sorted(v)[1] for v in zip(*reps)]
        def saving(num, den):
            stats = [1 - a/b for a, b in zip(num, den)]
            g = torch.Generator().manual_seed(0)
            boots = []
            for _ in range(2000):
                ii = torch.randint(0, len(stats), (len(stats),), generator=g).tolist()
                boots.append(sum(stats[i] for i in ii)/len(stats))
            return dict(mean=round(sum(stats)/len(stats), 4),
                        ci_lo=round(sorted(boots)[50], 4))
        results['S_total'] = saving(groups['D-compact'], groups['B'])
        results['S_incremental'] = saving(groups['D-compact'], groups['B+GAX'])
        results['S_target_total'] = round(0.5 * th['S_cal_total']['mean'], 4)
        results['S_target_incremental'] = round(0.5 * th['S_cal_incremental']['mean'], 4)
        results['timing_groups'] = {k: [round(x, 3) for x in v] for k, v in groups.items()}
        print(json.dumps({k: v for k, v in results.items() if k != 'arms'}, indent=2))
    path = os.path.join(TUG_DIR, f'{which}.json')
    json.dump(results, open(path, 'w'), indent=2)
    print('saved ->', path)
    return True

# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True,
                    choices=['cpu_test', 'functional', 'smoke', 'calibrate',
                             'gt1', 'gt2', 'gt3', 'gt4'])
    my, _ = ap.parse_known_args()

    if my.mode == 'cpu_test':
        sys.exit(0 if run_cpu_test() else 1)

    args = build_args(os.path.join('results', 'tug'))
    model, prompter, add_prompter, device = setup_model(args)
    if my.mode == 'functional':
        ok = mode_functional(args, model, prompter, add_prompter)
    elif my.mode == 'smoke':
        ok = mode_smoke(args, model, prompter, add_prompter)
    elif my.mode == 'calibrate':
        ok = mode_calibrate(args, model, prompter, add_prompter)
    elif my.mode in ('gt1', 'gt2', 'gt3', 'gt4'):
        ok = mode_gt(args, model, prompter, add_prompter, my.mode)
    sys.exit(0 if ok else 1)

if __name__ == '__main__':
    main()
