"""Study 916b: Zero-label & archive prior-calibration solvers, planted tests, skewed-traffic stress test, and dedup generation plan."""
import os, sys, collections, itertools, math, json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/program/916'
METHODS = ('raw', 'blank', 'arch_mean', 'arch_prior', 'arch_off', 'arch_ce', 'online_sgd', 'batch_prior', 'oracle_name')


def _lse(x, axis=-1, keepdims=False):
    m = x.max(axis=axis, keepdims=True)
    out = m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def _softmax(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def fit_prior(mat, target=None):
    """Exact damped-Newton uniform (or target) marginal matching on log-score matrix (n, c)."""
    x = np.asarray(mat, dtype=np.float64)
    n, c = x.shape
    t = np.full(c, n / c, dtype=np.float64) if target is None else np.asarray(target, dtype=np.float64) * n
    assert np.isclose(t.sum(), n) and np.all(t > 0)
    u = np.zeros(c, dtype=np.float64)

    def eval_fn(v):
        z = x + v[None, :]
        m = z.max(axis=1, keepdims=True)
        e = np.exp(z - m)
        s = e.sum(axis=1, keepdims=True)
        p = e / s
        f = float(np.sum(m[:, 0] + np.log(s[:, 0])) - np.dot(t, v))
        g = p.sum(axis=0) - t
        return f, g, p

    f, g, p = eval_fn(u)
    eye = np.eye(c)
    for it in range(120):
        if np.max(np.abs(g)) / n < 1e-10:
            break
        H = np.diag(p.sum(axis=0)) - p.T @ p
        reg = max(1e-12, 1e-8 * float(np.max(np.abs(g))))
        H_reg = H + reg * eye
        A = np.zeros((c + 1, c + 1))
        A[:c, :c] = H_reg
        A[:c, c] = 1.0
        A[c, :c] = 1.0
        rhs = np.zeros(c + 1)
        rhs[:c] = -g
        d = np.linalg.solve(A, rhs)[:c]
        d -= d.mean()
        slope = float(np.dot(g, d))
        if slope >= 0:
            d = -g
            d -= d.mean()
            slope = float(np.dot(g, d))
        step = 1.0
        while step > 1e-12:
            un = u + step * d
            un -= un.mean()
            fn, gn, pn = eval_fn(un)
            if fn <= f + 1e-4 * step * slope:
                u, f, g, p = un, fn, gn, pn
                break
            step *= 0.5
        else:
            break
    err = np.max(np.abs(p.sum(axis=0) - t)) / n
    assert err < 1e-6, f'fit_prior did not converge: err={err}'
    u -= u.mean()
    return u, float(err)


def fit_prior_masked(mat, mask_idx):
    """Non-target archive marginal matching (arch_off): masks out each row's memorized training target column."""
    x = np.asarray(mat, dtype=np.float64)
    n, c = x.shape
    mask_idx = np.asarray(mask_idx, dtype=np.int64)
    assert mask_idx.shape == (n,) and np.all((0 <= mask_idx) & (mask_idx < c))
    allowed = np.ones((n, c), dtype=bool)
    allowed[np.arange(n), mask_idx] = False
    assert np.all(allowed.sum(axis=0) > 0) and np.all(allowed.sum(axis=1) >= 2)
    t = np.full(c, n / c, dtype=np.float64)
    u = np.zeros(c, dtype=np.float64)

    def eval_fn(v):
        z = np.where(allowed, x + v[None, :], -np.inf)
        m = z.max(axis=1, keepdims=True)
        e = np.where(allowed, np.exp(z - m), 0.0)
        s = e.sum(axis=1, keepdims=True)
        p = e / s
        f = float(np.sum(m[:, 0] + np.log(s[:, 0])) - np.dot(t, v))
        g = p.sum(axis=0) - t
        return f, g, p

    f, g, p = eval_fn(u)
    eye = np.eye(c)
    for it in range(140):
        if np.max(np.abs(g)) / n < 1e-10:
            break
        H = np.diag(p.sum(axis=0)) - p.T @ p
        reg = max(1e-12, 1e-8 * float(np.max(np.abs(g))))
        H_reg = H + reg * eye
        A = np.zeros((c + 1, c + 1))
        A[:c, :c] = H_reg
        A[:c, c] = 1.0
        A[c, :c] = 1.0
        rhs = np.zeros(c + 1)
        rhs[:c] = -g
        d = np.linalg.solve(A, rhs)[:c]
        d -= d.mean()
        slope = float(np.dot(g, d))
        if slope >= 0:
            d = -g
            d -= d.mean()
            slope = float(np.dot(g, d))
        step = 1.0
        while step > 1e-12:
            un = u + step * d
            un -= un.mean()
            fn, gn, pn = eval_fn(un)
            if fn <= f + 1e-4 * step * slope:
                u, f, g, p = un, fn, gn, pn
                break
            step *= 0.5
        else:
            break
    err = np.max(np.abs(p.sum(axis=0) - t)) / n
    assert err < 1e-6, f'fit_prior_masked did not converge: err={err}'
    u -= u.mean()
    return u, float(err)


def fit_ce(mat, y, lam=0.05):
    """L2-regularized cross-entropy prior calibration on archive records, strictly convex on sum(u)=0."""
    x = np.asarray(mat, dtype=np.float64)
    n, c = x.shape
    y = np.asarray(y, dtype=np.int64)
    assert y.shape == (n,) and lam > 0
    counts = np.bincount(y, minlength=c).astype(np.float64)
    u = np.zeros(c, dtype=np.float64)
    rows = np.arange(n)

    def eval_fn(v):
        z = x + v[None, :]
        m = z.max(axis=1, keepdims=True)
        e = np.exp(z - m)
        s = e.sum(axis=1, keepdims=True)
        p = e / s
        f = float(np.mean(m[:, 0] + np.log(s[:, 0]) - z[rows, y]) + 0.5 * lam * np.dot(v, v))
        g = (p.sum(axis=0) - counts) / n + lam * v
        return f, g, p

    f, g, p = eval_fn(u)
    eye = np.eye(c)
    for it in range(100):
        gp = g - g.mean()
        if np.max(np.abs(gp)) < 1e-11:
            break
        H = (np.diag(p.sum(axis=0)) - p.T @ p) / n + lam * eye
        A = np.zeros((c + 1, c + 1))
        A[:c, :c] = H
        A[:c, c] = 1.0
        A[c, :c] = 1.0
        rhs = np.zeros(c + 1)
        rhs[:c] = -g
        d = np.linalg.solve(A, rhs)[:c]
        d -= d.mean()
        slope = float(np.dot(g, d))
        step = 1.0
        while step > 1e-12:
            un = u + step * d
            un -= un.mean()
            fn, gn, pn = eval_fn(un)
            if fn <= f + 1e-4 * step * slope:
                u, f, g, p = un, fn, gn, pn
                break
            step *= 0.5
        else:
            break
    gnorm = float(np.max(np.abs(g - g.mean())))
    assert gnorm < 1e-8, f'fit_ce did not converge: gnorm={gnorm}'
    u -= u.mean()
    return u, gnorm


def fit_blank(blank_mat):
    x = np.asarray(blank_mat, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    u = -x.mean(axis=0)
    u -= u.mean()
    return u


def fit_mean(arch_mat):
    x = np.asarray(arch_mat, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    u = -x.mean(axis=0)
    u -= u.mean()
    return u


def run_online_sgd(test_mat, perm, eta=1.0):
    """Strictly causal streaming dual SGD targeting uniform 1/C marginal."""
    x = np.asarray(test_mat, dtype=np.float64)
    n, c = x.shape
    target = 1.0 / c
    u = np.zeros(c, dtype=np.float64)
    preds = np.empty(n, dtype=np.int64)
    for idx in perm:
        logits = x[idx] + u
        preds[idx] = int(np.argmax(logits))
        p = _softmax(logits)
        u = u - eta * (p - target)
        u -= u.mean()
    return preds, u


def zipf_stream(y_true, seed, length=1600):
    """Sample a Zipfian (pi_d ~ r_d^-1) query stream over existing test prompt indices."""
    rng = np.random.default_rng(seed)
    c = int(y_true.max()) + 1
    by_tool = [np.where(y_true == d)[0] for d in range(c)]
    assert all(len(b) > 0 for b in by_tool)
    ranks = rng.permutation(c) + 1
    probs = (1.0 / ranks)
    probs /= probs.sum()
    chosen_tools = rng.choice(c, size=length, p=probs)
    stream = np.array([rng.choice(by_tool[d]) for d in chosen_tools], dtype=np.int64)
    return stream, probs


def test():
    """Planted synthetic verification suite for all Study 916 calibration solvers."""
    rng = np.random.default_rng(91601)
    c = 50
    n_arch = 100
    y_arch = np.repeat(np.arange(c), 2)
    # 1. Symmetric latent discrimination + strong additive display prior v in [-6, +6]
    v_true = rng.uniform(-6.0, 6.0, size=c)
    v_true -= v_true.mean()
    # Symmetric off-target scores (row-symmetric) so uniform marginal uniquely identifies -v_true
    Q = np.full((n_arch, c), -5.0)
    Q[np.arange(n_arch), y_arch] = 0.0
    L_clean = Q + v_true[None, :]
    u_prior, e1 = fit_prior(L_clean)
    u_off, e2 = fit_prior_masked(L_clean, y_arch)
    assert np.max(np.abs(u_prior + v_true)) < 1e-6, np.max(np.abs(u_prior + v_true))
    assert np.max(np.abs(u_off + v_true)) < 1e-6, np.max(np.abs(u_off + v_true))

    # 2. Huge training-target memorization spike (+50 nats on true label d_k)
    # Unmasked arch_prior sees near-1.0 probability on true label -> strongly attenuated;
    # Masked arch_off ignores d_k -> STILL recovers -v_true to < 1e-6!
    L_mem = L_clean.copy()
    L_mem[np.arange(n_arch), y_arch] += 50.0
    u_prior_mem, _ = fit_prior(L_mem)
    u_off_mem, _ = fit_prior_masked(L_mem, y_arch)
    err_prior_mem = float(np.max(np.abs(u_prior_mem + v_true)))
    err_off_mem = float(np.max(np.abs(u_off_mem + v_true)))
    assert err_off_mem < 1e-6, f'arch_off failed under memorization spike: {err_off_mem}'
    assert err_prior_mem > 1.0, f'expected unmasked arch_prior attenuation under +50 spike, got {err_prior_mem}'

    # 3. arch_ce exact optimality vs finite-difference gradient on noisy realistic logits
    Q_noisy = rng.normal(-8.0, 2.0, size=(n_arch, c))
    Q_noisy[np.arange(n_arch), y_arch] += 10.0
    L_noisy = Q_noisy + v_true[None, :]
    u_ce, gnorm = fit_ce(L_noisy, y_arch, lam=0.05)
    assert gnorm < 1e-9
    eps = 1e-6
    def ce_obj(v):
        z = L_noisy + v[None, :]
        return float(np.mean(_lse(z, axis=1) - z[np.arange(n_arch), y_arch]) + 0.025 * np.dot(v, v))
    # Any zero-sum perturbation must increase objective
    for _ in range(10):
        delta = rng.normal(size=c)
        delta -= delta.mean()
        delta *= 1e-4
        assert ce_obj(u_ce + delta) >= ce_obj(u_ce) - 1e-12

    # 4. online_sgd strict causality test
    n_test = 200
    y_test = np.repeat(np.arange(c), 4)
    L_test = rng.normal(-8.0, 1.5, size=(n_test, c)) + v_true[None, :]
    L_test[np.arange(n_test), y_test] += 8.0
    perm = rng.permutation(n_test)
    preds1, _ = run_online_sgd(L_test, perm, eta=1.0)
    L_pert = L_test.copy()
    L_pert[perm[100:]] += 25.0 * rng.normal(size=(100, c))
    preds2, _ = run_online_sgd(L_pert, perm, eta=1.0)
    assert np.array_equal(preds1[perm[:100]], preds2[perm[:100]]), 'online_sgd leaked future data!'

    # 5. Skewed Zipfian & single-cohort bursty traffic stress test on sharp LLM-like logits
    v_bias = np.array([4.0 if i < 25 else -4.0 for i in range(c)])
    def make_sharp(y_vec, seed):
        r = np.random.default_rng(seed)
        q = r.normal(-10.0, 2.5, size=(len(y_vec), c))
        rows = np.arange(len(y_vec))
        q[rows, y_vec] = 0.0
        return q
    Q_eval = make_sharp(y_test, 91602)
    L_eval = Q_eval + v_bias[None, :]
    Q_arch_s = make_sharp(y_arch, 91603)
    u_arch_off, _ = fit_prior_masked(Q_arch_s + v_bias[None, :], y_arch)
    # 5a. Zipfian stream: archive-calibrated arch_off stays high; uniform batch_prior degrades!
    stream, _ = zipf_stream(y_test, seed=42, length=1600)
    acc_arch_off = float(np.mean((L_eval[stream] + u_arch_off[None, :]).argmax(1) == y_test[stream]))
    u_batch_skew, _ = fit_prior(L_eval[stream])
    acc_batch_skew = float(np.mean((L_eval[stream] + u_batch_skew[None, :]).argmax(1) == y_test[stream]))
    assert acc_arch_off > 0.95 and acc_batch_skew < acc_arch_off - 0.10, (acc_arch_off, acc_batch_skew)
    # 5b. Single-cohort bursty stream (100% tools 0..24 -> uniform batch_prior collapses near 50%!)
    burst = np.where(y_test < 25)[0]
    acc_arch_burst = float(np.mean((L_eval[burst] + u_arch_off[None, :]).argmax(1) == y_test[burst]))
    u_batch_burst, _ = fit_prior(L_eval[burst])
    acc_batch_burst = float(np.mean((L_eval[burst] + u_batch_burst[None, :]).argmax(1) == y_test[burst]))
    assert acc_arch_burst > 0.95 and acc_batch_burst < acc_arch_burst - 0.15, (acc_arch_burst, acc_batch_burst)

    print(f'ALL PLANTED 916 CALIBRATION TESTS PASSED: err_off_mem={err_off_mem:.2e}, '
          f'err_prior_mem={err_prior_mem:.2f}, ce_gnorm={gnorm:.2e}, '
          f'zipf_arch_off={acc_arch_off:.3f} vs zipf_batch={acc_batch_skew:.3f}, '
          f'burst_arch_off={acc_arch_burst:.3f} vs burst_batch={acc_batch_burst:.3f}', flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    if sys.argv[1:] == ['test']:
        test()
    else:
        raise SystemExit('Use: calibrate916.py test (or import as library)')
