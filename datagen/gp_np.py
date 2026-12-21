"""
Pure-numpy GP-BO for small 2D problems: a fast drop-in for the BoTorch path (UCB only).

Why: with <= 50 points in 2D the linear algebra costs microseconds, but every BoTorch acquisition evaluation costs
~2 ms of framework overhead (profiled: 85-90% of a run is optimize_acqf). This module does the same computations
directly: same model, same acquisition, same optimisation scheme, analytic gradients.

Model and optimisation scheme:
  model        zero-mean GP, ARD lengthscales, ScaleKernel(RBF | Matern nu), fixed noise
  kernels      GPyTorch conventions: r = |dx / l|, Matern uses sqrt(2 nu) r
  posterior    latent f (no observation noise), variance clamped at 1e-12 like BoTorch's _mean_and_sigma
  UCB          mu + sqrt(beta) * sigma (BoTorch UpperConfidenceBound)
  optimiser    BoTorch optimize_acqf scheme: `raw` scrambled-Sobol samples, `restarts` starts drawn by Boltzmann
               sampling on standardised acquisition values (eta = 1, best raw point always included), then one joint
               L-BFGS-B over all starts on the summed acquisition (maxiter 2000), return the best start
  MLE          maximises the exact marginal likelihood like fit_gpytorch_mll: sigmoid-transformed raw parameters
               (GPyTorch Interval), loss / n, unbounded L-BFGS-B from initial values (ls 0.25, var 1.0)
Differences that remain: the random streams (Sobol scrambling, Boltzmann draws) and float rounding. numpy's kernel is
exact to ~1e-16; GPyTorch's distance computation loses up to ~1e-7, which shows up as small posterior differences.
"""
import math

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import erfcx, expit, ndtr
from scipy.stats import qmc, yeojohnson, yeojohnson_normmax

KINDS = ["rbf", "m12", "m32", "m52"]
JITTERS = (0.0, 1e-8, 1e-7, 1e-6)          # like linear_operator's psd_safe_cholesky for float64 (absolute jitter)


def corr(r2, kind):
    """Unit-variance correlation k(r2) and its derivative dk/d(r2), r2 = squared scaled distance."""
    if kind == "rbf":
        k = np.exp(-0.5 * r2)
        return k, -0.5 * k
    r = np.sqrt(np.maximum(r2, 0.0))
    if kind == "m12":
        k = np.exp(-r)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.where(r > 0, -k / (2 * np.where(r > 0, r, 1.0)), 0.0)      # not differentiable at r = 0
        return k, g
    if kind == "m32":
        s = math.sqrt(3.0) * r
        e = np.exp(-s)
        return (1 + s) * e, -1.5 * e
    if kind == "m52":
        s = math.sqrt(5.0) * r
        e = np.exp(-s)
        return (1 + s + s * s / 3) * e, -(5.0 / 6.0) * (1 + s) * e
    raise ValueError(kind)


def _check(X, y=None, kind=None, ls=None, var=None, noise=None):
    """Input validation: fail loudly on anything that would silently produce a wrong model."""
    X = np.asarray(X, float)
    if X.ndim != 2 or len(X) == 0 or not np.isfinite(X).all():
        raise ValueError(f"X must be a finite, non-empty (n x d) array, got shape {X.shape}")
    if y is not None:
        y = np.asarray(y, float)
        if y.shape != (len(X),) or not np.isfinite(y).all():
            raise ValueError(f"y must be finite with shape ({len(X)},), got {y.shape}")
    if kind is not None and kind not in KINDS:
        raise ValueError(f"unknown kernel {kind!r}")
    if ls is not None and not (np.isfinite(ls).all() and (np.asarray(ls) > 0).all()):
        raise ValueError(f"lengthscales must be finite and > 0, got {ls}")
    if var is not None and not (math.isfinite(var) and var > 0):
        raise ValueError(f"output scale must be finite and > 0, got {var}")
    if noise is not None and not (math.isfinite(noise) and noise >= 0):
        raise ValueError(f"noise must be finite and >= 0, got {noise}")
    return X, y


def kernel(A, B, kind, ls, var):
    """K (m x n), dk/dr2 (m x n, unit variance) and scaled differences D = (a - b) / ls (m x n x d)."""
    D = (A[:, None, :] - B[None, :, :]) / ls
    k, g = corr((D * D).sum(-1), kind)
    return var * k, g, D


def chol(K):
    """Cholesky with escalating diagonal jitter. Returns (L, jitter used)."""
    I = np.eye(len(K))
    for j in JITTERS:
        try:
            return np.linalg.cholesky(K + j * I), j
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("kernel matrix not positive definite")


class GP:
    """Exact GP posterior with fixed hyperparameters (y is the maximisation target, i.e. -f)."""

    def __init__(self, X, y, kind, ls, var, noise):
        X, y = _check(X, y, kind)
        self.X, self.kind = X, kind
        self.ls, self.var = np.broadcast_to(np.asarray(ls, float), (X.shape[1],)).copy(), float(var)
        _check(X, ls=self.ls, var=self.var, noise=float(noise))
        K, _, _ = kernel(X, X, kind, self.ls, self.var)
        self.L, self.jitter = chol(K + noise * np.eye(len(K)))
        self.alpha = cho_solve((self.L, True), y)
        if not np.isfinite(self.alpha).all():
            raise np.linalg.LinAlgError("non-finite GP weights")

    def predict(self, Xs, grad=False):
        """Posterior mean and sd at Xs (m x d); with grad=True also d mean / dx and d sd / dx (m x d)."""
        Xs = np.atleast_2d(Xs)
        Ks, g, D = kernel(Xs, self.X, self.kind, self.ls, self.var)
        mu = Ks @ self.alpha
        V = solve_triangular(self.L, Ks.T, lower=True)
        v = self.var - (V * V).sum(0)
        clamped = v < 1e-12
        sd = np.sqrt(np.where(clamped, 1e-12, v))
        if not grad:
            return mu, sd
        dK = self.var * g[..., None] * 2 * D / self.ls                   # d K(x_i, X_j) / d x_i, (m x n x d)
        W = solve_triangular(self.L.T, V, lower=False)                     # K^-1 Ks^T, (n x m)
        dmu = np.einsum("mnd,n->md", dK, self.alpha)
        dsd = np.einsum("mnd,nm->md", dK, W) * (-1.0 / sd)[:, None]       # d sqrt(v) = -2 w.dK / (2 sd)
        dsd[clamped] = 0.0
        return mu, sd, dmu, dsd

    def predict_cov(self, Xs):
        """Joint posterior mean (m,) and symmetric covariance matrix (m x m) at Xs (m x d)."""
        Xs = np.atleast_2d(np.asarray(Xs, float))
        Ks, _, _ = kernel(Xs, self.X, self.kind, self.ls, self.var)
        mu = Ks @ self.alpha
        V = solve_triangular(self.L, Ks.T, lower=True)
        Kss, _, _ = kernel(Xs, Xs, self.kind, self.ls, self.var)
        cov = Kss - V.T @ V
        cov = 0.5 * (cov + cov.T)
        return mu, cov


def yeo_johnson_standardize(y_min, return_lambda: bool = False):
    """Adaptive monotone Yeo-Johnson power transform on minimization objective y_min -> standardized maximization target z.

    Preserves near-linear metric curvature on Gaussian/symmetric functions (lambda ~ 1) while smoothly compressing
    multi-decade heavy right tails (lambda ~ 0) on polynomial/BBOB-like functions. Strictly order-reversing in y_min.
    If return_lambda=True, returns (z, lmbda).
    """
    y = np.asarray(y_min, float)
    lmbda = 1.0
    if len(y) < 4 or float(np.ptp(y)) < 1e-12:
        z = -y
        std = float(np.std(z, ddof=1)) if len(z) > 1 else 1.0
        out = (z - float(np.mean(z))) / max(std, 1e-9)
        return (out, lmbda) if return_lambda else out
    med = float(np.median(y))
    q75, q25 = np.percentile(y, [75.0, 25.0])
    scale = float(max(q75 - q25, np.std(y, ddof=1), 1e-9))
    r = (y - med) / scale
    try:
        lmbda = float(yeojohnson_normmax(r, brack=(-2.0, 2.0)))
        lmbda = float(np.clip(lmbda, -2.0, 2.0))
        w = yeojohnson(r, lmbda=lmbda)
        if not np.isfinite(w).all() or float(np.std(w, ddof=1)) < 1e-12:
            w = r
            lmbda = 1.0
    except Exception:
        w = r
        lmbda = 1.0
    z = -w
    std = float(np.std(z, ddof=1))
    out = (z - float(np.mean(z))) / max(std, 1e-9)
    return (out, lmbda) if return_lambda else out


_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)
_SQRT_PI_OVER_2 = math.sqrt(0.5 * math.pi)
_SQRT_PI = math.sqrt(math.pi)


def _log_h_and_ratios(u):
    """Numerically exact log(h(u)), Phi(u)/h(u), and phi(u)/h(u) for h(u) = u*Phi(u) + phi(u) across all real u.

    Uses direct evaluation for u > -1, scaled erfcx for -20 <= u <= -1, and asymptotic expansion for u < -20
    (Ament et al., NeurIPS 2023) so neither values nor gradients ever underflow or suffer cancellation.
    """
    u = np.asarray(u, float)
    log_h = np.empty_like(u)
    phi_over_h = np.empty_like(u)
    cdf_over_h = np.empty_like(u)

    m_pos = u > -1.0
    if np.any(m_pos):
        up = u[m_pos]
        pdf = np.exp(-0.5 * up * up - _LOG_SQRT_2PI)
        cdf = ndtr(up)
        h = np.maximum(up * cdf + pdf, 1e-300)
        log_h[m_pos] = np.log(h)
        phi_over_h[m_pos] = pdf / h
        cdf_over_h[m_pos] = cdf / h

    m_mid = (~m_pos) & (u >= -20.0)
    if np.any(m_mid):
        um = u[m_mid]
        z = -um / _SQRT_2
        ex = erfcx(z)
        q = np.maximum(1.0 - _SQRT_PI * z * ex, 1e-300)          # h(u) / phi(u)
        log_pdf = -0.5 * um * um - _LOG_SQRT_2PI
        log_h[m_mid] = log_pdf + np.log(q)
        phi_over_h[m_mid] = 1.0 / q
        cdf_over_h[m_mid] = (_SQRT_PI_OVER_2 * ex) / q

    m_far = u < -20.0
    if np.any(m_far):
        uf = u[m_far]
        inv_u2 = 1.0 / (uf * uf)
        # h(u)/phi(u) ~ (1/u^2) * (1 - 3/u^2 + 15/u^4 - 105/u^6 + 945/u^8)
        poly_q = 1.0 + inv_u2 * (-3.0 + inv_u2 * (15.0 + inv_u2 * (-105.0 + 945.0 * inv_u2)))
        q = np.maximum(inv_u2 * poly_q, 1e-300)
        # Phi(u)/phi(u) ~ (1/|u|) * (1 - 1/u^2 + 3/u^4 - 15/u^6 + 105/u^8)
        poly_c = 1.0 + inv_u2 * (-1.0 + inv_u2 * (3.0 + inv_u2 * (-15.0 + 105.0 * inv_u2)))
        log_pdf = -0.5 * uf * uf - _LOG_SQRT_2PI
        log_h[m_far] = log_pdf + np.log(q)
        phi_over_h[m_far] = 1.0 / q
        cdf_over_h[m_far] = (poly_c / (-uf)) / q

    return log_h, cdf_over_h, phi_over_h


def log_ei(gp, Xs, best_f, grad=False):
    """Analytic Log Expected Improvement (Ament et al. NeurIPS 2023) and exact gradient wrt Xs."""
    if not grad:
        mu, sd = gp.predict(Xs)
        u = (mu - best_f) / sd
        lh, _, _ = _log_h_and_ratios(u)
        return np.log(sd) + lh
    mu, sd, dmu, dsd = gp.predict(Xs, grad=True)
    u = (mu - best_f) / sd
    lh, cdf_over_h, phi_over_h = _log_h_and_ratios(u)
    val = np.log(sd) + lh
    dval = (cdf_over_h / sd)[:, None] * dmu + (phi_over_h / sd)[:, None] * dsd
    return val, dval


def propose_log_ei(gp, best_f, restarts, raw, rng, eta=1.0):
    """Maximise analytic LogEI on [0,1]^d using BoTorch's Sobol + Boltzmann + joint L-BFGS-B scheme."""
    if not (restarts >= 1 and raw >= restarts):
        raise ValueError(f"need 1 <= restarts <= raw, got restarts={restarts}, raw={raw}")
    d = gp.X.shape[1]
    R = qmc.Sobol(d, scramble=True, seed=rng).random(raw)
    a = log_ei(gp, R, best_f)
    if not np.isfinite(a).all():
        raise FloatingPointError("non-finite LogEI values on raw samples")
    if a.std() > 0:
        w = np.exp(np.clip(eta * (a - a.mean()) / a.std(), -50.0, 50.0))
        idx = rng.choice(raw, size=restarts, replace=False, p=w / w.sum())
    else:
        idx = rng.choice(raw, size=restarts, replace=False)
    best = int(a.argmax())
    if best not in idx:
        idx[-1] = best

    def f(z):
        v, dv = log_ei(gp, z.reshape(restarts, d), best_f, grad=True)
        return -float(v.sum()), -dv.ravel()

    S = R[idx]
    try:
        res = minimize(f, S.ravel(), jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)] * (restarts * d),
                       options={"maxiter": 200})
        Z = np.vstack([np.clip(res.x.reshape(restarts, d), 0.0, 1.0), S])
    except (FloatingPointError, ValueError, np.linalg.LinAlgError):
        Z = S
    v = log_ei(gp, Z, best_f)
    v = np.where(np.isfinite(v) & np.isfinite(Z).all(1), v, -np.inf)
    j = int(v.argmax())
    if not np.isfinite(v[j]):
        raise FloatingPointError("no finite LogEI value after optimisation")
    return Z[j].copy(), float(v[j])


def ucb(gp, Xs, beta, grad=False):
    b = math.sqrt(beta)
    if not grad:
        mu, sd = gp.predict(Xs)
        return mu + b * sd
    mu, sd, dmu, dsd = gp.predict(Xs, grad=True)
    return mu + b * sd, dmu + b * dsd


def propose_ucb(gp, beta, restarts, raw, rng, eta=1.0):
    """Maximise UCB on [0,1]^d with BoTorch's optimize_acqf scheme. Returns (x, acq value).

    Guarantees: x lies in [0,1]^d and is finite, and its UCB value is at least that of every start point (the joint
    L-BFGS-B over all restarts minimises the *sum*, which could lower an individual start; the starts are kept as
    candidates). Raises FloatingPointError if the acquisition is not finite on the raw samples."""
    if not (restarts >= 1 and raw >= restarts):
        raise ValueError(f"need 1 <= restarts <= raw, got restarts={restarts}, raw={raw}")
    d = gp.X.shape[1]
    R = qmc.Sobol(d, scramble=True, seed=rng).random(raw)
    a = ucb(gp, R, beta)
    if not np.isfinite(a).all():
        raise FloatingPointError("non-finite acquisition values on raw samples")
    if a.std() > 0:
        w = np.exp(eta * (a - a.mean()) / a.std())
        idx = rng.choice(raw, size=restarts, replace=False, p=w / w.sum())
    else:
        idx = rng.choice(raw, size=restarts, replace=False)
    best = int(a.argmax())
    if best not in idx:
        idx[-1] = best

    def f(z):
        v, dv = ucb(gp, z.reshape(restarts, d), beta, grad=True)
        return -v.sum(), -dv.ravel()

    S = R[idx]
    try:
        res = minimize(f, S.ravel(), jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)] * (restarts * d),
                       options={"maxiter": 2000})
        Z = np.vstack([np.clip(res.x.reshape(restarts, d), 0.0, 1.0), S])
    except (FloatingPointError, ValueError, np.linalg.LinAlgError):
        Z = S                                                                  # optimiser failed: best start point
    v = ucb(gp, Z, beta)
    v = np.where(np.isfinite(v) & np.isfinite(Z).all(1), v, -np.inf)
    j = int(v.argmax())
    if not np.isfinite(v[j]):
        raise FloatingPointError("no finite acquisition value after optimisation")
    return Z[j].copy(), float(v[j])


def nll(theta, X, y, kind, noise):
    """Negative log marginal likelihood and gradient in theta = (log ls_1..d, log var)."""
    d = X.shape[1]
    ls, var = np.exp(theta[:d]), math.exp(theta[d])
    K, g, D = kernel(X, X, kind, ls, var)
    n = len(y)
    L, j = chol(K + noise * np.eye(n))
    alpha = cho_solve((L, True), y)
    val = 0.5 * y @ alpha + np.log(np.diag(L)).sum() + 0.5 * n * math.log(2 * math.pi)
    A = np.outer(alpha, alpha) - cho_solve((L, True), np.eye(n))           # d nll / d theta = -0.5 tr(A dK)
    grad = np.empty(d + 1)
    for i in range(d):
        dK = var * g * (-2.0 * D[..., i] ** 2)                              # d K / d log ls_i
        grad[i] = -0.5 * (A * dK).sum()
    grad[d] = -0.5 * (A * K).sum()                                          # d K / d log var = K
    return val, grad


def fit_mle(X, y, kind, ls_bounds, var_bounds, ls0=0.25, var0=1.0, noise=1e-6):
    """Maximum-likelihood ls / var within bounds. Returns (ls array, var, success flag).

    Same optimisation problem *and path* as BoTorch's fit_gpytorch_mll on the same model: GPyTorch Interval constraints
    parameterise value = lo + (hi - lo) * sigmoid(raw), and L-BFGS-B (scipy defaults, unbounded) minimises the
    negative marginal log likelihood divided by n from the same initial values. The marginal likelihood of RBF and
    Matern-5/2 models is often multimodal, so matching the path (not just the objective) matters."""
    X, y = _check(X, y, kind)
    n, d = X.shape
    lo = np.array([ls_bounds[0]] * d + [var_bounds[0]], float)
    hi = np.array([ls_bounds[1]] * d + [var_bounds[1]], float)
    v0 = np.array([ls0] * d + [var0], float)
    if not (0 < lo).all() or not (lo < hi).all() or not ((lo <= v0) & (v0 <= hi)).all():
        raise ValueError(f"need 0 < lower < upper and initial values inside the bounds, got {lo}, {hi}, {v0}")
    p0 = np.clip((v0 - lo) / (hi - lo), 1e-12, 1 - 1e-12)
    raw0 = np.log(p0) - np.log1p(-p0)                                       # inverse sigmoid

    def value(raw):
        sig = expit(raw)                                                    # no overflow for large |raw|
        return lo + (hi - lo) * sig, (hi - lo) * sig * (1.0 - sig)

    def obj(raw):
        v, dv = value(raw)
        f, g = nll(np.log(v), X, y, kind, noise)                            # g = d nll / d log v
        return f / n, g / v * dv / n

    # BoTorch semantics: scipy status 0 (converged) or 1 (iteration limit) is a success; anything else (abnormal line
    # search, non-finite values, exceptions) rolls the parameters back to the initial values, like fit_gpytorch_mll
    # followed by a rollback. (BoTorch retries 5x, but without priors every retry starts from the same values.)
    try:
        res = minimize(obj, raw0, jac=True, method="L-BFGS-B")
        v = value(res.x)[0]
        ok = bool(res.status in (0, 1) and np.isfinite(res.fun) and np.isfinite(v).all())
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        ok = False
    if not ok:
        v = v0
    return v[:d].copy(), float(v[d]), ok


def fit_map(
    X,
    y,
    kind,
    ls_bounds,
    var_bounds,
    noise=1e-6,
    fit_noise=False,
    noise_bounds=(1e-6, 1.0),
    hvarfner_prior=True,
    os_prior=True,
):
    """MAP hyperparameter estimation with optional Hvarfner et al. (ICML 2024) sqrt(d)-scaled LogNormal lengthscale prior,
    decoupled outputscale prior (`os_prior`), and optional joint MAP observation noise variance fitting.

    Returns (ls_array, var, noise_val, ok).
    """
    X, y = _check(X, y, kind)
    n, d = X.shape
    ls_init = float(np.clip(0.205 * math.sqrt(d), ls_bounds[0] * 1.05, ls_bounds[1] * 0.95))
    if fit_noise:
        lo = np.array([ls_bounds[0]] * d + [var_bounds[0], noise_bounds[0]], float)
        hi = np.array([ls_bounds[1]] * d + [var_bounds[1], noise_bounds[1]], float)
        v0 = np.array([ls_init] * d + [1.0, float(np.clip(0.02, noise_bounds[0] * 1.5, noise_bounds[1] * 0.5))], float)
    else:
        lo = np.array([ls_bounds[0]] * d + [var_bounds[0]], float)
        hi = np.array([ls_bounds[1]] * d + [var_bounds[1]], float)
        v0 = np.array([ls_init] * d + [1.0], float)

    p0 = np.clip((v0 - lo) / (hi - lo), 1e-12, 1 - 1e-12)
    raw0 = np.log(p0) - np.log1p(-p0)

    # Hvarfner (2024) / BoTorch default LogNormalPrior(loc=sqrt(2) + 0.5*log(d), scale=sqrt(3)) in ls-space
    # Negative log density wrt ls: 0.5 * ((log(ls) - mu_d) / sigma)^2 + log(ls)  -> mode in ls is 0.205 * sqrt(d)
    mu_ls = math.sqrt(2.0) + 0.5 * math.log(max(d, 1))
    var_ls_prior = 3.0
    var_os_prior = 1.5 ** 2
    mu_noise = -4.0
    var_noise_prior = 2.0 ** 2

    def value(raw):
        sig = expit(raw)
        return lo + (hi - lo) * sig, (hi - lo) * sig * (1.0 - sig)

    def obj(raw):
        v, dv = value(raw)
        ls = v[:d]
        var = float(v[d])
        nv = float(v[d + 1]) if fit_noise else float(noise)
        K, g, D = kernel(X, X, kind, ls, var)
        L, _ = chol(K + nv * np.eye(n))
        alpha = cho_solve((L, True), y)
        val = 0.5 * float(y @ alpha) + float(np.log(np.diag(L)).sum()) + 0.5 * n * math.log(2.0 * math.pi)
        A = np.outer(alpha, alpha) - cho_solve((L, True), np.eye(n))

        grad_log = np.empty(len(v))
        for j in range(d):
            dK = var * g * (-2.0 * D[..., j] ** 2)
            grad_log[j] = -0.5 * float((A * dK).sum())
        grad_log[d] = -0.5 * float((A * K).sum())
        if fit_noise:
            grad_log[d + 1] = -0.5 * float(np.trace(A)) * nv

        # Decoupled priors so hvarfner_prior ablations toggle ONLY the lengthscale prior
        if hvarfner_prior:
            log_ls = np.log(ls)
            diff_ls = log_ls - mu_ls
            val += float(0.5 * np.sum(diff_ls ** 2) / var_ls_prior + np.sum(log_ls))
            grad_log[:d] += diff_ls / var_ls_prior + 1.0

        if os_prior:
            log_var = math.log(var)
            val += 0.5 * (log_var ** 2) / var_os_prior
            grad_log[d] += log_var / var_os_prior

        if fit_noise:
            log_nv = math.log(nv)
            diff_nv = log_nv - mu_noise
            val += 0.5 * (diff_nv ** 2) / var_noise_prior
            grad_log[d + 1] += diff_nv / var_noise_prior

        return val / n, (grad_log / v) * dv / n

    try:
        res = minimize(obj, raw0, jac=True, method="L-BFGS-B", options={"maxiter": 100})
        v = value(res.x)[0]
        ok = bool(res.status in (0, 1) and np.isfinite(res.fun) and np.isfinite(v).all())
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        ok = False
    if not ok:
        v = v0
    nv_out = float(v[d + 1]) if fit_noise else float(noise)
    return v[:d].copy(), float(v[d]), nv_out, ok
