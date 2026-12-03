"""Completeness ("how much is still missing?") estimators and stopping rules.

Data model: each judged-relevant paper has a capture history = the set of retrieval
channels that returned it (e.g. s2_search, s2_snippet, openalex, citation). From those
histories we estimate N, the total number of relevant papers reachable by the channels.

Methods (names used in the report):
  chapman      - two-sample Lincoln-Petersen/Chapman (SnowBallSLR-style, 2 "arms")
  chao         - Chao's lower bound for K occasions (SnowBallSLR-style)
  loglinear    - Poisson log-linear model with AIC-selected pairwise interactions (SnowBallSLR-style)
  curve        - exponential discovery curve f = 1 - exp(-n/tau) (re-implementation of the method
                 described in the Undermind whitepaper, Hartke & Ramette 2024; NOT their product)
  calibrated   - OURS: log-linear on judge-noise-corrected counts + split-conformal calibration
Stopping rules without an N estimate (only comparable on "when to stop"):
  saturation   - stop after k rounds without a new relevant paper (Denario / PaperScout style)
  scorecap     - stop when accumulated relevance points >= cap and >=1 top paper (Paper Finder snapshot)

IMPORTANT: guarantees of `calibrated` hold only if new queries are exchangeable with the
calibration queries; without a calibration file it falls back to a bootstrap interval and
reports calibrated=False.
"""
from __future__ import annotations

import itertools
import json
import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

Z90 = 1.6448536269514722   # two-sided 90% normal quantile


@dataclass
class Estimate:
    method: str
    N: float | None
    N_lo: float | None
    N_hi: float | None
    found: float
    recall: float | None = None
    recall_lo: float | None = None
    recall_hi: float | None = None
    calibrated: bool = False
    notes: str = ""

    def finish(self) -> "Estimate":
        if self.N is not None and self.N > 0:
            self.N = max(self.N, self.found)
            self.N_lo = max(self.N_lo if self.N_lo is not None else self.found, self.found)
            self.N_hi = max(self.N_hi if self.N_hi is not None else self.N, self.N)
            self.recall = min(1.0, self.found / self.N)
            self.recall_lo = min(1.0, self.found / self.N_hi) if self.N_hi else None
            self.recall_hi = min(1.0, self.found / self.N_lo) if self.N_lo else None
        return self

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


# --------------------------------------------------------------------------- helpers
def histories_matrix(histories: dict[str, set[str]], channels: list[str]) -> np.ndarray:
    """Rows = papers, cols = channels, 1 if captured."""
    return np.array([[1 if ch in h else 0 for ch in channels] for h in histories.values()], dtype=float).reshape(-1, len(channels))


def _cells(X: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Counts for each observable capture pattern (all non-zero 0/1 patterns)."""
    K = X.shape[1]
    pats = np.array([p for p in itertools.product([0, 1], repeat=K) if any(p)], dtype=float)
    w = np.ones(len(X)) if weights is None else weights
    counts = np.array([w[(X == p).all(axis=1)].sum() for p in pats])
    return pats, counts


# --------------------------------------------------------------------------- estimators
def chapman(X: np.ndarray, found: float) -> Estimate:
    """Two 'arms': the largest channel vs the union of all other channels."""
    if X.shape[1] < 2 or len(X) == 0:
        return Estimate("chapman", None, None, None, found, notes="needs >=2 channels").finish()
    a = int(np.argmax(X.sum(axis=0)))
    A = X[:, a] > 0
    B = (np.delete(X, a, axis=1).sum(axis=1)) > 0
    n1, n2, m = A.sum(), B.sum(), (A & B).sum()
    N = (n1 + 1) * (n2 + 1) / (m + 1) - 1
    var = (n1 + 1) * (n2 + 1) * (n1 - m) * (n2 - m) / ((m + 1) ** 2 * (m + 2))
    sd = math.sqrt(max(var, 0.0))
    note = "" if m >= 3 else "fewer than 3 overlapping papers: unreliable"
    return Estimate("chapman", N, N - Z90 * sd, N + Z90 * sd, found, notes=note).finish()


def chao(X: np.ndarray, found: float) -> Estimate:
    K = X.shape[1]
    if len(X) == 0:
        return Estimate("chao", None, None, None, found).finish()
    freq = X.sum(axis=1)
    S = float(len(X))
    f1, f2 = float((freq == 1).sum()), float((freq == 2).sum())
    c = (K - 1) / K if K > 1 else 1.0
    f0 = c * (f1 * f1 / (2 * f2) if f2 > 0 else f1 * (f1 - 1) / 2)
    if f0 <= 0:
        return Estimate("chao", S, S, S, found, notes="no singletons").finish()
    r = f1 / max(f2, 1.0)
    var = max(f2, 1.0) * (c * r ** 4 / 4 + c * r ** 3 + c * r ** 2 / 2)
    C = math.exp(Z90 * math.sqrt(math.log(1 + var / f0 ** 2)))
    # Chao's estimate is a lower bound under heterogeneity.
    return Estimate("chao", S + f0, S + f0 / C, S + f0 * C, found, notes="lower-bound estimator").finish()


@dataclass
class _PoissonFit:
    params: np.ndarray
    fittedvalues: np.ndarray
    aic: float


def _poisson_irls(Xd: np.ndarray, y: np.ndarray, max_iter: int = 100, tol: float = 1e-8) -> _PoissonFit:
    """Poisson GLM with log link by iteratively reweighted least squares (no statsmodels dependency).
    Accepts non-integer counts (used for judge-noise-corrected expected counts)."""
    beta = np.zeros(Xd.shape[1])
    beta[0] = math.log(max(y.mean(), 1e-6))
    for _ in range(max_iter):
        eta = np.clip(Xd @ beta, -30, 30)
        mu = np.exp(eta)
        z = eta + (y - mu) / mu
        W = mu
        XtW = Xd.T * W
        new = np.linalg.lstsq(XtW @ Xd + 1e-10 * np.eye(Xd.shape[1]), XtW @ z, rcond=None)[0]
        if np.max(np.abs(new - beta)) < tol:
            beta = new
            break
        beta = new
    mu = np.exp(np.clip(Xd @ beta, -30, 30))
    ll = float(np.sum(y * np.log(np.maximum(mu, 1e-300)) - mu - np.array([math.lgamma(v + 1) for v in y])))
    return _PoissonFit(beta, mu, 2 * Xd.shape[1] - 2 * ll)


def _fit_loglinear(pats: np.ndarray, counts: np.ndarray, inter: list[tuple[int, int]]) -> _PoissonFit:
    cols = [np.ones(len(pats))] + [pats[:, k] for k in range(pats.shape[1])]
    cols += [pats[:, i] * pats[:, j] for i, j in inter]
    return _poisson_irls(np.column_stack(cols), counts.astype(float))


def loglinear(X: np.ndarray, found: float, weights: np.ndarray | None = None, n_boot: int = 200,
              seed: int = 0, method: str = "loglinear") -> Estimate:
    K = X.shape[1]
    if K < 2 or len(X) == 0:
        return Estimate(method, None, None, None, found, notes="needs >=2 channels").finish()
    pats, counts = _cells(X, weights)
    obs = counts.sum()
    candidates: list[list[tuple[int, int]]] = [[]]
    if K >= 3:
        pairs = list(itertools.combinations(range(K), 2))
        candidates += [[p] for p in pairs]
        if len(pats) - (1 + K + len(pairs)) >= 1:     # keep >=1 residual df
            candidates.append(pairs)
    best = None
    for inter in candidates:
        try:
            res = _fit_loglinear(pats, counts, inter)
        except Exception:
            continue
        f0 = float(np.exp(res.params[0]))
        if not np.isfinite(f0) or f0 > 50 * max(obs, 1):      # unstable fit
            continue
        if best is None or res.aic < best[0].aic:
            best = (res, inter, f0)
    if best is None:
        return Estimate(method, None, None, None, found, notes="no stable log-linear fit").finish()
    res, inter, f0 = best
    N = obs + f0
    # Parametric bootstrap for the interval.
    rng = np.random.default_rng(seed)
    mu = res.fittedvalues
    boots = []
    for _ in range(n_boot):
        c = rng.poisson(mu).astype(float)
        try:
            rb = _fit_loglinear(pats, c, inter)
            fb = float(np.exp(rb.params[0]))
            if np.isfinite(fb) and fb < 50 * max(c.sum(), 1):
                boots.append(c.sum() + fb)
        except Exception:
            pass
    lo, hi = (np.quantile(boots, [0.05, 0.95]) if len(boots) >= 20 else (N, N))
    name = "independence" if not inter else "+".join(f"{i}x{j}" for i, j in inter)
    return Estimate(method, N, float(lo), float(hi), found, notes=f"model={name}; boot={len(boots)}").finish()


def discovery_curve(sequence: list[int], found: float) -> Estimate:
    """sequence[i] = 1 if the i-th judged paper was relevant (in judging order)."""
    from scipy.optimize import curve_fit
    if len(sequence) < 10 or sum(sequence) < 3:
        return Estimate("curve", None, None, None, found, notes="too few points").finish()
    n = np.arange(1, len(sequence) + 1, dtype=float)
    y = np.cumsum(sequence).astype(float)
    f = lambda x, A, tau: A * (1 - np.exp(-x / tau))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            (A, tau), cov = curve_fit(f, n, y, p0=[y[-1] * 1.5, len(n) / 2],
                                      bounds=([y[-1], 1e-3], [y[-1] * 100, len(n) * 100]), maxfev=20000)
        sd = math.sqrt(max(cov[0, 0], 0.0)) if np.isfinite(cov[0, 0]) else float("nan")
    except Exception as e:
        return Estimate("curve", None, None, None, found, notes=f"fit failed: {e}").finish()
    lo, hi = (A - Z90 * sd, A + Z90 * sd) if np.isfinite(sd) else (A, A)
    return Estimate("curve", float(A), float(lo), float(hi), found, notes=f"tau={tau:.1f}").finish()


# --------------------------------------------------------------------------- calibration
@dataclass
class Calibration:
    """Learned from queries with known answers (see eval/calibrate.py)."""
    q_lo: float = 0.0            # quantiles of log(N_true / N_hat) for the nominal level
    q_hi: float = 0.0
    level: float = 0.9
    judge_ppv: float = 1.0       # P(truly relevant | judged relevant)
    judge_for: float = 0.0       # P(truly relevant | judged not relevant)
    channel_capture: dict | None = None   # P(channel returns a relevant paper) (diagnostic only)
    # "Has anyone done X?": share of validation queries where a relevant paper existed but none was found
    existence_miss_rate: float | None = None
    existence_miss_ci: list | None = None
    existence_n: int = 0
    n_queries: int = 0
    fitted: bool = False

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        if path and Path(path).exists():
            return cls(**json.loads(Path(path).read_text()), fitted=True)
        return cls()

    def save(self, path: Path) -> None:
        d = asdict(self); d.pop("fitted")
        Path(path).write_text(json.dumps(d, indent=2))


def conformal_quantiles(log_ratios: list[float], level: float = 0.9) -> tuple[float, float]:
    """Split-conformal two-sided interval on r = log(N_true/N_hat) with finite-sample correction."""
    r = np.sort(np.asarray(log_ratios, dtype=float))
    n = len(r)
    if n == 0:
        return 0.0, 0.0
    a = 1 - level
    k_hi = min(n, math.ceil((n + 1) * (1 - a / 2)))
    k_lo = max(1, math.floor((n + 1) * (a / 2)))
    return float(r[k_lo - 1]), float(r[k_hi - 1])


def calibrated(X_all: np.ndarray, relevant: np.ndarray, cal: Calibration, n_boot: int = 200) -> Estimate:
    """X_all: capture matrix for ALL judged papers; relevant: bool per row (judge's label)."""
    w = np.where(relevant, cal.judge_ppv, cal.judge_for)       # expected true relevance per paper
    keep = w > 0
    found = float(w.sum())
    base = loglinear(X_all[keep], found, weights=w[keep], n_boot=n_boot, method="calibrated")
    if base.N is None:
        return base
    if cal.fitted:
        lo, hi = base.N * math.exp(cal.q_lo), base.N * math.exp(cal.q_hi)
        base.N_lo, base.N_hi, base.calibrated = lo, hi, True
        base.notes += f"; conformal level={cal.level} (n={cal.n_queries})"
    else:
        base.notes += "; NOT calibrated (no calibration file) - bootstrap interval only"
    return base.finish()


# --------------------------------------------------------------------------- stopping rules
def saturation_stop(new_relevant_per_round: list[int], k: int = 2) -> bool:
    return len(new_relevant_per_round) >= k and all(x == 0 for x in new_relevant_per_round[-k:])


def scorecap_stop(labels: list[str], cap: float = 50.0) -> bool:
    pts = {"highly_relevant": 2.0, "relevant": 1.0}
    return "highly_relevant" in labels and sum(pts.get(l, 0.0) for l in labels) >= cap


def all_estimates(histories_all: dict[str, set[str]], relevant: dict[str, bool], channels: list[str],
                  judge_sequence: list[int], cal: Calibration, n_boot: int = 200) -> dict[str, dict]:
    rel_hist = {k: h for k, h in histories_all.items() if relevant.get(k)}
    X_rel = histories_matrix(rel_hist, channels)
    found = float(len(rel_hist))
    X_all = histories_matrix(histories_all, channels)
    rel_vec = np.array([bool(relevant.get(k)) for k in histories_all])
    out = {
        "chapman": chapman(X_rel, found),
        "chao": chao(X_rel, found),
        "loglinear": loglinear(X_rel, found, n_boot=n_boot),
        "curve": discovery_curve(judge_sequence, found),
        "calibrated": calibrated(X_all, rel_vec, cal, n_boot=n_boot),
    }
    return {k: v.as_dict() for k, v in out.items()}
