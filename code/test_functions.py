"""Thesis Section 2 procedures; implementation corrections documented in docs/CHANGES.md."""
from scipy.special import xlogy
import numpy as np
from math import comb
from scipy.stats.distributions import chi2

from scipy.optimize import minimize
from scipy.stats import norm

def safe_log(x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    if np.any(x < 0): raise ValueError('Log argument must be nonnegative')
    np.log(x, out=out, where=x > 0)
    return out

def get_Ip (R, p, inv_cdf):
    """
    Get the violation process I.

    Parameters:
    - R: a vector of R_t, return at t
    - p: percentile

    Returns:
    - a vector of 1 and 0, 1 if the realized return is less than the p-percentile of the inverse CDF
    """
    return (R < inv_cdf(R, p)).astype(int)


def LRM_ind(I):
    return float(chi2.sf(LRM_ind2(I), df=1))

def LRM_ind2(I):
    I = _indicators(I)
    counts = np.array([[np.sum((I[:-1] == i) & (I[1:] == j)) for j in (0, 1)] for i in (0, 1)])
    def ll(n0, n1):
        if n0+n1 == 0: return 0.0
        p = n1/(n0+n1)
        return xlogy(n0, 1-p)+xlogy(n1, p)
    alt = sum(ll(*row) for row in counts)
    null = ll(*counts.sum(axis=0))
    return float(max(0, 2*(alt-null)))



def LRMgen_ind(I, s):
    return float(chi2.sf(LRMgen_ind2(I, s), df=1))


def LRMgen_ind2(I, s):
    I = _indicators(I)
    if not isinstance(s, (int, np.integer)) or s < 1: raise ValueError("s must be positive integer")
    def compute_J(I, s):
        T = len(I)
        J = np.zeros(T)
        for t in range(T):
            if t <= s:
                J[t] = int(np.any(I[0:t]))
            else:
                J[t] = int(np.any(I[t - s:t]))
        return J

    J = compute_J(I, s)
    # Compute transition counts
    T_11_gen = np.sum(I*J)
    T_01_gen = np.sum(I*(1-J))
    T_10_gen = np.sum((1-I)*J)
    T_00_gen = np.sum((1-I)*(1-J))

    T = len(I)
    T1 = np.sum(I)

    # Estimate probabilities
    p_E_hat = T_11_gen / (T_11_gen + T_10_gen) if T_11_gen + T_10_gen > 0 else 0
    p_S_hat = T_01_gen / (T_01_gen + T_00_gen) if T_01_gen + T_00_gen > 0 else 0
    pi_1_hat = T1 / T

    LR_stat = -2 * (
        - T_11_gen * safe_log(p_E_hat)
        - T_10_gen * safe_log(1 - p_E_hat)
        - T_01_gen * safe_log(p_S_hat)
        - T_00_gen * safe_log(1 - p_S_hat)
        + T1 * safe_log(pi_1_hat) 
        + (T - T1) * safe_log(1 - pi_1_hat)
    )
    return float(max(0, LR_stat))





def compute_duration(I):
    """
    Computes duration series D_i = t_i - t_{i-1}, starting from t_0 = 0.

    Parameters:
    - I: np.array of 0s and 1s (1 if VaR violation occurred at time t)

    Returns:
    - D: list of durations between violations, including from t = 0 to first violation
    """
    I = _indicators(I)
    violation_indices = np.where(I == 1)[0]
    if len(violation_indices) == 0:
        return np.array([])  # no violations
    t0 = 0
    all_times = np.concatenate(([t0], violation_indices))
    D = np.diff(all_times)
    D[0] = D[0]+1
    return D


def geometric_poly(d, a, h):
    """
    Computes the orthogonal polynomial M(d, a) for a geometric distribution.
    
    Parameters:
    - d: int or array-like, duration values
    - a: float, violation probability
    - j: int, polynomial order
    
    Returns:
    - M(d, a): array, orthogonal polynomial values
    """
    M = np.zeros(h)

    for j in range(h):
        if j == 0:
            M_j_minus_1 = 1
            M_j_minus_2 = 0
        elif j == 1:
            M_j_minus_1 = M[j-1]
            M_j_minus_2 = 1
        else:
            M_j_minus_1 = M[j-1]
            M_j_minus_2 = M[j-2]
        coeff1 = (1 - a) * (2 * j + 1) + a * (j - d + 1)
        coeff2 = (j + 1) * np.sqrt(1 - a)

        M[j] = coeff1 / coeff2 * M_j_minus_1 - j / (j + 1) * M_j_minus_2

    return M


def Jh_ind(I, h):
    return float(chi2.sf(Jh_ind2(I, h), df=h-1))


def Jh_ind2(I, h):
    """
    Computes the test statistic J_ind^h for verifying geometric distribution compliance.

    Parameters:
    - I: np.array, sequence of violations
    - h: int, order of the test statistic

    Returns:
    - J_h: float, test statistic value
    """
    
    I = _indicators(I)
    if not isinstance(h, (int, np.integer)) or h < 2: raise ValueError("h must be integer >= 2")
    if np.sum(I) in (0, len(I)): return 0.0
    D = compute_duration(I)
    a = np.sum(I)/len(I)
    N = len(D)    
    Md = np.zeros(h)

    for d in D:
        Md += geometric_poly(d, a, h)
        
    Jh = 1/N*(Md.T@Md) if N>0 else 0

    return Jh  # Convert from 1-element array to scalar


def count_runs(binary_series):
    """Count number of runs (K) in a binary series (0s and 1s)."""
    return int(np.sum(np.diff(_indicators(binary_series)) != 0) + 1)


def runs_test_pmf(k, I):
    I = _indicators(I)
    T, T1 = len(I), int(np.sum(I))
    T0 = T-T1
    if T1 in (0, T): return float(k == 1)
    if int(k) != k or k < 2: return 0.0
    def choose(n, r): return comb(int(n), int(r)) if 0 <= r <= n else 0
    if k % 2 == 0:
        numerator = 2*choose(T0-1,k//2-1)*choose(T1-1,k//2-1)
    else:
        j = (k-1)//2
        numerator = choose(T0-1,j)*choose(T1-1,j-1)+choose(T0-1,j-1)*choose(T1-1,j)
    return numerator/comb(T,T1)

def runs_p_value (I):
    k = count_runs(I)
    T = len(I)
    T1 = np.sum(I)
    T0 = T - T1
    p_value = 0
    for i in range(1,k+1):
        p_value += runs_test_pmf(i, I)
    return float(np.clip(p_value, 0, 1))


def runs_support_set(T1, T):
    """Construct support set K as defined in equation (16)."""
    if T1 == 0 or T1 == T:
        return np.array([1])
    elif 0 < T1 < T / 2:
        return np.array(list(range(2, 2 * T1 + 2)))  # +1 for inclusive upper bound
    elif T1 == T / 2:
        return np.array(list(range(2, 2 * T1 + 1)))
    else:
        return np.array(list(range(2, 2 * (T - T1) + 2)))


def RVaR_p_value(I, test = "left", rng=None):
    I = _indicators(I)
    if test not in ("left", "right", "two-sided"): raise ValueError("Invalid test side")
    T = len(I)
    T1 = np.sum(I)
    T0 = T-T1

    K = runs_support_set(T1, T)
    k = count_runs(I)
    RVaR = k + (norm.rvs(loc=0, scale=0.001) if rng is None else rng.normal(0, 0.001))

    P = np.zeros(len(K))
    for i in range(len(K)):
        P[i] = runs_test_pmf(K[i], I)

    Phi = norm.cdf(RVaR-K, loc=0, scale = 0.001)
    M = P*Phi

    if test == "left":
        return np.sum(M)
    elif test == "right":
        return 1- np.sum(M)
    else:
        return 2*min(np.sum(M), 1-np.sum(M))
    

def compute_duration_censor(I):
    """Thesis S(d)=P(D>=d); -1 denotes the time before the first observation.

    The first incomplete duration is left censored. Right censoring uses the
    remaining nonviolations + 1, so S(d) includes every observed nonviolation.
    """
    I = _indicators(I)
    hits = np.flatnonzero(I)
    if not len(hits): return np.array([len(I)+1]), np.array([-1]), np.array([1])
    D, starts, C = [], [], []
    if hits[0] > 0:
        D.append(hits[0]+1); starts.append(-1); C.append(1)
    for previous, current in zip(hits[:-1],hits[1:]):
        D.append(current-previous); starts.append(previous); C.append(0)
    if hits[-1] < len(I)-1:
        D.append(len(I)-hits[-1]); starts.append(hits[-1]); C.append(1)
    return np.array(D,dtype=int), np.array(starts,dtype=int), np.array(C,dtype=int)

def hazard_lambda(d, a, b, c, VaR):
    with np.errstate(over="ignore"):
        return a * (np.asarray(d, dtype=float) ** (b-1)) * np.exp(-c * np.asarray(VaR))


def logf_geom(d, a, b, c, VaR, start_index):
    return logL_geom((a,b,c),[d],[0],VaR,[start_index])

def logS_geom(d, a, b, c, VaR, start_index):
    return logL_geom((a,b,c),[d],[1],VaR,[start_index])

def logL_geom(para, D, C, VaR, start_indices):
    a, b, c = para
    total = 0.0
    for d, censored, start in zip(D,C,start_indices):
        days = np.arange(1, d + (not censored))
        hazards = hazard_lambda(days,a,b,c,np.asarray(VaR)[start+days])
        if np.any(~np.isfinite(hazards)) or np.any(hazards <= 0) or np.any(hazards >= 1):
            return -np.inf
        if censored: total += np.log1p(-hazards).sum()
        else: total += np.log1p(-hazards[:-1]).sum()+np.log(hazards[-1])
    return float(total)

def neg_logL_geom(para, D, C, VaR, start_indices):
    return -logL_geom(para, D, C, VaR, start_indices)


def estimate_mle_abc(D, C, I, VaR, start_indices):
    # Retain thesis parameter bounds; enforce valid hazards without clipping them.
    n_events = np.sum(1-C)
    exposures = np.sum(D-C)
    if exposures == 0 or n_events in (0, exposures):
        raise ValueError('Insufficient duration information for geometric MLE')
    a0 = n_events/exposures
    scale = max(np.max(np.abs(VaR)), 1e-4)
    negative_tail = max(0.0,-float(np.min(VaR)))
    def parameters(x):
        q,b,scaled_c = x
        c = scaled_c/scale
        return np.array([q*np.exp(-c*negative_tail), b, c])
    def objective(x):
        value = neg_logL_geom(parameters(x), D,C,VaR,start_indices)
        return value if np.isfinite(value) else 1e100
    candidates = []
    for initial in [(a0,1,0),(a0,0.7,0.1)]:
        result = minimize(objective,initial,method='L-BFGS-B',bounds=[(1e-8,1-1e-8),(1e-6,1),(0,None)],options={'maxiter':1000})
        if result.success and np.isfinite(result.fun): candidates.append(result)
    if not candidates: raise RuntimeError('MLE failed: both starting points failed')
    best = min(candidates,key=lambda r:r.fun)
    if -best.fun < logL_geom((a0,1,0),D,C,VaR,start_indices)-1e-6:
        raise RuntimeError('MLE failed: alternative likelihood below fitted null')
    return parameters(best.x)

def compute_geo_ind(I, VaR):
    """Geometric LR; retains thesis bounds and asymptotic chi-square(2) assumption."""
    I = _indicators(I)
    VaR = np.asarray(VaR,dtype=float)
    if VaR.shape != I.shape or not np.isfinite(VaR).all():
        raise ValueError('VaR must be finite and aligned with indicators')
    D, starts, C = compute_duration_censor(I)
    exposures, events = np.sum(D-C), np.sum(1-C)
    if exposures == 0 or events in (0, exposures): return 1.0
    fitted = estimate_mle_abc(D,C,I,VaR,starts)
    # Refit the nuisance parameter under the null, on exactly the same durations.
    null = logL_geom((events/exposures,1,0),D,C,VaR,starts)
    alt = logL_geom(fitted,D,C,VaR,starts)
    return float(chi2.sf(max(0,2*(alt-null)),df=2))




def _indicators(I):
    I = np.asarray(I)
    if I.ndim != 1 or len(I)<2 or not np.isin(I,[0,1]).all():
        raise ValueError('Require a one-dimensional binary sequence of length >= 2')
    return I.astype(int)
