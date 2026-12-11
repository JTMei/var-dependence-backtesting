import pandas as pd
import numpy as np
from math import comb
from scipy.stats.distributions import chi2
from arch import arch_model
from scipy.optimize import minimize
from scipy.stats import norm

def safe_log(x):
    return np.where(x == 0, 0, np.log(x))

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
    """
    Computes the likelihood ratio LR^M_ind for 1st-order Markov independence test.
    """
    def Tij(I, i, j):
        return np.sum((I[:-1] == i) & (I[1:] == j))

    T = len(I)
    T1 = np.sum(I)
    pi1 = T1 / T

    T00 = Tij(I, 0, 0)
    T01 = Tij(I, 0, 1)
    T10 = Tij(I, 1, 0)
    T11 = Tij(I, 1, 1)

    pi01 = T01 / (T-T1) if T>T1 else 0
    pi11 = T11 / T1 if T1>0 else 0
    

    term1 = T1 * safe_log(pi1) + (T - T1) * safe_log(1 - pi1)
    term2 = T01 * safe_log(pi01) + T00 * safe_log(1 - pi01) \
          + T11 * safe_log(pi11) + T10 * safe_log(1 - pi11)

    return 1 - chi2.cdf(-2 * (term1 - term2), df=1)

def LRM_ind2(I):
    """
    Computes the likelihood ratio LR^M_ind for 1st-order Markov independence test.
    """
    def Tij(I, i, j):
        return np.sum((I[:-1] == i) & (I[1:] == j))

    T = len(I)
    T1 = np.sum(I)
    pi1 = T1 / T

    T00 = Tij(I, 0, 0)
    T01 = Tij(I, 0, 1)
    T10 = Tij(I, 1, 0)
    T11 = Tij(I, 1, 1)

    pi01 = T01 / (T-T1)
    pi11 = T11 / T1 if T1>0 else 0

    term1 = T1 * safe_log(pi1) + (T - T1) * safe_log(1 - pi1)
    term2 = T01 * safe_log(pi01) + T00 * safe_log(1 - pi01) \
          + T11 * safe_log(pi11) + T10 * safe_log(1 - pi11)

    return -2 * (term1 - term2)



def LRMgen_ind (I, s):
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
    return 1- chi2.cdf(LR_stat, df=1)


def LRMgen_ind2(I, s):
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
    return LR_stat





def compute_duration(I):
    """
    Computes duration series D_i = t_i - t_{i-1}, starting from t_0 = 0.

    Parameters:
    - I: np.array of 0s and 1s (1 if VaR violation occurred at time t)

    Returns:
    - D: list of durations between violations, including from t = 0 to first violation
    """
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
    """
    Computes the test statistic J_ind^h for verifying geometric distribution compliance.

    Parameters:
    - I: np.array, sequence of violations
    - h: int, order of the test statistic

    Returns:
    - J_h: float, test statistic value
    """
    
    D = compute_duration(I)
    a = np.sum(I)/len(I)
    N = len(D)    
    Md = np.zeros(h)

    for d in D:
        Md += geometric_poly(d, a, h)
        
    Jh = 1/N*(Md.T@Md) if N>0 else 0

    return 1 - chi2.cdf(Jh, df=h - 1)  # Convert from 1-element array to scalar


def Jh_ind2(I, h):
    """
    Computes the test statistic J_ind^h for verifying geometric distribution compliance.

    Parameters:
    - I: np.array, sequence of violations
    - h: int, order of the test statistic

    Returns:
    - J_h: float, test statistic value
    """
    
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
    return np.sum(np.diff(binary_series) != 0) + 1


def runs_test_pmf(k, I):
    """
    Compute the probability P(K = k) under independence of VaR violations.
    
    Parameters:
    - K: number of runs
    - T: total number of observations
    - T1: number of violations (ones in the series)
    
    Returns:
    - P(K = k)
    """
    T = len(I)
    T1 = np.sum(I)
    T0 = T-T1 if T-T1 >0 else 0
    if k == 1:
        return 1 if T==T1 or T==T0 else 0
    else:
        if k % 2 == 0:  # k is even
            half = k // 2 - 1 if k>2 else 0
            numerator = 2 * comb(T0 - 1 if T0>1 else 0, half) * comb(T1 - 1 if T1>1 else 0, half)
        else:  # k is odd
            half_floor = (k - 1) // 2 if k>2 else 0
            half_ceil = (k - 1) // 2 - 1 if k>2 else 0
            numerator = (
                comb(T0 - 1 if T0>1 else 0, half_floor) * comb(T1 - 1 if T1>1 else 0, half_ceil) +
                comb(T0 - 1 if T0>1 else 0, half_ceil) * comb(T1 - 1 if T1>1 else 0,  half_floor)           
            )
        denominator = comb(T, T0)
        return numerator / denominator

def runs_p_value (I):
    k = count_runs(I)
    T = len(I)
    T1 = np.sum(I)
    T0 = T - T1
    p_value = 0
    for i in range(1,k+1):
        p_value += runs_test_pmf(i, I)
    return p_value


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


def RVaR_p_value(I, test = "left"):
    T = len(I)
    T1 = np.sum(I)
    T0 = T-T1

    K = runs_support_set(T1, T)
    k = count_runs(I)
    RVaR = k + norm.rvs(loc = 0, scale = 0.001)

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
    """
    Computes durations D and censoring flags C from violation indicators I.

    Parameters:
    - I: np.array of 0s and 1s (1 if VaR violation occurred at time t)

    Returns:
    - D: np.array of durations between violations (or from beginning)
    - violation_times: np.array of times (indices) of violations (excluding possible censored first)
    - C: np.array of censoring flags (0=uncensored, 1=censored)
    """
    violation_indices = np.where(I == 1)[0]

    if np.sum(I) == 0:
        # No violations at all
        print("no violation")
        return np.array([0]), np.array([0]), np.array([1])

    D = []
    C = []

    # Handle first duration:
    if violation_indices[0] != 0:
        # no violation at t=0
        first_duration = violation_indices[0]
        D.append(first_duration)
        C.append(1)

    inter_durations = np.diff(violation_indices)
    D.extend(inter_durations)
    C.extend([0] * len(inter_durations))

    # Handle last violation if no violation at end
    if violation_indices[-1] < len(I) - 1:
        # Sample ends before next violation → censor last duration
        last_duration = len(I) - 1 - violation_indices[-1]
        D.append(last_duration)
        C.append(1)

    if violation_indices[0] != 0:
        violation_indices = np.insert(violation_indices, 0, 0)

    D = np.array(D)
    C = np.array(C)

    return D, violation_indices[:len(D)], C

def hazard_lambda(d, a, b, c, VaR):
    return a * (d ** (b-1)) * np.exp(-c * VaR)


def logf_geom (d, a, b, c, VaR, start_index):
    logterm = np.clip(hazard_lambda(d, a, b, c, VaR[start_index+d]), 1e-12, 1-1e-12)
    logf = np.log(logterm)
    for di in range(1,d):
        logf += np.log(1-np.clip(hazard_lambda(di, a, b, c, VaR[start_index+di]), 1e-12, 1-1e-12))
    return logf

def logS_geom (d, a, b, c, VaR, start_index):
    logS = 0
    for di in range(1,d):
        logS += np.log(1-np.clip(hazard_lambda(di, a, b, c, VaR[start_index+di]), 1e-12, 1-1e-12))
    return logS

def logL_geom (para, D, C, VaR, start_indices):
    
    N = len(D)
    
    a, b, c = para

    logL = 0

    for i in range(N):
        d_i = D[i]
        c_i = C[i]
        start_index = start_indices[i]

        if c_i == 0:
            logL +=  logf_geom(d_i, a, b, c, VaR, start_index)
        else:  # censored
            logL += logS_geom(d_i, a, b, c, VaR, start_index)

    return logL

def neg_logL_geom(para, D, C, VaR, start_indices):
    return -logL_geom(para, D, C, VaR, start_indices)


def estimate_mle_abc(D, C, I, VaR, start_indices):
    init = (np.mean(I), 1, 0)
    bounds = [(1e-6, 1 - 1e-6), (0, 1), (0, None)]
    res = minimize(neg_logL_geom, init, args=(D, C, VaR, start_indices), bounds=bounds)
    if not res.success:
        raise RuntimeError("MLE failed:", res.message)
    return res.x

def compute_geo_ind(I, VaR):
    """
    Computes the likelihood ratio test statistic:
    LR = -2 (logL(estimated params) - logL(null))
    """

    D, start_indices, C = compute_duration_censor(I)

    a_hat, b_hat, c_hat = estimate_mle_abc(D, C, I,  VaR, start_indices)

    logL_alt = logL_geom([a_hat, b_hat, c_hat], D, C, VaR, start_indices)
    logL_null = logL_geom([a_hat, 1, 0], D, C, VaR, start_indices)
    LR = -2 * (logL_null - logL_alt)
    return 1 - chi2.cdf(LR, df=2)


'''    
    ### New run based method

def compute_duration_censor(I):
    """
    Computes duration series D_i = t_i - t_{i-1}, starting from t_0 = 0.

    Parameters:
    - I: np.array of 0s and 1s (1 if VaR violation occurred at time t)

    Returns:
    - D: list of durations between violations, including from t = 0 to first violation
    - violation_times: list of indexes corresponding to time of violation
    - C: list of censored
    """
    violation_indices = np.where(I == 1)[0]
    if len(violation_indices) == 0:
        return np.array([])  # no violations
    t0 = 0
    all_times = np.concatenate(([t0], violation_indices))
    D = np.diff(all_times)
    D[0] = D[0]+1
    C = np.zeros(len(I))
    if all_times[0] != 0:
        C[0] = 1
    if all_times[-1] != len(I)-1:
        C[-1] = 1
    return D, all_times[1:], C

def hazard_lambda(d, a, b, c, VaR):
    return a * (d ** (b-1)) * np.exp(-c * VaR)

def pdf_f_d(d, lambda_vals):
    product_term = np.prod([1 - lambda_vals[i] for i in range(d - 1)]) if d > 1 else 0
    return lambda_vals[d - 1] * product_term

def logpdf_f_d(d, lambda_vals):
    sum_term = np.sum([np.log(1 - lambda_vals[i]) for i in range(d - 1)]) if d > 1 else 0
    return lambda_vals[d - 1] + sum_term

def survival_S_d(d, lambda_vals):
    return np.prod([1 - lambda_vals[i] for i in range(d)])

def logsurvival_S_d(d, lambda_vals):
    return np.sum([np.log(1 - lambda_vals[i]) for i in range(d)])

def log_likelihood(para, D, C, VaR):
    """
    Compute the log-likelihood for durations D, censoring indicators C, and VaR series.
    Params:
    - D: durations array of length N
    - C: censoring indicators (1 = uncensored, 0 = censored)
    - VaR: array of volatility or VaR values at each D[i]
    - a, b, c: parameters
    """
    N = len(D)
    logL = 0

    a, b, c = para
    for i in range(N):
        d_i = D[i]
        c_i = C[i]
        VaR_i = VaR[i]
        lambda_vals = hazard_lambda(np.arange(1, d_i + 1), a, b, c, np.full(d_i, VaR_i))

        if c_i == 0:  # uncensored
            logf_d_i = logpdf_f_d(d_i, lambda_vals)
            logL += logf_d_i
        else:  # censored
            logS_d_i = logsurvival_S_d(d_i, lambda_vals)
            logL += logS_d_i

    return logL

def neg_log_likelihood(para, D, C, VaR):
    return -log_likelihood(para, D, C, VaR)

def estimate_mle_abc(D, duration_times, C, VaR):
    VaR_seq = VaR[duration_times]  # Align to durations
    init = (0.5, 1, 0)
    bounds = [(1e-6, 1 - 1e-6), (0, 1), (0, None)]
    res = minimize(neg_log_likelihood, init, args=(D, C, VaR_seq), bounds=bounds)
    if not res.success:
        raise RuntimeError("MLE failed:", res.message)
    return res.x  # returns (a_hat, b_hat, c_hat)


def compute_LR_stat(I, VaR):
    """
    Computes the likelihood ratio test statistic:
    LR = -2 (logL(estimated params) - logL(null))
    """

    D, duration_times, C = compute_duration_censor(I)

    a_hat, b_hat, c_hat = estimate_mle_abc(D, duration_times, C, VaR)

    # Under null: b = 1, c = 0
    logL_alt = log_likelihood([a_hat, b_hat, c_hat], D, C, VaR)
    logL_null = log_likelihood([a_hat, 1, 0], D, C, VaR)
    LR = -2 * (logL_null - logL_alt)
    return LR

def simulate_volatility(T=500, omega=0.01, alpha=0.05, beta=0.85):
    params = [omega, alpha, beta]  # these correspond to ω, α, β
    model = arch_model(None, mean='constant', vol='GARCH', p=1, q=1)
    sim = model.simulate(params, nobs=T)
    return sim['data'].to_numpy()


    ## literature method


def hazard_weibull(d, a, b):
    return a**b * b *(d ** (b-1)) * np.exp(-a**b*d**b)

def logpdf_f_d(d, lambda_vals):
    sum_term = np.sum([np.log(1 - lambda_vals[i]) for i in range(d - 1)]) if d > 1 else 0
    return lambda_vals[d - 1] + sum_term

def logsurvival_S_d(d, lambda_vals):
    return np.sum([np.log(1 - lambda_vals[i]) for i in range(d)])

def log_weibulllh(para, D, C):
    """
    Compute the log-likelihood for durations D, censoring indicators C, and VaR series.
    Params:
    - D: durations array of length N
    - C: censoring indicators (1 = uncensored, 0 = censored)
    - a, b, c: parameters
    """
    N = len(D)
    logL = 0

    a, b = para
    for i in range(N):
        d_i = D[i]
        c_i = C[i]
        lambda_vals = hazard_weibull(np.arange(1, d_i + 1), a, b)

        if c_i == 0:  # uncensored
            logf_d_i = logpdf_f_d(d_i, lambda_vals)
            logL += logf_d_i
        else:  # censored
            logS_d_i = logsurvival_S_d(d_i, lambda_vals)
            logL += logS_d_i

    return logL

def neg_log_weibulllh(para, D, C):
    return -log_weibulllh(para, D, C)

def estimate_mle_ab(D, C):
    init = (0.05, 1)
    bounds = [(1e-6, 1 - 1e-6), (0, 1)]
    res = minimize(neg_log_weibulllh, init, args=(D, C), bounds=bounds)
    if not res.success:
        raise RuntimeError("MLE failed:", res.message)
    return res.x  # returns (a_hat, b_hat, c_hat)


def compute_LR_wb(I):
    """
    Computes the likelihood ratio test statistic:
    LR = -2 (logL(estimated params) - logL(null))
    """

    D, _, C = compute_duration_censor(I)

    a_hat, b_hat = estimate_mle_ab(D, C)

    # Under null: b = 1, c = 0
    logL_alt = log_weibulllh([a_hat, b_hat], D, C)
    logL_null = log_weibulllh([a_hat, 1], D, C)
    LR = -2 * (logL_null - logL_alt)
    return LR    
    
'''