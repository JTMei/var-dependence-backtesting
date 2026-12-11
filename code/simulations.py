"""Thesis simulation definitions. No experiments run on import.

These functions were checked only with tiny synthetic unit-test inputs. Saved
results are historical and have not been recomputed after the corrections.
"""
import warnings
import numpy as np
import pandas as pd
from arch.univariate import ZeroMean, GARCH, Normal
from test_functions import LRM_ind,LRMgen_ind,Jh_ind,runs_p_value,RVaR_p_value,compute_geo_ind

TEST_NAMES=['LRM_ind','LRgenM_ind(s=5)','LRgenM_ind(s=10)','LRgenM_ind(s=15)',
            'J2_ind','RDVaR','RVaR']
VAR_LEVELS=(.01,.025,.05)  # Match thesis prose and Table 1 headings.
SAMPLE_SIZES=(250,500,750,1000)
RHOS=(.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6)

def get_alpha(rho,beta=.85):
    # Retain the thesis's piecewise squared-return dependence construction.
    discriminant=(2*rho)**2-4*(rho*beta-rho/beta)
    alpha1=(-2*rho+np.sqrt(discriminant))/2 if discriminant>=0 else np.nan
    alpha=alpha1 if np.isfinite(alpha1) and (alpha1+beta)**2+2*alpha1**2<1 else rho-beta/3
    if alpha<0: raise ValueError('Thesis mapping gives negative alpha for these parameters')
    return float(alpha)

def simulate_garch_returns(T,omega,alpha,beta,rng=None):
    if T<2 or omega<=0 or alpha<0 or beta<0: raise ValueError('Invalid GARCH parameters')
    rng=np.random.default_rng() if rng is None else rng
    if alpha+beta>=1:
        warnings.warn('Thesis parameter grid includes nonstationary GARCH; finite initialization is used.',RuntimeWarning)
    model=ZeroMean(volatility=GARCH(p=1,q=1),distribution=Normal(seed=rng))
    initial=omega/(1-alpha-beta) if alpha+beta<1 else omega
    sim=model.simulate([omega,alpha,beta],nobs=T,burn=500,initial_value_vol=initial)
    R,vol=sim['data'].to_numpy(),sim['volatility'].to_numpy()
    if not np.isfinite(R).all() or not np.isfinite(vol).all(): raise RuntimeError('Nonfinite simulated returns')
    return R,vol

def generate_violations(R,omega=None,alpha=None,beta=None,alpha_level=.05):
    # Preserve original full-sample quantile alternative; not a trading backtest.
    return (R<np.quantile(R,alpha_level)).astype(int)

def _pvalues(I,rng):
    return np.array([LRM_ind(I),LRMgen_ind(I,5),LRMgen_ind(I,10),LRMgen_ind(I,15),
                     Jh_ind(I,2),runs_p_value(I),RVaR_p_value(I,rng=rng)])

def accuracy_test(length,varlvl,N=10000,seed=2025):
    if N<1 or not 0<varlvl<1: raise ValueError('Invalid repetitions or VaR probability')
    rng=np.random.default_rng(seed);counts=np.zeros((3,7))
    for _ in range(N):
        values=_pvalues(rng.binomial(1,varlvl,length),rng)
        counts+=values[None,:]<np.array([.01,.05,.10])[:,None]
    return {(length,varlvl,level):counts[j]/N for j,level in enumerate([1,5,10])}

def power_test(rho,length=1000,varlvl=.05,N=10000,beta=.85,omega=.01,seed=2025):
    if N<1 or not 0<varlvl<1: raise ValueError('Invalid repetitions or VaR probability')
    rng=np.random.default_rng(seed);counts=np.zeros(7);alpha=get_alpha(rho,beta)
    for _ in range(N):
        R,_=simulate_garch_returns(length,omega,alpha,beta,rng)
        counts+=_pvalues(generate_violations(R,alpha_level=varlvl),rng)<.05
    return counts/N

def geometric_experiment(length,varlvl=.05,N=2000,rho=None,seed=2025):
    """Size (rho=None) or power: failures counted, no redraw/selection loop.

    Rates use all attempted repetitions, with failed fits recorded separately.
    They are lower bounds when failures>0, not silently conditional success rates.
    """
    if N<1 or not 0<varlvl<1: raise ValueError('Invalid repetitions or VaR probability')
    rng=np.random.default_rng(seed);counts=np.zeros(3);failures=0
    alpha=.05 if rho is None else get_alpha(rho)
    for _ in range(N):
        R,_=simulate_garch_returns(length,.01,alpha,.85,rng)
        I=rng.binomial(1,varlvl,length) if rho is None else generate_violations(R,alpha_level=varlvl)
        VaR=np.full(length,np.quantile(R,varlvl))
        try:
            p=compute_geo_ind(I,VaR)
        except RuntimeError:
            failures+=1;continue
        if not np.isfinite(p): failures+=1;continue
        counts+=p<np.array([.01,.05,.10])
    return {'rejection_rates':(counts/N).tolist(),'rejection_counts':counts.astype(int).tolist(),
            'attempts':N,'fit_failures':failures,'valid_fits':N-failures}

def power_tables(results,labels=TEST_NAMES):
    """One table per actual returned test; validates labels/vector lengths."""
    if any(len(values)!=len(labels) for values in results.values()):
        raise ValueError('Result vector and label counts disagree')
    rhos=sorted({r for r,n in results});lengths=sorted({n for r,n in results})
    frames={}
    for j,label in enumerate(labels):
        df=pd.DataFrame(index=rhos,columns=lengths,dtype=float)
        for (rho,length),values in results.items(): df.loc[rho,length]=values[j]
        frames[label]=df
    return frames
