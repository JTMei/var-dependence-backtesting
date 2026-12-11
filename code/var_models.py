"""Eight return-VaR forecasts in thesis Section 5. No data download on import."""
import numpy as np
from scipy.stats import norm, t
from arch import arch_model

MODEL_NAMES=['Normal',"Student's t",'GARCH-Normal','GJR-GARCH-Normal','GARCH-t','GJR-GARCH-t','HS','FHS']

def _sample(sample,p):
    x=np.asarray(sample,dtype=float)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all() or not 0<p<1:
        raise ValueError('Require finite one-dimensional sample and 0 < var_lvl < 1')
    return x

def normalVaR(sample_R,var_lvl=.05):
    x=_sample(sample_R,var_lvl)
    return float(x.mean()+x.std()*norm.ppf(var_lvl))

def studentVaR(sample_R,nu=8,var_lvl=.05):
    x=_sample(sample_R,var_lvl)
    if nu<=2: raise ValueError('Require nu > 2')
    return float(x.mean()+x.std()*t.ppf(var_lvl,nu)*np.sqrt((nu-2)/nu))

def _fit(x,GJR=False,distri='normal'):
    if x.std()==0: raise ValueError('GARCH requires nonconstant returns')
    scale=1/x.std()
    model=arch_model(x*scale,vol='GARCH',p=1,o=int(GJR),q=1,mean='Constant',dist=distri,rescale=False)
    res=model.fit(disp='off',show_warning=False)
    if res.convergence_flag!=0:
        raise RuntimeError('GARCH optimization failed: '+str(res.optimization_result.message))
    return res,scale

def _forecast(res,scale):
    fc=res.forecast(horizon=1,reindex=False)
    return float(fc.mean.iloc[-1,0]/scale),float(np.sqrt(fc.variance.iloc[-1,0])/scale)

def garchVaR(sample_R,var_lvl=.05,GJR=False,distri='Normal',nu=8):
    """Conditional one-step forecast; explicit nu retains original fixed-df quantile.

    nu=None optionally uses fitted t degrees of freedom. Original workflow uses 6.
    """
    x=_sample(sample_R,var_lvl);name=distri.lower()
    if name not in ('normal','student','studentst','t'): raise ValueError('Unknown innovation distribution')
    res,scale=_fit(x,GJR,'normal' if name=='normal' else 't')
    mu,sigma=_forecast(res,scale)
    if name=='normal': return mu+sigma*norm.ppf(var_lvl)
    df=float(res.params['nu']) if nu is None else nu
    if df<=2: raise ValueError('Require nu > 2')
    return mu+sigma*t.ppf(var_lvl,df)*np.sqrt((df-2)/df)

def _rank_quantile(x,p):
    # One-based nearest rank for the thesis order statistic R_(Tp).
    k=max(1,min(len(x),int(np.ceil(len(x)*p))))-1
    return float(np.partition(x,k)[k])

def historicalVaR(sample_R,var_lvl=.05):
    return _rank_quantile(_sample(sample_R,var_lvl),var_lvl)

def fhistoricalVaR(sample_R,var_lvl=.05):
    """Equations 36-37: rank standardized residuals, then forecast/rescale."""
    x=_sample(sample_R,var_lvl);res,scale=_fit(x)
    residuals=np.asarray(res.resid)/np.asarray(res.conditional_volatility)
    mu,sigma=_forecast(res,scale)
    return mu+sigma*_rank_quantile(residuals,var_lvl)
