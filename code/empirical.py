"""Opt-in empirical workflow; imports never download data or run experiments."""
from pathlib import Path
import numpy as np
import pandas as pd
from test_functions import LRM_ind2,LRMgen_ind2,Jh_ind2,RVaR_p_value,runs_p_value,compute_geo_ind
from var_models import MODEL_NAMES,normalVaR,studentVaR,garchVaR,historicalVaR,fhistoricalVaR

TEST_NAMES=['LRM_ind','LRgenM_ind(s=5)','LRgenM_ind(s=10)','LRgenM_ind(s=15)','J2_ind','RVaR','RDVaR','LRgeom_ind']

def download_returns(ticker,start='2010-01-01',end='2020-06-01'):
    """Fixed warm-up/study dates; fresh data are not the original snapshot."""
    import yfinance as yf
    data=yf.Ticker(ticker).history(start=start,end=end,auto_adjust=False)
    if data.empty: raise RuntimeError('Market data download returned no rows')
    data.index=data.index.tz_localize(None)
    return pd.DataFrame({'LogReturn':np.log(data.Close/data.Close.shift(1))}).dropna()

def _dataset(dataset):
    data=dataset[['LogReturn']].sort_index().copy()
    if not isinstance(data.index,pd.DatetimeIndex) or data.index.has_duplicates:
        raise ValueError('Require unique DatetimeIndex')
    if data.index.tz is not None: data.index=data.index.tz_localize(None)
    if not np.isfinite(data.to_numpy()).all(): raise ValueError('Returns must be finite')
    return data

def get_training_dates(dataset,end_date,window=500):
    data=_dataset(dataset).loc[:pd.Timestamp(end_date)]
    if len(data)<window: raise ValueError('Insufficient evaluation observations')
    return data.index[-window:].to_numpy()

def get_training_set(dataset,end_date,window=500):
    data=_dataset(dataset)
    return data.loc[get_training_dates(data,end_date,window)].to_numpy()

def get_all_training_sets(dataset,start,end,window=500):
    return {date:get_training_set(dataset,date,window) for date in pd.date_range(start,end,freq=pd.offsets.MonthEnd())}

def get_8VaR(date,dataset):
    prior=_dataset(dataset).loc[lambda d:d.index<pd.Timestamp(date),'LogReturn']
    if len(prior)<1000: raise ValueError('Need 1000 strictly prior observations')
    short,long=prior.tail(250).to_numpy(),prior.tail(1000).to_numpy()
    return np.array([normalVaR(short),studentVaR(short,nu=8),garchVaR(long),garchVaR(long,GJR=True),
        garchVaR(long,distri='t',nu=6),garchVaR(long,GJR=True,distri='t',nu=6),historicalVaR(short),fhistoricalVaR(short)])

def violation_process(training_dates,R,dataset):
    dates=pd.DatetimeIndex(training_dates);data=_dataset(dataset)
    expected=data.loc[dates,'LogReturn'].to_numpy();realized=np.asarray(R).reshape(-1)
    if len(dates)!=len(realized) or not np.array_equal(expected,realized):
        raise ValueError('Return observations and forecast dates are misaligned')
    forecasts=np.array([get_8VaR(date,data) for date in dates])
    return (realized[:,None]<forecasts).astype(int),forecasts

def MC_pvalues(I,N=1000,rng=None):
    """Plug-in Bernoulli calibration with ties and finite-MC correction."""
    I=np.asarray(I)
    if N<1: raise ValueError('N must be positive')
    rng=np.random.default_rng() if rng is None else rng
    funcs=[LRM_ind2,lambda x:LRMgen_ind2(x,5),lambda x:LRMgen_ind2(x,10),lambda x:LRMgen_ind2(x,15),lambda x:Jh_ind2(x,2)]
    observed=np.array([fn(I) for fn in funcs]);counts=np.zeros(5)
    for _ in range(N):
        simulated=rng.binomial(1,I.mean(),len(I))
        counts+=np.array([fn(simulated) for fn in funcs])>=observed
    return ((counts+1)/(N+1)).tolist()

def evaluate_monthly(dataset,start='2019-01-01',end='2020-05-31',window=500,N=1000,seed=2025):
    data=_dataset(dataset);rng=np.random.default_rng(seed);results={}
    for date in pd.date_range(start,end,freq=pd.offsets.MonthEnd()):
        dates=get_training_dates(data,date,window);R=data.loc[dates,'LogReturn'].to_numpy()
        I,VaR=violation_process(dates,R,data)
        results[date]=np.array([MC_pvalues(I[:,j],N,rng)+[RVaR_p_value(I[:,j],rng=rng),runs_p_value(I[:,j]),compute_geo_ind(I[:,j],VaR[:,j])] for j in range(8)])
    return results

def plot_test_timeseries(results,output=None):
    """Plot supplied estimates without replacing values or modifying inputs."""
    import matplotlib.pyplot as plt
    dates=sorted(results);values=np.stack([results[d] for d in dates])
    if values.shape[1:]!=(8,8): raise ValueError('Expected 8 models x 8 tests')
    fig,axes=plt.subplots(3,3,figsize=(15,12),sharex=True,sharey=True)
    for j,ax in enumerate(axes.flat[:8]):
        for k,label in enumerate(MODEL_NAMES): ax.plot(dates,values[:,k,j],label=label)
        ax.set_title(TEST_NAMES[j]);ax.axhline(.05,color='red',linestyle='--');ax.set_ylim(0,1);ax.grid(True)
    fig.delaxes(axes.flat[-1]);handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=4);fig.tight_layout(rect=[0,0,1,.94])
    if output is not None:
        path=Path(output);path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path)
    return fig
