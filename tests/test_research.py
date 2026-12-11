"""Offline unit/regression tests; no market downloads or thesis experiment reruns."""
from pathlib import Path
import sys
import json
import itertools
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import xlogy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import test_functions as tf
import var_models as vm
import empirical as emp
import simulations as sim


class IndependenceTests(unittest.TestCase):
    def test_runs_pmf_matches_exhaustive_small_binary_sequences(self):
        for n in range(2,8):
            for ones in range(n+1):
                observed={}
                for locations in itertools.combinations(range(n),ones):
                    x=np.zeros(n,dtype=int);x[list(locations)]=1
                    k=tf.count_runs(x);observed[k]=observed.get(k,0)+1
                total=sum(observed.values())
                for k in range(1,n+2):
                    self.assertAlmostEqual(tf.runs_test_pmf(k,x),observed.get(k,0)/total,places=12)

    def test_markov_matches_conditional_likelihood(self):
        I=np.array([0,0,1,1,0,1,0,0,0,1])
        counts=np.array([[3,3],[2,1]])
        p=counts[:,1]/counts.sum(axis=1)
        alt=sum(xlogy(counts[:,1],p)+xlogy(counts[:,0],1-p))
        nullp=counts[:,1].sum()/counts.sum()
        null=xlogy(counts[:,1].sum(),nullp)+xlogy(counts[:,0].sum(),1-nullp)
        self.assertAlmostEqual(tf.LRM_ind2(I),2*(alt-null))

    def test_constant_and_invalid_indicators(self):
        for I in [np.zeros(10,dtype=int),np.ones(10,dtype=int)]:
            for fn in [tf.LRM_ind,lambda x:tf.LRMgen_ind(x,5),lambda x:tf.Jh_ind(x,2),tf.runs_p_value]:
                self.assertEqual(fn(I),1)
            self.assertEqual(tf.compute_geo_ind(I,np.full(10,-.02)),1)
        for x in [[],[1],[0,2],[0,np.nan],[[0,1]]]:
            with self.assertRaises(ValueError): tf.LRM_ind(x)

    def test_randomized_runs_reproducible(self):
        I=np.array([0,0,1,0,1,1,0])
        self.assertEqual(tf.RVaR_p_value(I,rng=np.random.default_rng(9)),tf.RVaR_p_value(I,rng=np.random.default_rng(9)))

    def test_safe_log_and_duration(self):
        with np.errstate(all='raise'): np.testing.assert_equal(tf.safe_log([0,1]),[0,0])
        np.testing.assert_equal(tf.compute_duration([0,1,0,0,1]),[2,3])
        self.assertAlmostEqual(tf.geometric_poly(3,.1,2)[0],(1-.1*3)/np.sqrt(.9))

    def test_censored_geometric_likelihood_counts_all_survival_days(self):
        I=np.array([0,0,1,0,1,0,0])
        D,start,C=tf.compute_duration_censor(I)
        np.testing.assert_equal(D,[3,2,3]);np.testing.assert_equal(start,[-1,2,4])
        np.testing.assert_equal(C,[1,0,1])
        # First hit is conditioned away; five survival days and one uncensored hit.
        value=tf.logL_geom((.2,1,0),D,C,np.full(7,-.02),start)
        self.assertAlmostEqual(value,np.log(.2)+5*np.log(.8))

    def test_geometric_fit_finite_and_repeatable(self):
        I=np.array([0,0,1,0,0,0,1,1,0,0,0,0,1,0,0,1,0,0,0,0])
        VaR=np.linspace(-.04,-.01,len(I))
        a=tf.compute_geo_ind(I,VaR);b=tf.compute_geo_ind(I,VaR)
        self.assertTrue(0<=a<=1);self.assertEqual(a,b)
        with self.assertRaises(ValueError): tf.compute_geo_ind(I,VaR[:-1])


class ForecastTests(unittest.TestCase):
    def test_historical_one_based_order_statistic(self):
        self.assertEqual(vm.historicalVaR(np.arange(1,21),.05),1)

    def test_filtered_historical_ranks_residuals_not_raw_returns(self):
        res=SimpleNamespace(resid=np.array([-4.,-3.,2.,1.]),conditional_volatility=np.array([4.,1.,1.,1.]))
        with patch.object(vm,'_fit',return_value=(res,1)),patch.object(vm,'_forecast',return_value=(.1,2)):
            self.assertAlmostEqual(vm.fhistoricalVaR(np.array([-4.,-3.,2.,1.]),.25),.1-6)

    def test_eight_forecasts_on_one_synthetic_window(self):
        rng=np.random.default_rng(17)
        data=pd.DataFrame({'LogReturn':rng.normal(0,.01,1001)},index=pd.bdate_range('2010-01-01',periods=1001))
        values=emp.get_8VaR(data.index[-1],data)
        self.assertEqual(values.shape,(8,));self.assertTrue(np.isfinite(values).all())
        # Changing the forecast-day return cannot change a strictly prior forecast.
        changed=data.copy();changed.iloc[-1,0]=10
        np.testing.assert_allclose(emp.get_8VaR(data.index[-1],changed),values)

    def test_future_and_current_observations_excluded(self):
        data=pd.DataFrame({'LogReturn':np.arange(1100,dtype=float)},index=pd.bdate_range('2010-01-01',periods=1100))
        samples=[]
        def forecast(x,*args,**kwargs): samples.append(np.asarray(x));return -.1
        with patch.multiple(emp,normalVaR=forecast,studentVaR=forecast,garchVaR=forecast,historicalVaR=forecast,fhistoricalVaR=forecast):
            emp.get_8VaR(data.index[1050],data)
        self.assertEqual([len(s) for s in samples],[250,250,1000,1000,1000,1000,250,250])
        self.assertTrue(all(s.max()==1049 for s in samples))

    def test_alignment_rejects_wrong_return_window(self):
        data=pd.DataFrame({'LogReturn':np.arange(30,dtype=float)},index=pd.bdate_range('2020-01-01',periods=30))
        dates=emp.get_training_dates(data,data.index[-1],5)
        with self.assertRaises(ValueError): emp.violation_process(dates,np.arange(5),data)

    def test_monthly_uses_each_months_dates(self):
        data=pd.DataFrame({'LogReturn':np.arange(80,dtype=float)},index=pd.bdate_range('2020-01-01',periods=80))
        called=[]
        def violations(dates,R,frame):
            np.testing.assert_equal(R,frame.loc[dates,'LogReturn'])
            called.append(pd.Timestamp(dates[-1]))
            return np.zeros((len(dates),8),dtype=int),np.zeros((len(dates),8))
        with patch.object(emp,'violation_process',side_effect=violations),patch.object(emp,'MC_pvalues',return_value=[1.]*5),patch.object(emp,'compute_geo_ind',return_value=1.):
            emp.evaluate_monthly(data,'2020-02-01','2020-03-31',window=5,N=1)
        self.assertEqual(called,[pd.Timestamp('2020-02-28'),pd.Timestamp('2020-03-31')])

    def test_mc_ties_do_not_reject_constant_sequence(self):
        self.assertEqual(emp.MC_pvalues(np.zeros(10,dtype=int),N=2,rng=np.random.default_rng(1)),[1.]*5)

    def test_plot_values_labels_and_inputs_unchanged(self):
        values=np.arange(64).reshape(8,8)/64
        data={pd.Timestamp('2020-01-31'):values.copy(),pd.Timestamp('2020-02-29'):values.copy()}
        before={d:v.copy() for d,v in data.items()};fig=emp.plot_test_timeseries(data)
        for j,ax in enumerate(fig.axes):
            self.assertEqual(ax.get_title(),emp.TEST_NAMES[j])
            for k,line in enumerate(ax.lines[:8]):
                np.testing.assert_equal(line.get_ydata(),[values[k,j]]*2)
                self.assertEqual(line.get_label(),vm.MODEL_NAMES[k])
        for d in data: np.testing.assert_equal(before[d],data[d])
        plt.close(fig)


class BookkeepingTests(unittest.TestCase):
    def test_geometric_denominator_and_failures_without_redrawing(self):
        R=np.linspace(-.1,.1,20)
        with patch.object(sim,'simulate_garch_returns',return_value=(R,np.ones(20))) as draw,patch.object(sim,'compute_geo_ind',side_effect=[.001,RuntimeError('MLE failed'),.2]):
            result=sim.geometric_experiment(20,N=3)
        self.assertEqual(draw.call_count,3)
        self.assertEqual(result['fit_failures'],1)
        np.testing.assert_allclose(result['rejection_rates'],[1/3]*3)

    def test_accuracy_and_power_bookkeeping_with_fixed_fixtures(self):
        with patch.object(sim,'_pvalues',return_value=np.full(7,.02)):
            accuracy=sim.accuracy_test(20,.05,N=2)
            with patch.object(sim,'simulate_garch_returns',return_value=(np.arange(20),np.ones(20))):
                power=sim.power_test(.1,20,N=2)
        np.testing.assert_equal(accuracy[(20,.05,1)],np.zeros(7))
        np.testing.assert_equal(accuracy[(20,.05,5)],np.ones(7));np.testing.assert_equal(power,np.ones(7))

    def test_simulator_single_tiny_path_reproducible(self):
        a=sim.simulate_garch_returns(20,.01,.05,.85,np.random.default_rng(1))
        b=sim.simulate_garch_returns(20,.01,.05,.85,np.random.default_rng(1))
        np.testing.assert_equal(a,b)

    def test_table_dimensions_and_labels(self):
        frames=sim.power_tables({(.1,250):[.12]},labels=['LRgeom_ind'])
        self.assertEqual(frames['LRgeom_ind'].loc[.1,250],.12)
        with self.assertRaises(ValueError): sim.power_tables({(.1,250):[.12]})


if __name__=='__main__': unittest.main()
