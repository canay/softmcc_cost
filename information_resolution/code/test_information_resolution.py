import unittest
import numpy as np
from run_information_resolution import synthetic_population, mean_tail_bounds, summarize_sets


class ScientificChecks(unittest.TestCase):
    def test_calibrated_control(self):
        p0,p1,w0,w1,meta = synthetic_population()
        np.testing.assert_allclose(w1@p1, [.68,.68,1,.5], atol=1e-15)
        np.testing.assert_allclose(w0@p0, [.32,.32,0,.5], atol=1e-15)
        risks = .5*(w1@(p1<.5)) + .5*(w0@(p0>=.5))
        np.testing.assert_allclose(risks,[.2,.32,0,.5], atol=1e-15)
        for j in (0,1):
            for v in np.unique(np.r_[p0[:,j],p1[:,j]]):
                positive = .5*w1[p1[:,j]==v].sum()
                total = positive+.5*w0[p0[:,j]==v].sum()
                self.assertAlmostEqual(positive/total,v)

    def test_direct_laws_and_extremes(self):
        rng = np.random.default_rng(18)
        for _ in range(100):
            p0,p1 = rng.random((13,7)),rng.random((11,7))
            t = np.arange(.1,1,.1)
            a,b = p1.mean(0),p0.mean(0)
            lo1,hi1,lo0,hi0 = mean_tail_bounds(a,a,b,b,t)
            fn,fp = (p1[...,None]<t).mean(0),(p0[...,None]>=t).mean(0)
            self.assertTrue(np.all((lo1<=fn+1e-12)&(fn<=hi1+1e-12)))
            self.assertTrue(np.all((lo0<=fp+1e-12)&(fp<=hi0+1e-12)))
            wide = mean_tail_bounds(np.maximum(0,a-.2),np.minimum(1,a+.2),np.maximum(0,b-.1),np.minimum(1,b+.1),t)
            self.assertTrue(np.all(wide[0]<=lo1+1e-12) and np.all(wide[1]>=hi1-1e-12))
        perfect = mean_tail_bounds(np.array([1.]),np.array([1.]),np.array([0.]),np.array([0.]),t)
        self.assertTrue(all((v==0).all() for v in perfect))

    def test_ties_and_pair_certification(self):
        p0,p1,w0,w1,_ = synthetic_population()
        t = np.array([.5])
        fn = np.einsum('n,nmt->mt',w1,(p1[...,None]<t))
        fp = np.einsum('n,nmt->mt',w0,(p0[...,None]>=t))
        exact = tuple(x[None,...] for x in [fn,fn,fp,fp])
        width,cert,wrong,cov = summarize_sets(exact,fn,fp,[.5],t)
        self.assertTrue((width==0).all() and (wrong==0).all() and cov.all())
        self.assertTrue((cert==1).all())


if __name__ == '__main__':
    unittest.main()
