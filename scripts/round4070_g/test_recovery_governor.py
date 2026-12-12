import unittest
import numpy as np

from recovery_governor import CoupledGovernor, FREE, PROGRESS, path_step


def path(t):
    return np.array([t,t*t,-t,2*t,0,0,-t]*2)


class TestLoad(unittest.TestCase):
    def test_bilateral_target_lag_only(self):
        for enabled,lag,expected in [(False,[.006,.006],False),(True,[.006,0],False),
                                     (True,[.006,.006],True)]:
            c=CoupledGovernor(bilateral_confirmation=enabled)
            _,stop=c.update(np.ones(2)*.3,np.zeros(2),np.ones(2)*.2,
                            np.ones(2)*.05,np.zeros(2),lag)
            self.assertEqual(stop,expected)

    def test_stable_odometry_means_a_full_second(self):
        from recovery_governor import odometry_settled
        window=[]
        for i in range(51):
            self.assertFalse(odometry_settled(window,[i*.0003,0]))
        for i in range(51):
            stable=odometry_settled(window,[.015,0])
        self.assertTrue(stable)
        self.assertEqual(len(window),51)
        with self.assertRaises(ValueError):odometry_settled(window,[np.nan,0])

    def test_both_arms_unload_and_no_infeasible_freeze(self):
        c=CoupledGovernor()
        pr=np.ones(2)*.2
        for i in range(5):
            c.update(pr,np.ones(2)*.006,np.ones(2)*.14,np.ones(2)*.05,np.ones(2)*.05)
        for i in range(2):
            scale,stop=c.update(pr,np.array([.017,.004]),np.array([.2,.12]),
                                np.ones(2)*.05,np.array([0,.05]))
            self.assertEqual(stop,i==1)
            self.assertLess(scale,.1)
        self.assertTrue(c.release)
        self.assertEqual(c.update(pr,np.zeros(2),np.zeros(2),np.ones(2)*.05,np.ones(2)*.05),(0.,True))

    def test_normal_motion(self):
        c=CoupledGovernor()
        for p,x in zip(PROGRESS,FREE):
            for lag in (0,.04):
                a,b=c.update(np.full(2,p),np.full(2,x),np.full(2,.24),
                             np.full(2,.05),np.full(2,.05-lag))
                self.assertEqual((a,b),(1.,False))

    def test_load_with_progress(self):
        c=CoupledGovernor()
        for _ in range(50):
            self.assertEqual(c.update(np.full(2,.28),np.full(2,.023),np.full(2,.32),
                                      np.full(2,.05),np.full(2,.047)),(1.,False))

    def test_no_stale_advance_after_reversal(self):
        pr=np.full(2,.2)
        q=path(.2)
        for step in [.8]*10+[-.2]*65:
            old=pr.copy()
            pr,q2=path_step(path,pr,q,step,.5)
            self.assertLessEqual(abs(q2-q).max(),.010001)
            self.assertTrue(np.all((pr-old)*np.sign(step)>=0))
            np.testing.assert_allclose(q2,path(pr[0]))
            q=q2
        self.assertEqual(pr.max(),0.)

    def test_nonfinite_and_invalid_seed(self):
        c=CoupledGovernor()
        with self.assertRaises(ValueError):c.update(*[np.full(2,np.nan)]*5)
        with self.assertRaises(ValueError):path_step(path,np.zeros(2),np.ones(14),.1,.5)

    def test_slew_lag_with_decreasing_position_error(self):
        c=CoupledGovernor()
        c.ref_rate=np.array([.052,.053])
        x=np.array([.15,.15])
        scale,stop=c.update(x,np.array([.0012,.0035]),np.array([.134,.12]),c.ref_rate,
                            np.array([.013,.054]),np.array([.0179,0]))
        self.assertTrue(stop)
        self.assertEqual(scale,0)
        c=CoupledGovernor()
        self.assertFalse(c.update(x,x*0,x,x,x,np.full(2,.0179))[1])

    def test_raw_protection(self):
        c=CoupledGovernor()
        self.assertTrue(c.update(np.zeros(2),np.zeros(2),np.array([.72,0]),np.zeros(2),np.zeros(2))[1])


if __name__=='__main__':unittest.main()
