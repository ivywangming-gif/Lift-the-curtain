import unittest
import numpy as np
from system_probe import Probe,P,B,corroboration,RECOVERY
import torch

def sample(t=101,mm=55):
    return dict(step=t,valid=True,phase='ADVANCE',candidate=0,own_pose=np.eye(4),
        fk=np.array([[.3+mm/1000,0.,0.]]*2),q=np.zeros(29),q_cmd=np.zeros(29),
        qdot=np.zeros(29),effort=np.zeros(29),upper_ref=np.zeros(14),planned_upper=np.zeros((3,14)),
        base_command=np.zeros(3),own_velocity=np.zeros(2),own_height=.8,
        gravity=np.array([0.,0.,-1.]),imu_ang_vel=np.zeros(3))

class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
    def setUp(self):
        self.s=Probe()
        self.cfg=dict(point=[.3,0,0],normal=[1,0,0],error_bound_mm=15,exposure_step=100,
                      exposure_ns=500_000_000,max_age_ns=12_000_000,recovery_timeout_ns=1_000_000_000)
        self.s.reset('A',**self.cfg)
    def take(self,t=101,d=55,**kwargs):
        out=self.s.observe(sample(t,d),sample_ns=t*5000000,now_ns=t*5000000,**kwargs)
        self.assertFalse(out['model_authority'])
        self.assertIsNone(out['stop_request'])
        return out
    def end(self,d=91,**kw):
        for t in range(101,104):
            self.assertIsNone(self.take(t,d)['decision'])
        return self.take(104,d,**kw)
    def write(self,t=104):
        return self.s.record_write(dict(cause='MM90_TARGET',dispatch_step=104,target_set_step=104,
             write_step=t,dispatch_ns=520000001,target_set_ns=520000002,write_ns=520000003))
    def test_target_recovery_reset(self):
        r=self.end(terminal='MM90_TARGET')
        self.assertEqual(r['decision']['label'],P)
        self.assertFalse(r['complete'])
        self.write()
        for i,k in enumerate(RECOVERY):
            r=self.s.motion(k,105+i,525000000+i*5000000)
        self.assertTrue(r['complete'])
        self.s.reset('B',**self.cfg)
        self.assertIsNone(self.s._model.state)
        self.assertEqual(len(self.s.log),1)
        self.assertIsNone(self.take()['decision'])
    def test_only_physical_end(self):
        self.assertIsNone(self.end(86)['decision'])
    def test_guard_wins(self):
        r=self.end(terminal='MM90_TARGET',protected=True)
        self.assertTrue(r['protected'])
        self.assertEqual((r['decision']['source'],r['decision']['label']),('PROTECTION',B))
    def test_terminal_budget(self):
        self.assertEqual(self.end(60,terminal='ADVANCE_BUDGET')['decision']['label'],B)
    def test_terminal_budget_pass(self):
        self.assertEqual(self.end(86,terminal='ADVANCE_BUDGET')['decision']['label'],P)
    def test_missing_event(self):
        self.assertEqual(self.end()['state'],'FAULT')
    def test_invalid(self):
        row=sample();row['effort'][1]=np.nan
        r=self.s.observe(row,sample_ns=505000000,now_ns=505000000)
        self.assertIsNone(r['decision']);self.assertEqual(r['state'],'FAULT')
    def test_truth_rejected(self):
        r=self.s.observe(dict(sample(),wall_gap=0),sample_ns=505000000,now_ns=505000000)
        self.assertEqual(r['state'],'FAULT')
    def test_skipped(self):
        self.assertEqual(self.take(102)['state'],'FAULT')
    def test_late(self):
        self.assertEqual(self.s.watchdog(520000000)['fault'],'SENSOR_TIMEOUT')
    def test_fail_after_decision(self):
        self.end(terminal='MM90_TARGET')
        r=self.write(105)
        self.assertIsNone(r['decision']);self.assertTrue(r['stale_decision'])
    def test_timeout_after_write(self):
        self.end(terminal='MM90_TARGET');self.write()
        self.assertEqual(self.s.watchdog(2000000000)['fault'],'RECOVERY_TIMEOUT')
    def test_interrupted(self):
        self.take()
        with self.assertRaises(RuntimeError):self.s.reset('B',**self.cfg)
        self.s.abort('HOST_ABORT')
        self.s.reset('B',**self.cfg)
        self.assertEqual(self.s.status()['state'],'ADVANCE')
    def test_no_authority(self):
        def fixture(row):
            self.s._model.rule.diag=dict(strongL=1,vL=8,effort_changeL=.3,strongR=0)
            return dict(request=B,score=.1)
        self.s._model.observe=fixture
        r=self.take()
        self.assertEqual(r['shadow']['advisory'],B)
        self.assertIsNone(r['decision'])
        self.assertEqual(r['shadow']['expires_step'],104)
        self.assertFalse(r['shadow']['model_applied'])
    def test_no_cross_hand(self):
        self.assertEqual(corroboration(B,dict(strongL=1,vL=30,strongR=0,vR=0)),[])
    def test_no_false_target(self):
        self.assertEqual(self.end(75,terminal='MM90_TARGET')['state'],'FAULT')
    def test_bounds(self):
        with self.assertRaises(ValueError):Probe().reset('X',**dict(self.cfg,error_bound_mm=16))
if __name__=='__main__':unittest.main(verbosity=2)
