import unittest
from types import SimpleNamespace
import numpy as np
from v3_design import jobs, physical, PROXIES
from physics_scene_builder import resolve_wall_gap
from v3_passage import PassageOdometry,enable,segment_error,REV,SOLE
from recovery_launcher import ROOT,LIB,read

class Development(unittest.TestCase):
    def test_family_and_reference(self):
        rows=jobs();seen={};ids=set()
        for key,r in rows.items():
            if r['split']=='engineering':continue
            self.assertIn(r['split'],('train','validation'))
            self.assertEqual(seen.setdefault(r['family'],r['split']),r['split'])
            scene=physical(r)['scene_config']
            if r['passage']:
                self.assertEqual(physical(rows[key[:-4]])['scene_config'],scene)
            else:
                self.assertNotIn(scene['physical_config_id'],ids);ids.add(scene['physical_config_id'])
            if r.get('gap_m'):
                control=physical(rows[key[:2]+('S2' if r['scene']=='H5' else 'S1')])['scene_config']
                for k in ['geometry','topology','physics','sheets']:self.assertEqual(scene[k],control[k])
        self.assertEqual(len(ids),27)

    def test_interpolation_interface(self):
        baseline=jobs()['a_S4'];ids=[]
        for gap in (.02,.04,.05,.055,.05632,.06):
            scene=physical(dict(baseline,gap_m=gap))['scene_config'];ids.append(scene['physical_config_id'])
            self.assertEqual(resolve_wall_gap(scene['wall']),gap)
        self.assertEqual(len(set(ids)),6)
        for gap in [.019,.06001,float('nan')]:
            with self.assertRaises(ValueError):physical(dict(baseline,gap_m=gap))

    def test_sole_morphology(self):
        library=ROOT/LIB if (ROOT/LIB).exists() else ROOT/'external_inputs/windows_calibration'/LIB.name
        for side in ('left','right'):
            parts=[i for i in read(library)['parts'] if i['body_name']==side+'_ankle_roll_link']
            np.testing.assert_allclose(SOLE,[p['center_body_m'] for p in parts],atol=1.e-7)
            np.testing.assert_allclose([p['radius_m'] for p in parts],.005,atol=1.e-7)

    def test_binding_comparison(self):
        from copy import deepcopy
        from v3_handover import compare_morphology
        library=ROOT/LIB if (ROOT/LIB).exists() else ROOT/'external_inputs/windows_calibration'/LIB.name
        baseline=read(library)
        host=deepcopy(baseline)
        compare_morphology(host,baseline)
        next(x for x in host['parts'] if x['type']=='sphere')['radius_m']+=.001
        with self.assertRaises(AssertionError):compare_morphology(host,baseline)

    def test_odom_switch(self):
        p=dict(passage_odometry=REV,r2m_execution_mode='A1-Probe',passage_side='center',recovery_governor='COUPLED_V3')
        e=SimpleNamespace(protocol=p,core_probe_done=False,feedback_leg='pass',odom=SimpleNamespace(pose=np.eye(4),last_yaw_rate=0.,uncertainty_m=.01))
        for mode in ('A1-Probe','A2-Autonomous','A1-Passage'):
            p['r2m_execution_mode']=mode
            with self.assertRaises(ValueError):enable(e)
        e.core_probe_done=True;enable(e);self.assertIsInstance(e.odom,PassageOdometry)
        feet=np.tile(np.eye(4),(2,1,1));feet[:,2,3]=-.7
        for k in range(21):
            feet[:,0,3]=-.001*k
            e.odom.update_proprioception(feet,np.zeros(3),[0.,0.,-1.],[.2,0.,0.],.005)
        np.testing.assert_allclose(e.odom.pose[:2,3],[.02,0.])
        np.testing.assert_allclose(segment_error([3.,-.25],0.),[.70,-.25])
        np.testing.assert_allclose(segment_error([.3,.1],0.),[.3,.1])

if __name__=='__main__':unittest.main()
