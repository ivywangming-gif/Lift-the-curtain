import unittest
from types import SimpleNamespace
import numpy as np
from analyze_sim5090_experiment_a import metrics,deadlines
from sim5090_experiment_a_geometry import center_plane_map


class ExperimentATests(unittest.TestCase):
    def test_fragmented_surface_fit_rejects_background_and_floor(self):
        from sim5090_expa_robust_plane import visible_plane
        # Optical Z -> robot X, optical X/Y -> robot Y/Z.
        tr=np.eye(4);tr[:3,:3]=[[0,0,1],[1,0,0],[0,1,0]]
        depth=np.full((80,100),.5);depth[::5,:]=4.
        k=np.array([[100.,0,50],[0,100.,40],[0,0,1.]])
        fit=visible_plane(depth,k,tr,np.ones(depth.shape,dtype=bool))
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit['point'][0],.5)
        self.assertFalse(fit['truth_used'])
        depth[:55,:]=4.
        # A tiny foreground patch is not allowed to stand for the whole target.
        depth[55:,:]=.5
        fit=visible_plane(depth,k,tr,np.ones(depth.shape,dtype=bool))
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit['point'][0],4.)

    def test_local_visual_prerequisite_does_not_reclassify_zero_step_faults(self):
        from run_sim5090_core_v4_experiment_a import local_prerequisite_faults
        items=[dict(id='pvc',scene_id='PVC'),dict(id='mesh',scene_id='MESH')]
        cp=dict(completed=[dict(id='pvc',technical_error='CORE_ALIGNMENT_NO_VISIBLE_PLANE',native_physics_steps=2804),
                           dict(id='mesh',technical_error='CORE_ALIGNMENT_NO_VISIBLE_PLANE',native_physics_steps=0)])
        self.assertEqual([f['scene_id']for f in local_prerequisite_faults(cp,items)],['PVC'])
        # A genuinely revised initialization adapter is not the unchanged
        # failed prerequisite; retain its separate circuit identity.
        items[0]['initialization_adapter']='REPAIRED_ADAPTER'
        self.assertEqual(local_prerequisite_faults(cp,items)[0]['initialization_adapter'],'REPAIRED_ADAPTER')

    def test_initial_matched_walls_do_not_invent_independent_outer_families(self):
        from report_sim5090_experiment_a import analysis_family
        families={analysis_family(dict(physical_family='expa_panel_'+s))for s in('S1','S4','S5','S6')}
        self.assertEqual(len(families),1)
        self.assertNotIn(analysis_family(dict(physical_family='expa_panel_S2')),families)

    def test_plane_only_rgbd_video_overlay_does_not_require_invented_width(self):
        from sim5090_passage_video_overlay import annotate
        image=np.zeros((120,300,3),dtype=np.uint8)
        result=annotate(image,dict(intrinsic=np.eye(3),camera_to_robot=np.eye(4),robot_to_odometry=np.eye(4)),
                        dict(visual_target_odom_m=[1.,0.]),dict(width_m=None,allowance_m=0.))
        self.assertEqual(result.shape,image.shape)
        self.assertGreater(int(result.max()),0)

    def test_nearfield_plane_does_not_invent_aperture_edges(self):
        frontal=dict(point=[.35,.01,.16],normal=[-1,0,0],visible_samples=4000,residual_p95_m=.001)
        result=center_plane_map(frontal,np.eye(4),[0,0,-1],2000,'actual_frame.npz')
        self.assertIsNone(result['width_m'])
        self.assertFalse(result['aperture_edges_observed'])
        self.assertEqual(result['allowance_m'],0.)
        self.assertEqual(result['normal'],[-1.,0.,0.])

    def test_bad_depth_fit_cannot_supply_navigation_map(self):
        with self.assertRaises(ValueError):
            center_plane_map(dict(point=[.3,0,0],normal=[-1,0,0],visible_samples=4000,residual_p95_m=.1),np.eye(4),[0,0,-1],0,'bad_frame.npz')

    def test_no_decision_and_fallback_stay_in_denominators(self):
        rows=[]
        for i,label,decision,source,correct in [
            (0,'B','BLOCKED','BUDGET_FALLBACK_BLOCKED',True),
            (1,'B',None,'SAFETY_OVERRIDE',False),
            (2,'P','BLOCKED','EARLY_EVIDENCE_BLOCKED',False),
            (3,'U','PASSABLE','FULL_BUDGET_EVIDENCE_PASSABLE',False)]:
            rows.append(dict(id=str(i),label=label,decision=decision,decision_source=source,correct=correct,decision_time_s=2.,execution_success=False,physical_config_id=str(i),physical_family=str(i)))
        result=metrics(rows)
        self.assertEqual(result['U'],1)
        self.assertAlmostEqual(result['all_reference_correct_decision_rate'],1/3)
        self.assertAlmostEqual(result['no_decision_rate'],1/3)
        self.assertEqual(result['TCDR_B'],0.)
        self.assertEqual(result['false_reject'],1.)
        at_end=[r for r in deadlines(rows)if r['deadline_s']==3.]
        self.assertEqual(at_end[0]['B'],.5)
        self.assertEqual(at_end[1]['B'],0.)

    def test_controlled_start_initializes_legal_drift_reference(self):
        from sim5090_core_probe import CoreProbeSkills
        obj=SimpleNamespace(protocol={'experiment_a_controlled_alignment':True},
            feedback_target=None,odom=SimpleNamespace(pose=np.eye(4)),
            freeze_navigation_map=lambda:None,elapsed=2800,dt=.005,
            transition=lambda *args:None)
        obj.odom.pose[:2,3]=[.12,-.03]
        CoreProbeSkills.begin_precontact_alignment(obj)
        np.testing.assert_array_equal(obj.feedback_target,[.12,-.03])
        obj.odom.pose[0,3]=1.
        self.assertEqual(obj.feedback_target[0],.12)


if __name__=='__main__':unittest.main()
