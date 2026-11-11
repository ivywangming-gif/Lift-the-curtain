"""Check label masking, abstention and physical-group isolation."""
import unittest

import numpy as np

from freeze_sim5090_cohort import assign_groups
from train_sim5090_screening import metrics, calibrate


class ScreeningContracts(unittest.TestCase):
    def test_unknown_and_abstention_are_not_negative_labels(self):
        result = metrics(np.array([1,0,-1]),np.array([.9,.5,.1]),np.array([1,-1,0]))
        self.assertEqual((result['n'],result['tp'],result['tn'],result['fp'],result['fn'],result['uncertain']),
            (2,1,0,0,0,1))
        self.assertEqual(result['coverage'],.5)
        self.assertEqual(result['blocked_recall'],0.)

    def test_saturated_model_can_abstain_without_false_pass(self):
        y,p = np.array([0,0,1,1]),np.ones(4,np.float32)
        point = calibrate(y,p)
        d = np.where(p>=point['high'],1,np.where(p<point['low'],0,-1))
        self.assertTrue(np.all(d==-1))

    def test_configurations_and_empty_reference_are_isolated(self):
        rows = []
        for label in ('PASSABLE','BLOCKED'):
            for config in range(5):
                for seed in (1,2):
                    rows.append(dict(group=f'{label}_{config}',
                        labels=dict(left=label,right=label,overall=label),
                        scene_id='BI_A03_EMPTY_CONTROL' if label=='PASSABLE' and config==0 else 'OTHER',seed=seed))
        roles = assign_groups(rows)
        self.assertEqual(roles['PASSABLE_0'],'train')
        self.assertEqual(len(roles),10)
        for role in ('train','validation','calibration','test'):
            self.assertEqual({r['labels']['overall'] for r in rows if roles[r['group']]==role},
                {'PASSABLE','BLOCKED'})

    def test_rare_asymmetric_outcomes_remain_whole_configurations(self):
        rows = [dict(group=f'{label}_{i}',labels=dict(left=label,right=label,overall=label),
            scene_id='OTHER',seed=1) for label in ('PASSABLE','BLOCKED') for i in range(10)]
        rows.append(dict(group='asymmetric',labels=dict(left='BLOCKED',right='PASSABLE',overall='PASSABLE'),
            scene_id='OTHER',seed=1))
        roles = assign_groups(rows)
        self.assertIn('asymmetric',roles)
        for role in ('train','validation','calibration','test'):
            for target in ('left','right','overall'):
                self.assertEqual({r['labels'][target] for r in rows if roles[r['group']]==role},
                    {'PASSABLE','BLOCKED'})


if __name__=='__main__':
    unittest.main()
