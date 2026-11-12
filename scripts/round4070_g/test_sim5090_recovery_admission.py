"""Regression checks for per-configuration physical qualification."""
import copy
import unittest

from run_sim5090_recovery400 import numerical_job_admitted


class NumericalAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.plan = {'configuration_admission_run_ids':{'a':['a1','a2','a3'],'b':['b1','b2','b3']}}
        self.state = {'completed':{name:dict(fully_labeled=True,exported=True,
            hard_stop=None,audit_failure=None) for name in ('a1','a2','a3')}}
        self.repeat = dict(config='a',run_id='a4')

    def test_all_three_actual_exports_required(self):
        self.assertTrue(numerical_job_admitted(self.repeat,self.state,self.plan))
        for field,value in (('fully_labeled',False),('exported',False),
                ('hard_stop','FOLLOWUP_JOINT_VELOCITY_LIMIT'),('audit_failure','AUDIT_OR_EXPORT_FAILED')):
            with self.subTest(field=field):
                state = copy.deepcopy(self.state)
                state['completed']['a2'][field] = value
                self.assertFalse(numerical_job_admitted(self.repeat,state,self.plan))
        del self.state['completed']['a2']
        self.assertFalse(numerical_job_admitted(self.repeat,self.state,self.plan))

    def test_unrelated_failure_does_not_block_qualified_configuration(self):
        self.state['completed']['b1'] = dict(fully_labeled=False,exported=True)
        self.assertTrue(numerical_job_admitted(self.repeat,self.state,self.plan))
        self.assertFalse(numerical_job_admitted(dict(config='b',run_id='b4'),self.state,self.plan))

    def test_qualification_runs_can_execute_without_circular_gate(self):
        self.assertTrue(numerical_job_admitted(dict(config='b',run_id='b1'),self.state,self.plan))
        self.assertTrue(numerical_job_admitted(dict(config='legacy',run_id='old1'),self.state,self.plan))


if __name__=='__main__':
    unittest.main()
