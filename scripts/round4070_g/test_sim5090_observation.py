import unittest
import numpy as np

from sim5090_observation import window_indices


class CausalWindowTests(unittest.TestCase):
    def test_real_two_second_window_precedes_retraction_and_ignores_future(self):
        t = np.arange(4800)*.005
        phases = np.full(len(t),'stand',dtype='U32')
        phases[1400:2600] = 'bilateral_bounded_probe'
        phases[2600:] = 'coordinated_retract'
        indices,entry = window_indices(t,phases)
        self.assertEqual(entry,1400)
        self.assertEqual((indices[0],indices[-1]),(2000,2400))
        later = np.r_[t,t[-1]+np.arange(1,201)*.005]
        changed = np.r_[phases,np.full(200,'future_changed')]
        np.testing.assert_array_equal(window_indices(later,changed)[0],indices)

    def test_early_stop_uses_observed_samples_only(self):
        t = np.arange(500)*.005
        phases = np.full(500,'bilateral_bounded_probe',dtype='U32')
        phases[180:] = 'coordinated_retract'
        indices,_ = window_indices(t,phases)
        np.testing.assert_array_equal(indices,np.arange(180))
        self.assertLess(t[indices[-1]],t[180])

    def test_rejects_clock_reversal_instead_of_fabricating_history(self):
        with self.assertRaises(ValueError):
            window_indices([0,.005,.004,.015],['bilateral_bounded_probe']*4)


if __name__=='__main__':
    unittest.main()
