"""Regressions for exact scene-state replay and missing contact measurements."""
import unittest
import numpy as np

from sim5090_scene_recording_v2 import (
    actor_pose_wxyz, contact_sensor_peaks, moving_paths, require_same_tick_replay,
)


class RecordedSceneTests(unittest.TestCase):
    def recording(self):
        return dict(paths=np.asarray(['/World/Support']), step=np.asarray([0, 20, 40]),
            physics_time_s=np.asarray([.015, .115, .215]),
            pose_world_xyz_wxyz=np.tile([1., 2., 3., 1., 0., 0., 0.], (3, 1, 1)))

    def test_actor_and_com_quaternion_order_are_not_interchanged(self):
        # A 90-degree rotation around Z has distinct XYZW and WXYZ layouts.
        a = np.sqrt(.5)
        np.testing.assert_allclose(actor_pose_wxyz([[1, 2, 3, 0, 0, a, a]]), [1, 2, 3, a, 0, 0, a])
        with self.assertRaises(ValueError):
            actor_pose_wxyz([[1, 2, 3, 0, 0, 0, 0]])

    def test_exact_native_clock_including_warmup(self):
        np.testing.assert_array_equal(require_same_tick_replay(self.recording(), ['/World/Support'],
            np.asarray([20, 40]), np.asarray([.115, .215])), [1, 2])
        with self.assertRaisesRegex(ValueError, 'same-tick'):
            require_same_tick_replay(self.recording(), ['/World/Support'], np.asarray([20]), np.asarray([.1]))

    def test_missing_tick_is_never_interpolated(self):
        with self.assertRaisesRegex(ValueError, 'same-tick'):
            require_same_tick_replay(self.recording(), ['/World/Support'], np.asarray([21]), np.asarray([.12]))
        with self.assertRaisesRegex(ValueError, 'same-tick'):
            require_same_tick_replay(self.recording(), ['/World/Support'], np.asarray([60]), np.asarray([.315]))

    def test_wrong_actor_duplicate_tick_and_invalid_pose_rejected(self):
        with self.assertRaisesRegex(ValueError, 'inventory'):
            require_same_tick_replay(self.recording(), ['/World/Different'], [0], [.015])
        data = self.recording(); data['step'][1] = 0
        with self.assertRaisesRegex(ValueError, 'unique'):
            require_same_tick_replay(data, ['/World/Support'], [0], [.015])
        data = self.recording(); data['pose_world_xyz_wxyz'][0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'shape or values'):
            require_same_tick_replay(data, ['/World/Support'], [0], [.015])

    def test_door_and_support_are_both_required(self):
        self.assertEqual(moving_paths(dict(dynamic_body_paths=['/World/Rail'],
            door=dict(door_path='/World/Door'))), ['/World/Door', '/World/Rail'])

    def test_no_contact_samples_is_not_measured_zero(self):
        report = contact_sensor_peaks([], ['left_hand'])['left_hand']
        self.assertIsNone(report['max_force_n'])
        self.assertEqual(report['measurement_status'], 'NO_SAMPLES')
        actual = contact_sensor_peaks([[[0., 0., 0.]], [[3., 4., 0.]]], ['left_hand'])['left_hand']
        self.assertEqual(actual['max_force_n'], 5.)
        self.assertEqual(actual['recorded_samples'], 2)
        self.assertEqual(actual['nonzero_recorded_samples'], 1)


if __name__ == '__main__':
    unittest.main()
