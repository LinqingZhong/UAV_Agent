import unittest
from contextlib import contextmanager, nullcontext

from uav_agent.airsim_run import _scored_episode


@contextmanager
def failing_teardown():
    yield
    raise RuntimeError('Continuous environment worker failed')


class AirSimReportTests(unittest.TestCase):
    def test_completed_scores_and_perception_counters_survive_teardown_error(self):
        for passed in (True, False):
            with self.subTest(passed=passed):
                summary = {}
                with _scored_episode(failing_teardown(), summary):
                    summary.update(evaluator_report={'success': passed}, perception={'cloud_image_reviews': 0})
                self.assertIs(summary['evaluator_report']['success'], passed)
                self.assertEqual(summary['perception']['cloud_image_reviews'], 0)
                self.assertIn('Continuous environment worker failed', summary['cleanup_error'])

    def test_unscored_teardown_and_errors_inside_episode_propagate(self):
        with self.assertRaises(RuntimeError), _scored_episode(failing_teardown(), {}):
            pass
        with self.assertRaisesRegex(ValueError, 'observation'):
            with _scored_episode(nullcontext(), {'evaluator_report': {'success': True}}):
                raise ValueError('observation')
