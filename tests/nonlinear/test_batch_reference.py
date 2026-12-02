"""Execution batching is checked over repeated full logical updates."""
import importlib.util
import unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional nonlinear dependency torch is absent')

from pathlib import Path
import tempfile

from prepared_learning.nonlinear.config import Phase, StudyConfig, TRAINED_IDS


class BatchReferenceTests(unittest.TestCase):
    def test_twenty_updates_keep_all_methods_and_paired_states(self):
        from checks.nonlinear_batch_reference import run_reference
        config = StudyConfig(phase=Phase.FIXTURE, d=3, width=6, support_size=4, train_tasks=2, validation_tasks=2, train_queries=7, validation_queries=9, target_queries=7, logical_meta_batch=16, max_outer_updates=20)
        with tempfile.TemporaryDirectory() as directory:
            result = run_reference(config, Path(directory))
            self.assertTrue(Path(result['artifact_path']).is_file())
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(set(result['methods']), set(TRAINED_IDS))
        self.assertEqual(result['source_training_outer_updates'], 360)
        self.assertEqual(result['source_training_episode_presentations'], 5760)
        self.assertEqual(result['unique_source_labels'], 48)
        self.assertFalse(result['confirmatory'])
        self.assertTrue(all(row['schedule_equal'] and row['optimizer_steps_equal'] for row in result['methods'].values()))


if __name__ == '__main__':
    unittest.main()
