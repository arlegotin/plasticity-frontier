"""Generator and access tests use analytic moments and observed byte identities."""
import importlib
from dataclasses import replace
import math
import unittest
from unittest.mock import patch
import numpy as np
from scipy.integrate import quad

from prepared_learning.nonlinear.config import Phase, StudyConfig


class DataTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('prepared_learning.nonlinear.data')
        except ModuleNotFoundError:
            self.fail('stateless nonlinear data boundary is not implemented')
        self.config = StudyConfig()
        self.key = self.api.RngKey('mechanism2026110302', Phase.MECHANISM, 0)

    def test_signal_normalization_and_affine_diagnostic(self):
        self.assertAlmostEqual((24/13)*(13/12)/2, 1.)
        explained = quad(lambda w:(1+w*w)*math.exp(-w*w), .75, 1.5)[0]/.75
        self.assertAlmostEqual(explained, .63138, delta=1e-5)
        config = replace(self.config, phase=Phase.FIXTURE, target_queries=32)
        values = []
        for task in range(2048):
            case = self.api.exploratory_case(config, replace(self.key, task=task), Phase.MECHANISM)
            values.append(self.api.score_prediction(np.zeros(32), case))
        self.assertAlmostEqual(float(np.mean(values)), 1., delta=.07)

    def test_qr_sign_and_per_preparation_orientation(self):
        environment = self.api._environment(self.config, self.key)
        np.testing.assert_allclose(environment.rotation.T@environment.rotation, np.eye(8), atol=1e-14)
        np.testing.assert_allclose(np.linalg.eigvalsh(environment.covariance), np.sort(4.**(-np.arange(8)/7)), rtol=1e-13)
        self.assertTrue(np.all(environment.r_diagonal >= 0))
        other = self.api._environment(self.config, replace(self.key, replicate=1))
        self.assertFalse(np.array_equal(environment.rotation, other.rotation))

    def test_exact_source_label_counts(self):
        bank = self.api.source_bank(self.config, self.key)
        self.assertEqual((len(bank.train), len(bank.validation), bank.unique_labels), (1024, 256, 118784))
        first = bank.train[0]
        self.assertEqual((first.support.X.shape, first.query_inputs.X.shape), ((16, 8), (64, 8)))
        self.assertTrue(set(vars(bank)).isdisjoint({'rotation', 'covariance', 'u', 'phase', 'omega', 'A'}))

    def test_noisy_source_queries(self):
        config = replace(self.config, phase=Phase.FIXTURE, train_tasks=8, validation_tasks=4)
        bank = self.api.source_bank(config, self.key)
        task_key = bank.train[0].key
        teacher = self.api._teacher(config, task_key)
        noiseless = self.api._latent(teacher, bank.train[0].query_inputs.X)
        self.assertGreater(np.linalg.norm(bank.train[0].query_y-noiseless), .1)
        self.assertFalse(np.array_equal(bank.train[0].support.X, bank.train[0].query_inputs.X[:16]))

    def test_zero_direction_explicit_failure(self):
        with patch.object(self.api, '_direction_draw', return_value=np.zeros(8)):
            with self.assertRaisesRegex(ValueError, 'zero direction'):
                self.api._teacher(self.config, self.key)

    def test_stream_hashes_disjoint(self):
        keys = [self.key.child('environment'), self.key.child('train', 0), self.key.child('validation', 0), self.key.child('support'), self.key.child('query'), self.key.child('noise'), self.key.child('initialization'), self.key.child('minibatch'), self.key.child('bootstrap')]
        self.assertEqual(len({key.key_hash for key in keys}), len(keys))
        self.assertFalse(np.array_equal(self.api.rng_for(keys[0]).normal(size=10), self.api.rng_for(keys[1]).normal(size=10)))
        self.assertNotEqual(self.key.child('a', 1).key_hash, self.key.child('a1').key_hash)
        self.assertNotEqual(self.key.child('a', 1).key_hash, self.key.child('a', '1').key_hash)
        np.testing.assert_array_equal(self.api.rng_for(keys[0]).normal(size=10), self.api.rng_for(keys[0]).normal(size=10))

    def test_nested_truth_sentinel_rejected(self):
        with self.assertRaises((TypeError, ValueError)):
            self.api.require_support({'observed': {'X': np.ones((16, 8)), 'y': np.ones(16)}, 'nested': {'u': np.ones(8)}})
        case = self.api.exploratory_case(self.config, self.key, Phase.MECHANISM)
        with self.assertRaises((TypeError, ValueError)):
            self.api.require_support(case)
        self.api.require_support(case.support)

    def test_protected_requires_capability(self):
        key = replace(self.key, phase=Phase.CONFIRM)
        with self.assertRaises((ValueError, PermissionError)):
            self.api.exploratory_case(self.config, key, Phase.CONFIRM)
        with self.assertRaises((ValueError, PermissionError)):
            self.api.protected_case(self.config, key, None)
        with self.assertRaises((ValueError, PermissionError)):
            self.api.source_bank(self.config, key)

    def test_duplicate_episode_states_share_only_data(self):
        config = replace(self.config, phase=Phase.FIXTURE, train_tasks=2, validation_tasks=2)
        bank = self.api.source_bank(config, self.key)
        ids = self.api.episode_ids(self.key, update=0, logical_batch=16, train_tasks=2)
        self.assertEqual(len(ids), 16)
        self.assertLess(len(set(ids)), 16)
        self.assertEqual(ids, self.api.episode_ids(self.key, update=0, logical_batch=16, train_tasks=2))
        with self.assertRaises(ValueError):
            bank.train[0].support.X.setflags(write=True)
        with self.assertRaises(ValueError):
            bank.train[0].query_y[0] = 0

    def test_same_key_reproduction_and_invalid_scores(self):
        a = self.api.exploratory_case(self.config, self.key, Phase.MECHANISM)
        b = self.api.exploratory_case(self.config, self.key, Phase.MECHANISM)
        np.testing.assert_array_equal(a.support.y, b.support.y)
        np.testing.assert_array_equal(a.query_inputs.X, b.query_inputs.X)
        self.assertNotEqual(a.support.observation_hash, a.query_inputs.observation_hash)
        for prediction in [np.zeros((256, 1)), np.full(256, np.nan), np.zeros(255)]:
            with self.assertRaises((TypeError, ValueError)):
                self.api.score_prediction(prediction, a)
