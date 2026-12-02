"""Resource admission uses effective limits and preserves unknown capabilities."""
import contextlib
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('prepared_learning.nonlinear.runtime')
        except ModuleNotFoundError:
            self.fail('nonlinear runtime/resource admission is not implemented')

    def runtime(self, **changes):
        record = {'logical_cpu_count': 16, 'affinity_cpu_count': 8, 'quota_cpu_count': 2., 'available_ram_bytes': 12*1024**3, 'free_disk_bytes': 30*1024**3, 'peak_rss_bytes': 128*1024**2}
        record.update(changes)
        return record

    def test_missing_torch_is_structured_nonzero(self):
        from prepared_learning.nonlinear.cli import main
        with tempfile.TemporaryDirectory() as directory, patch.object(self.api, '_torch_module', return_value=None):
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                code = main(['doctor', '--output', directory])
            payload = json.loads(stream.getvalue())
            self.assertNotEqual(code, 0)
            self.assertEqual(payload['code'], 'DEPENDENCY_UNAVAILABLE')
            self.assertTrue(Path(payload['artifact_path']).is_file())

    def test_cpu_quota_affinity_minimum(self):
        envelope = self.api.resolve_envelope(self.runtime(), {})
        self.assertEqual((envelope.intraop_threads, envelope.interop_threads), (2, 1))
        self.assertEqual(self.api.resolve_envelope(self.runtime(quota_cpu_count=None), {}).intraop_threads, 4)

    def test_cgroup_ram_and_disk_envelopes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path/'cpu.max').write_text('200000 100000\n')
            (path/'memory.max').write_text(str(6*1024**3))
            (path/'memory.current').write_text(str(2*1024**3))
            limits = self.api.linux_limits(path)
        self.assertEqual(limits['quota_cpu_count'], 2.)
        self.assertEqual(limits['cgroup_available_ram_bytes'], 4*1024**3)
        envelope = self.api.resolve_envelope(self.runtime(available_ram_bytes=4*1024**3, free_disk_bytes=6*1024**3), {})
        self.assertEqual(envelope.ram_bytes, 2*1024**3)
        self.assertIsNone(envelope.disk_bytes)

    def test_framework_overhead_reported(self):
        runtime = self.runtime(available_ram_bytes=2*1024**3, peak_rss_bytes=2*1024**3)
        with self.assertRaisesRegex(ValueError, 'framework overhead'):
            self.api.resolve_envelope(runtime, {})
        envelope = self.api.resolve_envelope(runtime, {'ram_bytes': 3*1024**3})
        self.assertEqual(envelope.ram_bytes, 3*1024**3)

    def test_walltime_default_null(self):
        self.assertIsNone(self.api.resolve_envelope(self.runtime(), {}).walltime_seconds)
        with self.assertRaises(ValueError):
            self.api.resolve_envelope(self.runtime(), {'logical_meta_batch': 2})

    def test_peak_units_and_timing_boundaries(self):
        value, timing = self.api.timed_call('forward', lambda: sum(range(100)))
        self.assertEqual(value, 4950)
        self.assertGreater(timing['wall_ns'], 0)
        self.assertGreater(timing['peak_rss_bytes'], 0)
        self.assertEqual(timing['device'], 'cpu')
        self.assertEqual(timing['peak_scope'], 'process_lifetime_high_water')

    def test_real_runtime_cpu_capability(self):
        record = self.api.discover_runtime()
        self.assertGreater(record['logical_cpu_count'], 0)
        self.assertGreater(record['free_disk_bytes'], 0)
        self.assertIn('python', record)
        self.assertIn('torch', record)

    def test_real_doctor_artifact_is_finite_json(self):
        from prepared_learning.nonlinear.store import read_json
        with tempfile.TemporaryDirectory() as directory:
            artifact = self.api.doctor(Path(directory))
            report = read_json(Path(directory)/artifact.path)
            self.assertIn(report['code'], ('CPU_REFERENCE_READY', 'DEPENDENCY_UNAVAILABLE', 'EXPLORATORY_FEASIBILITY_UNRESOLVED', 'NUMERICAL_UNRESOLVED'))
            self.assertTrue(json.dumps(report, allow_nan=False))

    def test_resource_monitor_ram_disk_and_cached_scan(self):
        from prepared_learning.nonlinear.config import OperationalEnvelope
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'record').write_bytes(b'x'*2048)
            envelope = OperationalEnvelope(10**9, 1024, 1)
            with patch.object(self.api, 'peak_rss_bytes', return_value=100):
                monitor = self.api.ResourceMonitor(envelope, (root,))
                with self.assertRaises(self.api.OperationalLimitError):
                    monitor.check(force=True)
            with patch.object(self.api, 'peak_rss_bytes', return_value=10**10):
                with self.assertRaises(self.api.OperationalLimitError):
                    self.api.ResourceMonitor(envelope, (root,)).check()
            with patch.object(self.api, 'peak_rss_bytes', return_value=100):
                monitor = self.api.ResourceMonitor(OperationalEnvelope(10**9, 10**6, 1), (root,))
                first = monitor.check(force=True)
                with patch.object(monitor, '_disk_bytes', side_effect=AssertionError('unbounded repeated disk traversal')):
                    second = monitor.check()
                self.assertEqual(first['storage_bytes'], second['storage_bytes'])
