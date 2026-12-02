"""Measured capabilities, operational admission and explicitly bounded timing."""
from dataclasses import asdict
from datetime import UTC, datetime
import errno
import importlib.metadata
import math
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid

from .config import OperationalEnvelope
from .store import ArtifactRef, _atomic_json, _hash_file


class OperationalLimitError(RuntimeError):
    """Equivalent work can resume; this is not a failed scientific method."""


def is_storage_exhaustion(error):
    """Recognize actual filesystem/SQLite exhaustion through explicit causes."""
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, OSError) and current.errno in (errno.ENOSPC, errno.EDQUOT):
            return True
        if isinstance(current, sqlite3.Error):
            code = getattr(current, 'sqlite_errorcode', None)
            if (type(code) is int and code & 255 == sqlite3.SQLITE_FULL) or str(current).lower() == 'database or disk is full':
                return True
        pending.append(current.__cause__ if current.__cause__ is not None else current.__context__ if not current.__suppress_context__ else None)
    return False


def is_resource_interruption(error):
    return isinstance(error, OperationalLimitError) or is_storage_exhaustion(error)


def _storage_directory(path):
    directory = Path(path).resolve()
    while not directory.is_dir() and directory.parent != directory:
        directory = directory.parent
    return directory


def available_disk_bytes(path):
    """Actual destination-filesystem availability, without a policy fraction."""
    return int(shutil.disk_usage(_storage_directory(path)).free)


class ResourceMonitor:
    def __init__(self, envelope, roots, *, destination=None):
        self.envelope = envelope
        candidates = sorted({Path(path).resolve() for path in roots}, key=lambda path: len(path.parts))
        self.roots = tuple(path for index, path in enumerate(candidates) if not any(path.is_relative_to(parent) for parent in candidates[:index]))
        self.destination = Path(destination).resolve() if destination is not None else self.roots[0]
        self.last_scan = None
        self.storage_bytes = None

    def _disk_bytes(self):
        total = 0
        for root in self.roots:
            if root.is_file():
                total += root.stat().st_size
            elif root.is_dir():
                for path in root.rglob('*'):
                    if path.is_file() and not path.is_symlink():
                        total += path.stat().st_size
        return total

    def check(self, *, force=False):
        peak = peak_rss_bytes()
        if peak > self.envelope.ram_bytes:
            raise OperationalLimitError('measured process peak RSS exceeds declared RAM ceiling; preserve checkpoints and resume equivalent work')
        now = time.perf_counter_ns()/1e9
        if force or self.last_scan is None or (self.envelope.disk_bytes is not None and now-self.last_scan >= 60):
            self.storage_bytes = self._disk_bytes()
            self.last_scan = time.perf_counter_ns()/1e9
        if self.envelope.disk_bytes is not None and self.storage_bytes > self.envelope.disk_bytes:
            raise OperationalLimitError('measured study storage exceeds explicitly supplied external disk limit; preserve checkpoints and resume equivalent work')
        free = available_disk_bytes(self.destination)
        if free <= 0:
            raise OperationalLimitError('actual destination filesystem has no available space; preserve committed evidence and resume after capacity is restored')
        return {'peak_rss_bytes': peak, 'storage_bytes': self.storage_bytes, 'free_disk_bytes': free, 'storage_policy': 'actual_filesystem' if self.envelope.disk_bytes is None else 'explicit_external_limit', 'storage_scan_monotonic': self.last_scan, 'storage_scan_max_interval_seconds': 60 if self.envelope.disk_bytes is not None else None, 'scope_roots': [str(path) for path in self.roots]}


_RESOURCE_MONITORS = {}


def resource_monitor(path, envelope):
    path = Path(path).resolve()
    repository = Path(__file__).resolve().parents[3]
    if path.is_relative_to(repository):
        roots = [repository/name for name in ('runs/nonlinear_v1', 'reports/nonlinear_v1', 'artifacts/nonlinear_v1', 'locks/nonlinear_v1', '.venv-nonlinear')]
        if not any(path.is_relative_to(root) for root in roots):
            roots.append(path)
    else:
        root = path
        for parent in path.parents:
            identity = parent/'identity.json'
            if identity.exists():
                try:
                    data = __import__('json').loads(identity.read_text())
                    if 'confirmatory' in data and 'method_id' not in data:
                        root = parent
                        break
                except (OSError, ValueError):
                    pass
        roots = [root]
    key = (tuple(sorted(str(root) for root in roots)), envelope, _storage_directory(path).stat().st_dev)
    if key not in _RESOURCE_MONITORS:
        _RESOURCE_MONITORS[key] = ResourceMonitor(envelope, roots, destination=path)
    return _RESOURCE_MONITORS[key]


def _torch_module():
    try:
        import torch
        return torch
    except (ImportError, OSError):
        return None


def linux_limits(root=Path('/sys/fs/cgroup')):
    root = Path(root)
    result = {'quota_cpu_count': None, 'cgroup_ram_limit_bytes': None, 'cgroup_available_ram_bytes': None}
    try:
        quota, period = (root/'cpu.max').read_text().split()
        if quota != 'max' and int(quota) > 0 and int(period) > 0:
            result['quota_cpu_count'] = int(quota)/int(period)
    except (OSError, ValueError):
        pass
    try:
        maximum = (root/'memory.max').read_text().strip()
        current = int((root/'memory.current').read_text())
        if maximum != 'max':
            result['cgroup_ram_limit_bytes'] = int(maximum)
            result['cgroup_available_ram_bytes'] = max(0, int(maximum)-current)
    except (OSError, ValueError):
        pass
    return result


def peak_rss_bytes():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(raw if sys.platform == 'darwin' else raw*1024)


def _command(argv):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=10)
        return {'argv': argv, 'returncode': result.returncode, 'stdout': result.stdout.strip(), 'stderr': result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'argv': argv, 'returncode': None, 'stdout': '', 'stderr': str(exc)}


def _memory():
    receipts = []
    physical = available = None
    if sys.platform == 'darwin':
        host = _command(['sysctl', '-n', 'hw.memsize'])
        vm = _command(['vm_stat'])
        receipts.extend((host, vm))
        if host['returncode'] == 0:
            physical = int(host['stdout'])
        if vm['returncode'] == 0:
            header = re.search(r'page size of (\d+) bytes', vm['stdout'])
            pages = {name: int(value) for name, value in re.findall(r'^([^:]+):\s*(\d+)\.?', vm['stdout'], re.M)}
            if header and {'Pages free', 'Pages inactive', 'Pages speculative'} <= pages.keys():
                available = int(header.group(1))*sum(pages[name] for name in ('Pages free', 'Pages inactive', 'Pages speculative'))
    elif Path('/proc/meminfo').is_file():
        values = {name: int(value)*1024 for name, value in re.findall(r'^(\w+):\s*(\d+) kB', Path('/proc/meminfo').read_text(), re.M)}
        physical, available = values.get('MemTotal'), values.get('MemAvailable')
    return physical, available, receipts


def configure_runtime(envelope: OperationalEnvelope):
    torch = _torch_module()
    if torch is None:
        raise ImportError('nonlinear optional dependency torch is unavailable')
    torch.set_num_threads(envelope.intraop_threads)
    if torch.get_num_interop_threads() != envelope.interop_threads:
        torch.set_num_interop_threads(envelope.interop_threads)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)


def discover_runtime(*, storage_path=None):
    physical, available, receipts = _memory()
    limits = linux_limits() if sys.platform.startswith('linux') else {'quota_cpu_count': None, 'cgroup_ram_limit_bytes': None, 'cgroup_available_ram_bytes': None}
    bounded_available = [value for value in (available, limits['cgroup_available_ram_bytes']) if value is not None]
    available = min(bounded_available) if bounded_available else None
    logical = os.cpu_count() or 1
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else logical
    packages = {}
    for name in ('numpy', 'scipy', 'matplotlib', 'torch', 'pip', 'setuptools'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    torch = _torch_module()
    tensor = {'available': torch is not None}
    if torch is not None:
        tensor.update({'version': str(torch.__version__), 'cuda_available': torch.cuda.is_available(), 'cuda_build': torch.version.cuda, 'mps_built': torch.backends.mps.is_built(), 'mps_available': torch.backends.mps.is_available(), 'mps_float64': False, 'build': torch.__config__.show()})
        try:
            effective = min(value for value in (logical, affinity, limits['quota_cpu_count']) if value is not None)
            torch.set_num_threads(max(1, min(4, math.floor(effective))))
            if torch.get_num_interop_threads() != 1:
                torch.set_num_interop_threads(1)
            torch.use_deterministic_algorithms(True)
            probe = torch.tensor([.2, -.3], dtype=torch.float64, device='cpu', requires_grad=True)
            first, = torch.autograd.grad(torch.tanh(probe).square().sum(), probe, create_graph=True)
            second, = torch.autograd.grad(first.sum(), probe)
            tensor.update({'cpu_float64': bool(torch.isfinite(first).all() and torch.isfinite(second).all()), 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(), 'intraop_threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads()})
        except (RuntimeError, TypeError) as exc:
            tensor.update({'cpu_float64': False, 'capability_error': str(exc)})
    destination = Path.cwd() if storage_path is None else Path(storage_path).resolve()
    return {'schema_version': 1, 'python': sys.version, 'interpreter': sys.executable, 'platform': platform.platform(), 'machine': platform.machine(), 'logical_cpu_count': logical, 'affinity_cpu_count': affinity, **limits, 'physical_ram_bytes': physical, 'available_ram_bytes': available, 'available_ram_method': 'free+inactive+speculative vm_stat pages on macOS; MemAvailable bounded by cgroup remainder on Linux', 'free_disk_bytes': available_disk_bytes(destination), 'free_disk_path': str(destination), 'peak_rss_bytes': peak_rss_bytes(), 'peak_scope': 'process_lifetime_high_water', 'thread_environment': {name: os.environ.get(name) for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MPLCONFIGDIR')}, 'torch': tensor, 'packages': packages, 'discovery_commands': receipts, 'concurrent_workloads': 'not continuously measured; only this study training job is scheduled'}


def resolve_envelope(runtime, overrides):
    allowed = {'ram_bytes', 'disk_bytes', 'intraop_threads', 'interop_threads', 'execution_microbatch', 'walltime_seconds'}
    if set(overrides)-allowed:
        raise ValueError('only operational envelope overrides are allowed')
    if runtime['available_ram_bytes'] is None or runtime['free_disk_bytes'] <= 0:
        raise ValueError('effective available RAM/disk could not be established')
    effective = min(value for value in (runtime['logical_cpu_count'], runtime['affinity_cpu_count'], runtime['quota_cpu_count']) if value is not None)
    defaults = {'ram_bytes': min(4*1024**3, runtime['available_ram_bytes']//2), 'disk_bytes': None, 'intraop_threads': max(1, min(4, math.floor(effective))), 'interop_threads': 1, 'execution_microbatch': 1, 'walltime_seconds': None}
    envelope = OperationalEnvelope(**(defaults | dict(overrides)))
    if runtime['peak_rss_bytes'] > envelope.ram_bytes:
        raise ValueError('framework overhead exceeds soft RAM ceiling; record a prefreeze operational revision')
    return envelope


def timed_call(label, fn, device='cpu'):
    torch = _torch_module() if device != 'cpu' else None
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    result = fn()
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()
    measurement = {'label': label, 'wall_ns': time.perf_counter_ns()-wall, 'process_cpu_ns': time.process_time_ns()-cpu, 'peak_rss_bytes': peak_rss_bytes(), 'peak_scope': 'process_lifetime_high_water', 'device': device, 'warmup_included': False, 'synchronized': device != 'cpu'}
    return result, measurement


def doctor(output: Path) -> ArtifactRef:
    output = Path(output).resolve()
    attempt = output/(datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    attempt.mkdir(parents=True, exist_ok=False)
    runtime = discover_runtime(storage_path=attempt)
    code = 'CPU_REFERENCE_READY'
    status = 'ok'
    envelope = None
    reason = None
    if not runtime['torch']['available']:
        code, status, reason = 'DEPENDENCY_UNAVAILABLE', 'error', 'PyTorch optional dependency is missing or not importable'
    elif not runtime['torch'].get('cpu_float64'):
        code, status, reason = 'NUMERICAL_UNRESOLVED', 'error', 'required CPU float64 higher-order capability failed'
    try:
        envelope = resolve_envelope(runtime, {})
    except ValueError as exc:
        reason = str(exc) if reason is None else reason+'; '+str(exc)
        if status == 'ok':
            code, status = 'EXPLORATORY_FEASIBILITY_UNRESOLVED', 'error'
    payload = {'schema_version': 1, 'status': status, 'code': code, 'reason': reason, 'environment': runtime, 'envelope': asdict(envelope) if envelope is not None else None, 'attempt_path': str(attempt), 'artifact_path': str(attempt/'doctor.json'), 'claim_scope': 'runtime capability only; no learning or superiority evidence'}
    _atomic_json(attempt/'doctor.json', payload)
    path = attempt/'doctor.json'
    return ArtifactRef(str(path.relative_to(output)), _hash_file(path), path.stat().st_size, 'doctor')
