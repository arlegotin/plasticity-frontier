"""All eleven independent procedures, including learned tangent/ridge kernels."""
from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np
import torch

from .adaptation import adapt_neural
from .config import METHOD_IDS, MethodConfig
from .data import QueryInputs, RngKey, SupportData, require_support
from .models import MetaState, ParameterCounts, TaskState, augment, initial_c, initialize_meta, parameter_counts, predict_neural


class Method(Protocol):
    method_id: str
    def initialize(self, config: MethodConfig, key: RngKey) -> MetaState: ...
    def fit_task(self, meta: MetaState, support: SupportData, config: MethodConfig, training: bool) -> TaskState: ...
    def predict(self, state: TaskState, inputs: QueryInputs) -> torch.Tensor: ...
    def counts(self, meta: MetaState, state: TaskState) -> ParameterCounts: ...


def checked_spd_solve(matrix: torch.Tensor, rhs: torch.Tensor):
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or rhs.shape != (matrix.shape[0],):
        raise ValueError('square system and matching vector required')
    if matrix.dtype != torch.float64 or rhs.dtype != torch.float64 or matrix.device.type != 'cpu' or rhs.device.type != 'cpu':
        raise ValueError('CPU float64 solve required')
    if not bool(torch.isfinite(matrix).all() and torch.isfinite(rhs).all()):
        raise FloatingPointError('nonfinite ridge system')
    detached = matrix.detach()
    matrix_norm = float(torch.linalg.matrix_norm(detached))
    asymmetry = float(torch.linalg.matrix_norm(detached-detached.T))
    if asymmetry > 64*torch.finfo(torch.float64).eps*len(matrix)*matrix_norm:
        raise FloatingPointError('ridge system symmetry unresolved')
    factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
    if int(info) != 0:
        raise FloatingPointError('positive-penalty Cholesky failed; no jitter added')
    solution = torch.cholesky_solve(rhs.unsqueeze(-1), factor).squeeze(-1)
    if not bool(torch.isfinite(solution).all()):
        raise FloatingPointError('nonfinite solve result')
    error = float(torch.linalg.vector_norm((matrix@solution-rhs).detach()))
    scale = matrix_norm*float(torch.linalg.vector_norm(solution.detach()))+float(torch.linalg.vector_norm(rhs.detach()))
    if scale == 0:
        if error != 0:
            raise FloatingPointError('undefined nonzero residual at zero solve scale')
        relative, status = 0., 'exact_zero_rhs'
    else:
        relative, status = error/scale, 'defined'
    eigenvalues = torch.linalg.eigvalsh(detached)
    if not bool(eigenvalues[0] > 0) or not math.isfinite(relative) or relative > 5e-12:
        raise FloatingPointError('ridge conditioning/residual unresolved')
    diagnostic = {'relative_residual': relative, 'residual_status': status, 'absolute_residual': error, 'condition_number': float(eigenvalues[-1]/eigenvalues[0]), 'jitter': 0., 'factorization': 'Cholesky', 'relative_symmetry_error': asymmetry/matrix_norm if matrix_norm else 0.}
    return solution, diagnostic


def ridge_fit(features: torch.Tensor, y: torch.Tensor, penalty: float):
    if type(penalty) not in (int, float) or not math.isfinite(penalty) or penalty <= 0:
        raise ValueError('positive finite ridge penalty required; use SVD endpoint at zero')
    if features.ndim != 2 or features.shape[0] < 1 or features.shape[1] < 1 or y.shape != (features.shape[0],):
        raise ValueError('invalid feature-ridge shape')
    n = len(y)
    system = features@features.T+n*penalty*torch.eye(n, dtype=features.dtype, device=features.device)
    dual, diagnostic = checked_spd_solve(system, y)
    return features.T@dual, dict(diagnostic, penalty=penalty, normal_equation_penalty=n*penalty)


def svd_endpoint(features: np.ndarray, y: np.ndarray, rank_rule: Mapping):
    X, y = np.asarray(features), np.asarray(y)
    if X.dtype != np.float64 or y.dtype != np.float64 or X.ndim != 2 or y.shape != (len(X),) or not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError('finite float64 SVD endpoint data required')
    if set(rank_rule) != {'relative_cutoff', 'absolute_cutoff'}:
        raise ValueError('explicit SVD rank rule required')
    relative = rank_rule['relative_cutoff']
    relative = float(max(X.shape)*np.finfo(np.float64).eps) if relative is None else relative
    absolute = rank_rule['absolute_cutoff']
    if type(relative) not in (int, float) or type(absolute) not in (int, float) or not math.isfinite(relative+absolute) or relative < 0 or absolute < 0:
        raise ValueError('invalid SVD rank rule')
    U, singular, Vh = np.linalg.svd(X, full_matrices=False)
    cutoff = max(absolute, relative*float(singular[0])) if len(singular) else absolute
    active = singular > cutoff
    coefficient = Vh[active].T@((U[:, active].T@y)/singular[active])
    residual = X@coefficient-y
    return coefficient, {'rank': int(np.count_nonzero(active)), 'relative_cutoff': relative, 'absolute_cutoff': absolute, 'applied_cutoff': cutoff, 'singular_values': singular.tolist(), 'residual_norm': float(np.linalg.norm(residual)), 'penalty': 0., 'endpoint': 'independently_checked_svd_minimum_norm'}


def feature_map(meta: MetaState, X: torch.Tensor):
    if set(meta) != {'U', 'gamma'} or meta['U'].ndim != 2 or meta['U'].shape[1] != X.shape[-1]+1 or meta['gamma'].shape != ():
        raise ValueError('declared feature initializer required')
    q = augment(X)
    return torch.cat((torch.tanh(q@meta['U'].T), initial_c(meta)*q), dim=-1)


def rbf_kernel(H: torch.Tensor, X: torch.Tensor, Y: torch.Tensor):
    if H.shape != (X.shape[-1], X.shape[-1]) or Y.shape[-1] != X.shape[-1]:
        raise ValueError('RBF input/metric dimensions differ')
    difference = (X[:, None, :]-Y[None, :, :])@H
    return torch.exp(-.5*difference.square().sum(dim=-1))


@dataclass(frozen=True)
class _Method:
    method_id: str

    def initialize(self, config: MethodConfig, key: RngKey) -> MetaState:
        if config.method_id != self.method_id:
            raise ValueError('method identity mismatch')
        return initialize_meta(config, key)

    def fit_task(self, meta: MetaState, support: SupportData, config: MethodConfig, training: bool) -> TaskState:
        require_support(support)
        if config.method_id != self.method_id or support.X.shape[1] != config.input_dimension:
            raise ValueError('method/support contract mismatch')
        if self.method_id == 'B0' or config.predictor_mode == 'zero':
            return {}
        if self.method_id not in ('B6', 'B7', 'B9'):
            return adapt_neural(config, meta, support, config.steps, training)
        source = {name: value.clone() if training else value.detach().clone() for name, value in meta.items()}
        X = torch.tensor(support.X, dtype=torch.float64, device='cpu')
        y = torch.tensor(support.y, dtype=torch.float64, device='cpu')
        if self.method_id in ('B6', 'B7'):
            rows = config.width-int(self.method_id == 'B6')
            if source['U'].shape != (rows, config.input_dimension+1):
                raise ValueError('independently trained feature count differs')
            features = feature_map(source, X)
            if self.method_id == 'B6':
                if config.inner_rate is None:
                    raise ValueError('tangent GD needs its tuned scalar rate')
                coefficient = torch.zeros(features.shape[1], dtype=torch.float64, requires_grad=True)
                for _ in range(config.steps):
                    gradient = features.T@(features@coefficient-y)/len(y)
                    coefficient = coefficient-config.inner_rate*gradient
                    if not training:
                        coefficient = coefficient.detach().requires_grad_(True)
                    if not bool(torch.isfinite(coefficient).all()):
                        raise FloatingPointError('nonfinite tangent adaptation')
            else:
                coefficient, _ = ridge_fit(features, y, config.penalty)
            state = {'coef': coefficient, 'U': source['U'], 'c': initial_c(source)}
        else:
            if set(source) != {'H'} or source['H'].shape != (config.input_dimension, config.input_dimension):
                raise ValueError('declared RBF initializer required')
            if config.penalty is None:
                raise ValueError('positive tuned RBF penalty required')
            kernel = rbf_kernel(source['H'], X, X)
            system = kernel+len(y)*config.penalty*torch.eye(len(y), dtype=torch.float64)
            dual, _ = checked_spd_solve(system, y)
            state = {'dual': dual, 'H': source['H'], 'support_X': X}
        return state if training else {name: value.detach() for name, value in state.items()}

    def predict(self, state: TaskState, inputs: QueryInputs) -> torch.Tensor:
        if type(inputs) is not QueryInputs:
            raise TypeError('prediction accepts query inputs only')
        X = torch.tensor(inputs.X, dtype=torch.float64, device='cpu')
        if self.method_id == 'B0' or (self.method_id in ('B7', 'B9') and not state):
            return torch.zeros(len(X), dtype=torch.float64)
        if self.method_id in ('B6', 'B7'):
            if set(state) != {'coef', 'U', 'c'}:
                raise ValueError('invalid coefficient prediction state')
            q = augment(X)
            features = torch.cat((torch.tanh(q@state['U'].T), state['c']*q), dim=-1)
            return features@state['coef']
        if self.method_id == 'B9':
            if set(state) != {'dual', 'H', 'support_X'}:
                raise ValueError('invalid kernel prediction state')
            return rbf_kernel(state['H'], X, state['support_X'])@state['dual']
        return predict_neural(state, inputs)

    def counts(self, meta: MetaState, state: TaskState) -> ParameterCounts:
        if 'V' in meta:
            width, p = meta['V'].shape
        elif 'U' in meta:
            rows, p = meta['U'].shape
            width = rows*2 if self.method_id == 'B2' else rows+int(self.method_id in ('F', 'B3', 'B6'))
        else:
            width, p = 32, (meta['H'].shape[0]+1 if 'H' in meta else 9)
        config = MethodConfig(self.method_id, input_dimension=p-1, width=width)
        return parameter_counts(config, meta, state)


METHODS = {method_id: _Method(method_id) for method_id in METHOD_IDS}


def get_method(method_id: str) -> Method:
    try:
        return METHODS[method_id]
    except KeyError as exc:
        raise ValueError('unknown nonlinear method') from exc
