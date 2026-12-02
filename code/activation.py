import torch
import torch.nn as nn
import torch.nn.functional as F


class ScoreActivation(nn.Module):
    '''
    Base class for activation functions applied to non-negative distances x >= 0
    before negating to similarity scores: f(h, r, t) = -h(c_r * d(q, t)).
    '''
    is_identity = False

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class IdentityActivation(ScoreActivation):
    '''
    No activation (equivalent to h(x) = x).
    '''
    is_identity = True

    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        return dist


class HanonActivation(ScoreActivation):
    '''
    Hanon(x) = 1 / (gamma^{-1} + exp(-beta * (x - 0.5)))
    Nonlinear sigmoid-like function with a hard upper bound at gamma.
    '''
    def __init__(self, beta: float = 3.0, gamma: float = 10.0, **kwargs):
        super().__init__()
        if gamma <= 0:
            raise ValueError(f'Hanon gamma must be > 0, got {gamma}')
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.inv_gamma = 1.0 / self.gamma

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        x = dist.clamp_min(0.0)
        exponent = (-self.beta * (x - 0.5)).clamp(max=50.0)
        return 1.0 / (self.inv_gamma + torch.exp(exponent))


class HalinActivation(ScoreActivation):
    '''
    Halin(x) = 2x                              if 0 <= x < 1
             = min(beta * (x - 1) + 2, gamma)  if x >= 1
    Linear piecewise function with a hard upper bound at gamma.
    '''
    def __init__(self, beta: float = 10.0, gamma: float = 10.0, **kwargs):
        super().__init__()
        self.beta = float(beta)
        self.gamma = float(gamma)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        x = dist.clamp_min(0.0)
        linear_part = 2.0 * x
        hard_part = torch.clamp(self.beta * (x - 1.0) + 2.0, max=self.gamma)
        return torch.where(x < 1.0, linear_part, hard_part)


class ExpScaleActivation(ScoreActivation):
    '''
    RotL: h(x) = x * exp(x).
    Boosts large distances exponentially, which is useful for emphasizing large distances in the loss function.
    '''
    def __init__(self, max_x: float = 20.0, **kwargs):
        super().__init__()
        self.max_x = float(max_x)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        x = dist.clamp(min=0.0, max=self.max_x)
        return x * torch.exp(x)


class ArctanhActivation(ScoreActivation):
    '''
    Hyperbolic-inspired: h(x) = 2 * arctanh(x) = ln((1+x)/(1-x)).
    Requires x in [0, 1); automatically clamps at 1 - eps to avoid NaN in Euclidean space.
    '''
    def __init__(self, scale: float = 1.0, eps: float = 1e-6, **kwargs):
        super().__init__()
        if scale <= 0:
            raise ValueError(f'Arctanh scale must be > 0, got {scale}')
        self.scale = float(scale)
        self.max_val = 1.0 - float(eps)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        x = (dist / self.scale).clamp(min=0.0, max=self.max_val)
        return 2.0 * torch.atanh(x)


class TempScaleActivation(ScoreActivation):
    '''
    Temperature scaling: h(x) = x / tau
    '''
    def __init__(self, temp: float = 0.5, **kwargs):
        super().__init__()
        if temp <= 0:
            raise ValueError(f'Temperature must be > 0, got {temp}')
        self.inv_temp = 1.0 / float(temp)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        return dist.clamp_min(0.0) * self.inv_temp


class MarginShiftActivation(ScoreActivation):
    '''
    Margin-shifted ReLU: h(x) = max(0, x - m).
    Truncates distances below the margin m to zero, effectively ignoring them in the loss function.
    Eliminates gradient for pairs that have moved closer than the margin m.
    '''
    def __init__(self, margin: float = 0.0, **kwargs):
        super().__init__()
        self.margin = float(margin)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        return F.relu(dist.clamp_min(0.0) - self.margin)


ACTIVATION_REGISTRY = {
    'none': IdentityActivation,
    'identity': IdentityActivation,
    'hanon': HanonActivation,
    'halin': HalinActivation,
    'xex': ExpScaleActivation,
    'arctanh': ArctanhActivation,
    'temp': TempScaleActivation,
    'relu_shift': MarginShiftActivation,
}


def get_score_activation(args) -> ScoreActivation:
    name = (getattr(args, 'score_activation', None) or 'none').lower()
    if name not in ACTIVATION_REGISTRY:
        raise ValueError(
            f'Unknown score_activation: {name}. Available: {list(ACTIVATION_REGISTRY.keys())}'
        )
    return ACTIVATION_REGISTRY[name](
        beta=getattr(args, 'act_beta', 3.0),
        gamma=getattr(args, 'act_gamma', 10.0),
        temp=getattr(args, 'act_temp', 0.5),
        margin=getattr(args, 'act_margin', 0.0),
        scale=getattr(args, 'act_scale', 1.0),
    )