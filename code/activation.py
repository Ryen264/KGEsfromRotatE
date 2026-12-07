import torch
import torch.nn as nn
import torch.nn.functional as F


class ScoreActivation(nn.Module):
    '''
    Base class for monotonic activation functions applied to non-negative
    manifold distances d >= 0 before negating to similarity scores:
        f(h, r, t) = -h(c_r * d_kappa(q, t))
    '''
    is_identity = False

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class IdentityActivation(ScoreActivation):
    '''No activation: h(x) = x.'''
    is_identity = True

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        return dist


class HanonActivation(ScoreActivation):
    '''
    Hanon(x) = 1 / (gamma^{-1} + exp(-beta * (x - midpoint)))
    Smooth sigmoid-like saturation bounded above by gamma.
    '''
    def __init__(self, beta: float = 3.0, gamma: float = 10.0, midpoint: float = 1.0):
        super().__init__()
        if gamma <= 0:
            raise ValueError(f'Hanon gamma must be > 0, got {gamma}')
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.midpoint = float(midpoint)
        self.inv_gamma = 1.0 / self.gamma

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        x = dist.clamp_min(0.0)
        exponent = (-self.beta * (x - self.midpoint)).clamp(max=50.0)
        return 1.0 / (self.inv_gamma + torch.exp(exponent))


class HalinActivation(ScoreActivation):
    '''
    Halin(x) = 2x                              if 0 <= x < 1
             = min(beta * (x - 1) + 2, gamma)  if x >= 1
    Piecewise linear distance shaping capped at gamma (with optional leaky tail).
    '''
    def __init__(self, beta: float = 10.0, gamma: float = 10.0, tail_slope: float = 0.0):
        super().__init__()
        if gamma <= 2.0:
            raise ValueError(
                f'Halin gamma must be > 2.0 (since Halin(1.0) = 2.0), got {gamma}'
            )
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.tail_slope = float(tail_slope)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        x = dist.clamp_min(0.0)
        linear_part = 2.0 * x
        hard_raw = self.beta * (x - 1.0) + 2.0
        hard_part = torch.clamp(hard_raw, max=self.gamma)
        if self.tail_slope > 0.0:
            hard_part = hard_part + self.tail_slope * F.relu(hard_raw - self.gamma)
        return torch.where(x < 1.0, linear_part, hard_part)


class ExpScaleActivation(ScoreActivation):
    '''ExpScale: h(x) = x * exp(x) for emphasizing large distances.'''
    def __init__(self, max_x: float = 20.0):
        super().__init__()
        self.max_x = float(max_x)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        x = dist.clamp(min=0.0, max=self.max_x)
        return x * torch.exp(x)


class ArctanhActivation(ScoreActivation):
    '''
    Hyperbolic-inspired: h(x) = 2 * arctanh(x / scale) for x / scale <= 1 - eps,
    extended C1-continuously with a linear tail beyond 1 - eps so gradients
    never vanish on unit hyperspheres where chordal distances lie in [0, 2].
    '''
    def __init__(self, scale: float = 2.1, eps: float = 1e-3):
        super().__init__()
        if scale <= 0:
            raise ValueError(f'Arctanh scale must be > 0, got {scale}')
        if not (0.0 < eps < 1.0):
            raise ValueError(f'Arctanh eps must be in (0, 1), got {eps}')
        self.scale = float(scale)
        self.eps = float(eps)
        self.max_val = 1.0 - self.eps

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        u = dist.clamp_min(0.0) / self.scale
        u_clamped = u.clamp(max=self.max_val)
        base = 2.0 * torch.atanh(u_clamped)
        tail_slope = 2.0 / (1.0 - self.max_val * self.max_val)
        excess = F.relu(u - self.max_val)
        return base + tail_slope * excess


class TempScaleActivation(ScoreActivation):
    '''Temperature scaling: h(x) = x / tau.'''
    def __init__(self, temp: float = 0.5):
        super().__init__()
        if temp <= 0:
            raise ValueError(f'Temperature must be > 0, got {temp}')
        self.inv_temp = 1.0 / float(temp)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        return dist.clamp_min(0.0) * self.inv_temp


class MarginShiftActivation(ScoreActivation):
    '''Margin-shifted ReLU: h(x) = max(0, x - margin).'''
    def __init__(self, margin: float = 0.0):
        super().__init__()
        self.margin = float(margin)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        return F.relu(dist.clamp_min(0.0) - self.margin)


ACTIVATION_REGISTRY = {
    'none': IdentityActivation,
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

    act_cls = ACTIVATION_REGISTRY[name]
    if act_cls is IdentityActivation:
        return act_cls()
    if act_cls is HanonActivation:
        return act_cls(
            beta=getattr(args, 'act_beta', 3.0),
            gamma=getattr(args, 'act_gamma', 10.0),
            midpoint=getattr(args, 'act_midpoint', 1.0),
        )
    if act_cls is HalinActivation:
        return act_cls(
            beta=getattr(args, 'act_beta', 10.0),
            gamma=getattr(args, 'act_gamma', 10.0),
            tail_slope=0.0,
        )
    if act_cls is ExpScaleActivation:
        return act_cls(max_x=20.0)
    if act_cls is ArctanhActivation:
        return act_cls(
            scale=getattr(args, 'act_scale', 2.1),
            eps=1e-3,
        )
    if act_cls is TempScaleActivation:
        return act_cls(temp=getattr(args, 'act_temp', 0.5))
    if act_cls is MarginShiftActivation:
        return act_cls(margin=getattr(args, 'act_margin', 0.0))
    return act_cls()