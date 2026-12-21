"""
Unified Matrix Space for Knowledge Graph Embeddings (KGEs) and KGAU.

Abstracts algebraic spaces (Real k=1, Complex k=2, Quaternion k=4) into
block-matrix operations and unifies constant-curvature manifolds
(Hyperbolic kappa < 0, Flat kappa = 0, Spherical kappa > 0) under a single interface.
"""

import math
import warnings
from functools import lru_cache
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


_EPS = 1e-15            # numerical floor for norms / curvature
_KAPPA_TOL = 1e-8       # |kappa| below this is treated as flat
_NORM_MODES = ("global", "block")
_DIST_MODES = ("geodesic", "squared_geodesic", "l1", "block_l2")
_BALL_EPS = {torch.float32: 4e-3, torch.float64: 1e-5}   # mặc định của geoopt.PoincareBall

# Left-multiplication matrices of the basis elements {1, i, j, k} (rows/cols = components).
_BASIS_DATA = {
    1: [[[1.0]]],
    2: [
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, -1.0], [1.0, 0.0]],
    ],
    4: [
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        [[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 1.0, 0.0]],
        [[0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0, -1.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    ],
}


@lru_cache(maxsize=None)
def get_algebra_basis(block_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Cached basis matrices B of shape [K, K, K] for:
      - k = 1: Real (R)
      - k = 2: Complex (C)
      - k = 4: Quaternion (H)
    """
    if block_size not in _BASIS_DATA:
        raise ValueError(f"Unsupported block_size={block_size}. Expected one of {{1, 2, 4}}.")
    return torch.tensor(_BASIS_DATA[block_size], device=device, dtype=dtype)


class MatrixSpace(nn.Module):
    """
    Unified geometric & algebraic space parameterized by:
      - block_size (k): 1 (Real), 2 (Complex), 4 (Quaternion)
      - curvature (kappa): < 0 (Hyperbolic, kappa = -c), 0 (Flat), > 0 (Spherical)
      - norm_mode: 'global' (L2 hypersphere) or 'block' (unit modulus per k-block)
      - dist_mode: 'geodesic'         : Riemannian geodesic distance (L2 when flat)
                   'squared_geodesic' : geodesic distance squared (MuRP / AttH / MuRE)
                   'l1'               : component-wise L1 (flat only; a warning is emitted otherwise)
                   'block_l2'         : sum of L2 norms per block, e.g. sum of complex moduli for RotatE
                                        (flat only; a warning is emitted otherwise)
      - ball_eps: margin of the Poincare-ball projection used by `normalize` (hyperbolic only):
                  points are clipped to radius (1 - ball_eps) / sqrt(-kappa). A float, or 'auto' to pick it
                  by dtype like geoopt.PoincareBall (4e-3 for float32, 1e-5 for float64).
                  Only the projection uses it; the clamp inside `artanh` is intentionally independent.

    Note: for kappa -> 0 the hyperbolic/spherical geodesic tends to 2 * ||q - y||, whereas the
    flat branch returns ||q - y|| (plain Euclidean convention). Rankings are identical, scales differ by 2.
    Spherical (kappa > 0) support is experimental: antipodal points in `mobius_add` and the pole of
    `tan` in `expmap0` are not handled.
    """

    def __init__(
        self,
        block_size: int = 1,
        curvature: float = 0.0,
        norm_mode: str = "global",
        dist_mode: str = "geodesic",
        eps: float = 1e-12,
        ball_eps: Union[float, str] = "auto",     # "auto": 4e-3 (float32), 1e-5 (float64)
    ):
        super().__init__()
        if block_size not in (1, 2, 4):
            raise ValueError(f"block_size must be 1, 2, or 4, got {block_size}")
        if norm_mode not in _NORM_MODES:
            raise ValueError(f"norm_mode must be one of {_NORM_MODES}, got {norm_mode!r}")
        if dist_mode not in _DIST_MODES:
            raise ValueError(f"dist_mode must be one of {_DIST_MODES}, got {dist_mode!r}")
        self.k = int(block_size)
        self.curvature = curvature  # float or scalar Tensor
        self.norm_mode = norm_mode
        self.dist_mode = dist_mode
        self.eps = eps
        if isinstance(ball_eps, str):
            if ball_eps != "auto":
                raise ValueError(f"ball_eps must be a float in [0, 1) or 'auto', got {ball_eps!r}")
        elif not 0.0 <= float(ball_eps) < 1.0:
            raise ValueError(f"ball_eps must be a float in [0, 1) or 'auto', got {ball_eps!r}")
        self.ball_eps = ball_eps
        if dist_mode in ("l1", "block_l2") and not self.is_flat:
            warnings.warn(
                f"dist_mode={dist_mode!r} is flat-only; kappa={self.kappa_float} falls back to the geodesic distance."
            )

    def extra_repr(self) -> str:
        return (
            f"k={self.k}, curvature={self.curvature}, norm_mode={self.norm_mode!r}, "
            f"dist_mode={self.dist_mode!r}, ball_eps={self.ball_eps!r}"
        )

    # -------------------------------------------------------------------------
    # Curvature helpers
    # -------------------------------------------------------------------------

    @property
    def kappa_float(self) -> float:
        # NOTE: for a Tensor curvature on GPU, .item() forces a device sync.
        if isinstance(self.curvature, torch.Tensor):
            return float(self.curvature.detach().item())
        return float(self.curvature)

    @property
    def is_flat(self) -> bool:
        return abs(self.kappa_float) < _KAPPA_TOL

    @property
    def is_hyperbolic(self) -> bool:
        return self.kappa_float < -_KAPPA_TOL

    @property
    def is_spherical(self) -> bool:
        return self.kappa_float > _KAPPA_TOL

    @property
    def abs_kappa(self):
        """|kappa| (clamped away from 0); float or Tensor, following `curvature`."""
        k = self.curvature
        if isinstance(k, torch.Tensor):
            return k.abs().clamp_min(_EPS)
        return max(abs(k), _EPS)

    @property
    def sqrt_abs_kappa(self):
        """sqrt(|kappa|); float or Tensor, following `curvature`."""
        k = self.abs_kappa
        return k.sqrt() if isinstance(k, torch.Tensor) else math.sqrt(k)

    @staticmethod
    def _norm(x: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
        return torch.linalg.vector_norm(x, dim=-1, keepdim=keepdim)

    # -------------------------------------------------------------------------
    # Block-matrix tensor layout helpers: (..., D) <-> (..., M, K)
    # Preserves chunk-by-k memory layout: [comp_0 (M), comp_1 (M), ..., comp_{k-1} (M)]
    # -------------------------------------------------------------------------

    def _to_blocks(self, x: torch.Tensor) -> torch.Tensor:
        dim = x.size(-1)
        if dim % self.k != 0:
            raise ValueError(f"Embedding dim {dim} must be divisible by block_size={self.k}")
        return x.reshape(*x.shape[:-1], self.k, dim // self.k).transpose(-1, -2)

    def _from_blocks(self, blocks: torch.Tensor) -> torch.Tensor:
        m = blocks.size(-2)
        return blocks.transpose(-1, -2).reshape(*blocks.shape[:-2], self.k * m)

    def conjugate(self, x: torch.Tensor) -> torch.Tensor:
        """Algebraic conjugate: flips sign of imaginary components (indices 1..k-1)."""
        if self.k == 1:
            return x
        sign = x.new_tensor([1.0] + [-1.0] * (self.k - 1))
        return self._from_blocks(self._to_blocks(x) * sign)

    def to_block_matrix(self, rel_params: torch.Tensor) -> torch.Tensor:
        """Map relation parameter tensor (..., D) -> block matrix (..., M, K, K)."""
        basis = get_algebra_basis(self.k, rel_params.device, rel_params.dtype)
        return torch.einsum("...mk,kij->...mij", self._to_blocks(rel_params), basis)

    def multiply(self, a: torch.Tensor, b: torch.Tensor, conjugate_b: bool = False) -> torch.Tensor:
        """
        Algebraic product a * b (or a * conj(b)) via block matrix multiplication.
        Matches scalar product (k=1), complex product (k=2), and Hamilton product (k=4).
        """
        if conjugate_b:
            b = self.conjugate(b)
        m_a = self.to_block_matrix(a)                # (..., M, K, K)
        b_blocks = self._to_blocks(b).unsqueeze(-1)  # (..., M, K, 1)
        return self._from_blocks(torch.matmul(m_a, b_blocks).squeeze(-1))

    # -------------------------------------------------------------------------
    # Normalization & Manifold Projections
    # -------------------------------------------------------------------------

    def _ball_eps(self, x: torch.Tensor) -> float:
        return _BALL_EPS.get(x.dtype, 4e-3) if self.ball_eps == "auto" else float(self.ball_eps)

    def normalize(self, x: torch.Tensor, maxnorm: Optional[float] = None, **kwargs) -> torch.Tensor:
        """
        Space-native normalization (extra **kwargs are ignored, kept for API compatibility):
          - Hyperbolic (kappa < 0): project points outside the Poincare ball of radius (1 - ball_eps)/sqrt(-kappa).
          - Flat / Spherical (kappa >= 0):
              * norm_mode == 'block': unit modulus per k-dimensional algebraic block.
              * norm_mode == 'global': L2 unit vector across all D dimensions.
        """
        if self.is_hyperbolic:
            if maxnorm is None:
                maxnorm = (1.0 - self._ball_eps(x)) / self.sqrt_abs_kappa
            norm = self._norm(x, keepdim=True).clamp_min(_EPS)
            return torch.where(norm > maxnorm, x / norm * maxnorm, x)

        if self.norm_mode == "block" and self.k > 1:
            blocks = F.normalize(self._to_blocks(x), p=2, dim=-1, eps=self.eps)
            return self._from_blocks(blocks)

        return F.normalize(x, p=2, dim=-1, eps=self.eps)

    def project_manifold(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project embeddings onto the canonical KGAU metric manifold:
          - kappa < 0: Poincare ball
          - kappa = 0: unit hypersphere
          - kappa > 0: sphere of radius 1/sqrt(kappa)
        """
        if self.is_hyperbolic:
            return self.normalize(x)
        radius = 1.0 / self.sqrt_abs_kappa if self.is_spherical else 1.0
        return F.normalize(x, p=2, dim=-1, eps=self.eps) * radius

    # -------------------------------------------------------------------------
    # Gyrovector / Curvature Operators (Mobius add, expmap0, logmap0, transform)
    # -------------------------------------------------------------------------

    @staticmethod
    def artanh(x: torch.Tensor) -> torch.Tensor:
        eps = _BALL_EPS.get(x.dtype, 4e-3)
        return torch.atanh(x.clamp(-1.0 + eps, 1.0 - eps))

    def mobius_add(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        Unified gyrovector addition u (+)_kappa v for any curvature kappa.
        Reduces to Euclidean addition u + v when kappa = 0.
        """
        if self.is_flat:
            return u + v

        k = self.curvature
        norm_u_sq = (u * u).sum(dim=-1, keepdim=True)
        norm_v_sq = (v * v).sum(dim=-1, keepdim=True)
        dot_uv = (u * v).sum(dim=-1, keepdim=True)

        num = (1.0 - 2.0 * k * dot_uv - k * norm_v_sq) * u + (1.0 + k * norm_u_sq) * v
        den = 1.0 - 2.0 * k * dot_uv + (k ** 2) * norm_u_sq * norm_v_sq
        return num / den.clamp_min(_EPS)

    def expmap0(self, v: torch.Tensor) -> torch.Tensor:
        """Exponential map from tangent space at origin T_0 M -> manifold M."""
        if self.is_flat:
            return v
        s = self.sqrt_abs_kappa
        sn = s * self._norm(v, keepdim=True).clamp_min(_EPS)
        fn = torch.tanh if self.is_hyperbolic else torch.tan
        return fn(sn) * v / sn

    def logmap0(self, y: torch.Tensor) -> torch.Tensor:
        """Logarithmic map from manifold M -> tangent space at origin T_0 M."""
        if self.is_flat:
            return y
        s = self.sqrt_abs_kappa
        sn = s * self._norm(y, keepdim=True).clamp_min(_EPS)
        fn = self.artanh if self.is_hyperbolic else torch.atan
        return fn(sn) * y / sn

    def transform(
        self,
        h: torch.Tensor,
        rel_rot: Optional[torch.Tensor] = None,
        rel_trans: Optional[torch.Tensor] = None,
        conjugate_rot: bool = False,
        apply_normalize: bool = True,
    ) -> torch.Tensor:
        """
        Unified relational transformation in MatrixSpace:
          q = normalize( (M_r @ h) (+)_kappa b_r )
        With conjugate_rot=True the rotation is replaced by its conjugate (inverse for unit r):
          q = normalize( (M_conj(r) @ h) (+)_kappa b_r )
        """
        out = h
        if rel_rot is not None:
            rot = self.conjugate(rel_rot) if conjugate_rot else rel_rot
            out = self.multiply(rot, out)
        if rel_trans is not None:
            out = self.mobius_add(out, rel_trans)
        if apply_normalize:
            out = self.normalize(out)
        return out

    # -------------------------------------------------------------------------
    # Distances & Inner Products
    # -------------------------------------------------------------------------

    def geodesic_distance(self, q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Geodesic distance d_kappa(q, y) across all curvatures:
          - kappa = 0: ||q - y||_2
          - kappa < 0: (2 / sqrt(-kappa)) * artanh(sqrt(-kappa) * ||(-q) (+)_kappa y||_2)
          - kappa > 0: (2 / sqrt(kappa))  * atan(sqrt(kappa)  * ||(-q) (+)_kappa y||_2)
        """
        if self.is_flat:
            return self._norm(q - y)

        s = self.sqrt_abs_kappa
        sn = s * self._norm(self.mobius_add(-q, y))
        if self.is_hyperbolic:
            return (2.0 / s) * self.artanh(sn.clamp_min(1e-10))
        return (2.0 / s) * torch.atan(sn)

    def effective_dist_mode(self, p: Optional[int] = None) -> str:
        """
        dist_mode thực sự được `distance()` áp dụng khi truyền norm_p:
        p == 1 chỉ đổi 'geodesic' -> 'l1'; p == 2 chỉ đổi 'l1' -> 'geodesic'.
        Các chế độ chọn tường minh ('squared_geodesic' của MuRP/MuRE/AttH, 'block_l2' của RotatE)
        không bị norm_p ghi đè.
        """
        if p == 1 and self.dist_mode == "geodesic":
            return "l1"
        if p == 2 and self.dist_mode == "l1":
            return "geodesic"
        return self.dist_mode

    def distance(self, q: torch.Tensor, y: torch.Tensor, p: Optional[int] = None, **kwargs) -> torch.Tensor:
        """
        Model-specific distance controlled by `dist_mode` (extra **kwargs are ignored):
          - 'geodesic'         : d_kappa(q, y)
          - 'squared_geodesic' : d_kappa(q, y)^2 (e.g., MuRP / AttH)
          - 'l1'               : ||q - y||_1 (flat only; e.g., TransERR)
          - 'block_l2'         : sum of L2 distances over each k-block (flat only)
        The optional `p` only switches between 'geodesic' and 'l1' (see `effective_dist_mode`); modes chosen
        explicitly ('squared_geodesic', 'block_l2') are never overridden by `p`.
        Non-flat spaces fall back to the geodesic distance for 'l1' / 'block_l2' (a warning is emitted
        when the space is constructed).
        """
        mode = self.effective_dist_mode(p)

        if self.is_flat:
            if mode == "l1":
                return torch.linalg.vector_norm(q - y, ord=1, dim=-1)
            if mode == "block_l2":
                return self._norm(self._to_blocks(q) - self._to_blocks(y)).sum(dim=-1)

        d = self.geodesic_distance(q, y)
        return d ** 2 if mode == "squared_geodesic" else d

    def pairwise_sqdist(self, xi: torch.Tensor, xj: torch.Tensor) -> torch.Tensor:
        """
        Closed-form pairwise squared geodesic distance d_kappa(xi_a, xj_b)^2 of shape [Ci, Cj]
        for xi: [Ci, D], xj: [Cj, D], without allocating [Ci, Cj, D].
        """
        sq_xi = (xi * xi).sum(dim=-1, keepdim=True)        # [Ci, 1]
        sq_xj = (xj * xj).sum(dim=-1).unsqueeze(0)         # [1, Cj]
        eucl_sq = (sq_xi + sq_xj - 2.0 * (xi @ xj.transpose(0, 1))).clamp_min(0.0)

        if self.is_flat:
            return eucl_sq

        s = self.sqrt_abs_kappa
        k = self.abs_kappa
        if self.is_hyperbolic:
            denom = ((1.0 - k * sq_xi) * (1.0 - k * sq_xj)).clamp_min(1e-10)
            z = (1.0 + 2.0 * k * eucl_sq / denom).clamp_min(1.0 + 1e-6)
            return (torch.acosh(z) / s) ** 2

        denom = ((1.0 + k * sq_xi) * (1.0 + k * sq_xj)).clamp_min(1e-10)
        cos_angle = (1.0 - 2.0 * k * eucl_sq / denom).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        return (torch.acos(cos_angle) / s) ** 2

    def inner_product(self, q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Real-part algebraic inner product Re(q * conj(y)) = sum of component products."""
        return (q * y).sum(dim=-1)

    def cosine_similarity(self, q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """True cosine similarity over all D components (independent of norm_mode / curvature)."""
        return F.cosine_similarity(q, y, dim=-1, eps=self.eps)


_BLOCK_SIZE_BY_MODEL = {"ComplEx": 2, "RotatE": 2, "QuatE": 4, "TransERR": 4}
_HYPERBOLIC_MODELS = ("MuRP", "AttH")


def build_space(args) -> MatrixSpace:
    """
    Construct a MatrixSpace from CLI / JSON config args, supporting both
    explicit matrix-space hyperparameters and model-name defaults.
    """
    model_name = getattr(args, "model", "")
    norm_p = getattr(args, "norm_p", None)
    block_size = getattr(args, "space_block_size", None)
    curvature = getattr(args, "space_curvature", None)
    norm_mode = getattr(args, "space_norm_mode", None)
    dist_mode = getattr(args, "space_dist_mode", None)
    ball_eps = getattr(args, "space_ball_eps", None)

    if ball_eps is None:
        ball_eps = "auto"  # float or "auto" (by dtype, like geoopt)

    if block_size is None:
        block_size = _BLOCK_SIZE_BY_MODEL.get(model_name, 1)

    if curvature is None:
        if model_name in _HYPERBOLIC_MODELS:
            curvature = -abs(float(getattr(args, "curvature", 1.0)))
        else:
            curvature = 0.0

    if norm_mode is None:
        norm_mode = "block" if (curvature == 0.0 and block_size in (2, 4)) else "global"

    if dist_mode is None:
        if curvature < 0.0 or model_name == "MuRE":
            dist_mode = "squared_geodesic"      # MuRP / AttH / MuRE: -d^2
        elif model_name == "RotatE":
            dist_mode = "block_l2"              # RotatE: tổng modulus phức
        elif norm_p == 1 or (norm_p is None and block_size in (2, 4)):
            dist_mode = "l1"
        else:
            dist_mode = "geodesic"

    return MatrixSpace(
        block_size=block_size,
        curvature=curvature,
        norm_mode=norm_mode,
        dist_mode=dist_mode,
        ball_eps=ball_eps,
    )