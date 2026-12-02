"""
Unified Matrix Space for Knowledge Graph Embeddings (KGEs) and KGAU.

Abstracts algebraic spaces (Real k=1, Complex k=2, Quaternion k=4) into
block-matrix operations and unifies constant-curvature manifolds
(Hyperbolic kappa < 0, Flat kappa = 0, Spherical kappa > 0) under a single interface.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


_BASIS_CACHE = {}


def get_algebra_basis(block_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Build or retrieve cached basis matrices B of shape [K, K, K] for:
      - k = 1: Real (R)
      - k = 2: Complex (C)
      - k = 4: Quaternion (H)
    """
    key = (block_size, device, dtype)
    if key in _BASIS_CACHE:
        return _BASIS_CACHE[key]

    if block_size == 1:
        basis = torch.ones((1, 1, 1), device=device, dtype=dtype)
    elif block_size == 2:
        b0 = torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device, dtype=dtype)
        b1 = torch.tensor([[0.0, -1.0], [1.0, 0.0]], device=device, dtype=dtype)
        basis = torch.stack([b0, b1], dim=0)
    elif block_size == 4:
        b0 = torch.eye(4, device=device, dtype=dtype)
        b1 = torch.tensor([
            [0.0, -1.0,  0.0,  0.0],
            [1.0,  0.0,  0.0,  0.0],
            [0.0,  0.0,  0.0, -1.0],
            [0.0,  0.0,  1.0,  0.0],
        ], device=device, dtype=dtype)
        b2 = torch.tensor([
            [0.0,  0.0, -1.0,  0.0],
            [0.0,  0.0,  0.0,  1.0],
            [1.0,  0.0,  0.0,  0.0],
            [0.0, -1.0,  0.0,  0.0],
        ], device=device, dtype=dtype)
        b3 = torch.tensor([
            [0.0,  0.0,  0.0, -1.0],
            [0.0,  0.0, -1.0,  0.0],
            [0.0,  1.0,  0.0,  0.0],
            [1.0,  0.0,  0.0,  0.0],
        ], device=device, dtype=dtype)
        basis = torch.stack([b0, b1, b2, b3], dim=0)
    else:
        raise ValueError(f"Unsupported block_size={block_size}. Expected one of {{1, 2, 4}}.")

    _BASIS_CACHE[key] = basis
    return basis


class MatrixSpace(nn.Module):
    """
    Unified geometric & algebraic space parameterized by:
      - block_size (k): 1 (Real), 2 (Complex), 4 (Quaternion)
      - curvature (kappa): < 0 (Hyperbolic, kappa = -c), 0 (Flat), > 0 (Spherical)
      - norm_mode: 'global' (L2 hypersphere) or 'block' (unit modulus per k-block)
      - dist_mode: 'geodesic' (L2 / Riemannian geodesic), 'l1' (component L1),
                   'block_l2' (sum of L2 norms per block), 'squared_geodesic'
    """

    def __init__(
        self,
        block_size: int = 1,
        curvature: float = 0.0,
        norm_mode: str = "global",
        dist_mode: str = "geodesic",
        eps: float = 1e-12,
    ):
        super().__init__()
        if block_size not in (1, 2, 4):
            raise ValueError(f"block_size must be 1, 2, or 4, got {block_size}")
        self.k = int(block_size)
        self.curvature = curvature  # float or scalar Tensor
        self.norm_mode = norm_mode
        self.dist_mode = dist_mode
        self.eps = eps

    @property
    def kappa_float(self) -> float:
        if isinstance(self.curvature, torch.Tensor):
            return float(self.curvature.detach().item())
        return float(self.curvature)

    @property
    def is_flat(self) -> bool:
        return abs(self.kappa_float) < 1e-8

    @property
    def is_hyperbolic(self) -> bool:
        return self.kappa_float < -1e-8

    @property
    def is_spherical(self) -> bool:
        return self.kappa_float > 1e-8

    # -------------------------------------------------------------------------
    # Block-matrix tensor layout helpers: (..., D) <-> (..., M, K)
    # Preserves chunk-by-k memory layout: [comp_0 (M), comp_1 (M), ..., comp_{k-1} (M)]
    # -------------------------------------------------------------------------

    def _to_blocks(self, x: torch.Tensor) -> torch.Tensor:
        dim = x.size(-1)
        if dim % self.k != 0:
            raise ValueError(f"Embedding dim {dim} must be divisible by block_size={self.k}")
        m = dim // self.k
        return x.view(*x.shape[:-1], self.k, m).transpose(-1, -2)

    def _from_blocks(self, blocks: torch.Tensor) -> torch.Tensor:
        m = blocks.size(-2)
        return blocks.transpose(-1, -2).reshape(*blocks.shape[:-2], self.k * m)

    def conjugate(self, x: torch.Tensor) -> torch.Tensor:
        """Algebraic conjugate: flips sign of imaginary components (indices 1..k-1)."""
        if self.k == 1:
            return x
        blocks = self._to_blocks(x).clone()
        blocks[..., 1:] = -blocks[..., 1:]
        return self._from_blocks(blocks)

    def to_block_matrix(self, rel_params: torch.Tensor) -> torch.Tensor:
        """
        Map relation parameter tensor (..., D) -> block matrix (..., M, K, K).
        """
        r_blocks = self._to_blocks(rel_params)  # (..., M, K)
        basis = get_algebra_basis(self.k, rel_params.device, rel_params.dtype)
        return torch.einsum("...mk,kij->...mij", r_blocks, basis)

    def multiply(self, a: torch.Tensor, b: torch.Tensor, conjugate_b: bool = False) -> torch.Tensor:
        """
        General algebraic product (a * b or a * conj(b)) via block matrix multiplication.
        Matches scalar product (k=1), complex product (k=2), and Hamilton product (k=4).
        """
        if conjugate_b:
            b = self.conjugate(b)
        M_a = self.to_block_matrix(a)               # (..., M, K, K)
        b_blocks = self._to_blocks(b).unsqueeze(-1) # (..., M, K, 1)
        out_blocks = torch.matmul(M_a, b_blocks).squeeze(-1)
        return self._from_blocks(out_blocks)

    # -------------------------------------------------------------------------
    # Normalization & Manifold Projections
    # -------------------------------------------------------------------------

    def normalize(self, x: torch.Tensor, maxnorm: float = None, **kwargs) -> torch.Tensor:
        """
        Space-native normalization:
          - Hyperbolic (kappa < 0): project points outside Poincaré ball radius (1 - 1e-5)/sqrt(-kappa).
          - Flat / Spherical (kappa >= 0):
              * norm_mode == 'block': unit modulus per k-dimensional algebraic block.
              * norm_mode == 'global': L2 unit vector across full D dimensions.
        """
        if self.is_hyperbolic:
            if maxnorm is None:
                c = -self.curvature if isinstance(self.curvature, torch.Tensor) else -self.kappa_float
                sqrt_c = torch.sqrt(c.clamp_min(1e-15)) if isinstance(c, torch.Tensor) else math.sqrt(max(c, 1e-15))
                maxnorm = (1.0 - 1e-5) / sqrt_c
            norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(1e-15)
            projected = x / norm * maxnorm
            return torch.where(norm > maxnorm, projected, x)

        if self.norm_mode == "block" and self.k > 1:
            blocks = self._to_blocks(x)
            blocks = F.normalize(blocks, p=2, dim=-1, eps=self.eps)
            return self._from_blocks(blocks)

        return F.normalize(x, p=2, dim=-1, eps=self.eps)

    def project_manifold(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project embeddings onto the canonical KGAU metric manifold:
          - kappa < 0: Poincaré ball B^D_kappa
          - kappa = 0: Unit hypersphere S^{D-1}
          - kappa > 0: Stereographic sphere S^D_kappa
        """
        if self.is_hyperbolic:
            return self.normalize(x)
        if self.is_spherical:
            k = self.curvature if isinstance(self.curvature, torch.Tensor) else self.kappa_float
            sqrt_k = torch.sqrt(k.clamp_min(1e-15)) if isinstance(k, torch.Tensor) else math.sqrt(max(k, 1e-15))
            radius = 1.0 / sqrt_k
            return F.normalize(x, p=2, dim=-1, eps=self.eps) * radius
        return F.normalize(x, p=2, dim=-1, eps=self.eps)

    # -------------------------------------------------------------------------
    # Gyrovector / Curvature Operators (Mobius add, expmap0, logmap0, transform)
    # -------------------------------------------------------------------------

    @staticmethod
    def artanh(x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x, -1.0 + 1e-5, 1.0 - 1e-5)
        return 0.5 * torch.log((1.0 + x) / (1.0 - x))

    def mobius_add(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        Unified gyrovector addition u (+)_\kappa v for any curvature kappa.
        Reduces to standard Euclidean vector addition u + v when kappa = 0.
        """
        if self.is_flat:
            return u + v

        # Use positive c = -kappa formula for hyperbolic, general kappa formula otherwise
        k = self.curvature
        norm_u_sq = (u * u).sum(dim=-1, keepdim=True)
        norm_v_sq = (v * v).sum(dim=-1, keepdim=True)
        dot_uv = (u * v).sum(dim=-1, keepdim=True)

        num = (1.0 - 2.0 * k * dot_uv - k * norm_v_sq) * u + (1.0 + k * norm_u_sq) * v
        den = 1.0 - 2.0 * k * dot_uv + (k ** 2) * norm_u_sq * norm_v_sq
        return num / den.clamp_min(1e-15)

    def expmap0(self, v: torch.Tensor) -> torch.Tensor:
        """Exponential map from tangent space at origin T_0 M -> manifold M."""
        if self.is_flat:
            return v
        norm_v = torch.norm(v, p=2, dim=-1, keepdim=True)
        if self.is_hyperbolic:
            c = -self.curvature
            sqrt_c = torch.sqrt(c.clamp_min(1e-15)) if isinstance(c, torch.Tensor) else math.sqrt(c)
            return torch.tanh(sqrt_c * norm_v) * (v / norm_v.clamp_min(1e-15)) / sqrt_c
        k = self.curvature
        sqrt_k = torch.sqrt(k.clamp_min(1e-15)) if isinstance(k, torch.Tensor) else math.sqrt(k)
        return torch.tan(sqrt_k * norm_v) * (v / norm_v.clamp_min(1e-15)) / sqrt_k

    def logmap0(self, y: torch.Tensor) -> torch.Tensor:
        """Logarithmic map from manifold M -> tangent space at origin T_0 M."""
        if self.is_flat:
            return y
        norm_y = torch.norm(y, p=2, dim=-1, keepdim=True)
        if self.is_hyperbolic:
            c = -self.curvature
            sqrt_c = torch.sqrt(c.clamp_min(1e-15)) if isinstance(c, torch.Tensor) else math.sqrt(c)
            return self.artanh(sqrt_c * norm_y) * (y / norm_y.clamp_min(1e-15)) / sqrt_c
        k = self.curvature
        sqrt_k = torch.sqrt(k.clamp_min(1e-15)) if isinstance(k, torch.Tensor) else math.sqrt(k)
        return torch.atan(sqrt_k * norm_y) * (y / norm_y.clamp_min(1e-15)) / sqrt_k

    def transform(
        self,
        h: torch.Tensor,
        rel_rot: torch.Tensor = None,
        rel_trans: torch.Tensor = None,
        conjugate_rot: bool = False,
        apply_normalize: bool = True,
    ) -> torch.Tensor:
        """
        Unified relational transformation in MatrixSpace:
          q = normalize( (M_r @ h) (+)_\kappa b_r )
        """
        out = h
        if rel_rot is not None:
            out = self.multiply(rel_rot, out, conjugate_b=False) if not conjugate_rot else self.multiply(out, rel_rot, conjugate_b=True)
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
        First-order geodesic distance d_\kappa(q, y) across all curvatures:
          - kappa = 0: ||q - y||_2
          - kappa < 0: (2 / sqrt(-kappa)) * artanh(sqrt(-kappa) * ||(-q) (+)_\kappa y||_2)
          - kappa > 0: (2 / sqrt(kappa))  * atan(sqrt(kappa)  * ||(-q) (+)_\kappa y||_2)
        """
        if self.is_flat:
            return torch.norm(q - y, p=2, dim=-1)

        diff = self.mobius_add(-q, y)
        norm_diff = torch.norm(diff, p=2, dim=-1)

        if self.is_hyperbolic:
            c = -self.curvature
            sqrt_c = torch.sqrt(c.clamp_min(1e-15)) if isinstance(c, torch.Tensor) else math.sqrt(c)
            arg = torch.clamp(sqrt_c * norm_diff, 1e-10, 1.0 - 1e-5)
            return (2.0 / sqrt_c) * self.artanh(arg)

        k = self.curvature
        sqrt_k = torch.sqrt(k.clamp_min(1e-15)) if isinstance(k, torch.Tensor) else math.sqrt(k)
        return (2.0 / sqrt_k) * torch.atan(sqrt_k * norm_diff)

    def distance(self, q: torch.Tensor, y: torch.Tensor, p: int = None, **kwargs) -> torch.Tensor:
        """
        Model-specific distance function controlled by `dist_mode`:
          - 'geodesic': first-order geodesic distance d_\kappa(q, y)
          - 'squared_geodesic': d_\kappa(q, y)^2 (e.g., MuRP / AttH scoring)
          - 'l1': component-wise L1 distance ||q - y||_1 (e.g., RotatE / TransERR)
          - 'block_l2': sum of L2 distances over each k-block
        """
        mode = self.dist_mode
        if p == 1:
            mode = "l1"

        if mode == "l1" and self.is_flat:
            return torch.norm(q - y, p=1, dim=-1)
        if mode == "block_l2" and self.is_flat:
            q_b = self._to_blocks(q)
            y_b = self._to_blocks(y)
            return torch.norm(q_b - y_b, p=2, dim=-1).sum(dim=-1)
        if mode == "squared_geodesic":
            return self.geodesic_distance(q, y) ** 2
        return self.geodesic_distance(q, y)

    def pairwise_sqdist(self, xi: torch.Tensor, xj: torch.Tensor) -> torch.Tensor:
        """
        Closed-form pairwise squared geodesic distance d_\kappa(xi_a, xj_b)^2
        of shape [Ci, Cj] without allocating [Ci, Cj, D].
        Works identically for Flat (kappa=0), Hyperbolic (kappa<0), and Spherical (kappa>0).
        """
        sq_xi = (xi * xi).sum(dim=-1, keepdim=True)  # [Ci, 1]
        sq_xj = (xj * xj).sum(dim=-1, keepdim=True)  # [Cj, 1]
        eucl_sq = (sq_xi + sq_xj.transpose(0, 1) - 2.0 * (xi @ xj.transpose(0, 1))).clamp_min(0.0)

        if self.is_flat:
            return eucl_sq

        if self.is_hyperbolic:
            c = -self.curvature
            sqrt_c = torch.sqrt(c.clamp_min(1e-15)) if isinstance(c, torch.Tensor) else math.sqrt(c)
            denom = ((1.0 - c * sq_xi) * (1.0 - c * sq_xj.transpose(0, 1))).clamp_min(1e-10)
            z = (1.0 + (2.0 * c * eucl_sq) / denom).clamp_min(1.0 + 1e-6)
            dist = (1.0 / sqrt_c) * torch.acosh(z)
            return dist ** 2

        k = self.curvature
        sqrt_k = torch.sqrt(k.clamp_min(1e-15)) if isinstance(k, torch.Tensor) else math.sqrt(k)
        denom = ((1.0 + k * sq_xi) * (1.0 + k * sq_xj.transpose(0, 1))).clamp_min(1e-10)
        cos_angle = (1.0 - (2.0 * k * eucl_sq) / denom).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        dist = (1.0 / sqrt_k) * torch.acos(cos_angle)
        return dist ** 2

    def inner_product(self, q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Real-part algebraic inner product <q, y>."""
        return (q * y).sum(dim=-1)

    def cosine_similarity(self, q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        q_n = self.normalize(q)
        y_n = self.normalize(y)
        return self.inner_product(q_n, y_n)


def build_space(args) -> MatrixSpace:
    """
    Construct a MatrixSpace from CLI / JSON config args, supporting both
    explicit matrix-space hyperparameters and legacy model-name defaults.
    """
    model_name = getattr(args, "model", "")
    block_size = getattr(args, "space_block_size", None)
    curvature = getattr(args, "space_curvature", None)
    norm_mode = getattr(args, "space_norm_mode", None)
    dist_mode = getattr(args, "space_dist_mode", None)

    if block_size is None:
        if model_name in ("ComplEx", "RotatE", "pRotatE"):
            block_size = 2
        elif model_name in ("QuatE", "TransERR"):
            block_size = 4
        else:
            block_size = 1

    if curvature is None:
        if model_name in ("MuRP", "AttH"):
            c_init = float(getattr(args, "curvature", 1.0))
            curvature = -abs(c_init)
        else:
            curvature = 0.0

    if norm_mode is None:
        norm_mode = "block" if block_size in (2, 4) else "global"

    if dist_mode is None:
        if model_name in ("MuRP", "AttH"):
            dist_mode = "squared_geodesic"
        elif block_size in (2, 4):
            dist_mode = "l1"
        else:
            dist_mode = "geodesic"

    return MatrixSpace(
        block_size=block_size,
        curvature=curvature,
        norm_mode=norm_mode,
        dist_mode=dist_mode,
    )


# =============================================================================
# Backward-Compatible Adapters (will be retired once model.py is migrated)
# =============================================================================

class BaseSpace:
    _space = MatrixSpace(block_size=1, curvature=0.0)

    @classmethod
    def normalize(cls, x, **kwargs):
        return cls._space.normalize(x, **kwargs)

    @classmethod
    def distance(cls, q, y, **kwargs):
        return cls._space.distance(q, y, **kwargs)

    @classmethod
    def inner_product(cls, q, y):
        return cls._space.inner_product(q, y)

    @classmethod
    def cosine_similarity(cls, q, y):
        return cls._space.cosine_similarity(q, y)


class EuclideanSpace(BaseSpace):
    _space = MatrixSpace(block_size=1, curvature=0.0, norm_mode="global", dist_mode="geodesic")

    @staticmethod
    def normalize(x, p=2, **kwargs):
        return F.normalize(x, p=p, dim=-1)

    @staticmethod
    def distance(q, y, p=2, **kwargs):
        return torch.norm(q - y, p=p, dim=-1)


class ComplexSpace(BaseSpace):
    _space = MatrixSpace(block_size=2, curvature=0.0, norm_mode="block", dist_mode="l1")

    @staticmethod
    def multiply(x, y):
        return ComplexSpace._space.multiply(x, y, conjugate_b=False)

    @staticmethod
    def conj_multiply(x, y):
        return ComplexSpace._space.multiply(x, y, conjugate_b=True)


class QuaternionSpace(BaseSpace):
    _space = MatrixSpace(block_size=4, curvature=0.0, norm_mode="block", dist_mode="l1")

    @staticmethod
    def multiply(a, b):
        return QuaternionSpace._space.multiply(a, b, conjugate_b=False)

    @staticmethod
    def hamilton_product(a, b):
        return QuaternionSpace._space.multiply(a, b, conjugate_b=False)


class HyperbolicSpace(BaseSpace):
    _space = MatrixSpace(block_size=1, curvature=-1.0, norm_mode="global", dist_mode="squared_geodesic")

    @staticmethod
    def _with_c(c):
        c_val = float(c.item()) if isinstance(c, torch.Tensor) else float(c)
        if abs(c_val - 1.0) < 1e-8:
            return HyperbolicSpace._space
        return MatrixSpace(block_size=1, curvature=-abs(c_val), norm_mode="global", dist_mode="squared_geodesic")

    @staticmethod
    def normalize(x, maxnorm=1.0 - 1e-5, **kwargs):
        return HyperbolicSpace._space.normalize(x, maxnorm=maxnorm, **kwargs)

    @staticmethod
    def geodesic_distance(q, y, c=1.0, **kwargs):
        return HyperbolicSpace._with_c(c).geodesic_distance(q, y)

    @staticmethod
    def distance(q, y, c=1.0, **kwargs):
        return HyperbolicSpace._with_c(c).distance(q, y)

    @staticmethod
    def pairwise_sqdist(xi, xj, c=1.0):
        return HyperbolicSpace._with_c(c).pairwise_sqdist(xi, xj)

    @staticmethod
    def artanh(x):
        return MatrixSpace.artanh(x)

    @staticmethod
    def mobius_add(u, v, c=1.0):
        return HyperbolicSpace._with_c(c).mobius_add(u, v)

    @staticmethod
    def expmap0(v, c=1.0):
        return HyperbolicSpace._with_c(c).expmap0(v)

    @staticmethod
    def logmap0(y, c=1.0):
        return HyperbolicSpace._with_c(c).logmap0(y)