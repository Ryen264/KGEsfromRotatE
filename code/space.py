"""
Spaces for KGEs.

Includes:
1. Euclidean
2. Complex
3. Quaternion
4. Hyperbolic
"""

import torch
import torch.nn.functional as F

# =============================================================================
# Base space
# =============================================================================

class BaseSpace:
    @staticmethod
    def normalize(x, **kwargs):
        raise NotImplementedError

    @staticmethod
    def distance(q, y, **kwargs):
        raise NotImplementedError

    @staticmethod
    def inner_product(q, y):
        """Compute the inner product between two vectors."""
        raise NotImplementedError

    @classmethod
    def cosine_similarity(cls, q, y):
        """
        Compute the cosine similarity between two vectors.
        This is defined as the inner product of the normalized vectors.
        """
        q_n = cls.normalize(q)
        y_n = cls.normalize(y)
        return cls.inner_product(q_n, y_n)


# =============================================================================
# Euclidean space
# =============================================================================

class EuclideanSpace(BaseSpace):
    @staticmethod
    def normalize(x, p=2, **kwargs):
        """
        Normalize the vector x using the specified p-norm (default is 2-norm).
        """
        return F.normalize(x, p=p, dim=-1)
    
    @staticmethod
    def distance(q, y, p=2, **kwargs):
        """
        Compute the Minkowski distance between two vectors.
        Default is p=2 (Euclidean distance), can pass p=1 (Manhattan distance).
        """
        return torch.norm(q - y, p=p, dim=-1)

    @staticmethod
    def inner_product(q, y):
        """
        Compute the inner product between two vectors.
        """
        return (q * y).sum(dim=-1)


# =============================================================================
# Complex space
# =============================================================================

class ComplexSpace(BaseSpace):
    @staticmethod
    def normalize(x, **kwargs):
        """
        Normalize the complex vector x element-wise by its modulus.
        """
        re, im = torch.chunk(x, 2, dim=-1)
        modulus = torch.sqrt(re**2 + im**2).clamp_min(1e-12)
        return torch.cat([re / modulus, im / modulus], dim=-1)

    @staticmethod
    def distance(q, y, p=1, **kwargs):
        """
        Compute the L-p distance between two complex vectors.
        Default is p=1 (Manhattan distance) to maintain stable gradients.
        """
        re_q, im_q = torch.chunk(q, 2, dim=-1)
        re_y, im_y = torch.chunk(y, 2, dim=-1)
        return torch.norm(re_q - re_y, p=p, dim=-1) + torch.norm(im_q - im_y, p=p, dim=-1)

    @staticmethod
    def inner_product(q, y):
        """
        Compute the Hermitian inner product between two complex vectors.
        This is used to compute the cosine similarity (KGAU).
        """
        re_q, im_q = torch.chunk(q, 2, dim=-1)
        re_y, im_y = torch.chunk(y, 2, dim=-1)
        return (re_q * re_y + im_q * im_y).sum(dim=-1)

    @staticmethod
    def multiply(x, y):
        """
        Compute the element-wise multiplication of two complex vectors.
        """
        re_x, im_x = torch.chunk(x, 2, dim=-1)
        re_y, im_y = torch.chunk(y, 2, dim=-1)
        re_part = re_x * re_y - im_x * im_y
        im_part = re_x * im_y + im_x * re_y
        return torch.cat([re_part, im_part], dim=-1)

    @staticmethod
    def conj_multiply(x, y):
        """
        Compute the multiplication of two complex vectors with the second one conjugated.
        This is used specifically for the query_encoder of ComplEx.
        """
        re_x, im_x = torch.chunk(x, 2, dim=-1)
        re_y, im_y = torch.chunk(y, 2, dim=-1)
        re_part = re_x * re_y + im_x * im_y
        im_part = im_x * re_y - re_x * im_y
        return torch.cat([re_part, im_part], dim=-1)


# =============================================================================
# Quaternion space
# =============================================================================

class QuaternionSpace(BaseSpace):
    @staticmethod
    def normalize(x, **kwargs):
        """
        Normalize a quaternion.
        """
        s, i, j, k = torch.chunk(x, 4, dim=-1)
        modulus = torch.sqrt(s**2 + i**2 + j**2 + k**2).clamp_min(1e-12)
        return torch.cat([s / modulus, i / modulus, j / modulus, k / modulus], dim=-1)

    @staticmethod
    def distance(q, y, p=1, **kwargs):
        """
        Compute the L-p distance between two quaternions.
        Default is L1 distance as in TransERR.
        """
        s_q, i_q, j_q, k_q = torch.chunk(q, 4, dim=-1)
        s_y, i_y, j_y, k_y = torch.chunk(y, 4, dim=-1)
        return (torch.norm(s_q - s_y, p=p, dim=-1) +
                torch.norm(i_q - i_y, p=p, dim=-1) +
                torch.norm(j_q - j_y, p=p, dim=-1) +
                torch.norm(k_q - k_y, p=p, dim=-1))

    @staticmethod
    def inner_product(q, y):
        """
        Compute the inner product of two quaternions.
        This is used to compute the cosine similarity (QuatE).
        """
        return (q * y).sum(dim=-1)

    @staticmethod
    def multiply(a, b):
        """
        Multiply two quaternions.
        This is a wrapper for the Hamilton product.
        """
        return QuaternionSpace.hamilton_product(a, b)

    @staticmethod
    def hamilton_product(a, b):
        """
        Compute the Hamilton product of two quaternions.
        """
        s_a, x_a, y_a, z_a = torch.chunk(a, 4, dim=-1)
        s_b, x_b, y_b, z_b = torch.chunk(b, 4, dim=-1)

        A = s_a * s_b - x_a * x_b - y_a * y_b - z_a * z_b
        B = s_a * x_b + s_b * x_a + y_a * z_b - y_b * z_a
        C = s_a * y_b + s_b * y_a + z_a * x_b - z_b * x_a
        D = s_a * z_b + s_b * z_a + x_a * y_b - x_b * y_a
        return torch.cat([A, B, C, D], dim=-1)


# =============================================================================
# Hyperbolic space
# =============================================================================

class HyperbolicSpace(BaseSpace):
    @staticmethod
    def normalize(x, maxnorm=1.0 - 1e-5, **kwargs):
        """
        Normalize a vector in the Poincaré disk (must be less than 1).
        """
        norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(1e-15)
        projected = x / norm * maxnorm
        return torch.where(norm > maxnorm, projected, x)

    @staticmethod
    def geodesic_distance(q, y, c=1.0, **kwargs):
        """
        Compute first-order Poincaré geodesic distance d_c(q, y).
        """
        sqrt_c = c ** 0.5 if isinstance(c, (int, float)) else torch.sqrt(c.clamp_min(1e-15))
        mobius_sum = HyperbolicSpace.mobius_add(-q, y, c)
        norm_sum = torch.norm(mobius_sum, p=2, dim=-1)
        arg = torch.clamp(sqrt_c * norm_sum, 1e-10, 1.0 - 1e-5)
        return (2.0 / sqrt_c) * HyperbolicSpace.artanh(arg)

    @staticmethod
    def distance(q, y, c=1.0, **kwargs):
        """
        Compute squared Poincaré distance d_c(q, y)^2 for MuRP/AttH scoring.
        """
        dist = HyperbolicSpace.geodesic_distance(q, y, c=c, **kwargs)
        return dist ** 2

    @staticmethod
    def pairwise_sqdist(xi, xj, c=1.0):
        """
        Compute pairwise squared Poincaré distance d_c(xi_a, xj_b)^2 of shape [Ci, Cj]
        using the closed-form arccosh identity without allocating [Ci, Cj, D].
        """
        sqrt_c = c ** 0.5 if isinstance(c, (int, float)) else torch.sqrt(c.clamp_min(1e-15))
        maxnorm = (1.0 - 1e-5) / sqrt_c
        xi = HyperbolicSpace.normalize(xi, maxnorm=maxnorm)
        xj = HyperbolicSpace.normalize(xj, maxnorm=maxnorm)

        sq_xi = (xi * xi).sum(dim=-1, keepdim=True)  # [Ci, 1]
        sq_xj = (xj * xj).sum(dim=-1, keepdim=True)  # [Cj, 1]
        eucl_sq = (sq_xi + sq_xj.transpose(0, 1) - 2.0 * (xi @ xj.transpose(0, 1))).clamp_min(0.0)

        denom = ((1.0 - c * sq_xi) * (1.0 - c * sq_xj.transpose(0, 1))).clamp_min(1e-10)
        z = (1.0 + (2.0 * c * eucl_sq) / denom).clamp_min(1.0 + 1e-6)
        dist = (1.0 / sqrt_c) * torch.acosh(z)
        return dist ** 2

    @staticmethod
    def inner_product(q, y):
        """
        Compute the inner product between two vectors in Hyperbolic space.
        This is used to compute the cosine similarity.
        """
        return (q * y).sum(dim=-1)

    @staticmethod
    def artanh(x):
        """
        Compute the inverse hyperbolic tangent of x.
        """
        x = torch.clamp(x, -1.0 + 1e-5, 1.0 - 1e-5)
        return 0.5 * torch.log((1 + x) / (1 - x))

    @staticmethod
    def mobius_add(u, v, c=1.0):
        """
        Compute the Möbius addition of two vectors.
        """
        norm_u_sq = torch.norm(u, p=2, dim=-1, keepdim=True) ** 2
        norm_v_sq = torch.norm(v, p=2, dim=-1, keepdim=True) ** 2
        dot_uv = (u * v).sum(dim=-1, keepdim=True)
        
        num = (1 + 2 * c * dot_uv + c * norm_v_sq) * u + (1 - c * norm_u_sq) * v
        den = 1 + 2 * c * dot_uv + c ** 2 * norm_u_sq * norm_v_sq
        return num / den.clamp_min(1e-15)

    @staticmethod
    def expmap0(v, c=1.0):
        """
        Exponential map from the tangent space at the origin to the Hyperbolic space.
        """
        sqrt_c = c ** 0.5 if isinstance(c, (int, float)) else torch.sqrt(c.clamp_min(1e-15))
        norm_v = torch.norm(v, p=2, dim=-1, keepdim=True)
        return torch.tanh(sqrt_c * norm_v) * (v / norm_v.clamp_min(1e-15)) / sqrt_c

    @staticmethod
    def logmap0(y, c=1.0):
        """
        Logarithmic map from the Hyperbolic space to the tangent space at the origin.
        """
        sqrt_c = c ** 0.5 if isinstance(c, (int, float)) else torch.sqrt(c.clamp_min(1e-15))
        norm_y = torch.norm(y, p=2, dim=-1, keepdim=True)
        return HyperbolicSpace.artanh(sqrt_c * norm_y) * (y / norm_y.clamp_min(1e-15)) / sqrt_c