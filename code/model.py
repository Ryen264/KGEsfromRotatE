"""
Knowledge Graph Embedding (KGE) models unified over MatrixSpace.

Includes:
[Euclidean / Flat k=1, kappa=0]:
1. TransE
2. DistMult
3. MuRE

[Complex / Flat k=2, kappa=0]:
4. ComplEx
5. RotatE
6. pRotatE

[Quaternion / Flat k=4, kappa=0]:
7. QuatE
8. TransERR

[Hyperbolic / Curved kappa<0 (and arbitrary k in {1, 2, 4})]:
9. MuRP
10. AttH
"""

import logging
import random
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataloader import TestDataset
from .loss import (
    compute_kge_loss,
    is_kgau_family_loss,
)
from .metrics import (
    triple_classification_metrics,
    ranks_from_score_matrix,
    rotate_ranking_metrics_from_ranks,
)
from .activation import IdentityActivation
from .strategy import get_strategy, resolve_strategy_name
from .space import MatrixSpace, build_space

try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


def resolve_score_mode(args):
    '''
    Scoring mode from training setup for all Geometry-aware models.

    KGAU-family (loss or strategy) aligns manifold-projected query/target
    embeddings via geodesic distance, so ranking uses 'cosine' (negative
    manifold geodesic distance). NegSamp / AllNeg keep 'distance'.
    '''
    if is_kgau_family_loss(args):
        return 'cosine'
    try:
        if resolve_strategy_name(args) == 'kgau':
            return 'cosine'
    except (AttributeError, KeyError, ValueError):
        pass
    return 'distance'


# =============================================================================
# Base class
# =============================================================================

class KGEBase(object):
    '''
    Common interface for a KGE score function backed by MatrixSpace.

    `score(head, relation, tail, mode)` is decomposed into `query_encoder`
    and `target_encoder` so KGAU-family losses can reuse query and target
    embeddings directly without recomputing.
    '''
    def __init__(self, space: MatrixSpace = None, norm_p=None, **kwargs):
        self.space = space if space is not None else MatrixSpace(block_size=1, curvature=0.0)
        self.space_kwargs = {'p': norm_p} if norm_p is not None else {}

    @property
    def c(self):
        '''Positive curvature magnitude |kappa| for backward compatibility.'''
        return abs(self.space.kappa_float) if self.space.is_hyperbolic else 1.0

    @staticmethod
    def _split_complex(x):
        '''Split a [..., 2*d] embedding into its (real, imaginary) halves.'''
        return torch.chunk(x, 2, dim=-1)

    def _kgau_manifold_score(self, query, target):
        '''
        Negative first-order manifold geodesic distance -d_kappa(Pi(q), Pi(t)).
        Matches BaseKGAULoss._pairwise_distance identically across all spaces.
        '''
        q_m = self.space.project_manifold(query)
        t_m = self.space.project_manifold(target)
        return -self.space.geodesic_distance(q_m, t_m)

    def score(self, head, relation, tail, mode):
        raise NotImplementedError

    def query_encoder(self, head, relation, tail, mode):
        raise NotImplementedError

    def target_encoder(self, head, relation, tail, mode):
        raise NotImplementedError

    def score_query_entities(self, query, entity_embedding):
        '''
        Fast [B, D] x [E, D] -> [B, E] all-entity scoring without [B, E, D]
        expansion when running in KGAU ('cosine') mode across any MatrixSpace.
        '''
        if getattr(self, 'score_mode', 'distance') == 'cosine':
            q_m = self.space.project_manifold(query)
            e_m = self.space.project_manifold(entity_embedding)
            sqdist = self.space.pairwise_sqdist(q_m, e_m)
            return -torch.sqrt(sqdist.clamp_min(1e-12))
        raise NotImplementedError


# =============================================================================
# TransE
# =============================================================================

class TransE(KGEBase):
    '''
    TransE: Translating Embeddings for Modeling Multi-relational Data.
    Uses MatrixSpace gyrovector addition (reduces to + / - when kappa = 0).
    '''

    def __init__(self, margin_gamma, embedding_range=None, score_mode='distance', space=None, norm_p=None, **kwargs):
        super().__init__(space=space, norm_p=norm_p)
        self.margin_gamma = margin_gamma
        self.score_mode = score_mode

    def query_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return self.space.mobius_add(tail, -relation)
        return self.space.mobius_add(head, relation)

    def target_encoder(self, head, relation, tail, mode):
        return head if mode == 'head-batch' else tail

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            return self._kgau_manifold_score(query, target)
        return self.margin_gamma.item() - self.space.distance(query, target, **self.space_kwargs)

    def score_query_entities(self, query, entity_embedding):
        if self.score_mode == 'cosine':
            return super().score_query_entities(query, entity_embedding)
        if self.space.is_flat:
            p = self.space_kwargs.get('p', 1 if self.space.dist_mode == 'l1' else 2)
            return self.margin_gamma.item() - torch.cdist(query, entity_embedding, p=p)
        sqdist = self.space.pairwise_sqdist(self.space.normalize(query), self.space.normalize(entity_embedding))
        return self.margin_gamma.item() - torch.sqrt(sqdist.clamp_min(1e-12))


# =============================================================================
# DistMult
# =============================================================================

class DistMult(KGEBase):
    '''
    DistMult: Semantic matching model via algebraic block-matrix product.
    Reduces to Hadamard product for block_size=1 and generalizes to C/H blocks.
    '''

    def __init__(self, score_mode='distance', space=None, norm_p=None, **kwargs):
        super().__init__(space=space, norm_p=norm_p)
        self.score_mode = score_mode

    def query_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return self.space.multiply(tail, relation)
        return self.space.multiply(head, relation)

    def target_encoder(self, head, relation, tail, mode):
        return head if mode == 'head-batch' else tail

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            return self._kgau_manifold_score(query, target)
        return self.space.inner_product(query, target)


# =============================================================================
# MuRE (from MuRP: Multi-Relational Projection for Knowledge Graph Completion)
# =============================================================================

class MuRE(KGEBase):
    '''
    MuRE: Multi-Relational Euclidean (and flat MatrixSpace) model.
    '''

    def __init__(self, score_mode='distance', space=None, norm_p=None, **kwargs):
        super().__init__(space=space, norm_p=norm_p)
        self.score_mode = score_mode

    def query_encoder(self, head, relation, tail, mode):
        Ru, rv = torch.chunk(relation, 2, dim=-1)
        if mode == 'head-batch':
            Ru_safe = torch.where(
                Ru.abs() < 1e-5,
                torch.where(Ru >= 0, torch.full_like(Ru, 1e-5), torch.full_like(Ru, -1e-5)),
                Ru,
            )
            return self.space.mobius_add(tail, rv) / Ru_safe
        return self.space.mobius_add(head * Ru, -rv)

    def target_encoder(self, head, relation, tail, mode):
        return head if mode == 'head-batch' else tail

    def score(self, head, relation, tail, head_bias=0.0, tail_bias=0.0, mode='tail-batch'):
        if isinstance(head_bias, str):
            mode = head_bias
            head_bias = 0.0
            tail_bias = 0.0

        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            return self._kgau_manifold_score(query, target) + head_bias + tail_bias

        dist = self.space.distance(query, target, **self.space_kwargs)
        return -dist + head_bias + tail_bias


# =============================================================================
# ComplEx
# =============================================================================

class ComplEx(KGEBase):
    '''
    ComplEx: Complex Embeddings via block-matrix multiplication (block_size=2).
    '''

    def __init__(self, score_mode='distance', space=None, norm_p=None, **kwargs):
        if space is None:
            space = MatrixSpace(block_size=2, curvature=0.0, norm_mode='block', dist_mode='l1')
        super().__init__(space=space, norm_p=norm_p)
        self.score_mode = score_mode

    def query_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return self.space.multiply(tail, relation, conjugate_b=True)
        return self.space.multiply(head, relation, conjugate_b=False)

    def target_encoder(self, head, relation, tail, mode):
        return head if mode == 'head-batch' else tail

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            return self._kgau_manifold_score(query, target)
        return self.space.inner_product(query, target)

    def score_query_entities(self, query, entity_embedding):
        if self.score_mode == 'cosine':
            return super().score_query_entities(query, entity_embedding)
        return query @ entity_embedding.transpose(0, 1)


# =============================================================================
# RotatE
# =============================================================================
#
# The Triton kernels below implement the forward/backward of RotatE's
# all-entity distance score (used by `score_query_entities` in distance mode).

if _TRITON_AVAILABLE:
    @triton.jit
    def _rotate_allneg_fwd_kernel(
        re_q_ptr, im_q_ptr, re_e_ptr, im_e_ptr, scores_ptr,
        B, E, D,
        stride_qb, stride_qd,
        stride_ee, stride_ed,
        stride_sb, stride_se,
        gamma,
        BLOCK_E: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_e = tl.program_id(1)
        if pid_b >= B:
            return

        e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        e_mask = e_offs < E
        acc = tl.zeros((BLOCK_E,), dtype=tl.float32)

        for d0 in range(0, D, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D

            rq = tl.load(
                re_q_ptr + pid_b * stride_qb + d_offs * stride_qd,
                mask=d_mask, other=0.0,
            ).to(tl.float32)
            iq = tl.load(
                im_q_ptr + pid_b * stride_qb + d_offs * stride_qd,
                mask=d_mask, other=0.0,
            ).to(tl.float32)

            re = tl.load(
                re_e_ptr + e_offs[:, None] * stride_ee + d_offs[None, :] * stride_ed,
                mask=e_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            ie = tl.load(
                im_e_ptr + e_offs[:, None] * stride_ee + d_offs[None, :] * stride_ed,
                mask=e_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            re_diff = rq[None, :] - re
            im_diff = iq[None, :] - ie
            mod = tl.sqrt(re_diff * re_diff + im_diff * im_diff)
            mod = tl.where(d_mask[None, :], mod, 0.0)
            acc += tl.sum(mod, axis=1)

        tl.store(
            scores_ptr + pid_b * stride_sb + e_offs * stride_se,
            gamma - acc,
            mask=e_mask,
        )

    @triton.jit
    def _rotate_allneg_bwd_query_kernel(
        re_q_ptr, im_q_ptr, re_e_ptr, im_e_ptr, grad_scores_ptr,
        grad_re_q_ptr, grad_im_q_ptr,
        B, E, D,
        stride_qb, stride_qd,
        stride_ee, stride_ed,
        stride_sb, stride_se,
        BLOCK_E: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        '''One program per batch row; owns that query gradient (no atomics).'''
        pid_b = tl.program_id(0)
        if pid_b >= B:
            return

        for d0 in range(0, D, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            acc_re = tl.zeros((BLOCK_D,), dtype=tl.float32)
            acc_im = tl.zeros((BLOCK_D,), dtype=tl.float32)

            rq = tl.load(
                re_q_ptr + pid_b * stride_qb + d_offs * stride_qd,
                mask=d_mask, other=0.0,
            ).to(tl.float32)
            iq = tl.load(
                im_q_ptr + pid_b * stride_qb + d_offs * stride_qd,
                mask=d_mask, other=0.0,
            ).to(tl.float32)

            for e0 in range(0, E, BLOCK_E):
                e_offs = e0 + tl.arange(0, BLOCK_E)
                e_mask = e_offs < E
                gscore = tl.load(
                    grad_scores_ptr + pid_b * stride_sb + e_offs * stride_se,
                    mask=e_mask, other=0.0,
                ).to(tl.float32)

                re = tl.load(
                    re_e_ptr + e_offs[:, None] * stride_ee + d_offs[None, :] * stride_ed,
                    mask=e_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                ie = tl.load(
                    im_e_ptr + e_offs[:, None] * stride_ee + d_offs[None, :] * stride_ed,
                    mask=e_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)

                re_diff = rq[None, :] - re
                im_diff = iq[None, :] - ie
                mod = tl.maximum(tl.sqrt(re_diff * re_diff + im_diff * im_diff), 1e-12)
                g_re = -gscore[:, None] * (re_diff / mod)
                g_im = -gscore[:, None] * (im_diff / mod)
                g_re = tl.where(e_mask[:, None] & d_mask[None, :], g_re, 0.0)
                g_im = tl.where(e_mask[:, None] & d_mask[None, :], g_im, 0.0)
                acc_re += tl.sum(g_re, axis=0)
                acc_im += tl.sum(g_im, axis=0)

            tl.store(
                grad_re_q_ptr + pid_b * stride_qb + d_offs * stride_qd,
                acc_re, mask=d_mask,
            )
            tl.store(
                grad_im_q_ptr + pid_b * stride_qb + d_offs * stride_qd,
                acc_im, mask=d_mask,
            )

    @triton.jit
    def _rotate_allneg_bwd_entity_kernel(
        re_q_ptr, im_q_ptr, re_e_ptr, im_e_ptr, grad_scores_ptr,
        grad_re_e_ptr, grad_im_e_ptr,
        B, E, D,
        stride_qb, stride_qd,
        stride_ee, stride_ed,
        stride_sb, stride_se,
        BLOCK_B: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        '''One program per entity; owns that entity gradient (no atomics).'''
        pid_e = tl.program_id(0)
        if pid_e >= E:
            return

        for d0 in range(0, D, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            acc_re = tl.zeros((BLOCK_D,), dtype=tl.float32)
            acc_im = tl.zeros((BLOCK_D,), dtype=tl.float32)

            re = tl.load(
                re_e_ptr + pid_e * stride_ee + d_offs * stride_ed,
                mask=d_mask, other=0.0,
            ).to(tl.float32)
            ie = tl.load(
                im_e_ptr + pid_e * stride_ee + d_offs * stride_ed,
                mask=d_mask, other=0.0,
            ).to(tl.float32)

            for b0 in range(0, B, BLOCK_B):
                b_offs = b0 + tl.arange(0, BLOCK_B)
                b_mask = b_offs < B
                gscore = tl.load(
                    grad_scores_ptr + b_offs * stride_sb + pid_e * stride_se,
                    mask=b_mask, other=0.0,
                ).to(tl.float32)

                rq = tl.load(
                    re_q_ptr + b_offs[:, None] * stride_qb + d_offs[None, :] * stride_qd,
                    mask=b_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                iq = tl.load(
                    im_q_ptr + b_offs[:, None] * stride_qb + d_offs[None, :] * stride_qd,
                    mask=b_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)

                re_diff = rq - re[None, :]
                im_diff = iq - ie[None, :]
                mod = tl.maximum(tl.sqrt(re_diff * re_diff + im_diff * im_diff), 1e-12)
                g_re = -gscore[:, None] * (re_diff / mod)
                g_im = -gscore[:, None] * (im_diff / mod)
                g_re = tl.where(b_mask[:, None] & d_mask[None, :], g_re, 0.0)
                g_im = tl.where(b_mask[:, None] & d_mask[None, :], g_im, 0.0)
                acc_re += -tl.sum(g_re, axis=0)
                acc_im += -tl.sum(g_im, axis=0)

            tl.store(
                grad_re_e_ptr + pid_e * stride_ee + d_offs * stride_ed,
                acc_re, mask=d_mask,
            )
            tl.store(
                grad_im_e_ptr + pid_e * stride_ee + d_offs * stride_ed,
                acc_im, mask=d_mask,
            )


class _RotatEScoreQueryEntities(torch.autograd.Function):
    '''
    All-entity RotatE scores with saved-tensor footprint [B, D] + [E, D].
    '''
    _BYTES_BUDGET = 512 * 1024 * 1024
    _TRITON_BLOCK_E = 64
    _TRITON_BLOCK_D = 64
    _triton_disabled = False

    @staticmethod
    def _chunk_size(batch_size, half_dim, nentity):
        per_entity = max(batch_size * half_dim * 4 * 5, 1)
        return max(64, min(nentity, _RotatEScoreQueryEntities._BYTES_BUDGET // per_entity))

    @staticmethod
    def _distance(re_diff, im_diff):
        return torch.stack([re_diff, im_diff], dim=0).norm(dim=0).sum(dim=-1)

    @staticmethod
    def _use_triton(re_q):
        return (
            _TRITON_AVAILABLE
            and not _RotatEScoreQueryEntities._triton_disabled
            and re_q.is_cuda
            and re_q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    @staticmethod
    def _disable_triton(reason):
        if not _RotatEScoreQueryEntities._triton_disabled:
            logging.warning(
                'Disabling Triton RotatE AllNeg kernels (%s); using chunked PyTorch.',
                str(reason),
                exc_info=True
            )
        _RotatEScoreQueryEntities._triton_disabled = True

    @staticmethod
    def _forward_triton(re_q, im_q, re_e, im_e, gamma):
        batch_size, half_dim = re_q.shape
        nentity = re_e.size(0)
        scores = re_q.new_empty(batch_size, nentity)
        re_q_c = re_q.contiguous()
        im_q_c = im_q.contiguous()
        re_e_c = re_e.contiguous()
        im_e_c = im_e.contiguous()
        scores_c = scores.contiguous()

        block_e = _RotatEScoreQueryEntities._TRITON_BLOCK_E
        block_d = min(_RotatEScoreQueryEntities._TRITON_BLOCK_D, triton.next_power_of_2(half_dim))
        grid = (batch_size, triton.cdiv(nentity, block_e))
        with torch.cuda.device(re_q.device):
            _rotate_allneg_fwd_kernel[grid](
                re_q_c, im_q_c, re_e_c, im_e_c, scores_c,
                batch_size, nentity, half_dim,
                re_q_c.stride(0), re_q_c.stride(1),
                re_e_c.stride(0), re_e_c.stride(1),
                scores_c.stride(0), scores_c.stride(1),
                float(gamma),
                BLOCK_E=block_e,
                BLOCK_D=block_d,
            )
        return scores_c

    @staticmethod
    def _backward_triton(re_q, im_q, re_e, im_e, grad_scores):
        batch_size, half_dim = re_q.shape
        nentity = re_e.size(0)
        grad_re_q = torch.zeros_like(re_q)
        grad_im_q = torch.zeros_like(im_q)
        grad_re_e = torch.zeros_like(re_e)
        grad_im_e = torch.zeros_like(im_e)

        re_q_c = re_q.contiguous()
        im_q_c = im_q.contiguous()
        re_e_c = re_e.contiguous()
        im_e_c = im_e.contiguous()
        grad_scores_c = grad_scores.contiguous()
        grad_re_q_c = grad_re_q.contiguous()
        grad_im_q_c = grad_im_q.contiguous()
        grad_re_e_c = grad_re_e.contiguous()
        grad_im_e_c = grad_im_e.contiguous()

        block_e = _RotatEScoreQueryEntities._TRITON_BLOCK_E
        block_b = _RotatEScoreQueryEntities._TRITON_BLOCK_E
        block_d = min(_RotatEScoreQueryEntities._TRITON_BLOCK_D, triton.next_power_of_2(half_dim))

        with torch.cuda.device(re_q.device):
            _rotate_allneg_bwd_query_kernel[(batch_size,)](
                re_q_c, im_q_c, re_e_c, im_e_c, grad_scores_c,
                grad_re_q_c, grad_im_q_c,
                batch_size, nentity, half_dim,
                re_q_c.stride(0), re_q_c.stride(1),
                re_e_c.stride(0), re_e_c.stride(1),
                grad_scores_c.stride(0), grad_scores_c.stride(1),
                BLOCK_E=block_e,
                BLOCK_D=block_d,
            )
            _rotate_allneg_bwd_entity_kernel[(nentity,)](
                re_q_c, im_q_c, re_e_c, im_e_c, grad_scores_c,
                grad_re_e_c, grad_im_e_c,
                batch_size, nentity, half_dim,
                re_q_c.stride(0), re_q_c.stride(1),
                re_e_c.stride(0), re_e_c.stride(1),
                grad_scores_c.stride(0), grad_scores_c.stride(1),
                BLOCK_B=block_b,
                BLOCK_D=block_d,
            )
        return grad_re_q_c, grad_im_q_c, grad_re_e_c, grad_im_e_c

    @staticmethod
    def _forward_chunked(re_q, im_q, re_e, im_e, gamma):
        batch_size, half_dim = re_q.shape
        nentity = re_e.size(0)
        chunk = _RotatEScoreQueryEntities._chunk_size(batch_size, half_dim, nentity)
        scores = re_q.new_empty(batch_size, nentity)
        for start in range(0, nentity, chunk):
            end = min(start + chunk, nentity)
            re_diff = re_q.unsqueeze(1) - re_e[start:end].unsqueeze(0)
            im_diff = im_q.unsqueeze(1) - im_e[start:end].unsqueeze(0)
            scores[:, start:end] = float(gamma) - _RotatEScoreQueryEntities._distance(
                re_diff, im_diff
            )
        return scores, chunk

    @staticmethod
    def _backward_chunked(re_q, im_q, re_e, im_e, grad_scores, chunk):
        nentity = re_e.size(0)
        grad_re_q = torch.zeros_like(re_q)
        grad_im_q = torch.zeros_like(im_q)
        grad_re_e = torch.zeros_like(re_e)
        grad_im_e = torch.zeros_like(im_e)

        for start in range(0, nentity, chunk):
            end = min(start + chunk, nentity)
            re_diff = re_q.unsqueeze(1) - re_e[start:end].unsqueeze(0)
            im_diff = im_q.unsqueeze(1) - im_e[start:end].unsqueeze(0)
            moduli = torch.stack([re_diff, im_diff], dim=0).norm(dim=0).clamp_min(1e-12)
            grad = grad_scores[:, start:end].unsqueeze(-1)
            g_re = -grad * (re_diff / moduli)
            g_im = -grad * (im_diff / moduli)
            grad_re_q += g_re.sum(dim=1)
            grad_im_q += g_im.sum(dim=1)
            grad_re_e[start:end] -= g_re.sum(dim=0)
            grad_im_e[start:end] -= g_im.sum(dim=0)
        return grad_re_q, grad_im_q, grad_re_e, grad_im_e

    @staticmethod
    def forward(ctx, re_q, im_q, re_e, im_e, gamma):
        ctx.save_for_backward(re_q, im_q, re_e, im_e)
        ctx.gamma = float(gamma)
        use_triton = _RotatEScoreQueryEntities._use_triton(re_q)
        if use_triton:
            try:
                scores = _RotatEScoreQueryEntities._forward_triton(
                    re_q, im_q, re_e, im_e, ctx.gamma
                )
                ctx.use_triton = True
                ctx.chunk = None
                return scores
            except Exception as exc:
                _RotatEScoreQueryEntities._disable_triton(exc)
        ctx.use_triton = False
        scores, chunk = _RotatEScoreQueryEntities._forward_chunked(
            re_q, im_q, re_e, im_e, ctx.gamma
        )
        ctx.chunk = chunk
        return scores

    @staticmethod
    def backward(ctx, grad_scores):
        re_q, im_q, re_e, im_e = ctx.saved_tensors
        if ctx.use_triton:
            try:
                grads = _RotatEScoreQueryEntities._backward_triton(
                    re_q, im_q, re_e, im_e, grad_scores
                )
                return (*grads, None)
            except Exception as exc:
                _RotatEScoreQueryEntities._disable_triton(exc)
                chunk = _RotatEScoreQueryEntities._chunk_size(
                    re_q.size(0), re_q.size(1), re_e.size(0),
                )
                grads = _RotatEScoreQueryEntities._backward_chunked(
                    re_q, im_q, re_e, im_e, grad_scores, chunk,
                )
                return (*grads, None)
        grads = _RotatEScoreQueryEntities._backward_chunked(
            re_q, im_q, re_e, im_e, grad_scores, ctx.chunk
        )
        return (*grads, None)


class RotatE(KGEBase):
    '''
    RotatE: Knowledge Graph Embedding by Relational Rotation in MatrixSpace (block_size=2).
    '''
    SCORE_MODES = ('distance', 'cosine')

    def __init__(self, embedding_range, margin_gamma, score_mode='distance', space=None, norm_p=None, **kwargs):
        if space is None:
            space = MatrixSpace(block_size=2, curvature=0.0, norm_mode='block', dist_mode='l1')
        super().__init__(space=space, norm_p=norm_p)
        if score_mode not in self.SCORE_MODES:
            raise ValueError('RotatE score_mode must be one of {}, got {}'.format(self.SCORE_MODES, score_mode))
        self.embedding_range = embedding_range
        self.margin_gamma = margin_gamma
        self.score_mode = score_mode
        self.pi = 3.14159265358979323846

    def _relation_unit(self, relation):
        # Map relation phases in [-pi, pi] to [cos(theta), sin(theta)] of shape [..., 2*dim]
        phase_relation = relation / (self.embedding_range.item() / self.pi)
        return torch.cat([torch.cos(phase_relation), torch.sin(phase_relation)], dim=-1)

    def query_encoder(self, head, relation, tail, mode):
        rel_unit = self._relation_unit(relation)
        if mode == 'head-batch':
            return self.space.multiply(tail, rel_unit, conjugate_b=True)
        return self.space.multiply(head, rel_unit, conjugate_b=False)

    def target_encoder(self, head, relation, tail, mode):
        return head if mode == 'head-batch' else tail

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            return self._kgau_manifold_score(query, target)
        return self.margin_gamma.item() - self.space.distance(query, target, **self.space_kwargs)

    def score_query_entities(self, query, entity_embedding):
        if self.score_mode == 'cosine':
            return super().score_query_entities(query, entity_embedding)

        if self.space.is_flat and self.space.k == 2:
            re_q, im_q = self._split_complex(query)
            re_e, im_e = self._split_complex(entity_embedding)
            gamma = self.margin_gamma.detach().to(dtype=query.dtype, device=query.device)
            return _RotatEScoreQueryEntities.apply(re_q, im_q, re_e, im_e, gamma)

        sqdist = self.space.pairwise_sqdist(query, entity_embedding)
        return self.margin_gamma.item() - torch.sqrt(sqdist.clamp_min(1e-12))


# =============================================================================
# pRotatE
# =============================================================================

class pRotatE(KGEBase):
    '''
    pRotatE: Knowledge Graph Embedding by Relational Rotation (Phase only).
    Maps phases in R^D onto the torus (S^1)^D in R^{2D} as [cos(theta), sin(theta)]
    so query_encoder, target_encoder, score(), and KGAU losses share the exact same space.
    '''

    def __init__(self, embedding_range, margin_gamma, modulus, score_mode='distance', space=None, norm_p=None, **kwargs):
        super().__init__(space=space, norm_p=norm_p)
        self.margin_gamma = margin_gamma
        self.embedding_range = embedding_range
        self.modulus = modulus
        self.score_mode = score_mode
        self.pi = 3.14159265358979323846

    def _get_phase(self, x):
        return x / (self.embedding_range.item() / self.pi)

    @staticmethod
    def _phase_to_torus(phase):
        return torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)

    def query_encoder(self, head, relation, tail, mode):
        phase_relation = self._get_phase(relation)
        if mode == 'head-batch':
            phase_q = self._get_phase(tail) - phase_relation
        else:
            phase_q = self._get_phase(head) + phase_relation
        return self._phase_to_torus(phase_q)

    def target_encoder(self, head, relation, tail, mode):
        phase_t = self._get_phase(head) if mode == 'head-batch' else self._get_phase(tail)
        return self._phase_to_torus(phase_t)

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            return self._kgau_manifold_score(query, target)

        re_q, im_q = self._split_complex(query)
        re_t, im_t = self._split_complex(target)
        chord = torch.sqrt((re_q - re_t) ** 2 + (im_q - im_t) ** 2 + 1e-12)
        return self.margin_gamma.item() - chord.sum(dim=-1) * self.modulus


# =============================================================================
# QuatE
# =============================================================================

class QuatE(KGEBase):
    '''
    QuatE: Quaternion Knowledge Graph Embeddings via MatrixSpace (block_size=4).
    '''

    def __init__(self, score_mode='distance', space=None, norm_p=None, **kwargs):
        if space is None:
            space = MatrixSpace(block_size=4, curvature=0.0, norm_mode='block', dist_mode='l1')
        super().__init__(space=space, norm_p=norm_p)
        self.score_mode = score_mode

    def query_encoder(self, head, relation, tail, mode):
        rel_norm = self.space.normalize(relation, **self.space_kwargs)
        if mode == 'head-batch':
            return self.space.multiply(tail, rel_norm, conjugate_b=True)
        return self.space.multiply(head, rel_norm, conjugate_b=False)

    def target_encoder(self, head, relation, tail, mode):
        return head if mode == 'head-batch' else tail

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            return self._kgau_manifold_score(query, target)
        return self.space.inner_product(query, target)


# =============================================================================
# TransERR
# =============================================================================

class TransERR(KGEBase):
    '''
    TransERR: Translation-based KGE via Efficient Relation Rotation in MatrixSpace (block_size=4).
    '''

    def __init__(self, margin_gamma, embedding_range=None, score_mode='distance', space=None, norm_p=None, **kwargs):
        if space is None:
            space = MatrixSpace(block_size=4, curvature=0.0, norm_mode='block', dist_mode='l1')
        super().__init__(space=space, norm_p=norm_p)
        self.margin_gamma = margin_gamma
        self.score_mode = score_mode

    def query_encoder(self, head, relation, tail, mode):
        wh, r, wt = torch.chunk(relation, 3, dim=-1)
        if mode == 'head-batch':
            wt_norm = self.space.normalize(wt, **self.space_kwargs)
            rot_t = self.space.multiply(tail, wt_norm, conjugate_b=False)
            return self.space.mobius_add(rot_t, -r)
        wh_norm = self.space.normalize(wh, **self.space_kwargs)
        rot_h = self.space.multiply(head, wh_norm, conjugate_b=False)
        return self.space.mobius_add(rot_h, r)

    def target_encoder(self, head, relation, tail, mode):
        wh, _, wt = torch.chunk(relation, 3, dim=-1)
        if mode == 'head-batch':
            wh_norm = self.space.normalize(wh, **self.space_kwargs)
            return self.space.multiply(head, wh_norm, conjugate_b=False)
        wt_norm = self.space.normalize(wt, **self.space_kwargs)
        return self.space.multiply(tail, wt_norm, conjugate_b=False)

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            return self._kgau_manifold_score(query, target)
        return self.margin_gamma.item() - self.space.distance(query, target, **self.space_kwargs)


# =============================================================================
# MuRP
# =============================================================================

class MuRP(KGEBase):
    '''
    MuRP: Multi-Relational Poincaré model (and curved MatrixSpace generalization).
    '''

    def __init__(self, score_mode='distance', space=None, norm_p=None, **kwargs):
        if space is None:
            space = MatrixSpace(block_size=1, curvature=-1.0, norm_mode='global', dist_mode='squared_geodesic')
        super().__init__(space=space, norm_p=norm_p)
        self.score_mode = score_mode

    def query_encoder(self, head, relation, tail, mode):
        Ru, rvh = torch.chunk(relation, 2, dim=-1)
        rvh_n = self.space.normalize(rvh, **self.space_kwargs)

        if mode == 'head-batch':
            tail_n = self.space.normalize(tail, **self.space_kwargs)
            v_inv = self.space.normalize(self.space.mobius_add(tail_n, -rvh_n), **self.space_kwargs)
            v_e = self.space.logmap0(v_inv)
            Ru_safe = torch.where(
                Ru.abs() < 1e-3,
                torch.where(Ru >= 0, torch.full_like(Ru, 1e-3), torch.full_like(Ru, -1e-3)),
                Ru,
            )
            v_W = v_e / Ru_safe
            v_m = self.space.expmap0(v_W)
            return self.space.normalize(v_m, **self.space_kwargs)

        head_n = self.space.normalize(head, **self.space_kwargs)
        u_e = self.space.logmap0(head_n)
        u_W = u_e * Ru
        u_m = self.space.normalize(self.space.expmap0(u_W), **self.space_kwargs)
        query = self.space.mobius_add(u_m, rvh_n)
        return self.space.normalize(query, **self.space_kwargs)

    def target_encoder(self, head, relation, tail, mode):
        target = head if mode == 'head-batch' else tail
        return self.space.normalize(target, **self.space_kwargs)

    def score(self, head, relation, tail, head_bias=0.0, tail_bias=0.0, mode='tail-batch'):
        if isinstance(head_bias, str):
            mode = head_bias
            head_bias = 0.0
            tail_bias = 0.0

        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            return self._kgau_manifold_score(query, target) + head_bias + tail_bias

        sqdist = self.space.distance(query, target, **self.space_kwargs)
        return -sqdist + head_bias + tail_bias


# =============================================================================
# AttH
# =============================================================================

class AttH(KGEBase):
    '''
    AttH: Hyperbolic Attention Model (2D Givens Reflection + Rotation) over MatrixSpace.
    '''

    def __init__(self, score_mode='distance', space=None, norm_p=None, **kwargs):
        if space is None:
            space = MatrixSpace(block_size=1, curvature=-1.0, norm_mode='global', dist_mode='squared_geodesic')
        super().__init__(space=space, norm_p=norm_p)
        self.score_mode = score_mode

    @staticmethod
    def _givens_rotation(rot, entity, inverse=False):
        dim = entity.size(-1)
        if dim % 2 != 0:
            raise ValueError(f'AttH requires even embedding dim, got {dim}')
        half = dim // 2
        theta = rot[..., :half]
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        if inverse:
            sin_t = -sin_t
        x1, x2 = entity[..., :half], entity[..., half:]
        return torch.cat([cos_t * x1 - sin_t * x2, sin_t * x1 + cos_t * x2], dim=-1)

    @staticmethod
    def _givens_reflection(ref, entity):
        dim = entity.size(-1)
        if dim % 2 != 0:
            raise ValueError(f'AttH requires even embedding dim, got {dim}')
        half = dim // 2
        phi = ref[..., :half]
        cos_p = torch.cos(phi)
        sin_p = torch.sin(phi)
        x1, x2 = entity[..., :half], entity[..., half:]
        return torch.cat([cos_p * x1 + sin_p * x2, sin_p * x1 - cos_p * x2], dim=-1)

    @staticmethod
    def _attend_transforms(ref_x, rot_x, context_vec):
        cands = torch.stack([ref_x, rot_x], dim=-2)
        scale = 1.0 / np.sqrt(ref_x.size(-1))
        att_weights = torch.sum(context_vec.unsqueeze(-2) * cands * scale, dim=-1, keepdim=True)
        att_weights = torch.softmax(att_weights, dim=-2)
        return torch.sum(att_weights * cands, dim=-2)

    def query_encoder(self, head, relation, tail, mode):
        rot, ref, rel, context_vec = torch.chunk(relation, 4, dim=-1)
        rel_h = self.space.normalize(self.space.expmap0(rel))

        if mode == 'head-batch':
            tail_h = self.space.normalize(self.space.expmap0(tail))
            inv_trans = self.space.normalize(self.space.mobius_add(-rel_h, tail_h))
            u = self.space.logmap0(inv_trans)
            rot_u = self._givens_rotation(rot, u, inverse=True)
            ref_u = self._givens_reflection(ref, u)
            att_u = self._attend_transforms(ref_u, rot_u, context_vec)
            return self.space.normalize(self.space.expmap0(att_u))

        rot_q = self._givens_rotation(rot, head, inverse=False)
        ref_q = self._givens_reflection(ref, head)
        att_q = self._attend_transforms(ref_q, rot_q, context_vec)

        lhs = self.space.normalize(self.space.expmap0(att_q))
        return self.space.normalize(self.space.mobius_add(lhs, rel_h))

    def target_encoder(self, head, relation, tail, mode):
        target = head if mode == 'head-batch' else tail
        return self.space.normalize(self.space.expmap0(target))

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            return self._kgau_manifold_score(query, target)
        return -self.space.distance(query, target, **self.space_kwargs)


KGE_SCORERS = {
    'TransE': TransE,
    'DistMult': DistMult,
    'ComplEx': ComplEx,
    'RotatE': RotatE,
    'pRotatE': pRotatE,
    'QuatE': QuatE,
    'TransERR': TransERR,
    'MuRE': MuRE,
    'MuRP': MuRP,
    'AttH': AttH,
}


# =============================================================================
# KGEModel: embedding tables + train/eval loop around a MatrixSpace scorer
# =============================================================================

class KGEModel(nn.Module):
    '''
    Holds the entity/relation embedding tables and delegates geometric &
    algebraic scoring to a `KGEBase` scorer backed by `MatrixSpace`.
    '''

    def __init__(
        self,
        model_name,
        nentity,
        nrelation,
        dim,
        margin_gamma,
        double_entity_embedding=False,
        double_relation_embedding=False,
        score_mode='distance',
        norm_p=None,
        score_activation=None,
        act_train_only: bool = True,
        space: MatrixSpace = None,
        space_block_size: int = None,
        space_curvature: float = None,
        space_norm_mode: str = None,
        space_dist_mode: str = None
    ):
        super(KGEModel, self).__init__()
        self.model_name = model_name
        self.nentity = nentity
        self.nrelation = nrelation
        self.dim = dim
        self.epsilon = 2.0
        self.norm_p = norm_p
        self.score_mode = score_mode
        self.score_activation = score_activation if score_activation is not None else IdentityActivation()
        self.act_train_only = bool(act_train_only)
        self.tangent_entities = (model_name == 'AttH')

        # Build or attach unified MatrixSpace
        if space is not None:
            self.space = space
        else:
            self.space = self._build_default_space(
                model_name=model_name,
                norm_p=norm_p,
                block_size=space_block_size,
                curvature=space_curvature,
                norm_mode=space_norm_mode,
                dist_mode=space_dist_mode,
            )

        self.margin_gamma = nn.Parameter(
            torch.Tensor([margin_gamma]),
            requires_grad=False
        )

        self.embedding_range = nn.Parameter(
            torch.Tensor([(self.margin_gamma.item() + self.epsilon) / dim]),
            requires_grad=False
        )

        self.entity_dim = dim * 2 if double_entity_embedding else dim
        self.relation_dim = dim * 2 if double_relation_embedding else dim

        # Adjust relation_dim for models with composite relation parameter blocks
        if model_name == 'TransERR':
            self.relation_dim = self.entity_dim * 3
        elif model_name == 'AttH':
            self.relation_dim = self.entity_dim * 4  # rot, ref, trans, context_vec

        if self.entity_dim % self.space.k != 0:
            raise ValueError(
                f'entity_dim ({self.entity_dim}) must be divisible by space.k ({self.space.k})'
            )

        init_entity = torch.zeros(nentity, self.entity_dim)
        nn.init.uniform_(
            tensor=init_entity,
            a=-self.embedding_range.item(),
            b=self.embedding_range.item()
        )
        if self.space.is_hyperbolic and not self.tangent_entities:
            try:
                import geoopt
                self.entity_embedding = geoopt.ManifoldParameter(
                    init_entity,
                    manifold=geoopt.PoincareBall(c=abs(self.space.kappa_float)),
                )
            except ImportError:
                self.entity_embedding = nn.Parameter(init_entity)
        else:
            self.entity_embedding = nn.Parameter(init_entity)

        self.relation_embedding = nn.Parameter(torch.zeros(nrelation, self.relation_dim))
        nn.init.uniform_(
            tensor=self.relation_embedding,
            a=-self.embedding_range.item(),
            b=self.embedding_range.item()
        )

        if model_name in ['MuRE', 'MuRP']:
            self.head_bias = nn.Parameter(torch.zeros(nentity))
            self.tail_bias = nn.Parameter(torch.zeros(nentity))

        if model_name == 'pRotatE':
            self.modulus = nn.Parameter(torch.Tensor([0.5 * self.embedding_range.item()]))

        if model_name == 'ComplEx' and (not double_entity_embedding or not double_relation_embedding):
            raise ValueError('ComplEx should use --double_entity_embedding and --double_relation_embedding')

        if model_name == 'RotatE' and (not double_entity_embedding or double_relation_embedding):
            raise ValueError('RotatE should use --double_entity_embedding')

        if model_name == 'pRotatE' and (double_entity_embedding or double_relation_embedding):
            raise ValueError('pRotatE should not use double embeddings')

        if model_name not in KGE_SCORERS:
            raise ValueError('model %s not supported' % model_name)

        kwargs = {
            'score_mode': score_mode,
            'space': self.space,
            'norm_p': norm_p,
        }
        if model_name in ['RotatE', 'TransE', 'TransERR', 'pRotatE']:
            kwargs['embedding_range'] = self.embedding_range
            kwargs['margin_gamma'] = self.margin_gamma
            if model_name == 'pRotatE':
                kwargs['modulus'] = self.modulus

        self.kge_scorer = KGE_SCORERS[model_name](**kwargs)
        self.generator = None

    @staticmethod
    def _build_default_space(
        model_name: str,
        norm_p=None,
        block_size: int = None,
        curvature: float = None,
        norm_mode: str = None,
        dist_mode: str = None,
    ) -> MatrixSpace:
        return build_space(
            SimpleNamespace(
                model=model_name,
                norm_p=norm_p,
                space_block_size=block_size,
                space_curvature=curvature,
                space_norm_mode=norm_mode,
                space_dist_mode=dist_mode,
            )
        )

    def query_encoder(self, head, relation, tail=None, mode='tail-batch'):
        return self.kge_scorer.query_encoder(head, relation, tail, mode)

    def target_encoder(self, tail, head=None, relation=None, mode='tail-batch'):
        return self.kge_scorer.target_encoder(head, relation, tail, mode)

    def _lookup_triple(self, sample, mode):
        '''Index into the embedding tables for `sample`, per `mode`.'''
        head_bias, tail_bias = None, None

        if mode == 'single':
            head_idx, tail_idx = sample[:, 0], sample[:, 2]
            head = torch.index_select(self.entity_embedding, dim=0, index=head_idx).unsqueeze(1)
            relation = torch.index_select(self.relation_embedding, dim=0, index=sample[:, 1]).unsqueeze(1)
            tail = torch.index_select(self.entity_embedding, dim=0, index=tail_idx).unsqueeze(1)

            if hasattr(self, 'head_bias'):
                head_bias = torch.index_select(self.head_bias, dim=0, index=head_idx).unsqueeze(1)
                tail_bias = torch.index_select(self.tail_bias, dim=0, index=tail_idx).unsqueeze(1)
            return head, relation, tail, 'tail-batch', head_bias, tail_bias

        if mode == 'head-batch':
            tail_part, head_part = sample
            batch_size, negative_sample_size = head_part.size(0), head_part.size(1)
            head_idx, tail_idx = head_part.reshape(-1), tail_part[:, 2]

            head = torch.index_select(self.entity_embedding, dim=0, index=head_idx).view(batch_size, negative_sample_size, -1)
            relation = torch.index_select(self.relation_embedding, dim=0, index=tail_part[:, 1]).unsqueeze(1)
            tail = torch.index_select(self.entity_embedding, dim=0, index=tail_idx).unsqueeze(1)

            if hasattr(self, 'head_bias'):
                head_bias = torch.index_select(self.head_bias, dim=0, index=head_idx).view(batch_size, negative_sample_size)
                tail_bias = torch.index_select(self.tail_bias, dim=0, index=tail_idx).unsqueeze(1)
            return head, relation, tail, mode, head_bias, tail_bias

        if mode == 'tail-batch':
            head_part, tail_part = sample
            batch_size, negative_sample_size = tail_part.size(0), tail_part.size(1)
            head_idx, tail_idx = head_part[:, 0], tail_part.reshape(-1)

            head = torch.index_select(self.entity_embedding, dim=0, index=head_idx).unsqueeze(1)
            relation = torch.index_select(self.relation_embedding, dim=0, index=head_part[:, 1]).unsqueeze(1)
            tail = torch.index_select(self.entity_embedding, dim=0, index=tail_idx).view(batch_size, negative_sample_size, -1)

            if hasattr(self, 'head_bias'):
                head_bias = torch.index_select(self.head_bias, dim=0, index=head_idx).unsqueeze(1)
                tail_bias = torch.index_select(self.tail_bias, dim=0, index=tail_idx).view(batch_size, negative_sample_size)
            return head, relation, tail, mode, head_bias, tail_bias
        raise ValueError('mode %s not supported' % mode)

    def has_active_score_activation(self, force_act: bool = None) -> bool:
        if self.score_activation is None or getattr(self.score_activation, 'is_identity', False):
            return False
        if force_act is not None:
            return bool(force_act)
        return (not self.act_train_only) or self.training

    def _apply_score_activation(
        self, raw_dist: torch.Tensor, force_act: bool = None
    ) -> torch.Tensor:
        if not self.has_active_score_activation(force_act=force_act):
            return raw_dist
        return self.score_activation(raw_dist)

    def _score_raw(self, sample, mode: str = 'single') -> torch.Tensor:
        head, relation, tail, score_mode_arg, head_bias, tail_bias = self._lookup_triple(sample, mode)
        if self.model_name in ['MuRE', 'MuRP']:
            return self.kge_scorer.score(
                head, relation, tail,
                head_bias=head_bias, tail_bias=tail_bias, mode=score_mode_arg,
            )
        return self.kge_scorer.score(head, relation, tail, mode=score_mode_arg)

    def compute_energy(
        self,
        sample,
        mode: str = 'single',
        use_act: bool = None,
    ) -> torch.Tensor:
        '''
        Compute the energy E(h, r, t) for a given sample of triples (h, r, t).
          - mode='single': sample [B, 3] -> [B]
          - mode='head-batch'/'tail-batch': sample (triples [M, 3], cand_ids [M, C]) -> [M, C]
        '''
        raw_score = self._score_raw(sample, mode=mode)
        if mode == 'single':
            raw_score = raw_score.squeeze(-1)

        if self.score_mode == 'cosine':
            raw_energy = -raw_score
            if self.has_active_score_activation(force_act=use_act):
                return self._apply_score_activation(raw_energy.clamp_min(0.0), force_act=use_act)
            return raw_energy

        if self.model_name in ['TransE', 'RotatE', 'pRotatE', 'TransERR']:
            raw_dist = (self.margin_gamma - raw_score).clamp_min(0.0)
            return self._apply_score_activation(raw_dist, force_act=use_act)

        if self.model_name in ['MuRE', 'MuRP', 'AttH']:
            raw_dist = (-raw_score).clamp_min(0.0)
            return self._apply_score_activation(raw_dist, force_act=use_act)

        # DistMult / ComplEx / QuatE ở chế độ distance (inner product)
        return -raw_score

    def forward(self, sample, mode: str = 'single') -> torch.Tensor:
        raw_score = self._score_raw(sample, mode=mode)
        if not self.has_active_score_activation():
            return raw_score

        if self.score_mode == 'cosine':
            raw_dist = (-raw_score).clamp_min(0.0)
            return -self._apply_score_activation(raw_dist)

        if self.model_name in ['TransE', 'RotatE', 'pRotatE', 'TransERR']:
            raw_dist = (self.margin_gamma - raw_score).clamp_min(0.0)
            return self.margin_gamma - self._apply_score_activation(raw_dist)

        if self.model_name in ['MuRE', 'MuRP', 'AttH']:
            raw_dist = (-raw_score).clamp_min(0.0)
            return -self._apply_score_activation(raw_dist)

        return raw_score

    def compute_energy_all_entities(
        self,
        positive_sample: torch.Tensor,
        mode: str = 'tail-batch',
        use_act: bool = False,
        chunk_size: int = None,
    ) -> torch.Tensor:
        '''
        Tính ma trận năng lượng [M, nentity] với toàn bộ tập thực thể:
        ưu tiên fast-path ma trận khi không kích hoạt activation/bias,
        tự động chia chunk theo entity để tránh OOM khi cần.
        '''
        scorer = self.kge_scorer
        can_fast_path = (
            not hasattr(self, 'head_bias')
            and not self.tangent_entities
            and self.model_name != 'pRotatE'
        )
        if can_fast_path:
            head = self.entity_embedding[positive_sample[:, 0]].unsqueeze(1)
            relation = self.relation_embedding[positive_sample[:, 1]].unsqueeze(1)
            tail = self.entity_embedding[positive_sample[:, 2]].unsqueeze(1)
            enc_mode = 'head-batch' if mode == 'head-batch' else 'tail-batch'
            query = scorer.query_encoder(head, relation, tail, enc_mode).squeeze(1)
            try:
                scores = scorer.score_query_entities(query, self.entity_embedding)
                if self.score_mode == 'cosine':
                    raw_energy = (-scores).clamp_min(0.0)
                elif self.model_name in ['TransE', 'RotatE', 'pRotatE', 'TransERR']:
                    raw_energy = (self.margin_gamma - scores).clamp_min(0.0)
                else:
                    raw_energy = -scores
                return self._apply_score_activation(raw_energy, force_act=use_act)
            except NotImplementedError:
                pass

        nentity = self.nentity
        batch_size = positive_sample.size(0)
        device = positive_sample.device
        if chunk_size is None or chunk_size <= 0:
            entity_dim = self.entity_embedding.size(1)
            bytes_budget = 512 * 1024 * 1024
            per_entity = max(batch_size * entity_dim * 4 * 2, 1)
            chunk_size = max(256, min(nentity, bytes_budget // per_entity))

        chunks = []
        for start in range(0, nentity, chunk_size):
            end = min(start + chunk_size, nentity)
            candidates = torch.arange(start, end, device=device, dtype=torch.long)
            cand_ids = candidates.unsqueeze(0).expand(batch_size, -1)
            chunks.append(
                self.compute_energy((positive_sample, cand_ids), mode=mode, use_act=use_act)
            )
        return torch.cat(chunks, dim=1)

    def score_all_entities(self, positive_sample, mode='tail-batch'):
        '''
        Score each positive query against all entities without materializing [B, nentity, dim].
        '''
        scorer = self.kge_scorer

        if (
            self.has_active_score_activation()
            or hasattr(self, 'head_bias')
            or self.tangent_entities
            or self.model_name == 'pRotatE'
        ):
            return self._score_all_entities_chunked(positive_sample, mode)

        head = self.entity_embedding[positive_sample[:, 0]].unsqueeze(1)
        relation = self.relation_embedding[positive_sample[:, 1]].unsqueeze(1)
        tail = self.entity_embedding[positive_sample[:, 2]].unsqueeze(1)

        enc_mode = 'head-batch' if mode == 'head-batch' else 'tail-batch'
        query = scorer.query_encoder(head, relation, tail, enc_mode).squeeze(1)  # [B, D]

        try:
            return scorer.score_query_entities(query, self.entity_embedding)
        except NotImplementedError:
            return self._score_all_entities_chunked(positive_sample, mode)

    def _score_all_entities_chunked(self, positive_sample, mode, chunk_size=None):
        '''Fallback: score entity id chunks through forward().'''
        nentity = self.nentity
        batch_size = positive_sample.size(0)
        device = positive_sample.device
        if chunk_size is None:
            entity_dim = self.entity_embedding.size(1)
            bytes_budget = 512 * 1024 * 1024
            per_entity = max(batch_size * entity_dim * 4 * 2, 1)
            chunk_size = max(256, min(nentity, bytes_budget // per_entity))

        chunks = []
        for start in range(0, nentity, chunk_size):
            end = min(start + chunk_size, nentity)
            candidates = torch.arange(start, end, device=device, dtype=torch.long)
            negative_sample = candidates.unsqueeze(0).expand(batch_size, -1)
            chunks.append(self((positive_sample, negative_sample), mode=mode))
        return torch.cat(chunks, dim=1)

    @staticmethod
    def train_step(model, optimizer, train_iterator, args):
        '''A single train step. Apply back-propagation and return the loss.'''
        model.train()
        optimizer.zero_grad()

        strategy = get_strategy(args)
        batch = next(train_iterator)
        (
            positive_score, negative_score, subsampling_weight,
            positive_sample, mode, negative_weights, scores, labels,
        ) = strategy.prepare_train_batch(batch, model)

        loss, log = compute_kge_loss(
            positive_score, negative_score, subsampling_weight, model, args,
            positive_sample=positive_sample, mode=mode,
            negative_weights=negative_weights,
            scores=scores, labels=labels,
        )

        loss.backward()
        optimizer.step()

        return log

    @staticmethod
    def _test_step_countries(model, test_triples, args):
        '''Countries S* datasets are evaluated on AUC-PR.'''
        sample = []
        y_true = []
        relations = []
        for head, relation, tail in test_triples:
            for candidate_region in args.regions:
                y_true.append(1 if candidate_region == tail else 0)
                sample.append((head, relation, candidate_region))
                relations.append(relation)

        sample = torch.LongTensor(sample)
        if args.cuda:
            sample = sample.cuda()

        with torch.no_grad():
            y_score = model(sample).squeeze(-1).cpu().numpy()

        cls_metrics = triple_classification_metrics(
            np.array(y_true), y_score, relations, threshold_mode='global'
        )
        return {'auc_pr': cls_metrics.get('roc_auc', 0.0)}

    @staticmethod
    def _test_step_ranking(model, test_triples, all_true_triples, args):
        '''Standard (filtered) MRR, MR, HITS@1, HITS@3, HITS@10 evaluation.'''
        test_dataloader_head = DataLoader(
            TestDataset(
                test_triples,
                all_true_triples,
                args.nentity,
                args.nrelation,
                'head-batch'
            ),
            batch_size=args.test_batch_size,
            num_workers=4,
            collate_fn=TestDataset.collate_fn
        )

        test_dataloader_tail = DataLoader(
            TestDataset(
                test_triples,
                all_true_triples,
                args.nentity,
                args.nrelation,
                'tail-batch'
            ),
            batch_size=args.test_batch_size,
            num_workers=4,
            collate_fn=TestDataset.collate_fn
        )

        test_dataset_list = [test_dataloader_head, test_dataloader_tail]
        ranks = []

        with torch.no_grad():
            for test_dataset in test_dataset_list:
                eval_bar = tqdm(
                    test_dataset,
                    desc='  Evaluating Ranking',
                    unit='batch',
                    leave=False,
                    dynamic_ncols=True,
                    disable=True
                )
                for positive_sample, negative_sample, filter_bias, mode in eval_bar:
                    if args.cuda:
                        positive_sample = positive_sample.cuda()
                        negative_sample = negative_sample.cuda()
                        filter_bias = filter_bias.cuda()

                    score = model((positive_sample, negative_sample), mode)
                    score += filter_bias

                    if mode == 'head-batch':
                        positive_arg = positive_sample[:, 0]
                    elif mode == 'tail-batch':
                        positive_arg = positive_sample[:, 2]
                    else:
                        raise ValueError('mode %s not supported' % mode)

                    ranks.extend(ranks_from_score_matrix(score, positive_arg))

        return rotate_ranking_metrics_from_ranks(ranks)

    @staticmethod
    def _test_step_triple_classification(model, test_triples, all_true_triples, args):
        '''
        Evaluate Value Classification (Triple Classification) task.
        Supports both 'global' and 'relation' threshold modes via args.threshold_mode.
        '''
        y_true = []
        samples = []
        relations = []

        for head, relation, tail in test_triples:
            samples.append((head, relation, tail))
            y_true.append(1)
            relations.append(relation)

            if random.random() < 0.5:
                neg_head = random.randint(0, args.nentity - 1)
                samples.append((neg_head, relation, tail))
            else:
                neg_tail = random.randint(0, args.nentity - 1)
                samples.append((head, relation, neg_tail))
            y_true.append(0)
            relations.append(relation)

        sample_tensor = torch.LongTensor(samples)
        if args.cuda:
            sample_tensor = sample_tensor.cuda()

        with torch.no_grad():
            scores = model(sample_tensor, mode='single').squeeze(-1).cpu().numpy()

        t_mode = getattr(args, 'threshold_mode', 'relation')
        return triple_classification_metrics(y_true, scores, relations, threshold_mode=t_mode)

    @staticmethod
    def test_step(model, test_triples, all_true_triples, args):
        '''Evaluate the model on test or valid datasets.'''
        model.eval()

        if args.countries:
            return KGEModel._test_step_countries(model, test_triples, args)
        elif getattr(args, 'triple_classification', False):
            return KGEModel._test_step_triple_classification(model, test_triples, all_true_triples, args)
        return KGEModel._test_step_ranking(model, test_triples, all_true_triples, args)