"""
Knowledge Graph Embedding (KGE) models.

Includes:
[Euclidean Space]:
1. TransE
2. DistMult
3. MuRE

[Complex Space]:
4. ComplEx
5. RotatE
6. pRotatE

[Quaternion Space]:
7. QuatE
8. TransERR

[Hyperbolic Space]:
9. MuRP
10. AttH

"""

import logging

import numpy as np
import random # Thêm module random để sinh negative samples

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataloader import TestDataset
from .loss import (
    compute_kge_loss,
    UniGammaController,
    is_kgau_family_loss,
    is_learnable_kgau_gammas,
)
from .metrics import (
    triple_classification_metrics,
    ranks_from_score_matrix,
    rotate_ranking_metrics_from_ranks
)
from .activation import get_score_activation, IdentityActivation
from .strategy import get_strategy, resolve_strategy_name
from .space import EuclideanSpace, ComplexSpace, QuaternionSpace, HyperbolicSpace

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

    KGAU-family (loss or strategy) aligns L2-normalized query/target
    embeddings, so ranking uses cosine similarity. NegSamp / AllNeg keep
    RotatE distance.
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
    Common interface for a KGE score function.

    `score(head, relation, tail, mode)` is the training/eval-facing entry
    point. It is decomposed into `query_encoder` (the head/relation or
    relation/tail side, depending on `mode`) and `target_encoder` (the
    remaining entity) so that strategies which need the query and target
    embeddings separately (e.g. KGAU-style alignment losses) can reuse
    them instead of recomputing.
    '''
    def __init__(self, norm_p=None, **kwargs):
        # Đóng gói norm_p thành kwargs để dễ dàng truyền vào self.space.distance(**self.space_kwargs)
        self.space_kwargs = {'p': norm_p} if norm_p is not None else {}

    @staticmethod
    def _split_complex(x):
        '''Split a [..., 2*d] embedding into its (real, imaginary) halves.'''
        return torch.chunk(x, 2, dim=-1)

    def score(self, head, relation, tail, mode):
        raise NotImplementedError

    def query_encoder(self, head, relation, tail, mode):
        raise NotImplementedError

    def target_encoder(self, head, relation, tail, mode):
        raise NotImplementedError


# =============================================================================
# TransE
# =============================================================================

class TransE(KGEBase):
    '''
    TransE: Translating Embeddings for Modeling Multi-relational Data.
    '''
    
    def __init__(self, margin_gamma, embedding_range=None, score_mode='distance', space=EuclideanSpace, norm_p=None, **kwargs):
        super().__init__(norm_p=norm_p)
        self.margin_gamma = margin_gamma
        self.score_mode = score_mode
        self.space = space

    def query_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return tail - relation
        return head + relation

    def target_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return head
        return tail

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            query_n = self.space.normalize(query, **self.space_kwargs)
            target_n = self.space.normalize(target, **self.space_kwargs)
            return -self.space.distance(query_n, target_n, **self.space_kwargs)
        return self.margin_gamma.item() - self.space.distance(query, target, **self.space_kwargs)

    def score_query_entities(self, query, entity_embedding):
        p = self.space_kwargs.get('p', 2)
        if self.score_mode == 'cosine':
            query_n = self.space.normalize(query, **self.space_kwargs)
            entity_n = self.space.normalize(entity_embedding, **self.space_kwargs)
            return -torch.cdist(query_n, entity_n, p=p)
        return self.margin_gamma.item() - torch.cdist(query, entity_embedding, p=p)


# =============================================================================
# DistMult
# =============================================================================

class DistMult(KGEBase):
    '''
    DistMult: Semantic matching model via bilinear dot product.
    '''

    def __init__(self, score_mode='distance', space=EuclideanSpace, norm_p=None, **kwargs):
        super().__init__(norm_p=norm_p)
        self.score_mode = score_mode
        self.space = space

    def query_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return tail * relation
        return head * relation

    def target_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return head
        return tail

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            query_n = self.space.normalize(query, **self.space_kwargs)
            target_n = self.space.normalize(target, **self.space_kwargs)
            return -self.space.distance(query_n, target_n, **self.space_kwargs)
        return self.space.inner_product(query, target)


# =============================================================================
# MuRE (from MuRP: Multi-Relational Projection for Knowledge Graph Completion)
# =============================================================================

class MuRE(KGEBase):
    '''
    MuRE: Multi-Relational Euclidean model.
    '''

    def __init__(self, score_mode='distance', space=EuclideanSpace, norm_p=None, **kwargs):
        super().__init__(norm_p=norm_p)
        self.score_mode = score_mode
        self.space = space

    def query_encoder(self, head, relation, tail, mode):
        # relation trong MuRE gồm 2 phần: Ru (diagonal weight) và rv (translation)
        Ru, rv = torch.chunk(relation, 2, dim=-1)
        if mode == 'head-batch':
            return (tail + rv) / Ru.clamp_min(1e-5) # Đảo ngược xấp xỉ
        return head * Ru - rv

    def target_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return head
        return tail

    def score(self, head, relation, tail, head_bias, tail_bias, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)
        
        if self.score_mode == 'cosine':
            query_n = self.space.normalize(query, **self.space_kwargs)
            target_n = self.space.normalize(target, **self.space_kwargs)
            return -self.space.distance(query_n, target_n, **self.space_kwargs) + head_bias + tail_bias
            
        sqdist = self.space.distance(query, target, **self.space_kwargs)
        return -sqdist + head_bias + tail_bias


# =============================================================================
# ComplEx
# =============================================================================

class ComplEx(KGEBase):
    '''
    ComplEx: Complex Embeddings for Simple Link Prediction.

    Entities and relations are complex-valued (stored as concatenated
    [real, imaginary] halves). The score is the Hermitian dot product
    Re(<h * r, conj(t)>).
    '''

    def __init__(self, score_mode='distance', space=ComplexSpace, norm_p=None, **kwargs):
        super().__init__(norm_p=norm_p)
        self.score_mode = score_mode
        self.space = space

    def query_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return self.space.conj_multiply(relation, tail)
        return self.space.multiply(head, relation)

    def target_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return head
        return tail

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)
        
        if self.score_mode == 'cosine':
            query_n = self.space.normalize(query, **self.space_kwargs)
            target_n = self.space.normalize(target, **self.space_kwargs)
            return -self.space.distance(query_n, target_n, **self.space_kwargs)
        return self.space.inner_product(query, target)

    def score_query_entities(self, query, entity_embedding):
        '''
        Score queries against all entity embeddings without expanding to
        [B, E, D]. query: [B, D], entity_embedding: [E, D] -> scores [B, E].
        '''
        re_q, im_q = self._split_complex(query)
        re_e, im_e = self._split_complex(entity_embedding)
        return re_q @ re_e.transpose(0, 1) + im_q @ im_e.transpose(0, 1)


# =============================================================================
# RotatE
# =============================================================================
#
# The Triton kernels below implement the forward/backward of RotatE's
# all-entity distance score (used by `score_query_entities`). They are kept
# as module-level functions (required by `@triton.jit`) and are only ever
# invoked through `_RotatEScoreQueryEntities`, which is in turn a private
# implementation detail of `RotatE.score_query_entities`.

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
                # d(re_diff)/d(re_e)=-1 => accumulate -g_re over batch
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
    All-entity RotatE scores with ComplEx-like saved-tensor footprint: save
    query/entity embeddings only, recompute distance in backward.

    On CUDA + Triton: fused kernels (no [B, C, D] intermediates).
    Otherwise: chunked PyTorch stack+norm path.

    Private implementation detail of `RotatE.score_query_entities`.
    '''
    _BYTES_BUDGET = 512 * 1024 * 1024
    _TRITON_BLOCK_E = 64
    _TRITON_BLOCK_D = 64
    # Sticky disable after a launch failure (e.g. bad CUDA device context).
    _triton_disabled = False

    @staticmethod
    def _chunk_size(batch_size, half_dim, nentity):
        # Peak temps ~= re_diff + im_diff + stacked + norm ~ 5x [B, C, d] float32.
        per_entity = max(batch_size * half_dim * 4 * 5, 1)
        return max(64, min(nentity, _RotatEScoreQueryEntities._BYTES_BUDGET // per_entity))

    @staticmethod
    def _distance(re_diff, im_diff):
        # stack+norm is faster than sqrt(re^2+im^2) on GPU and finite at 0.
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
                # Recompute with chunked path (same inputs / grad_scores).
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
    RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space.

    Entities are complex (double_entity_embedding); relations are real
    phases (not doubled).

    score_mode:
      - 'distance' (NegSamp / AllNeg): margin_gamma - ||h o r - t||_1
      - 'cosine' (KGAU-family): cosine(query, target) after L2-normalize,
        matching KGAU alignment on normalized query/target embeddings.
    '''
    SCORE_MODES = ('distance', 'cosine')

    def __init__(self, embedding_range, margin_gamma, score_mode='distance', space=ComplexSpace, norm_p=None, **kwargs):
        super().__init__(norm_p=norm_p)
        if score_mode not in self.SCORE_MODES:
            raise ValueError('RotatE score_mode must be one of {}, got {}'.format(self.SCORE_MODES, score_mode))
        self.embedding_range = embedding_range
        self.margin_gamma = margin_gamma
        self.score_mode = score_mode
        self.space = space
        self.pi = 3.14159265358979323846

    def _relation_rotation(self, relation):
        # Map relation embeddings to phases in [-pi, pi], then to unit complex.
        phase_relation = relation / (self.embedding_range.item() / self.pi)
        return torch.cos(phase_relation), torch.sin(phase_relation)

    def query_encoder(self, head, relation, tail, mode):
        re_relation, im_relation = self._relation_rotation(relation)
        if mode == 'head-batch':
            # Inverse rotation: r^{-1} o t  (since |r|=1, r^{-1}=conj(r))
            re_tail, im_tail = self._split_complex(tail)
            re_query = re_relation * re_tail + im_relation * im_tail
            im_query = re_relation * im_tail - im_relation * re_tail
        else:
            # Forward rotation: h o r
            re_head, im_head = self._split_complex(head)
            re_query = re_head * re_relation - im_head * im_relation
            im_query = re_head * im_relation + im_head * re_relation
        return torch.cat([re_query, im_query], dim=-1)

    def target_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return head
        return tail

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            query_n = self.space.normalize(query, **self.space_kwargs)
            target_n = self.space.normalize(target, **self.space_kwargs)
            return -self.space.distance(query_n, target_n, **self.space_kwargs)
        return self.margin_gamma.item() - self.space.distance(query, target, **self.space_kwargs)

    def score_query_entities(self, query, entity_embedding):
        '''
        Score queries against all entity embeddings without expanding to
        [B, E, D] via forward()/index_select. Same contract as
        ComplEx.score_query_entities: query [B, D], entity_embedding [E, D]
        -> scores [B, E].

        cosine: L2-normalize then matmul (KGAU).
        distance: custom autograd / Triton path (NegSamp / AllNeg-style
        full-entity).
        '''
        if self.score_mode == 'cosine':
            query_n = F.normalize(query, p=2, dim=-1)
            entity_n = F.normalize(entity_embedding, p=2, dim=-1)
            return query_n @ entity_n.transpose(0, 1)

        re_q, im_q = self._split_complex(query)
        re_e, im_e = self._split_complex(entity_embedding)
        gamma = self.margin_gamma.detach().to(dtype=query.dtype, device=query.device)
        return _RotatEScoreQueryEntities.apply(re_q, im_q, re_e, im_e, gamma)


# =============================================================================
# pRotatE
# =============================================================================

class pRotatE(KGEBase):
    '''
    pRotatE: Knowledge Graph Embedding by Relational Rotation (Phase only).
    '''

    def __init__(self, embedding_range, margin_gamma, modulus, score_mode='distance', space=EuclideanSpace, norm_p=None, **kwargs):
        super().__init__(norm_p=norm_p)
        self.margin_gamma = margin_gamma
        self.embedding_range = embedding_range
        self.modulus = modulus
        self.score_mode = score_mode
        self.space = space
        self.pi = 3.14159265358979323846

    def _get_phase(self, x):
        # Đưa các giá trị embedding về phân phối đều trong khoảng [-pi, pi]
        return x / (self.embedding_range.item() / self.pi)

    def query_encoder(self, head, relation, tail, mode):
        phase_relation = self._get_phase(relation)
        if mode == 'head-batch':
            phase_tail = self._get_phase(tail)
            return phase_tail - phase_relation
        else:
            phase_head = self._get_phase(head)
            return phase_head + phase_relation

    def target_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return self._get_phase(head)
        return self._get_phase(tail)

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            # Hỗ trợ KGAU strategy: Ánh xạ pha thành vector 2D trên vòng tròn đơn vị để dùng cosine similarity
            q_c = torch.cat([torch.cos(query), torch.sin(query)], dim=-1)
            t_c = torch.cat([torch.cos(target), torch.sin(target)], dim=-1)
            return (q_c * t_c).sum(dim=-1)
        
        # Hàm score gốc của pRotatE
        score = torch.sin(query - target)
        score = torch.abs(score)
        return self.margin_gamma.item() - score.sum(dim=-1) * self.modulus


# =============================================================================
# QuatE
# =============================================================================

class QuatE(KGEBase):
    '''
    QuatE: Quaternion Knowledge Graph Embeddings.
    '''

    def __init__(self, score_mode='distance', space=QuaternionSpace, norm_p=None, **kwargs):
        super().__init__(norm_p=norm_p)
        self.score_mode = score_mode
        self.space = space

    def query_encoder(self, head, relation, tail, mode):
        # Chuẩn hóa relation quaternion
        rel_norm = self.space.normalize(relation, **self.space_kwargs)
        if mode == 'head-batch':
            # Nghịch đảo Quaternion cho relation (đảo dấu phần ảo x, y, z)
            s, x, y, z = torch.chunk(rel_norm, 4, dim=-1)
            rel_inv = torch.cat([s, -x, -y, -z], dim=-1)
            return self.space.hamilton_product(tail, rel_inv)
        return self.space.hamilton_product(head, rel_norm)

    def target_encoder(self, head, relation, tail, mode):
        if mode == 'head-batch':
            return head
        return tail

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            query_n = self.space.normalize(query, **self.space_kwargs)
            target_n = self.space.normalize(target, **self.space_kwargs)
            return -self.space.distance(query_n, target_n, **self.space_kwargs)        
        return self.space.inner_product(query, target)


# =============================================================================
# TransERR
# =============================================================================

class TransERR(KGEBase):
    '''
    TransERR: Translation-based Knowledge Graph Embedding via Efficient Relation Rotation
    '''

    def __init__(self, margin_gamma, embedding_range=None, score_mode='distance', space=QuaternionSpace, norm_p=None, **kwargs):
        super().__init__(norm_p=norm_p)
        self.margin_gamma = margin_gamma
        self.score_mode = score_mode
        self.space = space

    def query_encoder(self, head, relation, tail, mode):
        # Tách relation thành 3 phần wh, r, wt
        wh, r, wt = torch.chunk(relation, 3, dim=-1)
        if mode == 'head-batch':
            # Với target là head, query đại diện cho phần còn lại: calc(tail, wt) - r
            wt_norm = self.space.normalize(wt, **self.space_kwargs)
            return self.space.hamilton_product(tail, wt_norm) - r
        else:
            # Vời target là tail, query đại diện cho: calc(head, wh) + r
            wh_norm = self.space.normalize(wh, **self.space_kwargs)
            return self.space.hamilton_product(head, wh_norm) + r

    def target_encoder(self, head, relation, tail, mode):
        wh, r, wt = torch.chunk(relation, 3, dim=-1)
        if mode == 'head-batch':
            # target là calc(head, wh)
            wh_norm = self.space.normalize(wh, **self.space_kwargs)
            return self.space.hamilton_product(head, wh_norm)
        else:
            # target là calc(tail, wt)
            wt_norm = self.space.normalize(wt, **self.space_kwargs)
            return self.space.hamilton_product(tail, wt_norm)

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)

        if self.score_mode == 'cosine':
            query_n = self.space.normalize(query, **self.space_kwargs)
            target_n = self.space.normalize(target, **self.space_kwargs)
            return -self.space.distance(query_n, target_n, **self.space_kwargs)
        return self.margin_gamma.item() - self.space.distance(query, target, **self.space_kwargs)


# =============================================================================
# MuRP
# =============================================================================

class MuRP(KGEBase):
    '''
    MuRP: Multi-Relational Poincaré model.
    '''

    def __init__(self, score_mode='distance', space=HyperbolicSpace, norm_p=None, **kwargs):
        super().__init__(norm_p=norm_p)
        self.score_mode = score_mode
        self.space = space

    def query_encoder(self, head, relation, tail, mode):
        Ru, rvh = torch.chunk(relation, 2, dim=-1)
        rvh_n = self.space.normalize(rvh, **self.space_kwargs)

        if mode == 'head-batch':
            tail_n = self.space.normalize(tail, **self.space_kwargs)
            v_inv = self.space.mobius_add(tail_n, -rvh_n)
            v_inv = self.space.normalize(v_inv, **self.space_kwargs)
            v_e = self.space.logmap0(v_inv)
            Ru_safe = torch.where(
                Ru.abs() < 1e-3,
                torch.where(Ru >= 0, torch.full_like(Ru, 1e-3), torch.full_like(Ru, -1e-3)),
                Ru,
            )
            v_W = v_e / Ru_safe
            v_m = self.space.expmap0(v_W)
            return self.space.normalize(v_m, **self.space_kwargs)
        else:
            head_n = self.space.normalize(head, **self.space_kwargs)
            u_e = self.space.logmap0(head_n)
            u_W = u_e * Ru
            u_m = self.space.expmap0(u_W)
            u_m = self.space.normalize(u_m, **self.space_kwargs)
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
        
        sqdist = self.space.distance(query, target, **self.space_kwargs)
        return -sqdist + head_bias + tail_bias


# =============================================================================
# AttH
# =============================================================================

class AttH(KGEBase):
    '''
    AttH: Hyperbolic Attention Model (Reflection + Rotation).
    '''

    def __init__(self, score_mode='distance', space=HyperbolicSpace, norm_p=None, **kwargs):
        super().__init__(norm_p=norm_p)
        self.score_mode = score_mode
        self.space = space
        # Độ cong c có thể thiết lập là nn.Parameter trong KGEModel và truyền vào
        self.c = 1.0 

    def _givens_rotation(self, rot, entity):
        # Xấp xỉ phép quay Givens: tách tensor thành các khối 2D và nhân ma trận quay
        return rot * entity 

    def _givens_reflection(self, ref, entity):
        # Xấp xỉ phép phản xạ Givens
        return ref * entity

    def query_encoder(self, head, relation, tail, mode):
        # Trích xuất 4 thành phần quan hệ
        rot, ref, rel, context_vec = torch.chunk(relation, 4, dim=-1)
        
        rot_q = self._givens_rotation(rot, head)
        ref_q = self._givens_reflection(ref, head)
        
        cands = torch.stack([ref_q, rot_q], dim=1)
        
        # Self-attention mechanism
        scale = 1.0 / np.sqrt(head.size(-1))
        att_weights = torch.sum(context_vec.unsqueeze(1) * cands * scale, dim=-1, keepdim=True)
        att_weights = torch.softmax(att_weights, dim=1)
        att_q = torch.sum(att_weights * cands, dim=1)
        
        # Áp dụng phép biến đổi hyperbolic
        lhs = self.space.expmap0(att_q, self.c)
        rel_h = self.space.expmap0(rel, self.c)
        
        # Hyperbolic translation
        return self.space.mobius_add(lhs, rel_h, self.c)

    def target_encoder(self, head, relation, tail, mode):
        return self.space.expmap0(tail, self.c)

    def score(self, head, relation, tail, mode):
        query = self.query_encoder(head, relation, tail, mode)
        target = self.target_encoder(head, relation, tail, mode)
        
        return -self.space.distance(query, target, self.c, **self.space_kwargs)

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
    'AttH': AttH
}


# =============================================================================
# KGEModel: embedding tables + train/eval loop around a KGE score function
# =============================================================================

class KGEModel(nn.Module):
    '''
    Holds the entity/relation embedding tables and delegates scoring to a
    `KGEBase` score function (`self.kge_scorer`) selected via `model_name`.
    '''

    def __init__(self, model_name, nentity, nrelation, dim, margin_gamma,
                 double_entity_embedding=False, double_relation_embedding=False,
                 score_mode='distance', norm_p=None, use_rel_ratio=False,
                 score_activation=None, act_train_only=True):
        super(KGEModel, self).__init__()
        self.model_name = model_name
        self.nentity = nentity
        self.nrelation = nrelation
        self.dim = dim
        self.epsilon = 2.0
        self.norm_p = norm_p
        self.use_rel_ratio = use_rel_ratio
        self.score_activation = score_activation if score_activation is not None else IdentityActivation()
        self.act_train_only = act_train_only
        
        if self.use_rel_ratio:
            # Khởi tạo bằng 0 => sau Softmax * nrelation, giá trị c_r ban đầu = 1.0 cho mọi quan hệ
            self.raw_rel_ratio = nn.Parameter(torch.zeros(nrelation))

        # BẢO VỆ MÔ HÌNH PHI EUCLID: Ép buộc MuRP và AttH phải dùng distance,
        # bỏ qua yêu cầu 'cosine' mặc định từ KGAU Strategy.
        if model_name in ['MuRP', 'AttH']:
            self.score_mode = 'distance'
            score_mode = 'distance'
        else:
            self.score_mode = score_mode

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

        # Điều chỉnh relation_dim cho các mô hình đặc thù
        if model_name == 'TransERR':
            self.relation_dim = self.entity_dim * 3
        elif model_name == 'AttH':
            self.relation_dim = self.entity_dim * 4  # rot, ref, trans, context_vec

        init_entity = torch.zeros(nentity, self.entity_dim)
        nn.init.uniform_(
            tensor=init_entity,
            a=-self.embedding_range.item(),
            b=self.embedding_range.item()
        )
        if model_name == 'MuRP':
            try:
                import geoopt
                self.entity_embedding = geoopt.ManifoldParameter(
                    init_entity, manifold=geoopt.PoincareBall(c=1.0)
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

        # Khởi tạo tham số Bias đặc thù cho MuRE và MuRP
        if model_name in ['MuRE', 'MuRP']:
            self.head_bias = nn.Parameter(torch.zeros(nentity))
            self.tail_bias = nn.Parameter(torch.zeros(nentity))

        # pRotatE sử dụng thêm learnable parameter modulus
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

        # Đóng gói khởi tạo Scorer với norm_p linh hoạt
        kwargs = {
            'score_mode': score_mode,
            'norm_p': norm_p,
        }
        if model_name in ['RotatE', 'TransE', 'TransERR', 'pRotatE']:
            kwargs['embedding_range'] = self.embedding_range
            kwargs['margin_gamma'] = self.margin_gamma
            if model_name == 'pRotatE':
                kwargs['modulus'] = self.modulus

        self.kge_scorer = KGE_SCORERS[model_name](**kwargs)
        self.generator = None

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

    def get_all_rel_ratios(self, min_ratio=0.3, tau=1.0):
        '''
        Compute bounded relation weights c_r with sum(c_r) == nrelation
        and c_r >= min_ratio to prevent relation collapse and float32 underflow.
        '''
        probs = F.softmax(self.raw_rel_ratio / tau, dim=0)
        return min_ratio + self.nrelation * (1.0 - min_ratio) * probs

    def get_rel_ratio(self, relation_idx, min_ratio=0.3, tau=1.0):
        '''
        Get the learnable relation ratio c_r for a given relation index.
        '''
        c_r_all = self.get_all_rel_ratios(min_ratio=min_ratio, tau=tau)
        return c_r_all[relation_idx]

    def _scale_score_by_rel_ratio(self, score, relation_idx):
        c_r = self.get_rel_ratio(relation_idx).unsqueeze(-1)  # [B, 1]
        if self.score_mode == 'cosine':
            return score * c_r
        if hasattr(self.kge_scorer, 'margin_gamma') and self.model_name in ['TransE', 'RotatE', 'TransERR']:
            # score = margin - dist  =>  margin - c_r * dist (không nhân c_r vào margin)
            margin = self.kge_scorer.margin_gamma.item()
            return margin - c_r * (margin - score)
        return score * c_r

    def has_active_score_activation(self):
            if getattr(self.score_activation, 'is_identity', True):
                return False
            if self.act_train_only and not self.training:
                return False
            return True

    def _apply_rel_ratio_and_activation(self, score, relation_idx, head_bias=None, tail_bias=None):
        use_c_r = self.use_rel_ratio
        use_act = self.has_active_score_activation()
        if not use_c_r and not use_act:
            return score

        c_r = self.get_rel_ratio(relation_idx).unsqueeze(-1) if use_c_r else None  # [B, 1]
        bias = (head_bias + tail_bias) if (head_bias is not None and tail_bias is not None) else 0.0

        # 1. Trích xuất khoảng cách không âm d >= 0 theo từng score_mode / model
        if self.score_mode == 'cosine':
            if self.model_name == 'pRotatE':
                # pRotatE cosine mode trả về cos(theta) trong [-1, 1] => d = 1 - cos(theta)
                dist = (1.0 - score).clamp_min(0.0)
            else:
                # Các model khác trả về -distance(query_n, target_n) (+ bias với MuRE)
                dist = (-(score - bias)).clamp_min(0.0)
        elif self.model_name in ['TransE', 'RotatE', 'TransERR']:
            margin = self.kge_scorer.margin_gamma.item()
            dist = (margin - score).clamp_min(0.0)
        elif self.model_name in ['MuRE', 'MuRP', 'AttH']:
            dist = (-(score - bias)).clamp_min(0.0)
        else:
            raise ValueError(
                f'score_activation / use_rel_ratio yêu cầu score dạng khoảng cách '
                f'(score_mode="cosine" hoặc model distance-based), không hỗ trợ {self.model_name} ở chế độ inner-product.'
            )

        # 2. Áp dụng c_r và activation h(x)
        if use_c_r:
            dist = c_r * dist
        if use_act:
            dist = self.score_activation(dist)

        # 3. Khôi phục lại quy ước dấu của score
        if self.score_mode == 'cosine':
            return (1.0 - dist) if self.model_name == 'pRotatE' else (-dist + bias)
        if self.model_name in ['TransE', 'RotatE', 'TransERR']:
            return self.kge_scorer.margin_gamma.item() - dist
        return -dist + bias

    def forward(self, sample, mode='single'):
        '''
        Forward function that calculates the score of a batch of triples.
        In the 'single' mode, sample is a batch of triples.
        In the 'head-batch' or 'tail-batch' mode, sample consists of two
        parts. The first part is usually the positive sample. And the
        second part is the entities in the negative samples. Because
        negative samples and positive samples usually share two elements
        in their triple ((head, relation) or (relation, tail)).
        '''
        head, relation, tail, score_mode, head_bias, tail_bias = self._lookup_triple(sample, mode)
        
        if head_bias is not None:
            score = self.kge_scorer.score(head, relation, tail, head_bias, tail_bias, score_mode)
        else:
            score = self.kge_scorer.score(head, relation, tail, score_mode)

        rel_idx = sample[:, 1] if mode == 'single' else sample[0][:, 1]
        return self._apply_rel_ratio_and_activation(
            score, rel_idx, head_bias=head_bias, tail_bias=tail_bias
        )

    def score_all_entities(self, positive_sample, mode='tail-batch'):
        '''
        Score each positive query against all entities.

        Avoids materializing [B, nentity, dim] candidate embeddings (OOM on
        AllNeg / 1vsAll / KvsAll). Uses a query-[B,D] x entity-[E,D] path
        when the scorer supports it; otherwise falls back to chunked
        forward().
        '''
        scorer = self.kge_scorer
        
        # Khi bật rel_ratio hoặc score_activation, đi qua chunked forward() để đảm bảo tính nhất quán
        if self.use_rel_ratio or self.has_active_score_activation() or not hasattr(scorer, 'score_query_entities'):
            return self._score_all_entities_chunked(positive_sample, mode)

        head = self.entity_embedding[positive_sample[:, 0]].unsqueeze(1)
        relation = self.relation_embedding[positive_sample[:, 1]].unsqueeze(1)
        tail = self.entity_embedding[positive_sample[:, 2]].unsqueeze(1)

        if mode == 'head-batch':
            query = self.kge_scorer.query_encoder(head, relation, tail, mode)
        else:
            query = self.kge_scorer.query_encoder(head, relation, tail, 'tail-batch')

        query = query.squeeze(1)  # [B, D]
        return scorer.score_query_entities(query, self.entity_embedding)

    def _score_all_entities_chunked(self, positive_sample, mode, chunk_size=None):
        '''Fallback: score entity id chunks through forward().'''
        nentity = self.nentity
        batch_size = positive_sample.size(0)
        device = positive_sample.device
        if chunk_size is None:
            entity_dim = self.entity_embedding.size(1)
            # Keep ~512MiB peak for [B, C, D] float32 (+ mul intermediates).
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
        '''
        A single train step. Apply back-propagation and return the loss.
        '''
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

        if is_learnable_kgau_gammas(args):
            UniGammaController(args).clamp_log_gammas(model)

        return log

    @staticmethod
    def _test_step_countries(model, test_triples, args):
        '''Countries S* datasets are evaluated on AUC-PR.'''
        sample = list()
        y_true = list()
        for head, relation, tail in test_triples:
            for candidate_region in args.regions:
                y_true.append(1 if candidate_region == tail else 0)
                sample.append((head, relation, candidate_region))

        sample = torch.LongTensor(sample)
        if args.cuda:
            sample = sample.cuda()

        with torch.no_grad():
            y_score = model(sample).squeeze(1).cpu().numpy()

        y_true = np.array(y_true)
        cls_metrics = classification_metrics(
            y_true,
            (y_score > 0).astype(int),
            y_prob=y_score,
        )
        return {'auc_pr': cls_metrics['pr_auc']}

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
                # Dùng tqdm bọc dataloader đánh giá thay cho logging.info
                eval_bar = tqdm(
                    test_dataset, 
                    desc='  Evaluating Ranking', 
                    unit='batch', 
                    leave=False, 
                    dynamic_ncols=True,
                    disable=True # Thêm disable=True để tắt thanh tiến trình evaluation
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
            relations.append(relation) # Negative sample giữ nguyên relation
            
        sample_tensor = torch.LongTensor(samples)
        if args.cuda:
            sample_tensor = sample_tensor.cuda()
            
        with torch.no_grad():
            scores = model(sample_tensor, mode='single').squeeze(-1).cpu().numpy()
            
        # Lấy chế độ threshold từ args, mặc định là 'relation' vì nó cho kết quả tốt hơn
        t_mode = getattr(args, 'threshold_mode', 'relation')
        return triple_classification_metrics(y_true, scores, relations, threshold_mode=t_mode)

    @staticmethod
    def test_step(model, test_triples, all_true_triples, args):
        '''
        Evaluate the model on test or valid datasets.
        '''
        model.eval()

        if args.countries:
            return KGEModel._test_step_countries(model, test_triples, args)
        elif getattr(args, 'triple_classification', False):
            return KGEModel._test_step_triple_classification(model, test_triples, all_true_triples, args)
        return KGEModel._test_step_ranking(model, test_triples, all_true_triples, args)