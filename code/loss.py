"""
Loss functions for training KGE models.

Includes:
1. Squared Error Loss
2. Pointwise Hinge Loss
3. Binary Cross-Entropy Loss
4. Margin Ranking Loss
5. Bayesian Personalized Ranking Loss
6. Cross-Entropy Loss
7. Self-Adversarial Negative Sampling Loss
8. KGAU family losses (KGAU, KGmAU, KGmAmU, KGAU-QS)
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from .space import MatrixSpace, build_space


# Cache module-level vì get_loss(args) khởi tạo KGAUQSLoss mới ở mỗi step
# và save_model() dùng json.dump(vars(args)) nên không lưu tensor vào args.
_QS_ENTITY_LOG1M_P_SINGLE = None  # float64 [nentity]
_QS_ENTITY_NENTITY = None
_QS_ENTITY_KEY = None  # định danh dataset (tuỳ chọn) để tránh dùng nhầm thống kê của dataset khác


def regularization(model, coeff, p):
    '''
    Lp embedding regularization: coeff * (||E||_p^p + ||R||_p^p).
    '''
    if coeff == 0.0:
        return None, {}

    relation = model.relation_embedding
    if getattr(model, 'model_name', '') in ('MuRE', 'MuRP'):
        # relation = [R_diag | r]: phần tử đơn vị của R_diag là 1, không phải 0 => kéo Ru về 1.
        d = model.entity_dim
        relation = torch.cat([relation[:, :d] - 1.0, relation[:, d:]], dim=1)

    regularization_term = coeff * (
        model.entity_embedding.norm(p=p) ** p +
        relation.norm(p=p) ** p
    )
    return regularization_term, {'regularization': regularization_term.item()}


def weighted_mean(loss, subsampling_weight, uni_weight):
    if uni_weight or subsampling_weight is None:
        return loss.mean()
    weight = subsampling_weight.view(-1)
    return (weight * loss.reshape(-1)).sum() / weight.sum().clamp_min(1e-12)


class KGELoss:
    def __init__(self, args):
        self.args = args

    def __call__(self, positive_score, negative_score, subsampling_weight, model):
        raise NotImplementedError

    def _weighted_mean(self, loss, subsampling_weight):
        return weighted_mean(loss, subsampling_weight, getattr(self.args, 'uni_weight', False))

    def _finalize(self, loss, model, extra_log=None):
        '''Add regularization to `loss` and build the log dict (regularization, extras, loss).'''
        regularization_term, regularization_log = regularization(
            model, self.args.regularization_coeff, p=self.args.regularization_p
        )
        if regularization_term is not None:
            loss = loss + regularization_term
        return loss, {**regularization_log, **(extra_log or {}), 'loss': loss.item()}


class SquaredErrorLoss(KGELoss):
    '''
    Mean squared error on logits with targets y=1 (positive) and y=0 (negative)
    L = 1/2 * (f(x)-y)^2 + regularization
    '''

    def __call__(self, positive_score, negative_score, subsampling_weight, model):
        positive_loss = (positive_score.squeeze(dim=1) - 1).pow(2)
        negative_loss = negative_score.pow(2).mean(dim=1)
        loss = self._weighted_mean((positive_loss + negative_loss) / 2, subsampling_weight)
        return self._finalize(loss, model)


class PointwiseHingeLoss(KGELoss):
    '''
    Pointwise Hinge loss - a pointwise max-margin loss with labels l=1 (positive) and l=-1 (negative)
    L = max(0, margin - l * score) + regularization
    '''

    def __call__(self, positive_score, negative_score, subsampling_weight, model):
        margin = self.args.margin_gamma
        positive_loss = F.relu(margin - positive_score.squeeze(dim=1))
        negative_loss = F.relu(margin + negative_score).mean(dim=1)
        loss = self._weighted_mean((positive_loss + negative_loss) / 2, subsampling_weight)
        return self._finalize(loss, model)


class BinaryCrossEntropyLoss(KGELoss):
    '''
    Binary cross-entropy loss.

    Single-label / NegSamp (positive_score, negative_score):
        L = 1/2 * (BCE(pos, 1) + mean_j BCE(neg_j, 0))

    Labeled (scores [B, C], labels [B, C] in {0,1}):
        L = 1/2 * (mean_{c:y=1} BCE + mean_{c:y=0} BCE)
        - 1vsAll: labels are one-hot over entities
        - KvsAll: labels are multi-hot over known training completions

    Pos/neg are averaged separately so 1vsAll/KvsAll match NegSamp BCE.
    A plain mean over all entities is dominated by negatives (|E| >> k) and
    collapses to predicting near-zero probability for every candidate.
    '''

    def _from_pos_neg(self, positive_score, negative_score, subsampling_weight):
        positive_score = positive_score.squeeze(dim=1)
        positive_loss = F.binary_cross_entropy_with_logits(
            positive_score, torch.ones_like(positive_score), reduction='none',
        )
        negative_loss = F.binary_cross_entropy_with_logits(
            negative_score, torch.zeros_like(negative_score), reduction='none',
        ).mean(dim=1)
        return self._weighted_mean((positive_loss + negative_loss) / 2, subsampling_weight)

    def _from_labels(self, scores, labels, subsampling_weight):
        bce = F.binary_cross_entropy_with_logits(scores, labels.float(), reduction='none')
        pos_mask = (labels > 0.5).to(bce.dtype)
        neg_mask = 1.0 - pos_mask
        positive_loss = (bce * pos_mask).sum(dim=1) / pos_mask.sum(dim=1).clamp_min(1.0)
        negative_loss = (bce * neg_mask).sum(dim=1) / neg_mask.sum(dim=1).clamp_min(1.0)
        return self._weighted_mean((positive_loss + negative_loss) / 2, subsampling_weight)

    def __call__(self, positive_score, negative_score, subsampling_weight, model,
                 scores=None, labels=None, **_kwargs):
        if scores is not None and labels is not None:
            loss = self._from_labels(scores, labels, subsampling_weight)
        else:
            loss = self._from_pos_neg(positive_score, negative_score, subsampling_weight)
        return self._finalize(loss, model)


class MarginRankingLoss(KGELoss):
    '''
    Margin ranking loss - a pairwise margin-based ranking loss
    L = max(0, margin - positive_score + negative_score) + regularization
    '''

    def __call__(self, positive_score, negative_score, subsampling_weight, model):
        per_sample_loss = F.relu(
            self.args.margin_gamma - positive_score + negative_score
        ).mean(dim=1)
        loss = self._weighted_mean(per_sample_loss, subsampling_weight)
        return self._finalize(loss, model)


class BayesianPersonalizedRankingLoss(KGELoss):
    '''
    Bayesian personalized ranking loss - a pairwise logistic loss
    L = -log(sigmoid(f(x+) - f(x-))) + regularization
    '''

    def __call__(self, positive_score, negative_score, subsampling_weight, model):
        per_sample_loss = -F.logsigmoid(positive_score - negative_score).mean(dim=1)
        loss = self._weighted_mean(per_sample_loss, subsampling_weight)
        return self._finalize(loss, model)


class CrossEntropyLoss(KGELoss):
    '''
    Cross-entropy / softmax loss.

    Single-label / NegSamp (positive_score, negative_score):
        L = -log softmax([pos, neg...])[0]

    Labeled:
        - labels long [B]: class indices (1vsAll single-label)
              L = -log softmax(scores)[y]
        - labels float [B, C] multi-hot (KvsAll):
              L = - sum_c y_c log softmax(scores)_c / sum_c y_c
    '''

    def _from_pos_neg(self, positive_score, negative_score, subsampling_weight):
        scores = torch.cat([positive_score, negative_score], dim=1)
        target = torch.zeros(scores.size(0), dtype=torch.long, device=scores.device)
        per_sample = F.cross_entropy(scores, target, reduction='none')
        return self._weighted_mean(per_sample, subsampling_weight)

    def _from_labels(self, scores, labels, subsampling_weight):
        if labels.dim() == 1 and labels.dtype in (torch.int32, torch.int64):
            per_sample = F.cross_entropy(scores, labels.long(), reduction='none')
        else:
            # Multi-label softmax CE (LibKGE-style shared softmax over entities).
            labels = labels.float()
            log_probs = F.log_softmax(scores, dim=1)
            per_sample = -(labels * log_probs).sum(dim=1) / labels.sum(dim=1).clamp_min(1.0)
        return self._weighted_mean(per_sample, subsampling_weight)

    def __call__(self, positive_score, negative_score, subsampling_weight, model,
                 scores=None, labels=None, **_kwargs):
        if scores is not None and labels is not None:
            loss = self._from_labels(scores, labels, subsampling_weight)
        else:
            loss = self._from_pos_neg(positive_score, negative_score, subsampling_weight)
        return self._finalize(loss, model)


class SelfAdversarialNegativeSamplingLoss(KGELoss):
    '''
    Self-adversarial / uniform negative sampling loss (RotatE Eq. 6).

    L = -log(sigmoid(positive_score))
        - sum_j w_j * log(sigmoid(-negative_score_j))
        + regularization

    Negative weights w come from the training strategy (computed once in
    prepare_train_batch): UniformNS/BernoulliNS use 1/n; SelfAdvNS uses
    detached softmax(alpha * score). This loss must not recompute softmax.
    '''

    def _positive_sample_loss(self, positive_score, subsampling_weight):
        positive_log_prob = F.logsigmoid(positive_score).squeeze(dim=1)
        return -self._weighted_mean(positive_log_prob, subsampling_weight)

    def _negative_sample_loss(self, negative_score, subsampling_weight, negative_weights=None):
        if negative_weights is None:
            # Fallback when caller did not pass strategy weights (e.g. unit tests).
            from .strategy import get_strategy
            negative_weights = get_strategy(self.args).weight_negatives(negative_score)
        negative_log_prob = (negative_weights * F.logsigmoid(-negative_score)).sum(dim=1)
        return -self._weighted_mean(negative_log_prob, subsampling_weight)

    def __call__(self, positive_score, negative_score, subsampling_weight, model,
                 negative_weights=None):
        positive_loss = self._positive_sample_loss(positive_score, subsampling_weight)
        negative_loss = self._negative_sample_loss(
            negative_score, subsampling_weight, negative_weights=negative_weights,
        )
        return self._finalize(
            (positive_loss + negative_loss) / 2, model,
            {
                'positive_sample_loss': positive_loss.item(),
                'negative_sample_loss': negative_loss.item(),
            },
        )


# =============================================================================
# KGAU family
# =============================================================================

KGAU_UNIFORM_TERMS = [
    ('query', 'uniform_gamma_q'),
    ('target', 'uniform_gamma_y'),
    ('entity', 'uniform_gamma_e'),
]

KGAU_GAMMA_KEY_BY_TERM = dict(KGAU_UNIFORM_TERMS)

KGAU_FAMILY_LOSSES = ('kgau', 'kgmau', 'kgmamu', 'kgau_qs')


def is_kgau_family_loss(args):
    return getattr(args, 'loss', '') in KGAU_FAMILY_LOSSES


def resolve_uniform_pair_chunk_size(n, explicit=256):
    '''
    Pair-block width C for chunked uniformity (exact i<j reduction).

    explicit > 0: use min(explicit, n) (config/CLI default 256).
    explicit <= 0: no blocking - use full n (may OOM on large batches).
    '''
    if n <= 1:
        return 1
    chunk = int(explicit or 0)
    return n if chunk <= 0 else min(chunk, n)


def _chunked_pairwise_log_mean_exp(x, exponent_fn, pair_chunk_size, space):
    '''
    Exact log( mean_{i<j} exp(exponent_fn(d_kappa(x_i, x_j)^2)) ), computed block-wise
    through MatrixSpace.pairwise_sqdist. Uses logsumexp so it never underflows to log(0).
    '''
    if space is None:
        space = MatrixSpace(block_size=1, curvature=0.0)
    x = space.project_manifold(x)

    n = x.size(0)
    if n < 2:
        return (x * 0).sum()

    chunk = resolve_uniform_pair_chunk_size(n, pair_chunk_size)
    block_lse, count = [], 0

    for i0 in range(0, n, chunk):
        xi = x[i0:i0 + chunk]
        for j0 in range(i0, n, chunk):
            xj = x[j0:j0 + chunk]
            sq = space.pairwise_sqdist(xi, xj)
            if i0 == j0:  # diagonal block: keep only i < j
                upper = torch.ones(sq.shape, device=x.device, dtype=torch.bool).triu(diagonal=1)
                sq = sq.masked_select(upper)
            else:
                sq = sq.reshape(-1)
            if sq.numel() == 0:
                continue
            block_lse.append(torch.logsumexp(exponent_fn(sq), dim=0))
            count += sq.numel()

    return torch.logsumexp(torch.stack(block_lse), dim=0) - math.log(count)


def chunked_pairwise_uniformity(x, uniform_t=4, pair_chunk_size=0, space: MatrixSpace = None):
    '''
    Exact Wang-Isola uniformity: log(mean_{i<j} exp(-t * d_kappa(x_i, x_j)^2))
    computed uniformly via MatrixSpace.
    '''
    return _chunked_pairwise_log_mean_exp(
        x, lambda sq: -uniform_t * sq, pair_chunk_size, space,
    )


def chunked_pairwise_margin_uniformity(x, uniform_margin=2.0, uniform_t=4, pair_chunk_size=0,
                                       space: MatrixSpace = None):
    '''
    Exact soft-margin uniformity:
    log(mean_{i<j} exp(t * ReLU(m - d_kappa(x_i, x_j)^2)))
    computed uniformly via MatrixSpace.
    '''
    return _chunked_pairwise_log_mean_exp(
        x, lambda sq: uniform_t * F.relu(uniform_margin - sq), pair_chunk_size, space,
    )


def get_kgau_uniform_embeddings(head, relation, tail, query_e, target_e, term_key):
    if term_key == 'query':
        return query_e
    if term_key == 'target':
        return target_e
    if term_key == 'head':
        return head
    if term_key == 'tail':
        return tail
    if term_key == 'entity':
        return torch.cat([head, tail], dim=0)
    if term_key == 'relation':
        return relation
    raise ValueError('Unknown KGAU uniform term key: {}'.format(term_key))


# -----------------------------------------------------------------------------
# Schedules
# -----------------------------------------------------------------------------

def _schedule_progress(args, epoch, start_key, span_key):
    '''
    Linear progress in [0, 1] from `start_key` over `span_key` epochs.
    span is None (không đặt) -> dùng args.epochs; span <= 0 -> None (schedule tắt, hệ số = 1.0).
    '''
    if epoch is None:
        epoch = getattr(args, 'current_epoch', 0)
    start_epoch = getattr(args, start_key, 0)
    span = getattr(args, span_key, None)
    if span is None:
        span = getattr(args, 'epochs', 1)
    if span <= 0:
        return None
    return max(0.0, min(1.0, float(epoch - start_epoch) / float(span)))


def get_kgau_gamma_schedule_mult(args, epoch=None):
    if not getattr(args, 'gamma_linear_schedule', False):
        return 1.0
    progress = _schedule_progress(args, epoch, 'gamma_schedule_start_epoch', 'gamma_schedule_epochs')
    if progress is None:
        return 1.0
    end_mult = getattr(args, 'gamma_schedule_end', 0.1)
    return 1.0 + progress * (end_mult - 1.0)


def update_kgau_gamma_schedule(args):
    args.au_schedule_mult = get_kgau_gamma_schedule_mult(args)
    return args.au_schedule_mult


def get_qs_gamma_schedule_mult(args, epoch=None):
    '''
    Geometry-First Warm-up multiplier cho qs_gamma (độc lập với gamma_linear_schedule).
    Tăng tuyến tính từ qs_warmup_start_mult -> 1.0 trong qs_warmup_epochs,
    bắt đầu sau qs_warmup_start_epoch (epoch 1-indexed khớp main.py).
    '''
    if not getattr(args, 'qs_warmup_schedule', False):
        return 1.0
    progress = _schedule_progress(args, epoch, 'qs_warmup_start_epoch', 'qs_warmup_epochs')
    if progress is None:
        return 1.0
    start_mult = max(0.0, min(1.0, float(getattr(args, 'qs_warmup_start_mult', 0.0))))
    return start_mult + progress * (1.0 - start_mult)


def update_qs_gamma_schedule(args):
    args.qs_schedule_mult = get_qs_gamma_schedule_mult(args)
    return args.qs_schedule_mult


def set_qs_entity_stats(train_triples, nentity: int, key=None):
    '''
    Tính sẵn log(1 - c(e)/|T|) (float64) từ train_triples để hiệu chỉnh log-Q bias.
    Không đếm đúp self-loop (h == t) vì rút 1 triple chỉ đưa thực thể đó vào batch 1 lần.
    '''
    global _QS_ENTITY_LOG1M_P_SINGLE, _QS_ENTITY_NENTITY, _QS_ENTITY_KEY
    triples = np.asarray(train_triples, dtype=np.int64).reshape(-1, 3)
    heads, tails = triples[:, 0], triples[:, 2]
    counts = (
        np.bincount(heads, minlength=nentity)
        + np.bincount(tails[tails != heads], minlength=nentity)
    )
    num_triples = len(triples)

    if num_triples > 0:
        p_single = np.clip(counts.astype(np.float64) / float(num_triples), 0.0, 1.0 - 1e-12)
        log1m_p = np.log1p(-p_single)
    else:
        log1m_p = np.zeros(nentity, dtype=np.float64)

    _QS_ENTITY_LOG1M_P_SINGLE = torch.from_numpy(log1m_p)
    _QS_ENTITY_NENTITY = int(nentity)
    _QS_ENTITY_KEY = key


# -----------------------------------------------------------------------------
# Optimizer
# -----------------------------------------------------------------------------

_TORCH_OPTIMIZERS = {
    'adam': torch.optim.Adam,
    'adagrad': torch.optim.Adagrad,
    'sgd': torch.optim.SGD,
}
_GEOOPT_OPTIMIZERS = {
    'radam': 'RiemannianAdam',
    'riemannianadam': 'RiemannianAdam',
    'rsgd': 'RiemannianSGD',
    'riemanniansgd': 'RiemannianSGD',
}


def _get_optimizer_class(name):
    if name in _TORCH_OPTIMIZERS:
        return _TORCH_OPTIMIZERS[name]
    if name in _GEOOPT_OPTIMIZERS:
        try:
            import geoopt.optim as geoopt_optim
        except ImportError as e:
            raise ImportError(
                "Vui lòng cài đặt geoopt (pip install geoopt) để dùng optimizer '{}'".format(name)
            ) from e
        return getattr(geoopt_optim, _GEOOPT_OPTIMIZERS[name])
    raise ValueError('Unknown optimizer: {!r}. Supported: {}'.format(
        name, sorted([*_TORCH_OPTIMIZERS, *_GEOOPT_OPTIMIZERS])
    ))


def build_training_optimizer(model, args):
    opt_class = _get_optimizer_class(str(getattr(args, 'optimizer', 'Adam')).lower())
    embedding_params = [p for p in model.parameters() if p.requires_grad]
    return opt_class([{'params': embedding_params, 'lr': args.learning_rate, 'name': 'embeddings'}])


def set_optimizer_learning_rates(optimizer, lr):
    for group in optimizer.param_groups:
        group['lr'] = lr


# -----------------------------------------------------------------------------
# KGAU losses
# -----------------------------------------------------------------------------

class BaseKGAULoss(KGELoss):
    '''
    Base class for KGAU family losses.
    Handles alignment, uniform terms computation, logging, and regularization
    through the unified MatrixSpace interface.
    '''
    uses_align_margin = False  # KGmAU / KGmAmU: ReLU(d - align_margin)

    def __init__(self, args):
        super().__init__(args)
        self._default_space = build_space(args)

    def _get_space(self, model) -> MatrixSpace:
        if model is not None:
            if isinstance(getattr(model, 'space', None), MatrixSpace):
                return model.space
            scorer = getattr(model, 'kge_scorer', None)
            if isinstance(getattr(scorer, 'space', None), MatrixSpace):
                return scorer.space
            if hasattr(scorer, 'c'):
                c = scorer.c
                c_val = float(c.item()) if isinstance(c, torch.Tensor) else float(c)
                return MatrixSpace(block_size=1, curvature=-abs(c_val))
        return self._default_space

    def _pairwise_distance(self, query_e, target_e, model):
        space = self._get_space(model)
        return space.geodesic_distance(
            space.project_manifold(query_e), space.project_manifold(target_e)
        )

    def _compute_alignment_term(self, dist, margin=0.0):
        '''
        Unified alignment objective for KGAU / KGmAU / KGmAmU:
        ReLU(d - m)^alpha (m = 0 -> d^alpha), so alignment and Gaussian
        uniformity remain metric-consistent.
        '''
        align_alpha = getattr(self.args, 'align_alpha', 2.0)
        base_dist = F.relu(dist - margin) if margin > 0.0 else dist
        return base_dist.pow(align_alpha)

    def compute_alignment(self, query_e, target_e, relation_idx=None, model=None):
        margin = getattr(self.args, 'align_margin', 0.0) if self.uses_align_margin else 0.0
        dist = self._pairwise_distance(query_e, target_e, model)
        return self._compute_alignment_term(dist, margin=margin).mean()

    def compute_uniformity(self, embeddings, space: MatrixSpace = None):
        return chunked_pairwise_uniformity(
            embeddings,
            uniform_t=getattr(self.args, 'uniform_t', 4),
            pair_chunk_size=self._pair_chunk_size(),
            space=space,
        )

    def _pair_chunk_size(self):
        return int(getattr(self.args, 'uniform_pair_chunk_size', 256) or 0)

    def _compute_uniform_terms(self, head, relation, tail, query_e, target_e, model):
        uniform_loss_sum = query_e.new_zeros(())
        uniform_count = 0
        uniform_log = {}
        use_schedule = getattr(self.args, 'gamma_linear_schedule', False)
        schedule_mult = get_kgau_gamma_schedule_mult(self.args)
        space = self._get_space(model)

        for term_key, gamma_key in KGAU_UNIFORM_TERMS:
            gamma_init = getattr(self.args, gamma_key, 0.0)
            if gamma_init <= 0:
                continue
            embeddings = get_kgau_uniform_embeddings(
                head, relation, tail, query_e, target_e, term_key,
            )
            if (
                not space.is_flat
                and (getattr(model, 'tangent_entities', False) or getattr(model, 'model_name', '') == 'AttH')
                and term_key in ('head', 'tail', 'entity')
            ):
                embeddings = space.expmap0(embeddings)

            uniform_val = self.compute_uniformity(embeddings, space=space)
            gamma_weight = gamma_init * schedule_mult

            uniform_loss_sum = uniform_loss_sum + gamma_weight * uniform_val
            uniform_count += 1

            uniform_log['uniform_{}'.format(term_key)] = uniform_val.item()
            if use_schedule:
                uniform_log['uniform_gamma_eff_{}'.format(term_key)] = float(gamma_weight)

        return uniform_loss_sum, uniform_count, uniform_log

    def calculate_loss(self, head, relation, tail, model, mode, relation_idx=None):
        query_e = model.query_encoder(head, relation, tail, mode=mode)
        target_e = model.target_encoder(tail, head=head, relation=relation, mode=mode)

        # Dynamic dispatch to the specific alignment calculation of the subclass
        align_loss = self.compute_alignment(
            query_e, target_e, relation_idx=relation_idx, model=model
        )

        uniform_loss_sum, uniform_count, uniform_log = self._compute_uniform_terms(
            head, relation, tail, query_e, target_e, model,
        )
        uniform_loss = uniform_loss_sum / uniform_count if uniform_count > 0 else uniform_loss_sum

        return self._finalize(
            align_loss + uniform_loss, model,
            {
                **uniform_log,
                'align_loss': align_loss.item(),
                'uniform_loss': uniform_loss.item(),
            },
        )

    def __call__(self, positive_score, negative_score, subsampling_weight, model):
        raise NotImplementedError(
            f'{self.__class__.__name__} requires positive triple embeddings; '
            'use compute_kge_loss with positive_sample and mode.'
        )


class KGAULoss(BaseKGAULoss):
    '''L = alignment_loss + Avg(uniformity_loss)_terms + regularization'''


class KGmAULoss(BaseKGAULoss):
    '''L = margin_alignment_loss + Avg(uniformity_loss)_terms + regularization'''
    uses_align_margin = True


class KGmAmULoss(KGmAULoss):
    '''L = margin_alignment_loss + Avg(soft_margin_uniformity)_terms + regularization'''

    def compute_uniformity(self, embeddings, space: MatrixSpace = None):
        return chunked_pairwise_margin_uniformity(
            embeddings,
            uniform_margin=getattr(self.args, 'uniform_margin', 2.0),
            uniform_t=getattr(self.args, 'uniform_t', 4),
            pair_chunk_size=self._pair_chunk_size(),
            space=space,
        )


class KGAUQSLoss(BaseKGAULoss):
    '''
    Hybrid KGAU + Query Sampling Loss:
      L = align_weight * mean(E(h, r, t)^p)
          + gamma_q * L_unif(q) + gamma_y * L_unif(y) + gamma_e * L_unif(e)
          + qs_gamma * tau_qs * mean_{q in B_tilde} logsumexp(-E(q, E) / tau_qs)
          + regularization
    '''
    def __init__(self, args):
        super().__init__(args)
        self.align_weight = float(getattr(args, 'align_weight', 1.0))
        self.align_power = int(getattr(args, 'align_power', 1))
        if self.align_power < 1:
            raise ValueError(f'align_power (p) must be >= 1, got {self.align_power}')

        self.qs_gamma = float(getattr(args, 'qs_gamma', 0.5))
        self.qs_sample_ratio = float(getattr(args, 'qs_sample_ratio', 0.1))
        if not 0.0 < self.qs_sample_ratio <= 1.0:
            raise ValueError(f'qs_sample_ratio must be in (0, 1], got {self.qs_sample_ratio}')
        self.qs_temp = float(getattr(args, 'qs_temp', 1.0))
        if self.qs_temp <= 0.0:
            raise ValueError(f'qs_temp must be > 0, got {self.qs_temp}')
        self.qs_entity_chunk_size = int(getattr(args, 'qs_entity_chunk_size', 4096))
        self.qs_exclude_pos = bool(getattr(args, 'qs_exclude_pos', False))
        self.use_act_in_loss = bool(getattr(args, 'use_act_in_loss', False))

        # Cải tiến: Hard-Query Sampling theo phân phối p_i ~ exp(E_i / qs_pick_temp)
        self.qs_hard_sampling = bool(getattr(args, 'qs_hard_sampling', False))
        self.qs_pick_temp = float(getattr(args, 'qs_pick_temp', 1.0))
        if self.qs_hard_sampling and self.qs_pick_temp <= 0.0:
            raise ValueError(f'qs_pick_temp must be > 0, got {self.qs_pick_temp}')

        # Cải tiến: Xấp xỉ LogSumExp bằng In-Batch + Random Entities (kèm log-Q bias)
        self.qs_approx_mode = getattr(args, 'qs_approx_mode', 'full')
        if self.qs_approx_mode not in ('full', 'in_batch_random'):
            raise ValueError(
                f"qs_approx_mode must be 'full' or 'in_batch_random', got {self.qs_approx_mode}"
            )
        self.qs_num_random_entities = int(getattr(args, 'qs_num_random_entities', 512))
        if self.qs_num_random_entities < 0:
            raise ValueError(
                f'qs_num_random_entities must be >= 0, got {self.qs_num_random_entities}'
            )
        self.qs_use_log_q = bool(getattr(args, 'qs_use_log_q', True))

    def compute_alignment(self, query_e, target_e, relation_idx=None, model=None):
        dist = self._pairwise_distance(query_e, target_e, model)
        if self.use_act_in_loss and model is not None:
            dist = model._apply_score_activation(dist, force_act=True)
        return dist.pow(self.align_power).mean()

    def _sample_query_indices(self, batch_size, m, device, positive_sample, model, pos_energy=None):
        if not self.qs_hard_sampling:
            return torch.randperm(batch_size, device=device)[:m]

        if pos_energy is None:
            with torch.no_grad():
                pos_energy = model.compute_energy(positive_sample, mode='single', use_act=self.use_act_in_loss)
        energies_detached = pos_energy.detach().view(-1)
        pick_probs = F.softmax(energies_detached / self.qs_pick_temp, dim=0)

        if not torch.isfinite(pick_probs).all():
            return torch.randperm(batch_size, device=device)[:m]

        # Trộn epsilon đều cực nhỏ để tránh underflow khiến multinomial(..., replacement=False) báo lỗi
        pick_probs = (1.0 - 1e-6) * pick_probs + (1e-6 / batch_size)
        return torch.multinomial(pick_probs, num_samples=m, replacement=False)

    def _sample_qs_candidates(self, positive_sample, nentity, num_random, device):
        '''
        Ghép thực thể duy nhất trong mini-batch (E_B) với K thực thể rút đều từ E,
        khử trùng + sort tăng dần để phục vụ torch.searchsorted cho MPM, kèm log Q(e').
        '''
        global _QS_ENTITY_LOG1M_P_SINGLE
        in_batch_ids = torch.cat([positive_sample[:, 0], positive_sample[:, 2]], dim=0)
        if num_random > 0:
            rand_ids = torch.randint(0, nentity, (num_random,), device=device, dtype=torch.long)
            cand_ids = torch.unique(torch.cat([in_batch_ids, rand_ids], dim=0), sorted=True)
        else:
            cand_ids = torch.unique(in_batch_ids, sorted=True)

        if not self.qs_use_log_q:
            return cand_ids, None

        expected_key = getattr(self.args, 'qs_stats_key', None)
        if (
            _QS_ENTITY_LOG1M_P_SINGLE is None
            or _QS_ENTITY_NENTITY != int(nentity)
            or (expected_key is not None and _QS_ENTITY_KEY != expected_key)
        ):
            raise RuntimeError(
                "qs_approx_mode='in_batch_random' với qs_use_log_q=True cần gọi "
                "set_qs_entity_stats(train_triples, nentity) trước khi train."
            )
        if _QS_ENTITY_LOG1M_P_SINGLE.device != device:
            _QS_ENTITY_LOG1M_P_SINGLE = _QS_ENTITY_LOG1M_P_SINGLE.to(device)

        eff_b = max(int(positive_sample.size(0)) - 1, 0)  # số triple KHÁC triple đang xét trong batch
        p_b = -torch.expm1(eff_b * _QS_ENTITY_LOG1M_P_SINGLE[cand_ids])  # float64 [C]
        if num_random > 0:
            p_r = 1.0 if nentity <= 1 else -math.expm1(num_random * math.log1p(-1.0 / float(nentity)))
        else:
            p_r = 0.0
        q_prob = (p_b + p_r - p_b * p_r).clamp_min(1e-12)
        log_q = torch.log(q_prob).to(dtype=torch.float32)  # [C], <= 0
        return cand_ids, log_q

    def _qs_scaled_logits(self, sampled_triples, positive_sample, batch_mode, model):
        '''Return (scaled_logits [M, C], energies [M, C], cand_ids or None for "all entities").'''
        energy_kwargs = dict(
            mode=batch_mode, use_act=self.use_act_in_loss, chunk_size=self.qs_entity_chunk_size,
        )
        if self.qs_approx_mode == 'in_batch_random':
            cand_ids, log_q = self._sample_qs_candidates(
                positive_sample=positive_sample,
                nentity=model.nentity,
                num_random=self.qs_num_random_entities,
                device=positive_sample.device,
            )
            energies = model.compute_energy_for_entities(sampled_triples, cand_ids, **energy_kwargs)
            logits = -energies / self.qs_temp
            if log_q is not None:
                # h_i, t_i của chính triple i luôn có mặt trong batch (Q = 1, log Q = 0): dùng mask +
                # torch.where để tránh gán trùng cột khi h_i == t_i làm nhân đôi gradient vào energies[i, c].
                self_cols = torch.searchsorted(cand_ids, sampled_triples[:, [0, 2]])  # [M, 2], luôn tồn tại
                self_mask = torch.zeros_like(logits, dtype=torch.bool)
                self_mask.scatter_(1, self_cols, True)
                logits = torch.where(
                    self_mask,
                    logits,
                    logits - log_q.to(dtype=logits.dtype).unsqueeze(0),
                )
            return logits, energies, cand_ids

        energies = model.compute_energy_all_entities(sampled_triples, **energy_kwargs)
        return -energies / self.qs_temp, energies, None

    @staticmethod
    def _mask_known_positives(logits, positive_ids, cand_ids=None):
        '''
        In-place: set logits of known positive entities to -inf.
          positive_ids: - integer [M, k] entity ids padded with -1, or integer [M] (1vsAll class index);
                        - bool / float [M, nentity] multi-hot (KvsAll), > 0.5 means positive.
          cand_ids:     sorted candidate ids (= columns of `logits`), or None if columns are all entities.
        '''
        if positive_ids.is_floating_point() or positive_ids.dtype == torch.bool:
            mask = positive_ids if positive_ids.dtype == torch.bool else positive_ids > 0.5
            if cand_ids is not None:
                mask = mask[:, cand_ids]
            if mask.shape != logits.shape:
                raise ValueError(
                    f'multi-hot labels {tuple(positive_ids.shape)} incompatible with logits {tuple(logits.shape)}'
                )
            return logits.masked_fill_(mask, float('-inf'))
        if positive_ids.dim() == 1:
            positive_ids = positive_ids.unsqueeze(1)
        if positive_ids.dim() != 2:
            raise ValueError(f'unsupported positive label shape {tuple(positive_ids.shape)}')
        valid = positive_ids >= 0
        rows = torch.arange(positive_ids.size(0), device=logits.device).unsqueeze(1).expand_as(positive_ids)
        rows, ents = rows[valid], positive_ids[valid].long()
        if cand_ids is not None:
            num_cand = cand_ids.numel()
            cols = torch.searchsorted(cand_ids, ents)
            cols_safe = cols.clamp_max(num_cand - 1)
            hit = (cols < num_cand) & (cand_ids[cols_safe] == ents)
            rows, ents = rows[hit], cols_safe[hit]
        logits[rows, ents] = float('-inf')
        return logits

    def compute_qs_uniformity(self, positive_sample, model, mode,
        pos_label_idx=None, pos_energy=None, subsampling_weight=None
    ):
        batch_size = positive_sample.size(0)
        m = min(batch_size, max(1, int(round(batch_size * self.qs_sample_ratio))))
        perm = self._sample_query_indices(
            batch_size, m, positive_sample.device, positive_sample, model, pos_energy=pos_energy
        )
        sampled_triples = positive_sample[perm]  # [M, 3]
        batch_mode = 'head-batch' if mode == 'head-batch' else 'tail-batch'

        scaled_logits, energies, cand_ids = self._qs_scaled_logits(
            sampled_triples, positive_sample, batch_mode, model,
        )
        cand_size = scaled_logits.size(1)

        if self.qs_exclude_pos:
            scaled_logits = scaled_logits.clone()
            target_col = 0 if batch_mode == 'head-batch' else 2
            if pos_label_idx is not None:
                positive_ids = pos_label_idx[perm]  # [M, max_k], pad bằng -1
            else:
                positive_ids = sampled_triples[:, target_col].unsqueeze(1)
            self._mask_known_positives(scaled_logits, positive_ids, cand_ids)

            # Phòng ngừa hàng suy biến toàn bộ ứng viên bị mask (-inf -> NaN)
            all_masked = torch.isneginf(scaled_logits).all(dim=-1)
            if all_masked.any():
                if cand_ids is not None:
                    keep = ~all_masked
                    if not keep.any():
                        return (energies * 0.0).sum(), cand_size  # giữ đồ thị gradient
                    scaled_logits = scaled_logits[keep]
                    perm = perm[keep]
                else:
                    pos_targets = sampled_triples[all_masked, target_col]
                    scaled_logits[all_masked, pos_targets] = (
                        -energies[all_masked, pos_targets] / self.qs_temp
                    )

        lse = torch.logsumexp(scaled_logits, dim=-1)  # [M']
        sampled_weights = subsampling_weight.view(-1)[perm] if subsampling_weight is not None else None
        return self._weighted_mean(self.qs_temp * lse, sampled_weights), cand_size

    def calculate_loss(self, head, relation, tail, model, mode,
        relation_idx=None, positive_sample=None, pos_label_idx=None,
        subsampling_weight=None,
    ):
        zero = head.new_zeros(())
        pos_energy = None

        need_kgau_unif = any(
            getattr(self.args, gamma_key, 0.0) > 0.0 for _, gamma_key in KGAU_UNIFORM_TERMS
        )
        need_encoders = need_kgau_unif or (self.align_weight > 0.0 and positive_sample is None)
        query_e = target_e = None
        if need_encoders:  # encode once, shared by alignment and uniformity
            query_e = model.query_encoder(head, relation, tail, mode=mode)
            target_e = model.target_encoder(tail, head=head, relation=relation, mode=mode)

        # 1. Alignment Loss bậc p trên năng lượng mô hình E(h, r, t) + subsampling_weight
        if self.align_weight <= 0.0:
            align_loss = zero
        elif positive_sample is not None:
            pos_energy = model.compute_energy(
                positive_sample, mode='single', use_act=self.use_act_in_loss
            ).view(-1)
            align_loss = self._weighted_mean(pos_energy.pow(self.align_power), subsampling_weight)
        else:
            align_loss = self.compute_alignment(
                query_e, target_e, relation_idx=relation_idx, model=model
            )

        # 2. KGAU Uniformity (3 gammas q / y / e) - tự bỏ qua nếu gamma == 0
        if need_kgau_unif:
            uniform_loss_sum, uniform_count, uniform_log = self._compute_uniform_terms(
                head, relation, tail, query_e, target_e, model
            )
            uniform_loss = uniform_loss_sum / uniform_count if uniform_count > 0 else uniform_loss_sum
        else:
            uniform_loss, uniform_log = zero, {}

        # 3. Query Sampling Uniformity (Geometry-First Warm-up + In-Batch/Random LSE)
        qs_gamma_eff = self.qs_gamma * get_qs_gamma_schedule_mult(self.args)
        qs_unif, qs_cand_size = zero, 0
        if qs_gamma_eff > 0.0:
            if positive_sample is None:
                raise ValueError('KGAUQSLoss requires positive_sample when qs_gamma > 0.')
            qs_unif, qs_cand_size = self.compute_qs_uniformity(
                positive_sample, model, mode,
                pos_label_idx=pos_label_idx,
                pos_energy=pos_energy,
                subsampling_weight=subsampling_weight,
            )

        loss = self.align_weight * align_loss + uniform_loss + qs_gamma_eff * qs_unif

        extra_log = {
            **uniform_log,
            'align_loss': align_loss.item(),
            'uniform_loss': uniform_loss.item(),
            'qs_uniform': qs_unif.item(),
            'qs_cand_size': float(qs_cand_size),
        }

        if getattr(self.args, 'qs_warmup_schedule', False):
            extra_log['qs_gamma_eff'] = float(qs_gamma_eff)
        return self._finalize(loss, model, extra_log)


LOSS_REGISTRY = {
    'se': SquaredErrorLoss,
    'hinge': PointwiseHingeLoss,
    'bce': BinaryCrossEntropyLoss,
    'mr': MarginRankingLoss,
    'bpr': BayesianPersonalizedRankingLoss,
    'ce': CrossEntropyLoss,
    'sans': SelfAdversarialNegativeSamplingLoss,
    'kgau': KGAULoss,
    'kgmau': KGmAULoss,
    'kgmamu': KGmAmULoss,
    'kgau_qs': KGAUQSLoss,
}


def get_loss(args):
    loss_name = getattr(args, 'loss', 'sans')
    if loss_name not in LOSS_REGISTRY:
        raise ValueError('Unknown loss: {}'.format(loss_name))
    return LOSS_REGISTRY[loss_name](args)


def compute_kge_loss(positive_score, negative_score, subsampling_weight, model, args,
                     positive_sample=None, mode=None, negative_weights=None,
                     scores=None, labels=None):
    loss_name = getattr(args, 'loss', 'sans')

    if is_kgau_family_loss(args):
        if positive_sample is None or mode is None:
            raise ValueError('{} requires positive_sample and mode'.format(loss_name.upper()))
        head = model.entity_embedding[positive_sample[:, 0]]
        relation = model.relation_embedding[positive_sample[:, 1]]
        tail = model.entity_embedding[positive_sample[:, 2]]
        loss_fn = get_loss(args)

        if loss_name == 'kgau_qs':
            return loss_fn.calculate_loss(
                head, relation, tail, model, mode,
                relation_idx=positive_sample[:, 1],
                positive_sample=positive_sample,
                pos_label_idx=labels,
                subsampling_weight=subsampling_weight,
            )
        return loss_fn.calculate_loss(
            head, relation, tail, model, mode, relation_idx=positive_sample[:, 1]
        )

    loss_fn = get_loss(args)
    if loss_name == 'sans':
        return loss_fn(
            positive_score, negative_score, subsampling_weight, model,
            negative_weights=negative_weights,
        )
    if loss_name in ('bce', 'ce'):
        return loss_fn(
            positive_score, negative_score, subsampling_weight, model,
            scores=scores, labels=labels,
        )
    return loss_fn(positive_score, negative_score, subsampling_weight, model)