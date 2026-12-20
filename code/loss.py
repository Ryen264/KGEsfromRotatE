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
8. KGAU family losses (KGAU, KGMau, KGMamu)
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .space import MatrixSpace, build_space


# Cache module-level vì get_loss(args) khởi tạo KGAUQSLoss mới ở mỗi step
# và save_model() dùng json.dump(vars(args)) nên không lưu tensor vào args.
_QS_ENTITY_LOG1M_P_SINGLE = None  # float64 [nentity]
_QS_ENTITY_NENTITY = None


def regularization(model, coeff, p):
    '''
    Lp embedding regularization: coeff * (||E||_p^p + ||R||_p^p).
    '''
    if coeff == 0.0:
        return None, {}

    regularization_term = coeff * (
        model.entity_embedding.norm(p = p)**p +
        model.relation_embedding.norm(p = p)**p
    )
    return regularization_term, {'regularization': regularization_term.item()}


def weighted_mean(loss, subsampling_weight, uni_weight):
    if uni_weight:
        return loss.mean()
    weight = subsampling_weight.view(-1)
    loss = loss.view(-1)
    return (weight * loss).sum() / weight.sum()


class KGELoss:
    def __init__(self, args):
        self.args = args

    def __call__(self, positive_score, negative_score, subsampling_weight, model):
        raise NotImplementedError


class SquaredErrorLoss(KGELoss):
    '''
    Mean squared error on logits with targets y=1 (positive) and y=0 (negative)
    L = 1/2 * (f(x)-y)^2 + regularization
    '''

    def _weighted_mean(self, loss, subsampling_weight):
        return weighted_mean(loss, subsampling_weight, self.args.uni_weight)

    def __call__(self, positive_score, negative_score, subsampling_weight, model):
        positive_loss = (positive_score.squeeze(dim=1) - 1).pow(2)
        negative_loss = negative_score.pow(2).mean(dim=1)
        loss = self._weighted_mean((positive_loss + negative_loss) / 2, subsampling_weight)

        regularization_term, regularization_log = regularization(
            model, self.args.regularization_coeff, p=self.args.regularization_p
        )
        if regularization_term is not None:
            loss = loss + regularization_term

        log = {
            **regularization_log,
            'loss': loss.item()
        }
        return loss, log


class PointwiseHingeLoss(KGELoss):
    '''
    Pointwise Hinge loss - a pointwise max-margin loss with labels l=1 (positive) and l=-1 (negative)
    L = max(0, margin - l * score) + regularization
    '''

    def _weighted_mean(self, loss, subsampling_weight):
        return weighted_mean(loss, subsampling_weight, self.args.uni_weight)

    def __call__(self, positive_score, negative_score, subsampling_weight, model):
        margin = self.args.margin_gamma
        positive_loss = F.relu(margin - positive_score.squeeze(dim=1))
        negative_loss = F.relu(margin + negative_score).mean(dim=1)
        loss = self._weighted_mean((positive_loss + negative_loss) / 2, subsampling_weight)

        regularization_term, regularization_log = regularization(
            model, self.args.regularization_coeff, p=self.args.regularization_p
        )
        if regularization_term is not None:
            loss = loss + regularization_term

        log = {
            **regularization_log,
            'loss': loss.item()
        }
        return loss, log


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
    A plain mean over all entities is dominated by negatives (|E| ≫ k) and
    collapses to predicting near-zero probability for every candidate.
    '''

    def _weighted_mean(self, loss, subsampling_weight):
        return weighted_mean(loss, subsampling_weight, self.args.uni_weight)

    def _from_pos_neg(self, positive_score, negative_score, subsampling_weight):
        positive_loss = F.binary_cross_entropy_with_logits(
            positive_score.squeeze(dim=1),
            torch.ones(positive_score.size(0), device=positive_score.device),
            reduction='none',
        )
        negative_loss = F.binary_cross_entropy_with_logits(
            negative_score,
            torch.zeros_like(negative_score),
            reduction='none',
        ).mean(dim=1)
        return self._weighted_mean((positive_loss + negative_loss) / 2, subsampling_weight)

    def _from_labels(self, scores, labels, subsampling_weight):
        labels = labels.float()
        bce = F.binary_cross_entropy_with_logits(scores, labels, reduction='none')
        pos_mask = labels > 0.5
        neg_mask = ~pos_mask
        pos_denom = pos_mask.sum(dim=1).clamp_min(1).to(bce.dtype)
        neg_denom = neg_mask.sum(dim=1).clamp_min(1).to(bce.dtype)
        positive_loss = (bce * pos_mask.to(bce.dtype)).sum(dim=1) / pos_denom
        negative_loss = (bce * neg_mask.to(bce.dtype)).sum(dim=1) / neg_denom
        per_sample = (positive_loss + negative_loss) / 2
        return self._weighted_mean(per_sample, subsampling_weight)

    def __call__(self, positive_score, negative_score, subsampling_weight, model,
                 scores=None, labels=None, **_kwargs):
        if scores is not None and labels is not None:
            loss = self._from_labels(scores, labels, subsampling_weight)
        else:
            loss = self._from_pos_neg(positive_score, negative_score, subsampling_weight)

        regularization_term, regularization_log = regularization(
            model, self.args.regularization_coeff, p=self.args.regularization_p
        )
        if regularization_term is not None:
            loss = loss + regularization_term
        log = {
            **regularization_log,
            'loss': loss.item()
        }
        return loss, log


class MarginRankingLoss(KGELoss):
    '''
    Margin ranking loss - a pairwise margin-based ranking loss
    L = max(0, margin - positive_score + negative_score) + regularization
    '''

    def _weighted_mean(self, loss, subsampling_weight):
        return weighted_mean(loss, subsampling_weight, self.args.uni_weight)

    def __call__(self, positive_score, negative_score, subsampling_weight, model):
        positive_expanded = positive_score.expand_as(negative_score)
        target = torch.ones_like(negative_score)
        per_sample_loss = F.margin_ranking_loss(
            positive_expanded, negative_score, target,
            margin=self.args.margin_gamma, reduction='none',
        ).mean(dim=1)
        loss = self._weighted_mean(per_sample_loss, subsampling_weight)
        regularization_term, regularization_log = regularization(
            model, self.args.regularization_coeff, p=self.args.regularization_p
        )
        if regularization_term is not None:
            loss = loss + regularization_term

        log = {
            **regularization_log,
            'loss': loss.item()
        }
        return loss, log


class BayesianPersonalizedRankingLoss(KGELoss):
    '''
    Bayesian personalized ranking loss - a pairwise logistic loss
    L = -log(sigmoid(f(x+) - f(x-))) + regularization
    '''

    def _weighted_mean(self, loss, subsampling_weight):
        return weighted_mean(loss, subsampling_weight, self.args.uni_weight)

    def __call__(self, positive_score, negative_score, subsampling_weight, model):
        positive_expanded = positive_score.expand_as(negative_score)
        per_sample_loss = -F.logsigmoid(positive_expanded - negative_score).mean(dim=1)
        loss = self._weighted_mean(per_sample_loss, subsampling_weight)

        regularization_term, regularization_log = regularization(
            model, self.args.regularization_coeff, p=self.args.regularization_p
        )
        if regularization_term is not None:
            loss = loss + regularization_term

        log = {
            **regularization_log,
            'loss': loss.item()
        }
        return loss, log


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

    def _weighted_mean(self, loss, subsampling_weight):
        return weighted_mean(loss, subsampling_weight, self.args.uni_weight)

    def _from_pos_neg(self, positive_score, negative_score, subsampling_weight):
        scores = torch.cat([positive_score, negative_score], dim=1)
        target = torch.zeros(scores.size(0), dtype=torch.long, device=scores.device)
        return self._weighted_mean(
            F.cross_entropy(scores, target, reduction='none'),
            subsampling_weight,
        )

    def _from_labels(self, scores, labels, subsampling_weight):
        if labels.dtype in (torch.long, torch.int64, torch.int32) and labels.dim() == 1:
            per_sample = F.cross_entropy(scores, labels.long(), reduction='none')
        else:
            labels = labels.float()
            log_probs = F.log_softmax(scores, dim=1)
            # Multi-label softmax CE (LibKGE-style shared softmax over entities).
            denom = labels.sum(dim=1).clamp_min(1.0)
            per_sample = -(labels * log_probs).sum(dim=1) / denom
        return self._weighted_mean(per_sample, subsampling_weight)

    def __call__(self, positive_score, negative_score, subsampling_weight, model,
                 scores=None, labels=None, **_kwargs):
        if scores is not None and labels is not None:
            loss = self._from_labels(scores, labels, subsampling_weight)
        else:
            loss = self._from_pos_neg(positive_score, negative_score, subsampling_weight)

        regularization_term, regularization_log = regularization(
            model, self.args.regularization_coeff, p=self.args.regularization_p
        )
        if regularization_term is not None:
            loss = loss + regularization_term

        log = {
            **regularization_log,
            'loss': loss.item()
        }
        return loss, log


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

    def _weighted_mean(self, loss, subsampling_weight):
        return weighted_mean(loss, subsampling_weight, self.args.uni_weight)

    def _positive_sample_loss(self, positive_score, subsampling_weight):
        # RotatE: positive_sample_loss = -weighted_mean(logsigmoid(positive_score))
        positive_log_prob = F.logsigmoid(positive_score).squeeze(dim=1)
        return -self._weighted_mean(positive_log_prob, subsampling_weight)

    def _resolve_negative_weights(self, negative_score, negative_weights):
        if negative_weights is not None:
            return negative_weights
        # Fallback when caller did not pass strategy weights (e.g. unit tests).
        from .strategy import get_strategy
        return get_strategy(self.args).weight_negatives(negative_score)

    def _negative_sample_loss(self, negative_score, subsampling_weight, negative_weights=None):
        weights = self._resolve_negative_weights(negative_score, negative_weights)
        negative_log_prob = (weights * F.logsigmoid(-negative_score)).sum(dim=1)
        return -self._weighted_mean(negative_log_prob, subsampling_weight)

    def __call__(self, positive_score, negative_score, subsampling_weight, model,
                 negative_weights=None):
        positive_sample_loss_val = self._positive_sample_loss(positive_score, subsampling_weight)
        negative_sample_loss_val = self._negative_sample_loss(
            negative_score, subsampling_weight, negative_weights=negative_weights,
        )

        loss = (positive_sample_loss_val + negative_sample_loss_val) / 2

        regularization_term, regularization_log = regularization(
            model, self.args.regularization_coeff, p=self.args.regularization_p
        )
        if regularization_term is not None:
            loss = loss + regularization_term

        log = {
            **regularization_log,
            'positive_sample_loss': positive_sample_loss_val.item(),
            'negative_sample_loss': negative_sample_loss_val.item(),
            'loss': loss.item()
        }
        return loss, log


KGAU_UNIFORM_TERMS = [
    ('query', 'uniform_gamma_q'),
    ('target', 'uniform_gamma_y'),
    ('entity', 'uniform_gamma_e'),
]

KGAU_GAMMA_KEY_BY_TERM = {term_key: gamma_key for term_key, gamma_key in KGAU_UNIFORM_TERMS}

KGAU_FAMILY_LOSSES = ('kgau', 'kgmau', 'kgmamu', 'kgau_qs')

def is_kgau_family_loss(args):
    return getattr(args, 'loss', '') in KGAU_FAMILY_LOSSES

def resolve_uniform_pair_chunk_size(n, dim, explicit=256):
    '''
    Pair-block width C for chunked uniformity (exact i<j reduction).

    explicit > 0: use min(explicit, n) (config/CLI default 256).
    explicit <= 0: no blocking — use full n (may OOM on large batches).
    '''
    if n <= 1:
        return max(n, 1)
    chunk = int(explicit or 0)
    if chunk <= 0:
        return n
    return min(chunk, n)


def chunked_pairwise_uniformity(x, uniform_t=4, pair_chunk_size=0, space: MatrixSpace = None):
    '''
    Exact Wang-Isola uniformity: log(mean_{i<j} exp(-t * d_\kappa(x_i, x_j)^2))
    computed uniformly via MatrixSpace.
    '''
    if space is None:
        space = MatrixSpace(block_size=1, curvature=0.0)
    x = space.project_manifold(x)

    n = x.size(0)
    if n < 2:
        return (x * 0).sum()

    chunk = resolve_uniform_pair_chunk_size(n, x.size(1), pair_chunk_size)
    sum_exp = x.new_zeros(())
    count = 0

    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        xi = x[i0:i1]
        for j0 in range(i0, n, chunk):
            j1 = min(j0 + chunk, n)
            xj = x[j0:j1]
            sq = space.pairwise_sqdist(xi, xj)
            if i0 == j0:
                tri = torch.triu(
                    torch.ones(i1 - i0, j1 - j0, device=x.device, dtype=torch.bool),
                    diagonal=1,
                )
                vals = sq.masked_select(tri)
            else:
                vals = sq.reshape(-1)
            sum_exp = sum_exp + (-uniform_t * vals).exp().sum()
            count += vals.numel()

    return (sum_exp / max(count, 1)).log()


def chunked_pairwise_margin_uniformity(x, uniform_margin=2.0, uniform_t=4, pair_chunk_size=0, space: MatrixSpace = None):
    '''
    Exact soft-margin uniformity:
    log(mean_{i<j} exp(t * ReLU(m - d_\kappa(x_i, x_j)^2)))
    computed uniformly via MatrixSpace.
    '''
    if space is None:
        space = MatrixSpace(block_size=1, curvature=0.0)
    x = space.project_manifold(x)

    n = x.size(0)
    if n < 2:
        return (x * 0).sum()

    chunk = resolve_uniform_pair_chunk_size(n, x.size(1), pair_chunk_size)
    sum_exp = x.new_zeros(())
    count = 0

    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        xi = x[i0:i1]
        for j0 in range(i0, n, chunk):
            j1 = min(j0 + chunk, n)
            xj = x[j0:j1]
            sq = space.pairwise_sqdist(xi, xj)
            if i0 == j0:
                tri = torch.triu(
                    torch.ones(i1 - i0, j1 - j0, device=x.device, dtype=torch.bool),
                    diagonal=1,
                )
                vals = sq.masked_select(tri)
            else:
                vals = sq.reshape(-1)
            sum_exp = sum_exp + F.relu(uniform_margin - vals).mul(uniform_t).exp().sum()
            count += vals.numel()

    return (sum_exp / max(count, 1)).log()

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


def get_kgau_gamma_schedule_mult(args, epoch=None):
    if not getattr(args, 'gamma_linear_schedule', False):
        return 1.0
    if epoch is None:
        epoch = getattr(args, 'current_epoch', 0)
    start_epoch = getattr(args, 'gamma_schedule_start_epoch', 0)
    span = getattr(args, 'gamma_schedule_epochs', 0) or getattr(args, 'epochs', 1)
    if span <= 0:
        return 1.0
    progress = float(epoch - start_epoch) / float(span)
    progress = max(0.0, min(1.0, progress))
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
    if epoch is None:
        epoch = getattr(args, 'current_epoch', 0)
    start_epoch = getattr(args, 'qs_warmup_start_epoch', 0)
    span = getattr(args, 'qs_warmup_epochs', 0) or getattr(args, 'epochs', 1)
    if span <= 0:
        return 1.0
    progress = float(epoch - start_epoch) / float(span)
    progress = max(0.0, min(1.0, progress))
    start_mult = max(0.0, min(1.0, float(getattr(args, 'qs_warmup_start_mult', 0.0))))
    return start_mult + progress * (1.0 - start_mult)


def update_qs_gamma_schedule(args):
    args.qs_schedule_mult = get_qs_gamma_schedule_mult(args)
    return args.qs_schedule_mult


def set_qs_entity_stats(train_triples, nentity: int):
    '''
    Tính sẵn log(1 - c(e)/|T|) (float64) từ train_triples để hiệu chỉnh log-Q bias.
    Không đếm đúp self-loop (h == t) vì rút 1 triple chỉ đưa thực thể đó vào batch 1 lần.
    '''
    global _QS_ENTITY_LOG1M_P_SINGLE, _QS_ENTITY_NENTITY
    counts = np.zeros(nentity, dtype=np.int64)
    num_triples = 0
    for h, _, t in train_triples:
        h_i, t_i = int(h), int(t)
        counts[h_i] += 1
        if t_i != h_i:
            counts[t_i] += 1
        num_triples += 1

    if num_triples > 0:
        p_single = np.clip(counts.astype(np.float64) / float(num_triples), 0.0, 1.0 - 1e-12)
        log1m_p = np.log1p(-p_single)
    else:
        log1m_p = np.zeros(nentity, dtype=np.float64)

    _QS_ENTITY_LOG1M_P_SINGLE = torch.from_numpy(log1m_p)
    _QS_ENTITY_NENTITY = int(nentity)


def build_training_optimizer(model, args):
    lr = args.learning_rate
    opt_name = getattr(args, 'optimizer', 'Adam').lower()

    # Hàm hỗ trợ map tên optimizer sang Class tương ứng
    def get_optimizer_class(name):
        if name == 'adam':
            return torch.optim.Adam
        elif name == 'adagrad':
            return torch.optim.Adagrad
        elif name == 'sgd':
            return torch.optim.SGD
        elif name in ['radam', 'riemannianadam']:
            try:
                from geoopt.optim import RiemannianAdam
                return RiemannianAdam
            except ImportError:
                raise ImportError("Vui lòng cài đặt geoopt (pip install geoopt) để dùng RiemannianAdam cho MuRP")
        elif name in ['rsgd', 'riemanniansgd']:
            try:
                from geoopt.optim import RiemannianSGD
                return RiemannianSGD
            except ImportError:
                raise ImportError("Vui lòng cài đặt geoopt (pip install geoopt) để dùng RiemannianSGD cho MuRP")
        else:
            return torch.optim.Adam # Fallback mặc định

    OptClass = get_optimizer_class(opt_name)
    embedding_params = [p for p in model.parameters() if p.requires_grad]
    return OptClass([{'params': embedding_params, 'lr': lr, 'name': 'embeddings'}])

def set_optimizer_learning_rates(optimizer, lr):
    for group in optimizer.param_groups:
        group['lr'] = lr


class BaseKGAULoss(KGELoss):
    '''
    Base class for KGAU family losses. 
    Handles uniform terms computation, logging, and regularization
    through the unified MatrixSpace interface.
    '''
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
        q_m = space.project_manifold(query_e)
        t_m = space.project_manifold(target_e)
        return space.geodesic_distance(q_m, t_m)

    def compute_alignment(self, query_e, target_e, relation_idx=None, model=None):
        raise NotImplementedError

    def _compute_alignment_term(self, dist, relation_idx, model, margin=0.0):
        '''
        Unified alignment objective for KGAU / KGmAU / KGmAmU:
        pure manifold alignment c_r * ReLU(d - m)^alpha so alignment
        and Gaussian uniformity remain metric-consistent.
        '''
        align_alpha = getattr(self.args, 'align_alpha', 2.0)
        base_dist = F.relu(dist - margin) if margin > 0.0 else dist
        align_term = base_dist.pow(align_alpha) if align_alpha != 1.0 else base_dist
        return align_term

    def compute_uniformity(self, embeddings, space: MatrixSpace = None):
        raise NotImplementedError

    def _pair_chunk_size(self):
        return int(getattr(self.args, 'uniform_pair_chunk_size', 256) or 0)

    def _compute_uniform_terms(self, head, relation, tail, query_e, target_e, model):
        uniform_loss_sum = query_e.new_zeros(())
        uniform_count = 0
        uniform_log = {}
        epoch = getattr(self.args, 'current_epoch', 0)
        use_schedule = getattr(self.args, 'gamma_linear_schedule', False)
        schedule_mult = get_kgau_gamma_schedule_mult(self.args, epoch) if use_schedule else 1.0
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

        if uniform_count > 0:
            loss = align_loss + uniform_loss_sum / uniform_count
            uniform_loss_val = (uniform_loss_sum / uniform_count).item()
        else:
            loss = align_loss
            uniform_loss_val = 0.0

        regularization_term, regularization_log = regularization(
            model, self.args.regularization_coeff, p=self.args.regularization_p
        )
        if regularization_term is not None:
            loss = loss + regularization_term

        log = {
            **regularization_log,
            **uniform_log,
            'align_loss': align_loss.item(),
            'uniform_loss': uniform_loss_val,
            'loss': loss.item(),
        }
        return loss, log

    def __call__(self, positive_score, negative_score, subsampling_weight, model):
        raise NotImplementedError(
            f'{self.__class__.__name__} requires positive triple embeddings; '
            'use compute_kge_loss with positive_sample and mode.'
        )

class KGAULoss(BaseKGAULoss):
    '''L = alignment_loss + Avg(uniformity_loss)_terms + regularization'''
    def compute_alignment(self, query_e, target_e, relation_idx=None, model=None):
        dist = self._pairwise_distance(query_e, target_e, model)
        return self._compute_alignment_term(dist, relation_idx, model, margin=0.0).mean()

    def compute_uniformity(self, embeddings, space: MatrixSpace = None):
        uniform_t = getattr(self.args, 'uniform_t', 4)
        return chunked_pairwise_uniformity(
            embeddings, uniform_t=uniform_t, pair_chunk_size=self._pair_chunk_size(),
            space=space,
        )


class KGmAULoss(BaseKGAULoss):
    '''L = margin_alignment_loss + Avg(uniformity_loss)_terms + regularization'''
    def compute_alignment(self, query_e, target_e, relation_idx=None, model=None):
        align_margin = getattr(self.args, 'align_margin', 0.0)
        dist = self._pairwise_distance(query_e, target_e, model)
        return self._compute_alignment_term(dist, relation_idx, model, margin=align_margin).mean()

    def compute_uniformity(self, embeddings, space: MatrixSpace = None):
        uniform_t = getattr(self.args, 'uniform_t', 4)
        return chunked_pairwise_uniformity(
            embeddings, uniform_t=uniform_t, pair_chunk_size=self._pair_chunk_size(),
            space=space,
        )


class KGmAmULoss(BaseKGAULoss):
    '''L = margin_alignment_loss + Avg(soft_margin_uniformity)_terms + regularization'''
    def compute_alignment(self, query_e, target_e, relation_idx=None, model=None):
        align_margin = getattr(self.args, 'align_margin', 0.0)
        dist = self._pairwise_distance(query_e, target_e, model)
        return self._compute_alignment_term(dist, relation_idx, model, margin=align_margin).mean()

    def compute_uniformity(self, embeddings, space: MatrixSpace = None):
        uniform_t = getattr(self.args, 'uniform_t', 4)
        uniform_margin = getattr(self.args, 'uniform_margin', 2.0)
        return chunked_pairwise_margin_uniformity(
            embeddings, uniform_margin=uniform_margin, uniform_t=uniform_t,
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
        self.qs_temp = float(getattr(args, 'qs_temp', 1.0))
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


    def _weighted_mean(self, loss, subsampling_weight):
            if subsampling_weight is None:
                return loss.mean()
            return weighted_mean(loss, subsampling_weight, getattr(self.args, 'uni_weight', False))
            
    def compute_alignment(self, query_e, target_e, relation_idx=None, model=None):
        dist = self._pairwise_distance(query_e, target_e, model)
        if self.use_act_in_loss and model is not None:
            dist = model._apply_score_activation(dist, force_act=True)
        return dist.pow(self.align_power).mean() if self.align_power != 1 else dist.mean()

    def compute_uniformity(self, embeddings, space: MatrixSpace = None):
        uniform_t = getattr(self.args, 'uniform_t', 4)
        return chunked_pairwise_uniformity(embeddings, uniform_t=uniform_t, pair_chunk_size=self._pair_chunk_size(), space=space)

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

        if _QS_ENTITY_LOG1M_P_SINGLE is None or _QS_ENTITY_NENTITY != int(nentity):
            raise RuntimeError(
                "qs_approx_mode='in_batch_random' với qs_use_log_q=True cần gọi "
                "set_qs_entity_stats(train_triples, nentity) trước khi train."
            )
        if _QS_ENTITY_LOG1M_P_SINGLE.device != device:
            _QS_ENTITY_LOG1M_P_SINGLE = _QS_ENTITY_LOG1M_P_SINGLE.to(device)

        eff_b = max(int(positive_sample.size(0)) - 1, 1)
        p_b = -torch.expm1(eff_b * _QS_ENTITY_LOG1M_P_SINGLE[cand_ids])  # float64 [C]
        if num_random > 0:
            p_r = 1.0 if nentity <= 1 else -math.expm1(num_random * math.log1p(-1.0 / float(nentity)))
        else:
            p_r = 0.0
        q_prob = (p_b + p_r - p_b * p_r).clamp_min(1e-12)
        log_q = torch.log(q_prob).to(dtype=torch.float32)  # [C], <= 0
        return cand_ids, log_q

    def compute_qs_uniformity(self, positive_sample, model, mode,
        pos_label_idx=None, pos_energy=None, subsampling_weight=None
    ):
        batch_size = positive_sample.size(0)
        m = max(1, int(round(batch_size * self.qs_sample_ratio)))
        perm = self._sample_query_indices(
            batch_size, m, positive_sample.device, positive_sample, model, pos_energy=pos_energy
        )
        sampled_triples = positive_sample[perm]  # [M, 3]
        batch_mode = 'head-batch' if mode == 'head-batch' else 'tail-batch'

        use_approx = (self.qs_approx_mode == 'in_batch_random')
        if use_approx:
            cand_ids, log_q = self._sample_qs_candidates(
                positive_sample=positive_sample,
                nentity=model.nentity,
                num_random=self.qs_num_random_entities,
                device=positive_sample.device,
            )
            energies = model.compute_energy_for_entities(
                sampled_triples,
                cand_ids,
                mode=batch_mode,
                use_act=self.use_act_in_loss,
                chunk_size=self.qs_entity_chunk_size,
            )  # [M, C]
            scaled_logits = -energies / self.qs_temp
            if log_q is not None:
                scaled_logits = scaled_logits - log_q.to(dtype=scaled_logits.dtype).unsqueeze(0)
            cand_size = int(cand_ids.numel())
        else:
            cand_ids = None
            energies = model.compute_energy_all_entities(
                sampled_triples,
                mode=batch_mode,
                use_act=self.use_act_in_loss,
                chunk_size=self.qs_entity_chunk_size,
            )  # [M, nentity]
            scaled_logits = -energies / self.qs_temp
            cand_size = int(energies.size(1))

        if self.qs_exclude_pos:
            scaled_logits = scaled_logits.clone()
            target_col = 0 if batch_mode == 'head-batch' else 2

            if use_approx:
                if pos_label_idx is not None:
                    sampled_pos_idx = pos_label_idx[perm]  # [M, max_k], pad bằng -1
                    valid = sampled_pos_idx >= 0
                    if valid.any():
                        row_idx = (
                            torch.arange(m, device=positive_sample.device)
                            .unsqueeze(1)
                            .expand_as(sampled_pos_idx)
                        )
                        pos_e = sampled_pos_idx[valid].long()
                        col = torch.searchsorted(cand_ids, pos_e)
                        col_safe = col.clamp_max(cand_size - 1)
                        hit = (col < cand_size) & (cand_ids[col_safe] == pos_e)
                        scaled_logits[row_idx[valid][hit], col_safe[hit]] = float('-inf')
                else:
                    row_idx = torch.arange(m, device=positive_sample.device)
                    pos_targets = sampled_triples[:, target_col].long()
                    col = torch.searchsorted(cand_ids, pos_targets)
                    col_safe = col.clamp_max(cand_size - 1)
                    hit = (col < cand_size) & (cand_ids[col_safe] == pos_targets)
                    scaled_logits[row_idx[hit], col_safe[hit]] = float('-inf')
            else:
                if pos_label_idx is not None:
                    sampled_pos_idx = pos_label_idx[perm]  # [M, max_k], pad bằng -1
                    valid = sampled_pos_idx >= 0
                    if valid.any():
                        row_idx = (
                            torch.arange(m, device=positive_sample.device)
                            .unsqueeze(1)
                            .expand_as(sampled_pos_idx)
                        )
                        scaled_logits[row_idx[valid], sampled_pos_idx[valid]] = float('-inf')
                else:
                    row_idx = torch.arange(m, device=positive_sample.device)
                    pos_targets = sampled_triples[:, target_col]
                    scaled_logits[row_idx, pos_targets] = float('-inf')

            # Phòng ngừa hàng suy biến toàn bộ ứng viên bị mask (-inf -> NaN)
            all_masked = torch.isneginf(scaled_logits).all(dim=-1)
            if all_masked.any():
                if use_approx:
                    keep = ~all_masked
                    if not keep.any():
                        return energies.new_zeros(()), cand_size
                    scaled_logits = scaled_logits[keep]
                    perm = perm[keep]
                else:
                    pos_targets = sampled_triples[all_masked, target_col]
                    scaled_logits[all_masked, pos_targets] = (
                        -energies[all_masked, pos_targets] / self.qs_temp
                    )

        lse = torch.logsumexp(scaled_logits, dim=-1)  # [M']
        sampled_weights = (
            subsampling_weight.view(-1)[perm] if subsampling_weight is not None else None
        )
        return self._weighted_mean(self.qs_temp * lse, sampled_weights), cand_size

    def calculate_loss(self, head, relation, tail, model, mode,
        relation_idx=None, positive_sample=None, pos_label_idx=None,
        subsampling_weight=None,
    ):
        zero = head.new_zeros(())
        pos_energy = None

        # 1. Alignment Loss bậc p trên năng lượng mô hình E(h, r, t) + subsampling_weight
        if self.align_weight > 0.0:
            if positive_sample is not None:
                pos_energy = model.compute_energy(
                    positive_sample, mode='single', use_act=self.use_act_in_loss
                ).view(-1)
                per_sample_align = (
                    pos_energy.pow(self.align_power)
                    if self.align_power != 1
                    else pos_energy
                )
                align_loss = self._weighted_mean(per_sample_align, subsampling_weight)
            else:
                query_e = model.query_encoder(head, relation, tail, mode=mode)
                target_e = model.target_encoder(tail, head=head, relation=relation, mode=mode)
                align_loss = self.compute_alignment(
                    query_e, target_e, relation_idx=relation_idx, model=model
                )
        else:
            align_loss = zero

        # 2. KGAU Uniformity (3 gammas q / y / e) - tự bỏ qua nếu gamma == 0
        need_kgau_unif = any(
            getattr(self.args, gamma_key, 0.0) > 0.0
            for _, gamma_key in KGAU_UNIFORM_TERMS
        )
        if need_kgau_unif:
            query_e = model.query_encoder(head, relation, tail, mode=mode)
            target_e = model.target_encoder(tail, head=head, relation=relation, mode=mode)
            uniform_loss_sum, _, uniform_log = self._compute_uniform_terms(
                head, relation, tail, query_e, target_e, model
            )
        else:
            uniform_loss_sum = zero
            uniform_log = {}

        # 3. Query Sampling Uniformity (Geometry-First Warm-up + In-Batch/Random LSE)
        use_qs_warmup = getattr(self.args, 'qs_warmup_schedule', False)
        epoch = getattr(self.args, 'current_epoch', 0)
        qs_warmup_mult = get_qs_gamma_schedule_mult(self.args, epoch) if use_qs_warmup else 1.0
        qs_gamma_eff = self.qs_gamma * qs_warmup_mult
        qs_cand_size = 0

        if qs_gamma_eff > 0.0:
            if positive_sample is None:
                raise ValueError('KGAUQSLoss requires positive_sample when qs_gamma > 0.')
            qs_unif, qs_cand_size = self.compute_qs_uniformity(
                positive_sample, model, mode,
                pos_label_idx=pos_label_idx,
                pos_energy=pos_energy,
                subsampling_weight=subsampling_weight,
            )
        else:
            qs_unif = zero

        loss = (
            self.align_weight * align_loss
            + uniform_loss_sum
            + qs_gamma_eff * qs_unif
        )

        regularization_term, regularization_log = regularization(
            model, self.args.regularization_coeff, p=self.args.regularization_p
        )
        if regularization_term is not None:
            loss = loss + regularization_term

        log = {
            **regularization_log,
            **uniform_log,
            'align_loss': align_loss.item(),
            'uniform_loss': uniform_loss_sum.item(),
            'qs_uniform': qs_unif.item(),
            'qs_cand_size': float(qs_cand_size),
            'loss': loss.item(),
        }
        if use_qs_warmup:
            log['qs_gamma_eff'] = float(qs_gamma_eff)
        return loss, log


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
            raise ValueError(
                '{} requires positive_sample and mode'.format(loss_name.upper())
            )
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
            head, relation, tail, model, mode,
            relation_idx=positive_sample[:, 1]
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