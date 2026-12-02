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

import torch
import torch.nn as nn
import torch.nn.functional as F

from .space import HyperbolicSpace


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


KGAU_FAMILY_LOSSES = ('kgau', 'kgmau', 'kgmamu')

def is_kgau_family_loss(args):
    return getattr(args, 'loss', '') in KGAU_FAMILY_LOSSES


def is_learnable_kgau_gammas(args):
    return is_kgau_family_loss(args) and getattr(args, 'learnable_kgau_gammas', False)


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


def _normalized_sqdist_block(xi, xj):
    '''||a-b||^2 for L2-normalized rows via 2 - 2 a·b. Shape [Ci, Cj].'''
    return (2.0 - 2.0 * (xi @ xj.transpose(0, 1))).clamp_min(0)


def chunked_pairwise_uniformity(x, uniform_t=4, pair_chunk_size=0, is_hyperbolic=False, c=1.0,):
    '''
    Exact Wang-Isola uniformity: log(mean_{i<j} exp(-t * d(x_i, x_j)^2)).
    Uses Poincaré geodesic squared distance when is_hyperbolic=True,
    and L2-normalized spherical squared distance otherwise.
    '''
    if is_hyperbolic:
        sqrt_c = c ** 0.5 if isinstance(c, (int, float)) else torch.sqrt(c.clamp_min(1e-15))
        x = HyperbolicSpace.normalize(x, maxnorm=(1.0 - 1e-5) / sqrt_c)
    else:
        x = F.normalize(x, dim=-1)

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
            if is_hyperbolic:
                sq = HyperbolicSpace.pairwise_sqdist(xi, xj, c=c)
            else:
                sq = _normalized_sqdist_block(xi, xj)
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


def chunked_pairwise_margin_uniformity(x, uniform_margin=2.0, uniform_t=4, pair_chunk_size=0, is_hyperbolic=False, c=1.0,):
    '''
    Exact soft-margin uniformity:
    log(mean_{i<j} exp(t * ReLU(m - d(x_i, x_j)^2))).
    '''
    if is_hyperbolic:
        sqrt_c = c ** 0.5 if isinstance(c, (int, float)) else torch.sqrt(c.clamp_min(1e-15))
        x = HyperbolicSpace.normalize(x, maxnorm=(1.0 - 1e-5) / sqrt_c)
    else:
        x = F.normalize(x, dim=-1)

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
            if is_hyperbolic:
                sq = HyperbolicSpace.pairwise_sqdist(xi, xj, c=c)
            else:
                sq = _normalized_sqdist_block(xi, xj)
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


class UniGammaController(object):
    def __init__(self, args):
        self.args = args

    def active_terms(self):
        active = []
        for term_key, gamma_key in KGAU_UNIFORM_TERMS:
            if getattr(self.args, gamma_key, 0.0) > 0:
                active.append(term_key)
        return active

    def gamma_init(self, term_key):
        gamma_key = KGAU_GAMMA_KEY_BY_TERM[term_key]
        return getattr(self.args, gamma_key, 0.0)

    def schedule_mult(self, epoch):
        if not getattr(self.args, 'gamma_linear_schedule', False):
            return 1.0
        start_epoch = getattr(self.args, 'gamma_schedule_start_epoch', 0)
        span = getattr(self.args, 'gamma_schedule_epochs', 0) or getattr(self.args, 'epochs', 1)
        if span <= 0:
            return 1.0
        progress = float(epoch - start_epoch) / float(span)
        progress = max(0.0, min(1.0, progress))
        end_mult = getattr(self.args, 'gamma_schedule_end', 0.1)
        return 1.0 + progress * (end_mult - 1.0)

    def effective_gamma(self, model, term_key, epoch):
        if not hasattr(model, 'kgau_log_gamma_adj'):
            self.ensure_model_params(model)
        gamma_init = self.gamma_init(term_key)
        schedule = self.schedule_mult(epoch)
        log_adj = torch.clamp(model.kgau_log_gamma_adj[term_key], max=0.0)
        return gamma_init * schedule * torch.exp(log_adj)

    def ensure_model_params(self, model):
        if hasattr(model, 'kgau_log_gamma_adj'):
            return
        active = self.active_terms()
        if not active:
            return
        device = model.entity_embedding.device
        model.kgau_log_gamma_adj = nn.ParameterDict({
            term_key: nn.Parameter(torch.zeros((), device=device))
            for term_key in active
        })

    def clamp_log_gammas(self, model):
        for param in model.kgau_log_gamma_adj.parameters():
            param.data.clamp_(max=0.0)

    def log_effective_gammas(self, model, epoch):
        log = {}
        for term_key in self.active_terms():
            eff = self.effective_gamma(model, term_key, epoch)
            if isinstance(eff, torch.Tensor):
                log['uniform_gamma_eff_{}'.format(term_key)] = eff.item()
            else:
                log['uniform_gamma_eff_{}'.format(term_key)] = float(eff)
        return log


def update_kgau_gamma_schedule(args):
    if not is_learnable_kgau_gammas(args):
        return 1.0
    controller = UniGammaController(args)
    epoch = getattr(args, 'current_epoch', 0)
    args.au_schedule_mult = controller.schedule_mult(epoch)
    return args.au_schedule_mult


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

    if is_learnable_kgau_gammas(args):
        # ĐẢM BẢO khởi tạo các learnable parameters TRƯỚC khi optimizer thu thập params
        UniGammaController(args).ensure_model_params(model)

    gamma_lr = getattr(args, 'log_kgau_gamma_lr', None) or lr
    rel_ratio_lr = getattr(args, 'rel_ratio_lr', None) or (0.05 * lr)

    embedding_params = []
    gamma_params = []
    rel_ratio_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith('kgau_log_gamma_adj.'):
            gamma_params.append(param)
        elif name == 'raw_rel_ratio':
            rel_ratio_params.append(param)
        else:
            embedding_params.append(param)

    param_groups = [{'params': embedding_params, 'lr': lr, 'name': 'embeddings'}]
    if gamma_params:
        param_groups.append({'params': gamma_params, 'lr': gamma_lr, 'name': 'gamma'})
    if rel_ratio_params:
        param_groups.append({'params': rel_ratio_params, 'lr': rel_ratio_lr, 'name': 'rel_ratio'})

    return OptClass(param_groups)


def set_optimizer_learning_rates(optimizer, lr, gamma_lr=None, rel_ratio_lr=None):
    for group in optimizer.param_groups:
        g_name = group.get('name', 'embeddings')
        if g_name == 'gamma':
            group['lr'] = gamma_lr if gamma_lr is not None else lr
        elif g_name == 'rel_ratio':
            group['lr'] = rel_ratio_lr if rel_ratio_lr is not None else (0.05 * lr)
        else:
            group['lr'] = lr


class BaseKGAULoss(KGELoss):
    '''
    Base class for KGAU family losses. 
    Handles uniform terms computation, logging, and regularization.
    Subclasses must implement `compute_alignment` and `compute_uniformity`.
    '''
    def _is_hyperbolic(self, model):
        if model is None:
            return False
        scorer = getattr(model, 'kge_scorer', None)
        return getattr(scorer, 'space', None) is HyperbolicSpace or getattr(model, 'model_name', '') in ('MuRP', 'AttH')

    def _get_curvature(self, model):
        scorer = getattr(model, 'kge_scorer', None)
        return getattr(scorer, 'c', 1.0)

    def _pairwise_distance(self, query_e, target_e, model):
        if self._is_hyperbolic(model):
            c = self._get_curvature(model)
            sqrt_c = c ** 0.5 if isinstance(c, (int, float)) else torch.sqrt(c.clamp_min(1e-15))
            maxnorm = (1.0 - 1e-5) / sqrt_c
            q_h = HyperbolicSpace.normalize(query_e, maxnorm=maxnorm)
            t_h = HyperbolicSpace.normalize(target_e, maxnorm=maxnorm)
            return HyperbolicSpace.geodesic_distance(q_h, t_h, c=c)
        x, y = F.normalize(query_e, dim=-1), F.normalize(target_e, dim=-1)
        return F.pairwise_distance(x, y, p=2, eps=1e-8)

    def compute_alignment(self, query_e, target_e, relation_idx=None, model=None):
        raise NotImplementedError

    def _apply_rel_ratio(self, align_term, relation_idx, model):
        if getattr(model, 'use_rel_ratio', False) and relation_idx is not None:
            c_r = model.get_rel_ratio(relation_idx)  # [B]
            return c_r * align_term
        return align_term

    def _has_active_score_activation(self, model):
        return (
            model is not None
            and hasattr(model, 'has_active_score_activation')
            and model.has_active_score_activation()
        )

    def _activate_distance(self, dist, relation_idx, model):
        if getattr(model, 'use_rel_ratio', False) and relation_idx is not None:
            dist = model.get_rel_ratio(relation_idx) * dist
        return model.score_activation(dist)

    def compute_uniformity(self, embeddings, is_hyperbolic=False, c=1.0):
        raise NotImplementedError

    def _pair_chunk_size(self):
        return int(getattr(self.args, 'uniform_pair_chunk_size', 256) or 0)

    def _compute_uniform_terms(self, head, relation, tail, query_e, target_e, model):
        uniform_loss_sum = query_e.new_zeros(())
        uniform_count = 0
        uniform_log = {}
        epoch = getattr(self.args, 'current_epoch', 0)
        learnable = is_learnable_kgau_gammas(self.args)
        controller = UniGammaController(self.args) if learnable else None
        is_hyp = self._is_hyperbolic(model)
        c = self._get_curvature(model)

        for term_key, gamma_key in KGAU_UNIFORM_TERMS:
            gamma_init = getattr(self.args, gamma_key, 0.0)
            if gamma_init <= 0:
                continue
            embeddings = get_kgau_uniform_embeddings(
                head, relation, tail, query_e, target_e, term_key,
            )
            if is_hyp and getattr(model, 'model_name', '') == 'AttH' and term_key in ('head', 'tail', 'entity'):
                embeddings = HyperbolicSpace.expmap0(embeddings, c=c)
            
            # Dynamic dispatch to the specific uniformity calculation of the subclass
            uniform_val = self.compute_uniformity(embeddings, is_hyperbolic=is_hyp, c=c)
            
            if learnable:
                gamma_weight = controller.effective_gamma(model, term_key, epoch)
            else:
                gamma_weight = gamma_init
                
            uniform_loss_sum = uniform_loss_sum + gamma_weight * uniform_val
            uniform_count += 1
            
            # Standardize logging keys across all KGAU variants for easier metric tracking
            uniform_log['uniform_{}'.format(term_key)] = uniform_val.item()
            if learnable:
                eff_item = (
                    gamma_weight.item()
                    if isinstance(gamma_weight, torch.Tensor)
                    else float(gamma_weight)
                )
                uniform_log['uniform_gamma_eff_{}'.format(term_key)] = eff_item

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

        rel_ratio_log = {}
        if getattr(model, 'use_rel_ratio', False):
            c_r_all = model.get_all_rel_ratios()
            rel_ratio_reg_coeff = getattr(self.args, 'rel_ratio_reg_coeff', 0.1)
            if rel_ratio_reg_coeff > 0:
                rel_ratio_reg = rel_ratio_reg_coeff * (c_r_all - 1.0).pow(2).mean()
                loss = loss + rel_ratio_reg
                rel_ratio_log['rel_ratio_reg'] = rel_ratio_reg.item()
            with torch.no_grad():
                rel_ratio_log['c_r_min'] = c_r_all.min().item()
                rel_ratio_log['c_r_max'] = c_r_all.max().item()

        log = {
            **regularization_log,
            **uniform_log,
            **rel_ratio_log,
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
        align_alpha = getattr(self.args, 'align_alpha', 2.0)
        dist = self._pairwise_distance(query_e, target_e, model)
        if self._has_active_score_activation(model):
            act_dist = self._activate_distance(dist, relation_idx, model)
            align_term = act_dist.pow(2) if getattr(self.args, 'act_pos_square', False) else act_dist
            return align_term.mean()
        align_term = dist.pow(align_alpha)
        return self._apply_rel_ratio(align_term, relation_idx, model).mean()

    def compute_uniformity(self, embeddings, is_hyperbolic=False, c=1.0):
        uniform_t = getattr(self.args, 'uniform_t', 4)
        return chunked_pairwise_uniformity(
            embeddings, uniform_t=uniform_t, pair_chunk_size=self._pair_chunk_size(),
            is_hyperbolic=is_hyperbolic, c=c,
        )


class KGmAULoss(BaseKGAULoss):
    '''L = margin_alignment_loss + Avg(uniformity_loss)_terms + regularization'''
    def compute_alignment(self, query_e, target_e, relation_idx=None, model=None):
        align_margin = getattr(self.args, 'align_margin', 0.0)
        dist = self._pairwise_distance(query_e, target_e, model)
        if self._has_active_score_activation(model):
            act_dist = self._activate_distance(dist, relation_idx, model)
            shifted = F.relu(act_dist - align_margin)
            align_term = shifted.pow(2) if getattr(self.args, 'act_pos_square', False) else shifted
            return align_term.mean()
        align_term = F.relu(dist - align_margin).pow(2)
        return self._apply_rel_ratio(align_term, relation_idx, model).mean()

    def compute_uniformity(self, embeddings, is_hyperbolic=False, c=1.0):
        uniform_t = getattr(self.args, 'uniform_t', 4)
        return chunked_pairwise_uniformity(
            embeddings, uniform_t=uniform_t, pair_chunk_size=self._pair_chunk_size(),
            is_hyperbolic=is_hyperbolic, c=c,
        )


class KGmAmULoss(BaseKGAULoss):
    '''L = margin_alignment_loss + Avg(soft_margin_uniformity)_terms + regularization'''
    def compute_alignment(self, query_e, target_e, relation_idx=None, model=None):
        align_margin = getattr(self.args, 'align_margin', 0.0)
        dist = self._pairwise_distance(query_e, target_e, model)
        if self._has_active_score_activation(model):
            act_dist = self._activate_distance(dist, relation_idx, model)
            shifted = F.relu(act_dist - align_margin)
            align_term = shifted.pow(2) if getattr(self.args, 'act_pos_square', False) else shifted
            return align_term.mean()
        align_term = F.relu(dist - align_margin).pow(2)
        return self._apply_rel_ratio(align_term, relation_idx, model).mean()

    def compute_uniformity(self, embeddings, is_hyperbolic=False, c=1.0):
        uniform_t = getattr(self.args, 'uniform_t', 4)
        uniform_margin = getattr(self.args, 'uniform_margin', 2.0)
        return chunked_pairwise_margin_uniformity(
            embeddings, uniform_margin=uniform_margin, uniform_t=uniform_t,
            pair_chunk_size=self._pair_chunk_size(),
            is_hyperbolic=is_hyperbolic, c=c,
        )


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
        return get_loss(args).calculate_loss(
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
