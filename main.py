import argparse
import json
import logging
import os
import random
import time
from datetime import datetime

import numpy as np
import torch
from tqdm import tqdm

try:
    from code.activation import get_score_activation
    from code.space import build_space
    from code.model import KGEModel, resolve_score_mode
    from code.loss import (
        UniGammaController,
        build_training_optimizer,
        is_kgau_family_loss,
        is_learnable_kgau_gammas,
        set_optimizer_learning_rates,
        update_kgau_gamma_schedule,
    )
    from code.strategy import get_strategy, resolve_strategy_name
except ImportError:
    from activation import get_score_activation
    from space import build_space
    from model import KGEModel, resolve_score_mode
    from loss import (
        UniGammaController,
        build_training_optimizer,
        is_kgau_family_loss,
        is_learnable_kgau_gammas,
        set_optimizer_learning_rates,
        update_kgau_gamma_schedule,
    )
    from strategy import get_strategy, resolve_strategy_name


def steps_per_epoch(num_train_triples, batch_size):
    batches = (num_train_triples + batch_size - 1) // batch_size
    return 2 * batches


def parse_args(args=None):
    # =========================================================================
    # PASS 1: Quét tìm file config JSON trước
    # =========================================================================
    conf_parser = argparse.ArgumentParser(add_help=False)
    conf_parser.add_argument(
        'config_file', nargs='?', type=str, default=None,
        help='Đường dẫn đến file cấu hình JSON (Ví dụ: configs/ComplEx128_WN18RR_kgau4_100e.json)'
    )

    known_args, remaining_argv = conf_parser.parse_known_args(args)

    defaults = {}
    if known_args.config_file and known_args.config_file.endswith('.json'):
        with open(known_args.config_file, 'r') as fjson:
            defaults = json.load(fjson)

    # =========================================================================
    # PASS 2: Khởi tạo parser chính và nạp thông số
    # =========================================================================
    parser = argparse.ArgumentParser(
        description='Training and Testing Knowledge Graph Embedding Models',
        parents=[conf_parser]
    )

    parser.add_argument('--no_cuda', action='store_true', help='Ép không dùng GPU (Mặc định tự động dùng GPU nếu có)')

    parser.add_argument('--do_train', action='store_true')
    parser.add_argument('--do_valid', action='store_true')
    parser.add_argument('--do_test', action='store_true')

    parser.add_argument('--countries', action='store_true', help='Use Countries S1/S2/S3 datasets')
    parser.add_argument('--regions', type=int, nargs='+', default=None, help='Region Id for Countries S1/S2/S3 datasets')

    parser.add_argument('--data_path', type=str, default=None)
    parser.add_argument('--model', default='TransE', type=str)
    parser.add_argument('-de', '--double_entity_embedding', action='store_true')
    parser.add_argument('-dr', '--double_relation_embedding', action='store_true')

    # Unified MatrixSpace parameters
    parser.add_argument('--space_block_size', type=int, default=None, choices=[1, 2, 4],
                        help='Algebraic block size k: 1 (Real), 2 (Complex), 4 (Quaternion)')
    parser.add_argument('--space_curvature', type=float, default=None,
                        help='Constant manifold curvature kappa: <0 (Hyperbolic), 0 (Flat), >0 (Spherical)')
    parser.add_argument('--space_norm_mode', type=str, default=None, choices=['global', 'block'],
                        help='Manifold normalization mode: global or per-block')
    parser.add_argument('--space_dist_mode', type=str, default=None,
                        choices=['geodesic', 'squared_geodesic', 'l1', 'block_l2'],
                        help='Distance metric mode inside MatrixSpace')
    parser.add_argument('--curvature', type=float, default=1.0,
                        help='Positive curvature magnitude c=|kappa| for hyperbolic models when space_curvature is unset')

    parser.add_argument('-n', '--negative_sample_size', default=128, type=int)
    parser.add_argument('--negative_chunk_size', default=256, type=int, help='Max negatives scored per chunk')
    parser.add_argument('-d', '--dim', default=500, type=int)
    parser.add_argument('-g', '--margin_gamma', default=12.0, type=float)
    parser.add_argument('-adv', '--negative_adversarial_sampling', action='store_true')
    parser.add_argument('-a', '--adversarial_temperature', default=1.0, type=float)

    parser.add_argument('--strategy', default=None, type=str,
                        choices=['uniform', 'bernoulli', 'selfadv', 'kbgan', '1vsall', 'kvsall', 'kgau'],
                        help='Training strategy. Include "kbgan" for adversarial sampling via Generator.')

    # Args cho Value / Triple Classification
    parser.add_argument('--triple_classification', action='store_true',
                        help='Evaluate on Value / Triple Classification task')
    parser.add_argument('--threshold_mode', default='relation', type=str, choices=['global', 'relation'],
                        help='Threshold search mode for Triple Classification')
    parser.add_argument('--generator_checkpoint', default=None, type=str,
                        help='Path to the pre-trained KGE generator checkpoint (required if strategy=kbgan)')

    parser.add_argument('-b', '--batch_size', default=1024, type=int)
    parser.add_argument('-r', '--regularization_coeff', default=0.0, type=float)
    parser.add_argument('-rp', '--regularization_p', default=3, type=int)
    parser.add_argument('--norm_p', default=None, type=float,
                        help='Norm p for Lp distance/normalization override (default: None)')
    parser.add_argument('--use_rel_ratio', action='store_true',
                        help='Use learnable relation-specific scalar c_r')
    parser.add_argument('--rel_ratio_lr', type=float, default=None)
    parser.add_argument('--rel_ratio_reg_coeff', type=float, default=0.1)

    # Score activation parameters
    parser.add_argument('--score_activation', type=str, default='none',
                        choices=['none', 'hanon', 'halin', 'xex', 'arctanh', 'temp', 'relu_shift'])
    parser.add_argument('--act_beta', type=float, default=3.0)
    parser.add_argument('--act_gamma', type=float, default=10.0)
    parser.add_argument('--act_midpoint', type=float, default=1.0)
    parser.add_argument('--act_temp', type=float, default=0.5)
    parser.add_argument('--act_margin', type=float, default=0.0)
    parser.add_argument('--act_scale', type=float, default=2.1)
    parser.add_argument('--act_train_only', action='store_true', default=True)
    parser.add_argument('--no_act_train_only', action='store_false', dest='act_train_only')
    parser.add_argument('--act_in_loss', action='store_true', default=False,
                        help='Apply score_activation inside KGAU alignment loss (default: False)')
    parser.add_argument('--no_act_in_loss', action='store_false', dest='act_in_loss')
    parser.add_argument('--act_align_pow', type=float, default=1.0,
                        help='Exponent on activated distance in KGAU alignment')
    parser.add_argument('--act_align_weight', type=float, default=1.0,
                        help='Scale weight compensating activation slope in KGAU alignment loss')

    parser.add_argument('--test_batch_size', default=4, type=int)
    parser.add_argument('--uni_weight', action='store_true')

    parser.add_argument('-lr', '--learning_rate', default=0.0001, type=float)
    parser.add_argument('-init', '--init_checkpoint', default=None, type=str)

    parser.add_argument('--optimizer', default='Adam', type=str,
                        help='Optimizer options: Adam, Adagrad, SGD, radam (RiemannianAdam), rsgd (RiemannianSGD)')
    parser.add_argument('-save', '--save_path', default=None, type=str)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--warm_up_epochs', default=None, type=int)
    parser.add_argument('--log_epochs', default=1, type=int)

    parser.add_argument('--loss', default='sans', type=str,
                        choices=['se', 'hinge', 'bce', 'mr', 'bpr', 'ce', 'sans', 'kgau', 'kgmau', 'kgmamu'])

    # KGAU family parameters
    parser.add_argument('--align_margin', default=0.0, type=float)
    parser.add_argument('--align_alpha', default=2.0, type=float)
    parser.add_argument('--uniform_margin', default=2.0, type=float)
    parser.add_argument('--uniform_t', default=4, type=float)
    parser.add_argument('--uniform_pair_chunk_size', default=256, type=int)
    parser.add_argument('--uniform-gamma-q', dest='uniform_gamma_q', default=1.0, type=float)
    parser.add_argument('--uniform-gamma-y', dest='uniform_gamma_y', default=1.0, type=float)
    parser.add_argument('--uniform-gamma-e', dest='uniform_gamma_e', default=0.0, type=float)

    parser.add_argument('--learnable_kgau_gammas', action='store_true')
    parser.add_argument('--log_kgau_gamma_lr', default=None, type=float)
    parser.add_argument('--gamma_linear_schedule', action='store_true')
    parser.add_argument('--gamma_schedule_end', default=0.1, type=float)
    parser.add_argument('--gamma_schedule_start_epoch', default=0, type=int)
    parser.add_argument('--gamma_schedule_epochs', default=0, type=int)

    parser.add_argument('--nentity', type=int, default=0, help='DO NOT MANUALLY SET')
    parser.add_argument('--nrelation', type=int, default=0, help='DO NOT MANUALLY SET')
    parser.add_argument('--seed', default=42, type=int)

    # =========================================================================
    # Áp dụng Defaults từ JSON và Parse CLI args để đè lên
    # =========================================================================
    parser.set_defaults(**defaults)
    parsed_args = parser.parse_args(remaining_argv)
    parsed_args.config_file = known_args.config_file

    # 1. Tự động nhận diện GPU
    parsed_args.cuda = (not parsed_args.no_cuda) and torch.cuda.is_available()

    # 2. Tự động kích hoạt train/valid/test nếu chạy bằng file config JSON
    if known_args.config_file:
        if not (parsed_args.do_train or parsed_args.do_valid or parsed_args.do_test):
            parsed_args.do_train = True
            parsed_args.do_valid = True
            parsed_args.do_test = True

    # 3. Tự động gán save_path vào thư mục outputs/ với timestamp
    if parsed_args.do_train and parsed_args.save_path is None:
        if known_args.config_file:
            config_name = os.path.basename(known_args.config_file).replace('.json', '')
        else:
            config_name = "main_cli"
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        parsed_args.save_path = os.path.join('outputs', f"{config_name}_{timestamp}")

    return parsed_args


def override_config(args):
    '''Override model, MatrixSpace, and data configuration from checkpoint config.json.'''
    with open(os.path.join(args.init_checkpoint, 'config.json'), 'r') as fjson:
        argparse_dict = json.load(fjson)

    args.countries = argparse_dict.get('countries', False)
    if args.data_path is None:
        args.data_path = argparse_dict['data_path']
    args.model = argparse_dict['model']
    args.double_entity_embedding = argparse_dict['double_entity_embedding']
    args.double_relation_embedding = argparse_dict['double_relation_embedding']
    args.dim = argparse_dict['dim']
    args.test_batch_size = argparse_dict.get('test_batch_size', 4)
    args.norm_p = argparse_dict.get('norm_p', None)

    args.space_block_size = argparse_dict.get('space_block_size', None)
    args.space_curvature = argparse_dict.get('space_curvature', None)
    args.space_norm_mode = argparse_dict.get('space_norm_mode', None)
    args.space_dist_mode = argparse_dict.get('space_dist_mode', None)
    args.curvature = argparse_dict.get('curvature', 1.0)

    args.use_rel_ratio = argparse_dict.get('use_rel_ratio', False)
    args.score_activation = argparse_dict.get('score_activation', 'none')
    args.act_beta = argparse_dict.get('act_beta', 3.0)
    args.act_gamma = argparse_dict.get('act_gamma', 10.0)
    args.act_midpoint = argparse_dict.get('act_midpoint', 1.0)
    args.act_temp = argparse_dict.get('act_temp', 0.5)
    args.act_margin = argparse_dict.get('act_margin', 0.0)
    args.act_scale = argparse_dict.get('act_scale', 2.1)
    args.act_train_only = argparse_dict.get('act_train_only', True)
    args.act_in_loss = argparse_dict.get('act_in_loss', False)
    args.act_align_pow = argparse_dict.get('act_align_pow', 1.0)
    args.act_align_weight = argparse_dict.get('act_align_weight', 1.0)


def save_model(model, optimizer, save_variable_list, args, checkpoint_name='checkpoint'):
    '''Save model/optimizer checkpoints, config.json, and numpy embedding arrays.'''
    with open(os.path.join(args.save_path, 'config.json'), 'w') as fjson:
        json.dump(vars(args), fjson, indent=4)

    torch.save({
        **save_variable_list,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }, os.path.join(args.save_path, checkpoint_name))

    np.save(
        os.path.join(args.save_path, 'entity_embedding'),
        model.entity_embedding.detach().cpu().numpy(),
    )
    np.save(
        os.path.join(args.save_path, 'relation_embedding'),
        model.relation_embedding.detach().cpu().numpy(),
    )


def clone_model_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def read_triple(file_path, entity2id, relation2id):
    '''Read triples and map them into ids.'''
    triples = []
    with open(file_path) as fin:
        for line in fin:
            h, r, t = line.strip().split('\t')
            triples.append((entity2id[h], relation2id[r], entity2id[t]))
    return triples


def set_logger(args):
    '''Write logs to a single file to avoid cluttering tqdm console output.'''
    if args.do_train:
        log_file = os.path.join(args.save_path, 'train.log')
    else:
        log_file = os.path.join(args.save_path or args.init_checkpoint, 'test.log')

    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    logging.basicConfig(
        format='%(asctime)s %(levelname)-8s %(message)s',
        level=logging.INFO,
        datefmt='%Y-%m-%d %H:%M:%S',
        filename=log_file,
        filemode='w'
    )


def log_metrics(mode, epoch, metrics):
    '''Write evaluation metrics to log file.'''
    for metric in metrics:
        logging.info('%s %s at epoch %d: %f' % (mode, metric, epoch, metrics[metric]))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main(args):
    seed = getattr(args, 'seed', None)
    set_seed(seed if seed is not None else 42)

    if (not args.do_train) and (not args.do_valid) and (not args.do_test):
        raise ValueError('one of train/val/test mode must be choosed.')

    if args.init_checkpoint:
        override_config(args)
    elif args.data_path is None:
        raise ValueError('one of init_checkpoint/data_path must be choosed.')

    if args.do_train and args.save_path is None:
        raise ValueError('Where do you want to save your trained model?')

    if args.save_path and not os.path.exists(args.save_path):
        os.makedirs(args.save_path)

    set_logger(args)

    with open(os.path.join(args.data_path, 'entities.dict')) as fin:
        entity2id = {}
        for line in fin:
            eid, entity = line.strip().split('\t')
            entity2id[entity] = int(eid)

    with open(os.path.join(args.data_path, 'relations.dict')) as fin:
        relation2id = {}
        for line in fin:
            rid, relation = line.strip().split('\t')
            relation2id[relation] = int(rid)

    if args.countries:
        regions = []
        with open(os.path.join(args.data_path, 'regions.list')) as fin:
            for line in fin:
                regions.append(entity2id[line.strip()])
        args.regions = regions

    nentity = len(entity2id)
    nrelation = len(relation2id)
    args.nentity = nentity
    args.nrelation = nrelation

    space = build_space(args)
    score_activation = get_score_activation(args)

    if not getattr(score_activation, 'is_identity', True):
        print(
            f"ScoreActivation: {args.score_activation} | "
            f"act_in_loss={getattr(args, 'act_in_loss', False)} | "
            f"act_train_only={getattr(args, 'act_train_only', True)}"
        )
        if (
            is_kgau_family_loss(args)
            and not getattr(args, 'act_in_loss', False)
            and getattr(args, 'act_train_only', True)
        ):
            logging.warning(
                'score_activation=%s is set with KGAU loss, but act_in_loss=False and act_train_only=True; '
                'activation will not affect training loss or inference scores. '
                'Set "act_train_only": false for inference-only score shaping, or "act_in_loss": true to use in alignment loss.',
                args.score_activation,
            )

    print('Model:', args.model)
    print(f'MatrixSpace: k={space.k}, kappa={space.kappa_float}, norm={space.norm_mode}, dist={space.dist_mode}')
    print('Data Path:', args.data_path)
    print('#entity:', nentity)
    print('#relation:', nrelation)

    train_triples = read_triple(os.path.join(args.data_path, 'train.txt'), entity2id, relation2id)
    valid_triples = read_triple(os.path.join(args.data_path, 'valid.txt'), entity2id, relation2id)
    test_triples = read_triple(os.path.join(args.data_path, 'test.txt'), entity2id, relation2id)

    steps_per_epoch_val = steps_per_epoch(len(train_triples), args.batch_size)
    all_true_triples = train_triples + valid_triples + test_triples

    kge_model = KGEModel(
        model_name=args.model,
        nentity=nentity,
        nrelation=nrelation,
        dim=args.dim,
        margin_gamma=args.margin_gamma,
        double_entity_embedding=args.double_entity_embedding,
        double_relation_embedding=args.double_relation_embedding,
        score_mode=resolve_score_mode(args),
        norm_p=getattr(args, 'norm_p', None),
        use_rel_ratio=getattr(args, 'use_rel_ratio', False),
        score_activation=score_activation,
        act_train_only=getattr(args, 'act_train_only', True),
        space=space,
    )

    if args.cuda:
        kge_model = kge_model.cuda()

    # --- KHỞI TẠO GENERATOR CHO KBGAN ---
    if resolve_strategy_name(args) == 'kbgan':
        if not args.generator_checkpoint:
            raise ValueError('KBGAN strategy requires a pre-trained generator. Please provide --generator_checkpoint')

        print('Loading Generator for KBGAN from %s...' % args.generator_checkpoint)
        gen_checkpoint = torch.load(os.path.join(args.generator_checkpoint, 'checkpoint'))

        with open(os.path.join(args.generator_checkpoint, 'config.json'), 'r') as fjson:
            gen_args = json.load(fjson)

        generator_model = KGEModel(
            model_name=gen_args['model'],
            nentity=nentity,
            nrelation=nrelation,
            dim=gen_args['dim'],
            margin_gamma=gen_args['margin_gamma'],
            double_entity_embedding=gen_args['double_entity_embedding'],
            double_relation_embedding=gen_args['double_relation_embedding'],
            score_mode=gen_args.get('score_mode', 'distance'),
            space_block_size=gen_args.get('space_block_size', None),
            space_curvature=gen_args.get('space_curvature', None),
            space_norm_mode=gen_args.get('space_norm_mode', None),
            space_dist_mode=gen_args.get('space_dist_mode', None),
        )
        generator_model.load_state_dict(gen_checkpoint['model_state_dict'], strict=False)
        generator_model.eval()
        if args.cuda:
            generator_model = generator_model.cuda()

        kge_model.generator = generator_model

    init_step = 0
    if args.init_checkpoint:
        print('Loading checkpoint %s...' % args.init_checkpoint)
        checkpoint = torch.load(os.path.join(args.init_checkpoint, 'checkpoint'))
        init_step = checkpoint['step']
        kge_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        print('Randomly Initializing %s Model...' % args.model)

    if is_learnable_kgau_gammas(args):
        UniGammaController(args).ensure_model_params(kge_model)

    step = init_step
    best_valid_metric = float('-inf')
    best_valid_epoch = None
    best_model_state = None
    valid_metric_key = 'MRR' if not args.triple_classification else 'f1'
    epoch_times = []

    if args.do_train:
        strategy = get_strategy(args)
        train_iterator = strategy.build_train_iterator(train_triples, nentity, nrelation)

        current_learning_rate = args.learning_rate
        optimizer = build_training_optimizer(kge_model, args)
        warm_up_epochs_val = args.warm_up_epochs if args.warm_up_epochs is not None else args.epochs // 2
        warm_up_steps_internal = warm_up_epochs_val * steps_per_epoch_val

        if args.init_checkpoint:
            current_learning_rate = checkpoint['current_learning_rate']
            if 'warm_up_epochs' in checkpoint:
                warm_up_epochs_val = checkpoint['warm_up_epochs']
                warm_up_steps_internal = warm_up_epochs_val * steps_per_epoch_val
            elif 'warm_up_steps' in checkpoint:
                warm_up_steps_internal = checkpoint['warm_up_steps']
                warm_up_epochs_val = warm_up_steps_internal // steps_per_epoch_val
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        print('\n--- Start Training ---')
        print(f"Output directory: {args.save_path}")
        print(f"Strategy: {resolve_strategy_name(args)} | Loss: {args.loss} | Epochs: {args.epochs}")

        training_logs = []
        init_epoch = init_step // steps_per_epoch_val + 1

        epoch_bar = tqdm(
            range(init_epoch, args.epochs + 1),
            desc='Training',
            unit='epoch',
            dynamic_ncols=True
        )

        for epoch in epoch_bar:
            epoch_start_time = time.time()
            if is_learnable_kgau_gammas(args):
                args.current_epoch = epoch
                update_kgau_gamma_schedule(args)

            step_bar = tqdm(
                range(steps_per_epoch_val),
                desc=f'  Epoch {epoch}',
                unit='batch',
                leave=False,
                dynamic_ncols=True,
                disable=True
            )

            for _ in step_bar:
                log = kge_model.train_step(kge_model, optimizer, train_iterator, args)
                training_logs.append(log)
                step += 1

                # --- Điều chỉnh Learning Rate ---
                if step >= warm_up_steps_internal:
                    current_learning_rate = current_learning_rate / 10
                    tqdm.write(f'Change learning_rate to {current_learning_rate} at epoch {epoch}')
                    if len(optimizer.param_groups) > 1:
                        lr_scale = current_learning_rate / args.learning_rate
                        custom_rel_lr = getattr(args, 'rel_ratio_lr', None)
                        scaled_rel_lr = (custom_rel_lr * lr_scale) if custom_rel_lr is not None else (0.05 * current_learning_rate)
                        set_optimizer_learning_rates(
                            optimizer,
                            current_learning_rate,
                            gamma_lr=getattr(args, 'log_kgau_gamma_lr', None) or current_learning_rate,
                            rel_ratio_lr=scaled_rel_lr,
                        )
                    else:
                        for group in optimizer.param_groups:
                            group['lr'] = current_learning_rate
                    warm_up_steps_internal = warm_up_steps_internal * 3
                    warm_up_epochs_val = warm_up_epochs_val * 3

            # --- Ghi Log Train theo Epoch ---
            if training_logs and (epoch % args.log_epochs == 0 or epoch == args.epochs):
                metrics = {
                    metric: sum(l[metric] for l in training_logs) / len(training_logs)
                    for metric in training_logs[0].keys()
                }
                log_metrics('Training average', epoch, metrics)
                training_logs = []

            # --- LƯU TRỮ VÀ ĐÁNH GIÁ CUỐI MỖI EPOCH ---
            save_variable_list = {
                'step': step,
                'current_learning_rate': current_learning_rate,
                'warm_up_epochs': warm_up_epochs_val
            }
            save_model(kge_model, optimizer, save_variable_list, args)

            if args.do_valid:
                metrics = kge_model.test_step(kge_model, valid_triples, all_true_triples, args)
                log_metrics('Valid', epoch, metrics)
                epoch_bar.set_postfix_str(f"Valid {valid_metric_key}={metrics.get(valid_metric_key, 0):.4f}")

                if valid_metric_key in metrics and metrics[valid_metric_key] > best_valid_metric:
                    best_valid_metric = metrics[valid_metric_key]
                    best_valid_epoch = epoch
                    best_model_state = clone_model_state(kge_model)

                    save_variable_list.update({
                        'best_valid_metric': best_valid_metric,
                        'best_valid_metric_name': valid_metric_key,
                        'best_valid_epoch': best_valid_epoch,
                    })
                    save_model(
                        kge_model, optimizer, save_variable_list, args,
                        checkpoint_name='checkpoint_best',
                    )
                    tqdm.write(f'---> New best valid {valid_metric_key} = {best_valid_metric:.4f} at epoch {epoch}')

            epoch_times.append(time.time() - epoch_start_time)

        if best_model_state is not None:
            kge_model.load_state_dict(best_model_state)
            print(f'\nRestored best model at epoch {best_valid_epoch} (valid {valid_metric_key} = {best_valid_metric:.4f}) for final evaluation')

    # =========================================================================
    # Giai đoạn đánh giá cuối cùng & Lưu kết quả ra file results.txt
    # =========================================================================
    results_file = os.path.join(args.save_path or args.init_checkpoint, 'results.txt')
    print('\nFinal Evaluating for full report...')

    avg_time = sum(epoch_times) / len(epoch_times) if args.do_train and epoch_times else 0.0
    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3) if args.cuda else 0.0

    valid_lp, valid_tc, test_lp, test_tc = {}, {}, {}, {}

    if args.do_valid:
        print('--> Valid Link Prediction...')
        valid_lp = KGEModel._test_step_ranking(kge_model, valid_triples, all_true_triples, args)
        print('--> Valid Triple Classification...')
        valid_tc = KGEModel._test_step_triple_classification(kge_model, valid_triples, all_true_triples, args)

    if args.do_test:
        print('--> Test Link Prediction...')
        test_lp = KGEModel._test_step_ranking(kge_model, test_triples, all_true_triples, args)
        print('--> Test Triple Classification...')
        test_tc = KGEModel._test_step_triple_classification(kge_model, test_triples, all_true_triples, args)

    best_epoch_str = str(best_valid_epoch) if args.do_train and best_valid_epoch is not None else "N/A"
    best_metric_val = best_valid_metric if args.do_train and best_valid_metric != float('-inf') else 0.0
    metric_name = valid_metric_key if args.do_train else "Metric"
    config_path = getattr(args, 'config_file', 'CLI') or 'CLI'

    with open(results_file, 'w') as f:
        f.write(f"Config path: {config_path}\n")
        f.write(f"MRR: {test_lp.get('MRR', 0):.4f}\n")
        f.write(f"Hit@1: {test_lp.get('HITS@1', 0):.4f}\n")
        f.write(f"Hit@3: {test_lp.get('HITS@3', 0):.4f}\n")
        f.write(f"Hit@10: {test_lp.get('HITS@10', 0):.4f}\n")
        f.write(f"Acc: {test_tc.get('accuracy', test_tc.get('acc', 0)):.4f}\n")
        f.write(f"F1: {test_tc.get('f1', 0):.4f}\n")
        f.write(f"PR-AUC: {test_tc.get('pr_auc', 0):.4f}\n")
        f.write(f"ROC-AUC: {test_tc.get('roc_auc', 0):.4f}\n")
        f.write(f"Time per epoch (s): {avg_time:.2f}\n")
        f.write(f"Peak GPU Memory (GB): {peak_mem:.4f}\n")
        f.write(f"Best Valid epoch: {best_epoch_str}\n")
        f.write(f"Best Valid {metric_name}: {best_metric_val:.4f}\n")
        f.write(f"Valid MRR: {valid_lp.get('MRR', 0):.4f}\n")
        f.write(f"Valid Hit@1: {valid_lp.get('HITS@1', 0):.4f}\n")
        f.write(f"Valid Hit@3: {valid_lp.get('HITS@3', 0):.4f}\n")
        f.write(f"Valid Hit@10: {valid_lp.get('HITS@10', 0):.4f}\n")
        f.write(f"Valid Acc: {valid_tc.get('accuracy', valid_tc.get('acc', 0)):.4f}\n")
        f.write(f"Valid F1: {valid_tc.get('f1', 0):.4f}\n")
        f.write(f"Valid PR-AUC: {valid_tc.get('pr_auc', 0):.4f}\n")
        f.write(f"Valid ROC-AUC: {valid_tc.get('roc_auc', 0):.4f}\n")

    if args.save_path:
        print(f'\nAll results and checkpoints have been saved to: {args.save_path}')


if __name__ == '__main__':
    main(parse_args())