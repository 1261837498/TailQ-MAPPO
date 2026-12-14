"""MDP runner and shared reporting helpers for the three comparison baselines."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
from algo.MAPPO import UINT32_MASK, derive_env_seed, set_global_seed
from algo.non_nueral.mdp import MdpAgent
from simulator.objects import Order
from tools.load_data import (CHENGDU121_PREPROCESSING, CHENGDU121_PRICE_PROTOCOLS,
                             load_envs_NYU143, load_envs_chengdu121)
from run.run_MAPPO import TailServiceTracker, test as mappo_test

METRICS = ('gmv', 'orr', 'regional_service_p10',
           'regional_service_worst10_mean', 'tail_service_cvar',
           'tail_risk_mean', 'tail_risk_max', 'tail_violation_rate')
TAIL_EVAL_DEFAULTS = dict(tail_service_window=9, tail_service_target=0.60,
                          tail_service_min_requests=5, tail_service_cvar_alpha=0.90,
                          tail_service_budget=0.36)


def add_evaluation_arguments(parser):
    parser.add_argument('--test_iter', type=int, default=5)
    parser.add_argument('--test_seed', type=int, default=1314520)
    parser.add_argument('--env_seed', type=int, default=326)
    parser.add_argument('--dynamic_env', action='store_true')
    parser.add_argument('--exp_name', default=None)
    add_tail_evaluation_arguments(parser)
    parser.add_argument('--report_tail_service_metrics', action='store_true',
                        help='Accepted for compatibility; evaluation always reports tail metrics')


def add_tail_evaluation_arguments(parser, *, use_defaults=True):
    for key, default in TAIL_EVAL_DEFAULTS.items():
        parser.add_argument('--' + key, type=type(default), default=default if use_defaults else None)


def validate_evaluation_arguments(args):
    if (args.test_iter < 1 or args.tail_service_window < 1
            or args.tail_service_min_requests < 1
            or not 0 < args.tail_service_target <= 1
            or not 0 < args.tail_service_cvar_alpha < 1
            or not np.isfinite(args.tail_service_budget) or args.tail_service_budget < 0):
        raise ValueError('Invalid test count or tail-service parameters')
    args.tail_use_cvar = True
    args.grid_num = 143
    if not hasattr(args, 'driver_num'):
        args.driver_num = 2000
    args.TIME_LEN = 144
    if args.exp_name and (Path(args.exp_name).name != args.exp_name
                          or args.exp_name in ('.', '..') or '\\' in args.exp_name):
        raise ValueError('exp_name must be a single directory name')


def add_comparison_city_arguments(parser):
    parser.add_argument('--city', choices=('nyc', 'chengdu'), default='nyc')
    parser.add_argument('--driver_num', type=int)
    parser.add_argument('--chengdu_price_model', choices=tuple(CHENGDU121_PRICE_PROTOCOLS),
                        help='Chengdu-only; defaults to legacy_gaussian for these comparators')


def configure_comparison_city(args, *, test):
    if args.city == 'nyc':
        if args.chengdu_price_model is not None:
            raise ValueError('--chengdu_price_model requires --city chengdu')
        args.grid_num, reference_fleet = 143, 2000
    else:
        root = PROJECT_ROOT / 'data' / 'chengdu121'
        payload = (root / 'metadata.json').read_bytes()
        metadata = json.loads(payload)
        if metadata['schema'] != 'chengdu121_approximate_coopride_v1' or metadata['shape'] != [11, 11]:
            raise ValueError('Expected the approved Chengdu121 dataset')
        args.grid_num, reference_fleet = 121, metadata['fleet_size_reference']
        args.chengdu_price_model = args.chengdu_price_model or 'legacy_gaussian'
        args.city_price_protocol = CHENGDU121_PRICE_PROTOCOLS[args.chengdu_price_model]
        args.city_preprocessing = CHENGDU121_PREPROCESSING
        args.city_metadata_sha256 = hashlib.sha256(payload).hexdigest()
        split = metadata['files']['test' if test else 'train']
        args.city_data_path = str(root / split['name'])
        args.city_data_sha256 = split['sha256']
        args.city_training_data_sha256 = metadata['files']['train']['sha256']
    if args.driver_num is None:
        args.driver_num = reference_fleet
    if args.driver_num < 1:
        raise ValueError('--driver_num must be positive')
    last_seed = args.test_seed + args.test_iter - 1
    last_sim_seed = last_seed if test and args.dynamic_env else args.env_seed * 1000
    if (not 0 <= args.test_seed <= last_seed <= UINT32_MASK or not 0 <= args.env_seed
            or not 0 <= last_sim_seed <= UINT32_MASK - args.TIME_LEN - args.grid_num + 2):
        raise ValueError('Seeds must fit uint32 including simulator slot and region offsets')


def load_comparison_env(args, *, test):
    if args.city == 'chengdu':
        env, _, _, _, grid_num = load_envs_chengdu121(
            test=test, driver_num=args.driver_num, price_model=args.chengdu_price_model)
    else:
        env, _, _, _, grid_num = load_envs_NYU143(driver_num=args.driver_num)
    if grid_num != args.grid_num or len(env.nodes) != args.grid_num:
        raise ValueError(f'Expected {args.grid_num} regions for {args.city}, got {grid_num}')
    return env


def check_comparison_checkpoint(args, model, method):
    settings = model.with_name('args.json')
    if args.city == 'nyc':
        if settings.is_file() and json.loads(settings.read_text(encoding='utf-8')).get('city') == 'chengdu':
            raise ValueError('Chengdu checkpoint requires --city chengdu')
        return
    if not settings.is_file():
        raise ValueError(f'Chengdu checkpoint requires {settings}')
    saved = json.loads(settings.read_text(encoding='utf-8'))
    keys = ('city', 'method', 'mode', 'grid_num', 'driver_num', 'feature_normal',
            'od_edge_threshold', 'env_seed', 'train_seed', 'city_preprocessing',
            'city_metadata_sha256', 'city_training_data_sha256', 'city_price_protocol')
    expected = dict(vars(args), mode='train', method=method)
    mismatched = [key for key in keys if saved.get(key) != expected.get(key)]
    if mismatched:
        raise ValueError('Checkpoint configuration differs in ' + ', '.join(mismatched))


def mappo_comparison_test(env, agent, args, device):
    model = Path(args.model_dir)
    destination = model.with_name(model.stem.lower() + '.log')
    pending = destination.with_name(f'.{destination.name}.{uuid4().hex}.tmp')
    args.test_log_path = str(pending)
    try:
        mappo_test(env, agent, args=args, device=device)
        with pending.open('a', encoding='utf-8') as handle:
            config = dict(city=args.city, city_price_protocol=args.city_price_protocol,
                          city_data_sha256=args.city_data_sha256, driver_num=args.driver_num,
                          env_seed=args.env_seed, test_seed=args.test_seed, test_iter=args.test_iter,
                          dynamic_env=args.dynamic_env, **{k: getattr(args, k) for k in TAIL_EVAL_DEFAULTS})
            handle.write('evaluation ' + ' '.join(f'{key}={value}' for key, value in config.items()) + '\n')
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    args.test_log_path = str(destination)
    print(f'Evaluation log: {destination}', flush=True)


def experiment_directory(name, training=False, *, grid_num=143):
    path = PROJECT_ROOT / 'logs' / 'synthetic' / f'grid{grid_num}' / name
    if training:
        if path.exists():
            path = path.with_name(path.name + '_' + time.strftime('%Y%m%d_%H%M%S')
                                  + '_' + str(time.time_ns()))
        path.mkdir(parents=True, exist_ok=False)
    else:
        path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoint_path(value, default_name):
    path = Path(value).expanduser().resolve()
    if path.is_dir():
        path = path / default_name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def save_settings(path, args):
    with (Path(path) / 'setting.txt').open('w', encoding='utf-8') as handle:
        for key, value in sorted(vars(args).items()):
            handle.write('{} : {}\n'.format(key, value))
        handle.write('argv : {}\n'.format(repr(sys.argv)))


class EvaluationLog:
    def __init__(self, directory, name, args):
        directory = Path(directory)
        chengdu = getattr(args, 'city', None) == 'chengdu'
        if not chengdu:
            directory /= 'test'
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / (name.lower() + '.log')
        self.temporary = (directory / f'.{self.path.name}.{uuid4().hex}.tmp' if chengdu
                          else self.path.with_suffix('.log.tmp'))
        self.rows = []
        self.handle = self.temporary.open('w', encoding='utf-8')
        self.handle.write('checkpoint={}\n'.format(getattr(args, 'model_dir', None)))
        fields = ('test_iter', 'test_seed', 'env_seed', 'dynamic_env',
                  'tail_service_window', 'tail_service_target',
                  'tail_service_min_requests', 'tail_service_cvar_alpha',
                  'tail_service_budget')
        if chengdu:
            fields += ('city', 'driver_num', 'city_price_protocol', 'city_data_sha256')
        self.handle.write(' '.join('{}={}'.format(key, getattr(args, key))
                                   for key in fields) + '\n')

    def episode(self, iteration, seed, gmv, orr, tracker):
        row = dict(gmv=float(gmv), orr=float(orr))
        summary = tracker.episode_summary()
        row.update({key: summary[key] for key in METRICS[2:]})
        if not all(np.isfinite(value) for value in row.values()):
            raise RuntimeError('Nonfinite evaluation metric')
        self.rows.append(row)
        line = 'test_episode={} seed={} '.format(iteration, seed)
        line += ' '.join('{}={:.6f}'.format(key, row[key]) for key in METRICS)
        self.handle.write(line + '\n')
        self.handle.flush()
        print(line)

    def finish(self):
        fields = []
        for key in METRICS:
            values = np.asarray([row[key] for row in self.rows], dtype=np.float64)
            fields.extend(('{}_mean={:.6f}'.format(key, values.mean()),
                           '{}_std={:.6f}'.format(key, values.std(ddof=0))))
        line = 'summary ' + ' '.join(fields)
        self.handle.write(line + '\n')
        self.handle.close()
        os.replace(self.temporary, self.path)
        print(line)
        print('Evaluation log: {}'.format(self.path))

    def close(self):
        self.handle.close()
        if self.temporary.name.startswith('.'):
            self.temporary.unlink(missing_ok=True)


def observe_tail(tracker, env):
    tracker.observe(env.last_active_real_demand, env.last_new_real_orders,
                    env.last_served_orders)


def mdp_episode(env, model, args, training):
    _, _, _, _, _, global_orders = env.reset()
    tracker = TailServiceTracker(args) if not training else None
    gmv = 0.0
    for _ in range(args.TIME_LEN):
        pairs = model.act(env.city_time, global_orders, update=training)
        pairs = [pairs[i][:env.nodes[i].idle_driver_num] for i in range(env.n_nodes)]
        orders = env.get_orders_by_id(pairs)
        # Preserve the released MDP + Random Fleet Management intervention.
        for region, selected in enumerate(orders):
            neighbors = env.nodes[region].layers_neighbors_id[0]
            for index, order in enumerate(selected):
                if order.get_service_type() >= 0 and len(neighbors) > 0:
                    destination = np.random.choice(neighbors, 1).item()
                    selected[index] = Order(env.nodes[region], env.nodes[destination],
                                            order.get_begin_time(), 1,
                                            order.get_price(), 0, service_type=1)
        global_orders, _ = env.step(orders, generate_order=1, mode='MDP')
        gmv += env.gmv
        if tracker is not None:
            observe_tail(tracker, env)
    return gmv, env.order_response_rate, tracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('train', 'test'), default='train')
    parser.add_argument('--model_dir', default=None)
    parser.add_argument('-a', '--algo', choices=('MDP',), default='MDP')
    parser.add_argument('-t', '--train_round', type=int, default=1400)
    add_evaluation_arguments(parser)
    args = parser.parse_args()
    validate_evaluation_arguments(args)
    if args.train_round < 1:
        parser.error('train_round must be positive')
    if args.mode == 'test' and args.model_dir is None:
        parser.error('--model_dir is required with --mode test')
    args.fleet_help = True
    args.random_fleet = True
    random.seed(0)
    np.random.seed(0)
    env, _, _, _, _ = load_envs_NYU143(driver_num=args.driver_num)
    env.fleet_help = True
    model = MdpAgent(args.TIME_LEN, env.n_nodes)
    env.reset_randomseed(0)
    if args.mode == 'train':
        directory = experiment_directory(args.exp_name or 'MDP', training=True)
        args.log_dir = str(directory)
        save_settings(directory, args)
        print('Experiment directory: {}'.format(directory))
        best_gmv = -float('inf')
        orr_at_best_gmv = 0.0
        with (directory / 'train.log').open('w', encoding='utf-8') as log:
            for iteration in range(args.train_round):
                seed = (derive_env_seed(args.env_seed, 0, iteration) if args.dynamic_env
                        else args.env_seed * 1000)
                env.reset_randomseed(seed)
                gmv, orr, _ = mdp_episode(env, model, args, training=True)
                if gmv > best_gmv:
                    best_gmv, orr_at_best_gmv = gmv, orr
                    model.save_MDP(str(directory), 'Best')
                model.save_MDP(str(directory))
                line = ('episode={} gmv={:.6f} orr={:.6f} best_gmv={:.6f} '
                        'orr_at_best_gmv={:.6f}').format(
                            iteration, gmv, orr, best_gmv, orr_at_best_gmv)
                log.write(line + '\n')
                log.flush()
                print(line)
    else:
        checkpoint = checkpoint_path(args.model_dir, 'MDP.pkl')
        args.model_dir = str(checkpoint)
        model.load_param(str(checkpoint))
        log = EvaluationLog(checkpoint.parent, checkpoint.stem, args)
        try:
            for iteration in range(args.test_iter):
                seed = args.test_seed + iteration
                set_global_seed(seed)
                env.reset_randomseed(seed & UINT32_MASK if args.dynamic_env else args.env_seed * 1000)
                gmv, orr, tracker = mdp_episode(env, model, args, training=False)
                log.episode(iteration, seed, gmv, orr, tracker)
            log.finish()
        finally:
            log.close()


if __name__ == '__main__':
    main()
