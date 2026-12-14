"""Isolated released-code CoopRide using project-local city simulators."""
import os
os.environ['MKL_NUM_THREADS'] = '1'
import argparse
import json
import hashlib
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
import torch
from algo.coopride_baseline import PPO
from algo.MAPPO import set_global_seed, derive_env_seed
from tools.load_data import (load_envs_NYU143, load_envs_chengdu121,
                             load_envs_city143, CHENGDU121_PREPROCESSING,
                             CHENGDU121_PRICE_PROTOCOLS, resolve_chengdu_price_model)
from run.run_mdp import (add_evaluation_arguments, validate_evaluation_arguments,
                         save_settings, EvaluationLog, TailServiceTracker, observe_tail,
                         METRICS)


def get_parameter():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('train', 'test'), default='train')
    parser.add_argument('--model_dir')
    parser.add_argument('--city', choices=('nyc', 'chengdu', 'sf', 'chicago'), default='nyc')
    parser.add_argument('--chengdu_price_model', choices=('legacy_gaussian', 'tits_time_duration'), default=None,
                        help='New Chengdu training defaults to TITS-style pricing; test follows checkpoint args')
    parser.add_argument('--driver_num', type=int, default=None)
    parser.add_argument('--train_seed', type=int, default=0)
    parser.add_argument('--max_iter', type=int, default=3000)
    parser.add_argument('--feature_normal', type=int, choices=(2,), default=2)
    parser.add_argument('--od_edge_threshold', type=float, default=30)
    parser.add_argument('--fix_terminal_bootstrap', action='store_true',
                        help='Zero terminal values after ValueNorm denormalization (default: released behavior)')
    parser.add_argument('--coopride_diagnostics', action='store_true',
                        help='Append training-only terminal/gradient/update diagnostics (default: off)')
    parser.add_argument('--device', choices=('gpu', 'cpu'), default='gpu')
    add_evaluation_arguments(parser)
    parser.set_defaults(env_seed=None)
    args = parser.parse_args()
    if args.city != 'chengdu' and args.chengdu_price_model is not None:
        parser.error('--chengdu_price_model is valid only with --city chengdu')
    requested_drivers = args.driver_num
    if requested_drivers is not None and requested_drivers < 1:
        parser.error('--driver_num must be positive')
    if args.env_seed is None:
        args.env_seed = 6 if args.city == 'chengdu' else 326
    validate_evaluation_arguments(args)
    if (args.max_iter < 1 or not 0 <= args.train_seed < 2**32
            or not np.isfinite(args.od_edge_threshold) or args.od_edge_threshold < 0
            or not 0 <= args.env_seed < 2**32 // 1000
            or not 0 <= args.test_seed < 2**32 - args.test_iter):
        parser.error('Invalid iteration count, seed or OD threshold')
    if args.exp_name is not None:
        parser.error('CoopRide uses fixed seed directories for each terminal bootstrap protocol')
    if args.mode == 'train' and args.model_dir:
        parser.error('--model_dir is test-only; training resume is not supported')
    if args.mode == 'test' and not args.model_dir:
        parser.error('--model_dir is required in test mode')
    if args.mode == 'test' and args.coopride_diagnostics:
        parser.error('--coopride_diagnostics is training-only')
    # Algorithm settings from the official run_CoTa.py, independent of SST flags.
    vars(args).update(dict(
        MAX_ITER=args.max_iter, TIME_LEN=144, grid_num=143, driver_num=2000,
        dispatch_interval=10, speed=10, wait_time=10, city_time_start=0,
        neighbor_dispatch=False, onoff_driver=False, batch_size=1000,
        actor_lr=0.001, critic_lr=0.001, meta_lr=0.001,
        train_actor_iters=1, train_critic_iters=1, train_phi_iters=1,
        gamma=0.97, lam=0.95, max_grad_norm=10, clip_ratio=0.2,
        ent_factor=0.005, adv_normal=True, clip=True, steps_per_epoch=144,
        grad_multi='mean', minibatch_num=5, parallel_episode=5,
        parallel_way='mix', parallel_queue=True, return_scale=False,
        use_orthogonal=True, use_value_clip=True, use_valuenorm=True,
        use_huberloss=False, use_lr_anneal=False, use_GAEreturn=True,
        use_rnn=False, use_GAT=False, use_GCN=False, use_DGCN=True,
        use_dropout=False, global_emb=False, use_auxi=False, auxi_loss='mse',
        auxi_effi=0.01, use_fake_auxi=0, use_regularize='None',
        regularize_alpha=0.1, activate_fun='relu', use_neighbor_state=False,
        adj_rank=3, merge_method='cat', actor_centralize=True,
        critic_centralize=True, reward_scale=5, memory_size=720,
        FM_mode='RLmerge', remove_fake_order=False, ORR_reward=False,
        ORR_reward_effi=1, only_ORR=False, use_state_diff=False,
        use_order_time=False, new_order_entropy=True, order_grid=True,
        use_mdp=0, update_value=True, rm_state=[], state_remove='',
        state_emb_choose=2, log_feature=False, log_distribution=False,
        log_phi=False, meta_choose=4, meta_scope=4, team_rank=0,
        global_share=False, initialization_seed=args.train_seed,
        upstream_commit='794186ad2f980a165f4397926eed9eacc2959eed',
        implementation='coopride_released_scope_v1',
    ))
    if requested_drivers is not None:
        args.driver_num = requested_drivers
    if args.city != 'nyc':
        city_dir = PROJECT_ROOT / 'data' / ('chengdu121' if args.city == 'chengdu' else args.city)
        metadata_path = city_dir / 'metadata.json'
        metadata_bytes = metadata_path.read_bytes()
        metadata = json.loads(metadata_bytes)
        if str(metadata.get('training_readiness', '')).startswith('NOT_SUITABLE'):
            parser.error('City dataset is marked NOT_SUITABLE; preserve the candidate-capacity restriction')
        args.grid_num = 121 if args.city == 'chengdu' else 143
        expected_schema = ('chengdu121_approximate_coopride_v1'
                           if args.city == 'chengdu' else 'coopride_city143')
        expected_shape = [11, 11] if args.city == 'chengdu' else [13, 11]
        if (metadata.get('city') != args.city or metadata.get('schema') != expected_schema
                or metadata.get('shape') != expected_shape):
            parser.error('City metadata does not match the selected dataset')
        if requested_drivers is None:
            args.driver_num = (metadata['fleet_size_reference'] if args.city == 'chengdu'
                               else metadata['statistics']['recommended_driver_num'])
        args.city_metadata_sha256 = hashlib.sha256(metadata_bytes).hexdigest()
        args.city_training_data_sha256 = metadata['files']['train']['sha256']
        args.city_data_sha256 = metadata['files'][args.mode]['sha256']
        args.city_data_path = str(city_dir / metadata['files'][args.mode]['name'])
        args.city_preprocessing = (CHENGDU121_PREPROCESSING if args.city == 'chengdu'
                                   else 'prepared_city143_v1')
        if args.city == 'chengdu':
            try:
                args.chengdu_price_model = resolve_chengdu_price_model(
                    args.chengdu_price_model, test=args.mode == 'test', model_dir=args.model_dir)
            except ValueError as error:
                parser.error(str(error))
            args.city_price_protocol = CHENGDU121_PRICE_PROTOCOLS[args.chengdu_price_model]
    args.terminal_bootstrap_mode = 'zero' if args.fix_terminal_bootstrap else 'released'
    return args


class ScalarRecord:
    """Route released writer/log callbacks into the compact training record."""
    def __init__(self):
        self.values = {}

    def add_scalar(self, name, value, global_step=None):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        if not np.isfinite(value):
            raise FloatingPointError('Nonfinite CoopRide diagnostic: ' + name)
        self.values[name.removeprefix('train ').replace(' ', '_')] = float(value)

    def save_log_phi(self, step, phi):
        for index, value in enumerate(phi):
            self.add_scalar('phi_{}'.format(index), value)


def episode(env, agent, args, device, training):
    states, _, orders, indices, _, _ = env.reset(mode='PPO2')
    state = agent.process_state(states, 0)
    actor_hidden = torch.zeros((1, agent.agent_num, agent.hidden_dim))
    critic_hidden = torch.zeros_like(actor_hidden)
    order, mask = agent.process_order(orders, 0)
    tracker = None if training else TailServiceTracker(args)
    gmv = 0.0
    orr = -1.0
    for timestep in range(args.TIME_LEN):
        order = agent.remove_order_grid(order)
        mask = agent.mask_fake(order, mask)
        result = agent.action(state, order, actor_hidden, critic_hidden, mask,
                              indices, device, sample=True, FM_mode=args.FM_mode)
        (action, local_value, global_value, oldp, mask_agent, mask_order,
         mask_action, mask_entropy, next_actor, next_critic, action_ids, _) = result
        next_states, next_orders, next_indices, _ = env.step(
            env.get_orders_by_id(action_ids), generate_order=1, mode='PPO2')
        gmv += env.gmv
        if env.order_response_rate >= 0:
            orr = env.order_response_rate
        if tracker is not None:
            observe_tail(tracker, env)
        # Terminal successor is stored, never embedded with out-of-range time 144.
        next_state = agent.process_state(next_states, timestep + 1)
        if training:
            reward = torch.tensor([node.gmv for node in env.nodes]) / args.reward_scale
            agent.buffer.push(state, next_state, order, action, reward[:, None],
                              local_value, global_value, oldp, mask_order,
                              mask_action, mask_agent, mask_entropy,
                              actor_hidden.squeeze(0), critic_hidden.squeeze(0))
        state, indices = next_state, next_indices
        actor_hidden, critic_hidden = next_actor, next_critic
        if timestep + 1 < args.TIME_LEN:
            order, mask = agent.process_order(next_orders, timestep + 1)
    if training:
        agent.buffer.finish_path_local(torch.zeros((agent.agent_num, agent.meta_scope + 1)), terminal=True)
        agent.buffer.path_start_idx = agent.buffer.record_start_idx
        agent.buffer.finish_path_global(torch.zeros((1, 1)), terminal=True)
    if not np.isfinite(gmv) or not np.isfinite(orr) or orr < 0:
        raise FloatingPointError('Invalid episode GMV/ORR')
    return gmv, orr, tracker


def main():
    args = get_parameter()
    output_root = PROJECT_ROOT / 'logs' / 'synthetic' / ('grid' + str(args.grid_num))
    experiment_prefix = 'CoopRide_terminal0_s' if args.fix_terminal_bootstrap else 'CoopRide_s'
    if args.city != 'nyc':
        experiment_prefix = args.city + '_' + experiment_prefix
    if args.city == 'chengdu' and args.chengdu_price_model == 'tits_time_duration':
        experiment_prefix = experiment_prefix.replace('CoopRide_', 'CoopRide_TITSPrice_')
    checkpoint = None
    if args.mode == 'train':
        directory = output_root / (experiment_prefix + str(args.train_seed))
        if directory.exists() or directory.is_symlink():
            raise FileExistsError('Refusing to overwrite experiment path: {}'.format(directory))
    else:
        checkpoint = Path(args.model_dir).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = PROJECT_ROOT / checkpoint
        if checkpoint.is_dir():
            checkpoint = checkpoint / 'Best.pkl'
        checkpoint = checkpoint.resolve(strict=True)
        directory = checkpoint.parent
        experiment_match = re.fullmatch(re.escape(experiment_prefix) + r'([0-9]+)(?:_[0-9]+)?',
                                        directory.name)
        if directory.parent != output_root.resolve() or experiment_match is None:
            raise ValueError('Expected checkpoint directory {}<seed> or {}<seed>_<number> under {}; '
                             'match --fix_terminal_bootstrap to the training protocol'.format(
                                 experiment_prefix, experiment_prefix, output_root))
        args.model_dir = str(checkpoint)
        args.train_seed = int(experiment_match.group(1))
        args.initialization_seed = args.train_seed
    args.log_dir = str(directory)
    if args.device == 'gpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; explicitly select --device cpu if intended')
    device = torch.device('cuda' if args.device == 'gpu' else 'cpu')
    if args.city == 'chengdu':
        env, _, _, _, grid_num = load_envs_chengdu121(
            test=args.mode == 'test', driver_num=args.driver_num, price_model=args.chengdu_price_model)
    elif args.city != 'nyc':
        env, _, _, _, grid_num = load_envs_city143(args.city, test=args.mode == 'test', driver_num=args.driver_num)
    else:
        env, _, _, _, grid_num = load_envs_NYU143(driver_num=args.driver_num)
    if grid_num != args.grid_num:
        raise ValueError('Environment grid count differs from configuration')
    env.fleet_help = True
    # The loader resets NumPy to zero; PPO must reseed immediately before all networks.
    agent = PPO(env, args, device)
    agent.move_device(device)
    print('CoopRide terminal_bootstrap_mode={}'.format(args.terminal_bootstrap_mode), flush=True)
    if args.mode == 'test':
        agent.load_param(checkpoint)
        for net in (agent.actor, agent.critic, agent.actor_old, agent.actor_new,
                    agent.value_local_normalizer, agent.value_global_normalizer):
            net.eval()
        log = EvaluationLog(directory, checkpoint.stem, args)
        log.path = directory / 'test' / (checkpoint.stem + '.log')
        log.handle.write('terminal_bootstrap_mode={}\n'.format(args.terminal_bootstrap_mode))
        try:
            with torch.no_grad():
                for iteration in range(args.test_iter):
                    seed = set_global_seed(args.test_seed + iteration)
                    env.reset_randomseed(seed if args.dynamic_env else args.env_seed * 1000)
                    gmv, orr, tracker = episode(env, agent, args, device, False)
                    log.episode(iteration, seed, gmv, orr, tracker)
            log.finish()
            for key in METRICS:
                values = np.asarray([row[key] for row in log.rows])
                prefix = 'EVAL_RESULT' if key in ('gmv', 'orr') else 'EVAL_TAIL'
                print('{} {} mean: {:.6f}, std: {:.6f}'.format(
                    prefix, key.upper() if prefix == 'EVAL_RESULT' else key,
                    values.mean(), values.std(ddof=0)))
        finally:
            log.close()
        return
    # Reserve the output only after device, environment and model setup succeeds.
    directory.mkdir(parents=True, exist_ok=False)
    save_settings(directory, args)
    (directory / 'args.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    record = ScalarRecord()
    agent.logs = record
    best_gmv = float('-inf')
    orr_at_best = 0.0
    with (directory / 'train.log').open('x', encoding='utf-8') as handle:
        for iteration in range(args.max_iter):
            episode_start = time.perf_counter()
            seed = (derive_env_seed(args.env_seed, args.train_seed, iteration)
                    if args.dynamic_env else args.env_seed * 1000)
            env.reset_randomseed(seed)
            gmv, orr, _ = episode(env, agent, args, device, True)
            record.values.clear()
            if args.coopride_diagnostics:
                for key, value in agent.buffer.terminal_diagnostics.items():
                    record.add_scalar(key, value)
            if iteration + 1 >= args.parallel_episode:
                agent.update(device, record)
                if args.coopride_diagnostics:
                    for key, value in agent.diagnostics.items():
                        record.add_scalar(key, value)
            args.completed_episodes = iteration + 1
            if gmv > best_gmv:
                best_gmv, orr_at_best = gmv, orr
                agent.save_param(directory, 'Best')
            agent.save_param(directory, 'param')
            line = ('episode={} gmv={:.4f} orr={:.6f} best_gmv={:.4f} '
                    'orr_at_best_gmv={:.6f}').format(iteration, gmv, orr, best_gmv, orr_at_best)
            line += ''.join((' {}={:.6e}' if k.startswith('diag_') else ' {}={:.6f}').format(k, v)
                            for k, v in record.values.items())
            handle.write(line + '\n')
            handle.flush()
            episode_seconds = time.perf_counter() - episode_start
            print('{} episode_seconds={:.2f}'.format(line, episode_seconds), flush=True)


if __name__ == '__main__':
    main()
''''''