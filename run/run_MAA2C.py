import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run.run_MAPPO import PROJECT_ROOT, get_parameter as mappo_parameters, test
from run.run_mdp import (add_comparison_city_arguments, check_comparison_checkpoint,
                         configure_comparison_city, load_comparison_env, mappo_comparison_test)
from algo.MAA2C import MAA2C, Transition
from algo.MAPPO import derive_env_seed
import torch


def get_parameter(argv=None):
    parser = argparse.ArgumentParser(description='Centralized-critic A2C', allow_abbrev=False)
    parser.add_argument('--mode', choices=('train', 'test'), default='train')
    add_comparison_city_arguments(parser)
    parser.add_argument('--feature_normal', type=int, choices=(2,), default=2)
    parser.add_argument('--od_edge_threshold', type=float, default=30)
    parser.add_argument('--env_seed', type=int, default=326)
    parser.add_argument('--train_seed', type=int, default=0)
    parser.add_argument('--max_iter', type=int, default=3000)
    parser.add_argument('--exp_name')
    parser.add_argument('--model_dir', type=Path)
    parser.add_argument('--dynamic_env', action='store_true')
    parser.add_argument('--test_iter', type=int, default=5)
    parser.add_argument('--test_seed', type=int, default=1314520)
    parser.add_argument('--tail_service_window', type=int, default=9)
    parser.add_argument('--tail_service_target', type=float, default=0.60)
    parser.add_argument('--tail_service_min_requests', type=int, default=5)
    parser.add_argument('--tail_service_cvar_alpha', type=float, default=0.90)
    parser.add_argument('--tail_service_budget', type=float, default=0.36)
    parser.add_argument('--actor_lr', type=float, default=3e-4)
    parser.add_argument('--critic_lr', type=float, default=1e-3)
    parser.add_argument('--value_loss_coef', type=float, default=0.5)
    parser.add_argument('--ent_factor', type=float, default=0.005)
    parser.add_argument('--gamma', type=float, default=0.97)
    parser.add_argument('--lam', type=float, default=0.95)
    parser.add_argument('--max_grad_norm', type=float, default=10.0)
    options = parser.parse_args(argv)
    if options.mode == 'test' and options.model_dir is None:
        parser.error('--model_dir is required in test mode')
    if options.mode == 'train' and options.model_dir is not None:
        parser.error('MAA2C training starts from a fresh initialization')
    if options.exp_name is not None and (not options.exp_name.strip()
            or options.exp_name in ('.', '..') or any(c in options.exp_name for c in '/\\:')):
        parser.error('--exp_name must be a single directory name')
    if min(options.max_iter, options.test_iter, options.tail_service_window,
           options.tail_service_min_requests) < 1:
        parser.error('Episode counts, tail window and minimum request count must be positive')
    if not all(0 <= getattr(options, key) <= (2**32 - 1) // divisor for key, divisor in
               (('train_seed', 1), ('test_seed', 1), ('env_seed', 1000))):
        parser.error('Seeds must fit the simulator uint32 range')
    positive = (options.actor_lr, options.critic_lr, options.value_loss_coef, options.max_grad_norm)
    nonnegative = (options.ent_factor, options.od_edge_threshold, options.tail_service_budget)
    if (not all(math.isfinite(x) and x > 0 for x in positive)
            or not all(math.isfinite(x) and x >= 0 for x in nonnegative)
            or not 0 <= options.gamma <= 1 or not 0 <= options.lam <= 1
            or not 0 < options.tail_service_target <= 1
            or not 0 < options.tail_service_cvar_alpha < 1):
        parser.error('Invalid A2C or tail metric hyperparameter')

    args = mappo_parameters([], configure_output=False)
    vars(args).update(vars(options))
    args.test = args.mode == 'test'
    if args.test:
        args.model_dir = str((PROJECT_ROOT / args.model_dir.expanduser()).resolve())
    try:
        configure_comparison_city(args, test=args.test)
        if args.test:
            model = Path(args.model_dir)
            model.relative_to(PROJECT_ROOT)
            check_comparison_checkpoint(args, model, 'MAA2C')
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.MAX_ITER, args.TEST_ITER, args.TEST_SEED = args.max_iter, args.test_iter, args.test_seed
    args.track_tail_metrics = args.report_tail_service_metrics = args.test
    args.tail_use_cost_critic = args.tail_use_dual = False
    args.parallel_episode = 1
    args.parallel_queue = args.clip = args.use_value_clip = False
    args.log_feature = args.writer_logs = False
    args.memory_size = args.TIME_LEN
    return args


def train(env, agent, args, log_dir):
    best_gmv = -math.inf
    best_orr = 0.0
    rnn = torch.zeros(1, agent.agent_num, agent.hidden_dim)
    settings = json.dumps(vars(args), indent=2, sort_keys=True) + '\n'
    (log_dir / 'setting.txt').write_text(settings, encoding='utf-8')
    if args.city == 'chengdu':
        (log_dir / 'args.json').write_text(settings, encoding='utf-8')
    with (log_dir / 'train.log').open('x', encoding='utf-8', buffering=1) as log:
        for episode in range(args.MAX_ITER):
            print(f'\n---- ROUND: #{episode} ----', flush=True)
            started = perf_counter()
            seed = (derive_env_seed(args.env_seed, args.train_seed, episode) if args.dynamic_env
                    else args.env_seed * 1000)
            env.reset_randomseed(seed)
            states, _, orders, order_ids, _, _ = env.reset(mode='PPO2')
            episode_gmv = 0.0
            match_count = relocation_count = stay_count = 0
            for t in range(args.TIME_LEN):
                state = agent.process_state(states, t)
                order, candidates = agent.process_order(orders, t)
                order = agent.remove_order_grid(order)
                candidates = agent.mask_fake(order, candidates)
                action, value, _, _, _, masks, draws, _, _, _, selected_ids, _ = agent.action(
                    state, order, rnn, rnn, candidates, order_ids, agent.device, FM_mode=args.FM_mode)
                regions, slots = draws.nonzero(as_tuple=True)
                chosen = action[regions, slots].long()
                feasible = masks[regions, slots]
                invalid = int((~feasible.gather(-1, chosen[:, None])).sum())
                if invalid:
                    raise RuntimeError(f'episode={episode} step={t} invalid_action_count={invalid}')
                stay_index = torch.tensor([node.fleet_order_num for node in env.nodes])[regions]
                match_count += int((chosen > stay_index).sum())
                relocation_count += int((chosen < stay_index).sum())
                stay_count += int((chosen == stay_index).sum())

                states, orders, order_ids, _ = env.step(env.get_orders_by_id(selected_ids),
                                                        generate_order=1, mode='PPO2')
                reward = torch.tensor([node.gmv for node in env.nodes], dtype=torch.float32)
                reward = (reward / args.reward_scale).sum().item()
                agent.rollout.append(Transition(state, order, candidates, regions, chosen,
                                                feasible, value, reward))
                episode_gmv += float(env.gmv)

            episode_orr = float(env.order_response_rate)
            if episode_gmv > best_gmv:
                best_gmv, best_orr = episode_gmv, episode_orr
                agent.save_checkpoint(log_dir / 'Best.pkl', episode=episode, gmv=best_gmv,
                                      orr=best_orr, selection=args.best_selection)
            diagnostics = agent.update(terminal=True)
            agent.save_checkpoint(log_dir / 'Latest.pkl', episode=episode, gmv=episode_gmv,
                                  orr=episode_orr, selection='latest_completed_update')
            elapsed = perf_counter() - started
            count = max(1, match_count + relocation_count + stay_count)
            line = (f'episode={episode} gmv={episode_gmv:.4f} orr={episode_orr:.6f} '
                    f'best_gmv={best_gmv:.4f} orr_at_best_gmv={best_orr:.6f} '
                    f'match_ratio={match_count/count:.6f} relocation_ratio={relocation_count/count:.6f} '
                    f'stay_ratio={stay_count/count:.6f} invalid_action_count=0')
            line += ''.join(f' {key}={value:.8g}' for key, value in diagnostics.items())
            log.write(line + '\n')
            print(f'>>> Time: [{elapsed:.4f}] Mean_ORR: [{episode_orr:.4f}] GMV: [{episode_gmv:.4f}] '
                  f'Best_ORR: [{best_orr:.4f}] Best_GMV: [{best_gmv:.4f}]\n{line}', flush=True)


def main(argv=None):
    args = get_parameter(argv)
    if not torch.cuda.is_available():
        raise RuntimeError('The shared MAPPO DGCN backbone requires a CUDA device')
    device = torch.device('cuda')
    env = load_comparison_env(args, test=args.test)
    env.fleet_help = True
    agent = MAA2C(env, args, device)
    if args.test:
        model = Path(args.model_dir)
        checkpoint = agent.load_param(model)
        agent.actor.eval()
        agent.critic.eval()
        if args.city == 'chengdu':
            print(f'MAA2C checkpoint={model} train_seed={args.train_seed} '
                  f'episode={checkpoint["episode"]} updates={agent.step}', flush=True)
            mappo_comparison_test(env, agent, args, device)
            return
        test_dir = model.parent / 'test'
        test_dir.mkdir(exist_ok=True)
        log_path = test_dir / f'{model.stem.lower()}.log'
        if log_path.exists():
            log_path = test_dir / f'{model.stem.lower()}_{uuid.uuid4().hex[:8]}.log'
        args.test_log_path = str(log_path)
        print(f'MAA2C checkpoint={model} train_seed={args.train_seed} '
              f'episode={checkpoint["episode"]} updates={agent.step} test_log={log_path}', flush=True)
        test(env, agent, args=args, device=device)
    else:
        name = args.exp_name or f'MAA2C_s{args.train_seed}'
        if args.city == 'chengdu' and args.exp_name is None:
            name = 'chengdu_' + name
        log_dir = PROJECT_ROOT / 'logs' / 'synthetic' / f'grid{args.grid_num}' / name
        if log_dir.exists():
            log_dir = log_dir.with_name(f'{name}_{uuid.uuid4().hex[:8]}')
        log_dir.mkdir(parents=True, exist_ok=False)
        args.log_dir = str(log_dir)
        if args.city == 'chengdu':
            args.method = 'MAA2C'
        args.algorithm = MAA2C.CHECKPOINT_FORMAT
        args.best_selection = 'highest_training_gmv_behavior_policy'
        print(f'MAA2C train_seed={args.train_seed} episodes={args.MAX_ITER} log_dir={log_dir}', flush=True)
        train(env, agent, args, log_dir)


if __name__ == '__main__':
    main()
