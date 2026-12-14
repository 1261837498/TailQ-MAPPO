"""Evaluate price-only maximum-weight matching on NYC Grid143."""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from run.run_mdp import (
    EvaluationLog, METRICS, TailServiceTracker, UINT32_MASK,
    add_evaluation_arguments, experiment_directory, load_envs_NYU143,
    observe_tail, save_settings, set_global_seed, validate_evaluation_arguments,
)

MAX_ORDER_NUM = 100


def km_action(env, order_ids):
    if env.neighbor_dispatch or env.fleet_help:
        raise ValueError('KM requires local passenger pickup with fleet management disabled')
    if len(order_ids) != len(env.nodes):
        raise ValueError('Expected one simulator candidate list per NYC region')

    actions = []
    for node, candidates in zip(env.nodes, order_ids):
        region = node.get_node_index()
        # Reserve the RLmerge fleet-candidate slots even though KM never generates them.
        candidate_count = len(candidates) + len(node.layers_neighbors_id[0])
        if candidate_count > MAX_ORDER_NUM:
            raise ValueError(
                f'NYC RLmerge candidate overflow at slot {env.city_time}, grid {region}: '
                f'{candidate_count} > {MAX_ORDER_NUM}')
        capacity = min(node.idle_driver_num, MAX_ORDER_NUM)
        if capacity <= 0:
            actions.append([])
            continue
        ranked = []
        for origin, index in candidates:
            if origin != region:
                raise ValueError(f'Unexpected candidate from grid {origin} in grid {region}')
            order = node.orders[index]
            if (order.get_service_type() != -1 or order.served
                    or order.get_begin_position() is not node
                    or not order.get_begin_time() <= env.city_time
                    <= order.get_begin_time() + order.get_wait_time()):
                continue
            price = order.get_price()
            if not math.isfinite(price):
                raise ValueError(f'Nonfinite passenger fare at slot {env.city_time}, grid {region}')
            if price > 0:
                ranked.append((-price, index))
        ranked.sort()
        # Omitted draws leave all unmatched drivers idle, as the simulator's Stay does.
        actions.append([(region, index) for _, index in ranked[:capacity]])
    return actions


def evaluate_episode(env, args):
    _, _, _, order_ids, _, _ = env.reset(mode='PPO2')
    tracker = TailServiceTracker(args)
    gmv = []
    for _ in range(args.TIME_LEN):
        orders = env.get_orders_by_id(km_action(env, order_ids))
        _, _, order_ids, _ = env.step(orders, generate_order=1, mode='PPO2')
        gmv.append(env.gmv)
        observe_tail(tracker, env)
    return np.sum(gmv), env.order_response_rate, tracker


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', choices=('test',), default='test')
    parser.add_argument('--feature_normal', type=int, choices=(2,), default=2,
                        help='Reference MAPPO configuration metadata')
    parser.add_argument('--od_edge_threshold', type=float, choices=(30,), default=30,
                        help='Reference MAPPO graph configuration metadata')
    add_evaluation_arguments(parser)
    args = parser.parse_args(argv)
    try:
        validate_evaluation_arguments(args)
    except ValueError as error:
        parser.error(str(error))
    if args.exp_name is not None:
        parser.error('KM uses the dedicated KM_Revenue output directory')
    last_seed = args.test_seed + args.test_iter - 1
    last_simulator_seed = last_seed if args.dynamic_env else args.env_seed * 1000
    if (not 0 <= args.test_seed <= last_seed <= UINT32_MASK
            or not 0 <= last_simulator_seed <= UINT32_MASK - args.TIME_LEN - (args.grid_num - 1)):
        parser.error('Seeds must fit NumPy uint32 including the simulator slot and region offsets')
    args.city = 'nyc'
    args.fleet_help = False
    args.max_order_num = MAX_ORDER_NUM
    return args


def main():
    args = parse_args()
    env, _, _, _, _ = load_envs_NYU143(driver_num=args.driver_num)
    env.fleet_help = args.fleet_help
    # The shared helper's training option reserves a fresh directory on each invocation.
    directory = experiment_directory('KM_Revenue', training=True)
    save_settings(directory, args)
    log = EvaluationLog(directory, 'km_revenue', args)
    print(f'KM-Revenue evaluation directory {log.path.parent}', flush=True)
    try:
        for iteration in range(args.test_iter):
            seed = set_global_seed(args.test_seed + iteration)
            env.reset_randomseed(seed if args.dynamic_env else args.env_seed * 1000)
            gmv, orr, tracker = evaluate_episode(env, args)
            log.episode(iteration, seed, gmv, orr, tracker)
        log.finish()
        for key in METRICS:
            values = np.asarray([row[key] for row in log.rows])
            prefix = 'EVAL_RESULT' if key in ('gmv', 'orr') else 'EVAL_TAIL'
            label = key.upper() if key in ('gmv', 'orr') else key
            print(f'{prefix} {label} mean: {values.mean():.6f}, std: {values.std(ddof=0):.6f}')
    finally:
        log.close()


if __name__ == '__main__':
    main()
