"""Evaluate the existing KM-Revenue policy under its No Rebalancing name."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from run.run_KM import MAX_ORDER_NUM, km_action
from run.run_mdp import (
    EvaluationLog, TailServiceTracker, add_comparison_city_arguments, add_evaluation_arguments,
    configure_comparison_city, experiment_directory, load_comparison_env, observe_tail,
    save_settings, set_global_seed, validate_evaluation_arguments,
)


METHOD = 'NoRebalancing_RevenueGreedy'
COUNTS = ('selected_passenger_orders', 'executed_passenger_matches',
          'selected_fleet_actions', 'executed_fleet_actions', 'idle_vehicles_after_matching')


def revenue_greedy_action(env, order_ids):
    # PPO2 already yields unique IDs. Keep the same ranking even if an ID is repeated.
    return km_action(env, [list(dict.fromkeys(candidates)) for candidates in order_ids])


def evaluate_episode(env, args):
    _, _, _, order_ids, _, _ = env.reset(mode='PPO2')
    tracker = TailServiceTracker(args)
    gmv = []
    totals = dict.fromkeys(COUNTS, 0)
    dispatch = env.step_assign_order_broadcast_neighbor_reward_update
    executed_fleet, idle_after = 0, 0

    def observe_dispatch(*dispatch_args, **dispatch_kwargs):
        nonlocal executed_fleet, idle_after
        served, rewards = dispatch(*dispatch_args, **dispatch_kwargs)
        drivers = (env.drivers[driver_id] for _, driver_id in served)
        executed_fleet = sum(driver.onservice and driver.order.get_service_type() > 0
                             for driver in drivers)
        idle_after = env.n_drivers  # Before arrivals can add idle vehicles.
        return served, rewards

    env.step_assign_order_broadcast_neighbor_reward_update = observe_dispatch
    try:
        for _ in range(args.TIME_LEN):
            orders = env.get_orders_by_id(revenue_greedy_action(env, order_ids))
            service_types = [order.get_service_type() for region in orders for order in region]
            selected_fleet = sum(service > 0 for service in service_types)
            selected_passengers = sum(service == -1 for service in service_types)
            if selected_passengers != len(service_types):
                raise RuntimeError('Revenue-Greedy submitted a non-passenger action')
            idle_before = env.n_drivers
            _, _, order_ids, _ = env.step(orders, generate_order=1, mode='PPO2')
            executed_passengers = int(env.last_served_orders.sum())
            if (executed_fleet or executed_passengers != selected_passengers
                    or idle_after != idle_before - executed_passengers):
                raise RuntimeError(f'Revenue-Greedy assignment mismatch at slot {env.city_time - 1}')
            for key, count in zip(COUNTS, (selected_passengers, executed_passengers,
                                          selected_fleet, executed_fleet, idle_after)):
                totals[key] += count
            gmv.append(env.gmv)
            observe_tail(tracker, env)
    finally:
        env.step_assign_order_broadcast_neighbor_reward_update = dispatch
    return np.sum(gmv), env.order_response_rate, tracker, totals


def count_fields(counts):
    return ' '.join(f'{key}={counts[key]}' for key in COUNTS)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', choices=('test',), default='test')
    parser.add_argument('--feature_normal', type=int, choices=(2,), default=2)
    parser.add_argument('--od_edge_threshold', type=float, choices=(30,), default=30)
    add_evaluation_arguments(parser)
    add_comparison_city_arguments(parser)
    args = parser.parse_args(argv)
    try:
        validate_evaluation_arguments(args)
        configure_comparison_city(args, test=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.max_order_num = MAX_ORDER_NUM
    args.fleet_help = False
    return args


def main(argv=None):
    args = parse_args(argv)
    args.method = METHOD
    args.matching_policy = 'KM_Revenue'
    args.no_rebalancing = True
    env = load_comparison_env(args, test=True)
    env.fleet_help = args.fleet_help
    name = args.exp_name or (f'chengdu_{METHOD}' if args.city == 'chengdu' else METHOD)
    directory = experiment_directory(name, training=True, grid_num=args.grid_num)
    save_settings(directory, args)
    log = EvaluationLog(directory, METHOD, args)
    print(f'{METHOD} test_log={log.path}', flush=True)
    totals = dict.fromkeys(COUNTS, 0)
    try:
        for iteration in range(args.test_iter):
            seed = set_global_seed(args.test_seed + iteration)
            env.reset_randomseed(seed if args.dynamic_env else args.env_seed * 1000)
            gmv, orr, tracker, counts = evaluate_episode(env, args)
            log.episode(iteration, seed, gmv, orr, tracker)
            line = f'nr_episode={iteration} seed={seed} {count_fields(counts)}'
            log.handle.write(line + '\n')
            log.handle.flush()
            print(line)
            for key in COUNTS:
                totals[key] += counts[key]
        summary = 'EVAL_NO_REBALANCING ' + count_fields(totals)
        log.handle.write(summary + '\n')
        print(summary)
        log.finish()
    finally:
        log.close()


if __name__ == '__main__':
    main()
