"""Evaluate KM with causal demand-gap relocation on NYC Grid143."""
import argparse
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from algo.km_demand_gap_baseline import (
    DEFAULT_BUDGET_RATIO, DEMAND_HISTORY_SLOTS, DONOR_RESERVE, RELOCATION_COOLDOWN_SLOTS,
    demand_gap_action,
)
from run.run_KM import MAX_ORDER_NUM
from run.run_mdp import (
    EvaluationLog, METRICS, TailServiceTracker, UINT32_MASK, add_evaluation_arguments,
    experiment_directory, load_envs_NYU143, observe_tail, save_settings, set_global_seed,
    validate_evaluation_arguments,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', choices=('test',), default='test')
    parser.add_argument('--feature_normal', type=int, choices=(2,), default=2)
    parser.add_argument('--od_edge_threshold', type=float, choices=(30,), default=30)
    parser.add_argument('--heuristic_relocation_budget_ratio', type=float, default=DEFAULT_BUDGET_RATIO,
                        help='Fraction of post-KM decision slots allowed to relocate (default: 0.10)')
    add_evaluation_arguments(parser)
    args = parser.parse_args(argv)
    try:
        validate_evaluation_arguments(args)
    except ValueError as error:
        parser.error(str(error))
    if args.exp_name is not None:
        parser.error('KM DemandGap uses its own experiment directory')
    if not 0 <= args.heuristic_relocation_budget_ratio <= 1:
        parser.error('--heuristic_relocation_budget_ratio must be between 0 and 1')
    last_seed = args.test_seed + args.test_iter - 1
    last_simulator_seed = last_seed if args.dynamic_env else args.env_seed * 1000
    if (not 0 <= args.test_seed <= last_seed <= UINT32_MASK
            or not 0 <= last_simulator_seed <= UINT32_MASK - args.TIME_LEN - (args.grid_num - 1)):
        parser.error('Seeds must fit NumPy uint32 including simulator slot and region offsets')
    args.city = 'nyc'
    args.fleet_help = args.heuristic_relocation_budget_ratio > 0
    args.max_order_num = MAX_ORDER_NUM
    args.demand_history_slots = DEMAND_HISTORY_SLOTS
    args.donor_reserve = DONOR_RESERVE
    args.relocation_cooldown_slots = RELOCATION_COOLDOWN_SLOTS
    return args


def evaluate_episode(env, args, diagnostics, iteration, seed):
    env.fleet_help = args.fleet_help
    env.i2_diagnostics_enabled = True  # Simulator execution/arrival audit only.
    _, _, _, order_ids, _, _ = env.reset(mode='PPO2')
    tracker = TailServiceTracker(args)
    recent_demand = deque(maxlen=DEMAND_HISTORY_SLOTS)
    blocked_until = {}
    gmv = []
    for step in range(args.TIME_LEN):
        recent_demand.append([node.new_order for node in env.nodes])
        actions, passengers, surplus, deficit = demand_gap_action(
            env, order_ids, np.mean(recent_demand, axis=0),
            blocked_until, args.heuristic_relocation_budget_ratio,
            final_slot=step == args.TIME_LEN - 1,
        )
        orders = env.get_orders_by_id(actions)
        counts = [len(pairs) for pairs in passengers]
        selected_od = [(origin, order.get_end_position_id())
                       for origin, (region_orders, matched) in enumerate(zip(orders, counts))
                       for order in region_orders[matched:]]
        stay = env.n_drivers - sum(map(len, actions))
        _, _, order_ids, _ = env.step(orders, generate_order=1, mode='PPO2')
        executed = env._diagnostic_executed_relocation
        driver_ids = [driver_id for _, _, driver_id in executed]
        duplicate = len(set(driver_ids)) != len(driver_ids)
        if (stay < 0 or duplicate or counts != env.last_served_orders.tolist()
                or selected_od != env.last_executed_relocation_od
                or selected_od != env.last_arrived_relocation_od):
            raise RuntimeError(f'KM DemandGap assignment audit failed at seed {seed}, slot {step}')
        travel_slots = len(driver_ids) * (env.city_time - step)
        cost = sum(-env.drivers[driver_id].last_reward for driver_id in driver_ids)
        for driver_id in driver_ids:
            blocked_until[driver_id] = env.city_time + RELOCATION_COOLDOWN_SLOTS
        diagnostics.write(
            f'test_episode={iteration} seed={seed} slot={step} matched={sum(counts)} '
            f'relocation_selected={len(selected_od)} relocation_executed={len(executed)} '
            f'surplus_regions={surplus} deficit_regions={deficit} '
            f'relocation_vehicle_slots={travel_slots} relocation_cost={cost:.6f} '
            f'stay={stay} duplicate_driver=0 invalid_destination=0\n')
        gmv.append(env.gmv)
        observe_tail(tracker, env)
    return np.sum(gmv), env.order_response_rate, tracker


def main():
    args = parse_args()
    env, _, _, _, _ = load_envs_NYU143(driver_num=args.driver_num)
    directory = experiment_directory('KM_DemandGap', training=True)
    save_settings(directory, args)
    log = EvaluationLog(directory, 'km_demand_gap', args)
    print(f'KM DemandGap evaluation directory {log.path.parent}', flush=True)
    try:
        with (log.path.parent / 'relocation.log').open('x', encoding='utf-8', buffering=1) as diagnostics:
            for iteration in range(args.test_iter):
                seed = set_global_seed(args.test_seed + iteration)
                env.reset_randomseed(seed if args.dynamic_env else args.env_seed * 1000)
                gmv, orr, tracker = evaluate_episode(env, args, diagnostics, iteration, seed)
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
