"""Price-based Greedy evaluation on the released NYU143 simulator."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run.run_mdp import (add_evaluation_arguments, validate_evaluation_arguments,
                         experiment_directory, save_settings, EvaluationLog,
                         TailServiceTracker, observe_tail, load_envs_NYU143,
                         set_global_seed, UINT32_MASK)


def greedy_action(env):
    actions = []
    for node in env.nodes:
        candidates = [(index, order) for index, order in enumerate(node.orders)
                      if not order.served]
        # Order.get_state()[2] is price * 0.1, preserving the original objective.
        candidates.sort(key=lambda item: item[1].get_state()[2], reverse=True)
        actions.append([(node.get_node_index(), index) for index, _ in candidates])
    return actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('test',), default='test')
    add_evaluation_arguments(parser)
    args = parser.parse_args()
    validate_evaluation_arguments(args)
    args.fleet_help = False
    directory = experiment_directory(args.exp_name or 'Greedy')
    save_settings(directory, args)
    env, _, _, _, _ = load_envs_NYU143(driver_num=args.driver_num)
    env.fleet_help = False
    env.reset_randomseed(0)
    log = EvaluationLog(directory, 'greedy', args)
    try:
        for iteration in range(args.test_iter):
            seed = args.test_seed + iteration
            set_global_seed(seed)
            env.reset_randomseed(seed & UINT32_MASK if args.dynamic_env else args.env_seed * 1000)
            env.reset()
            tracker = TailServiceTracker(args)
            gmv = 0.0
            for _ in range(args.TIME_LEN):
                orders = env.get_orders_by_id(greedy_action(env))
                env.step(orders, generate_order=1, mode='MDP')
                observe_tail(tracker, env)
                gmv += env.gmv
            log.episode(iteration, seed, gmv, env.order_response_rate, tracker)
        log.finish()
    finally:
        log.close()


if __name__ == '__main__':
    main()
