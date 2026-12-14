from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import run_KM as km
from run import run_NoRebalancing as nr
from run import run_greedy as greedy
from simulator.objects import Node, Order


class MatchingTests(unittest.TestCase):
    def test_capacity_prices_ties_and_valid_unique_passengers(self):
        node = Node(0)
        node.layers_neighbors_id = [[1, 2]]
        node.idle_driver_num = 2
        node.orders = [
            Order(node, node, 8, 1, 4),
            Order(node, node, 8, 1, 9),
            Order(node, node, 8, 1, 4),
            Order(node, node, 6, 1, 100),  # Expired at slot 8.
            Order(node, node, 8, 1, 100),  # Already served.
            Order(node, node, 8, 1, 100, service_type=1),
            Order(node, node, 8, 1, 100, service_type=0),
            Order(node, node, 9, 1, 100),  # Future order.
            Order(node, node, 7, 1, 2),  # Equality at the expiry boundary is valid.
        ]
        node.orders[4].set_assigned_time(8)
        env = SimpleNamespace(nodes=[node], city_time=8, fleet_help=False, neighbor_dispatch=False)
        candidates = [[(0, index) for index in (6, 2, 1, 5, 7, 3, 0, 4, 1, 8)]]
        self.assertEqual(nr.revenue_greedy_action(env, candidates), [[(0, 1), (0, 0)]])
        node.idle_driver_num = 5
        self.assertEqual(nr.revenue_greedy_action(env, candidates), [[(0, 1), (0, 0), (0, 2), (0, 8)]])
        self.assertEqual(nr.revenue_greedy_action(env, [[(0, 5), (0, 6)]]), [[]])
        node.idle_driver_num = 0
        self.assertEqual(nr.revenue_greedy_action(env, candidates), [[]])


class NYCEquivalenceTests(unittest.TestCase):
    @staticmethod
    def order_key(order):
        return (order.get_begin_position_id(), order.get_end_position_id(), order.get_begin_time(),
                order.get_duration(), order.get_wait_time(), order.get_price())

    def trace_episode(self, method, args):
        env, _, _, _, _ = nr.load_envs_NYU143(driver_num=args.driver_num)
        self.assertFalse(env.fleet_help or env.neighbor_dispatch)
        seed = nr.set_global_seed(args.test_seed)
        env.reset_randomseed(seed)
        reset, step = env.reset, env.step
        update_status = env.step_driver_status_control
        rows = []
        candidate_ids = None
        unmatched_idle = ()
        arrived_cross_region = 0

        def traced_reset(*reset_args, **kwargs):
            nonlocal candidate_ids
            result = reset(*reset_args, **kwargs)
            candidate_ids = result[3]
            return result

        def traced_status():
            nonlocal unmatched_idle, arrived_cross_region
            idle = tuple((node.get_node_index(), driver_id) for node in env.nodes
                         for driver_id, driver in node.drivers.items()
                         if driver.online and not driver.onservice)
            unmatched_idle = idle
            arriving = [(driver, driver.order.get_end_position()) for driver in env.drivers.values()
                        if driver.onservice and driver.order.get_service_type() == -1
                        and driver.order.get_begin_position() is not driver.order.get_end_position()
                        and driver.order.get_assigned_time() + driver.order.get_duration()
                        + driver.order.get_pickup_time() == env.city_time]
            update_status()
            for origin, driver_id in idle:
                driver = env.drivers[driver_id]
                self.assertTrue(driver.online and not driver.onservice)
                self.assertEqual(driver.get_node_id(), origin)
            for driver, destination in arriving:
                self.assertFalse(driver.onservice)
                self.assertIs(driver.node, destination)
            arrived_cross_region += len(arriving)

        def traced_step(orders, *step_args, **kwargs):
            nonlocal candidate_ids
            indices = {id(order): index for node in env.nodes for index, order in enumerate(node.orders)}
            real = tuple((indices[id(order)], self.order_key(order)) for region in orders for order in region
                         if order.get_service_type() == -1)
            eligible = []
            for node, candidates in zip(env.nodes, candidate_ids):
                for origin, index in candidates:
                    order = env.nodes[origin].orders[index]
                    if (order.get_service_type() == -1 and not order.served
                            and order.get_begin_position() is node and order.get_price() > 0
                            and order.get_begin_time() <= env.city_time
                            <= order.get_begin_time() + order.get_wait_time()):
                        eligible.append((index, self.order_key(order)))
            idle_before = tuple(node.idle_driver_num for node in env.nodes)
            self.assertFalse(any(order.get_service_type() > 0 for row in orders for order in row))
            result = step(orders, *step_args, **kwargs)
            if kwargs['mode'] == 'PPO2':
                candidate_ids = result[2]
            else:
                candidate_ids = [[(node.get_node_index(), i) for i, order in enumerate(node.orders)
                                  if not order.served] for node in env.nodes]
            served = tuple(int(value) for value in env.last_served_orders)
            self.assertEqual(len(unmatched_idle), sum(idle_before) - sum(served))
            rows.append(dict(eligible=tuple(eligible), selected=real, served=served,
                             idle_before=idle_before, idle_after=tuple(node.idle_driver_num for node in env.nodes),
                             unmatched_idle=len(unmatched_idle), vehicles=len(env.drivers),
                             gmv=env.gmv, orr=env.order_response_rate))
            return result

        env.reset, env.step = traced_reset, traced_step
        env.step_driver_status_control = traced_status
        result = method(env, args)
        self.assertEqual((env.city_time, len(rows)), (144, 144))
        self.assertGreater(arrived_cross_region, 0)
        self.assertTrue(all(row['vehicles'] == 2000 for row in rows))
        return rows, result, arrived_cross_region

    @staticmethod
    def greedy_mdp_episode(env, args):
        env.reset()
        tracker = nr.TailServiceTracker(args)
        gmv = 0
        for _ in range(args.TIME_LEN):
            env.step(env.get_orders_by_id(greedy.greedy_action(env)), generate_order=1, mode='MDP')
            nr.observe_tail(tracker, env)
            gmv += env.gmv
        return gmv, env.order_response_rate, tracker

    def test_fixed_seed_full_episode_km_revenue_equivalence(self):
        args = nr.parse_args(['--test_iter', '1', '--test_seed', '1314520', '--dynamic_env'])
        km_rows, km_result, km_arrivals = self.trace_episode(km.evaluate_episode, args)
        nr_rows, nr_result, nr_arrivals = self.trace_episode(nr.evaluate_episode, args)
        self.assertEqual(km_arrivals, nr_arrivals)
        self.assertEqual(km_result[:2], nr_result[:2])
        self.assertEqual(km_result[2].step_metrics, nr_result[2].step_metrics)
        self.assertEqual(km_result[2].episode_summary(), nr_result[2].episode_summary())
        for day_slot, (km_row, nr_row) in enumerate(zip(km_rows, nr_rows)):
            with self.subTest(slot=day_slot):
                self.assertEqual(km_row, nr_row)
        totals = nr_result[3]
        self.assertEqual(totals['selected_fleet_actions'], 0)
        self.assertEqual(totals['executed_fleet_actions'], 0)
        self.assertEqual(totals['selected_passenger_orders'], sum(len(row['selected']) for row in nr_rows))
        self.assertEqual(totals['executed_passenger_matches'], sum(sum(row['served']) for row in nr_rows))
        self.assertEqual(totals['idle_vehicles_after_matching'], sum(row['unmatched_idle'] for row in nr_rows))
        self.assertGreater(totals['executed_passenger_matches'], 0)
        print(f'KM_EQUIVALENCE seed={args.test_seed} slots={len(nr_rows)} '
              f'cross_region_passenger_arrivals={nr_arrivals} '
              f'max_idle_region={max(max(row["idle_before"]) for row in nr_rows)} '
              + nr.count_fields(totals), flush=True)

        greedy_rows, greedy_result, greedy_arrivals = self.trace_episode(self.greedy_mdp_episode, args)
        different_submissions = 0
        for slot, (km_row, greedy_row) in enumerate(zip(km_rows, greedy_rows)):
            with self.subTest(greedy_slot=slot):
                different_submissions += km_row['selected'] != greedy_row['selected']
                self.assertEqual({k: v for k, v in km_row.items() if k != 'selected'},
                                 {k: v for k, v in greedy_row.items() if k != 'selected'})
        self.assertGreater(different_submissions, 0)
        self.assertEqual(km_arrivals, greedy_arrivals)
        self.assertAlmostEqual(km_result[0], greedy_result[0], places=8)
        self.assertEqual(km_result[1], greedy_result[1])
        self.assertEqual(km_result[2].step_metrics, greedy_result[2].step_metrics)
        print(f'GREEDY_MDP seed={args.test_seed} differing_passenger_submission_slots='
              f'{different_submissions}; execution, idle counts and step risk equal', flush=True)


if __name__ == '__main__':
    unittest.main()
