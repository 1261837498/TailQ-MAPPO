"""Hand-solvable Eq. (5), causal OD history and actual NYC simulator mapping checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from baselines.mpc_lstm.forecaster import (
    BACK, FORWARD, STEPS, CausalHistory, demand_seeds, forecast_validation, new_od_counts,
    require_disjoint_seeds, windows,
)
from baselines.mpc_lstm.optimizer import Plan, solve_mpc
from run.run_MPCLSTM import (FORMAL_PASSENGER_FIRST, NYCNetwork, check_formal_protocol, load_envs_NYU143,
                            parse_args, test_directory as make_test_directory)


class MPCModelTests(unittest.TestCase):
    def solve(self, supply, forecast, waiting, **kwargs):
        arcs = np.asarray([[0, 0], [0, 1], [1, 0], [1, 1]])
        return solve_mpc(np.asarray(supply), np.asarray([0, 1, 0]), np.asarray([1, 0, 0]),
                         np.asarray([2, 2, 1]), arcs, np.asarray(forecast),
                         np.asarray(waiting, dtype=int).reshape(-1, 3), drop_cost=100,
                         rebalance_cost=1, idle_cost=0, time_limit=5, relative_gap=0, **kwargs)

    def test_draw_limit_reoptimizes_with_forced_stay_and_flow_conservation(self):
        supply = [[110, 0], [0, 0], [0, 0], [0, 0]]
        forecast = [[0, 0, 0], [0, 105, 0], [0, 0, 0], [0, 0, 0]]
        uncapped = self.solve(supply, forecast, [])
        capped = self.solve(supply, forecast, [], first_step_draw_limit=[98, 100])
        np.testing.assert_array_equal(uncapped.rebalancing, [5, 105, 0, 0])
        np.testing.assert_array_equal(capped.rebalancing, [12, 98, 0, 0])
        self.assertEqual(capped.diagnostics['horizon_passenger'], 98)
        self.assertEqual(capped.diagnostics['horizon_drop'], 7)
        self.assertEqual(capped.diagnostics['flow_residual'], 0)

    def test_exhausted_draw_budget_blocks_remaining_current_passenger(self):
        plan = self.solve([[2, 0], [0, 0], [0, 0], [0, 0]],
                          np.zeros((4, 3), dtype=int), [[0, 0, 1]], first_step_draw_limit=[0, 100])
        np.testing.assert_array_equal(plan.passenger, [0, 0, 0])
        np.testing.assert_array_equal(plan.rebalancing, [2, 0, 0, 0])
        self.assertEqual(plan.diagnostics['planned_drop_now'], 1)
        self.assertEqual(plan.diagnostics['flow_residual'], 0)

    def test_rebalance_then_two_slot_passenger_arrival(self):
        # One car must relocate 0->1 at offset 0. It serves 1->0 at offset 1,
        # cannot reach the offset-2 request from 0, and serves the offset-3 request.
        plan = self.solve([[1, 0], [0, 0], [0, 0], [0, 0]],
                          [[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]], [])
        np.testing.assert_array_equal(plan.rebalancing, [0, 1, 0, 0])
        np.testing.assert_array_equal(plan.passenger, [0, 0, 0])
        self.assertEqual(plan.diagnostics['status'], 'optimal')
        self.assertEqual(plan.diagnostics['objective'], 101)
        self.assertEqual(plan.diagnostics['horizon_passenger'], 2)
        self.assertEqual(plan.diagnostics['horizon_drop'], 1)
        self.assertEqual(plan.diagnostics['constraint_residual'], 0)

    def test_committed_arrival_waiting_and_expiring_cohort(self):
        plan = self.solve([[0, 0], [1, 0], [0, 0], [0, 0]],
                          np.zeros((4, 3), dtype=int), [[0, 0, 1], [0, 1, 1]])
        self.assertEqual(plan.diagnostics['status'], 'optimal')
        self.assertEqual(plan.diagnostics['objective'], 175)
        self.assertEqual(plan.diagnostics['planned_wait_later'], 1)
        self.assertEqual(plan.diagnostics['planned_drop_now'], 1)
        self.assertEqual(plan.diagnostics['horizon_passenger'], 1)
        self.assertEqual(plan.diagnostics['flow_residual'], 0)


class ForecastTests(unittest.TestCase):
    def test_positive_od_error_and_regional_cancellation(self):
        class ConstantRates:
            def __call__(self, history):
                return torch.zeros((len(history), FORWARD, 3))

        days = np.broadcast_to(np.asarray([1, 2, 0], dtype=np.float32), (1, STEPS, 3))
        report = forecast_validation(ConstantRates(), days, days, np.asarray([0, 0, 1]), 2, 32)
        self.assertEqual(report['train_supported_od'], 2)
        metrics = report['results']['lstm']
        self.assertEqual(metrics['all_grid_od']['mae'], 0.5)
        self.assertAlmostEqual(metrics['reachable_od']['mae'], 2 / 3)
        self.assertEqual(metrics['positive_target_od']['mae'], 0.5)
        self.assertEqual(metrics['region_outbound']['mae'], 1.0)
        self.assertEqual(metrics['city_total']['mae'], 0.0)
        for name in ('persistence', 'train_slot_mean'):
            self.assertEqual(report['results'][name]['reachable_od']['rmse'], 0.0)

    def test_splits_and_history_are_causal(self):
        train, validation = demand_seeds(15, 3)
        require_disjoint_seeds(train, validation)
        require_disjoint_seeds(train + validation, [326000, 1100000, 1314520, 1314524])
        with self.assertRaises(ValueError):
            require_disjoint_seeds(train, [train[0] + 50])

        days = np.arange(2 * STEPS, dtype=np.float32).reshape(2, STEPS, 1)
        day = np.asarray([1, 1, 0])
        slot = np.asarray([0, 65, STEPS - 2])
        inputs, targets, valid = windows(days, day, slot)
        self.assertEqual(inputs[0, -1, 0], STEPS)
        self.assertTrue((inputs[0, :-1] == 0).all())
        self.assertEqual(int(valid[-1].sum()), 1)
        self.assertEqual(targets[1, 0, 0], inputs[1, -1, 0] + 1)
        changed = days.copy()
        changed[1, 66:] += 10000
        np.testing.assert_array_equal(inputs, windows(changed, day, slot)[0])

        class InputRecorder:
            def __call__(self, history):
                self.history = history.numpy().copy()
                return torch.zeros((1, FORWARD, 1))

        model = InputRecorder()
        history = CausalHistory(1)
        for current in days[1, :66]:
            history.predict(model, current)
        np.testing.assert_array_equal(model.history, inputs[1:2])
        self.assertEqual(model.history.shape, (1, BACK, 1))


class SimulatorMappingTests(unittest.TestCase):
    def test_passenger_fifo_keeps_candidates_beyond_100_in_waiting(self):
        network = NYCNetwork.__new__(NYCNetwork)
        network.origin = network.destination = np.asarray([0])
        network.duration = np.asarray([1])
        env = SimpleNamespace(nodes=[None], city_time=1)
        supply = np.zeros((25, 1), dtype=int)
        supply[0, 0] = 115
        candidates = [(1, i, 2, None) for i in reversed(range(112))] + [(0, 112, 1, None)]
        residual, waiting, reserved = network.reserve_passengers(
            env, supply, np.asarray([[0, 0, 1], [0, 1, 112]]), {0: candidates}, 100)
        self.assertEqual(reserved[0], [(0, 112)] + [(0, i) for i in range(99)])
        np.testing.assert_array_equal(waiting, [[0, 1, 13]])
        self.assertEqual(residual[0, 0], 15)
        self.assertEqual(residual[1, 0], 100)

    def test_passenger_first_reserves_supply_and_preserves_pickup_on_solver_failure(self):
        env, *_ = load_envs_NYU143()
        env.fleet_help = True
        env.i2_diagnostics_enabled = True
        network = NYCNetwork(env)
        env.reset_randomseed(1100000)
        env.reset(mode='PPO2')
        _, _, candidates, _ = env.step([[] for _ in env.nodes], generate_order=1, mode='PPO2')
        supply, waiting, by_od, fleet = network.observe(env, candidates)
        residual, residual_waiting, reserved = network.reserve_passengers(env, supply, waiting, by_od)
        passenger_counts = np.zeros(env.n_nodes, dtype=int)
        for od, choices in by_od.items():
            passenger_counts[network.origin[od]] += len(choices)
        counts = np.asarray(list(map(len, reserved)))
        np.testing.assert_array_equal(counts, np.minimum(passenger_counts, supply[0]))
        self.assertEqual(len({order for region in reserved for order in region}), counts.sum())
        self.assertEqual(waiting[:, 2].sum() - residual_waiting[:, 2].sum(), counts.sum())
        self.assertEqual(residual.sum(), supply.sum())
        np.testing.assert_array_equal(supply[0] - residual[0], counts)
        auto_orders, expected_idle = network.actions(env, Plan(None, None, {}), residual, by_od, fleet, reserved)
        returns = np.zeros_like(supply)
        for i, orders in enumerate(auto_orders):
            expected = sorted((begin, index) for od, choices in by_od.items() if network.origin[od] == i
                              for begin, index, _, _ in choices)
            self.assertEqual(reserved[i], [(i, index) for _, index in expected[:counts[i]]])
            for order in orders:
                returns[order.get_duration(), order.get_end_position_id()] += 1
        np.testing.assert_array_equal(residual[1:] - supply[1:], returns[1:])
        env.step(auto_orders, generate_order=1, mode='PPO2')
        np.testing.assert_array_equal(env.last_served_orders, counts)
        self.assertEqual(len(env.last_executed_relocation_od), 0)
        np.testing.assert_array_equal(expected_idle, [node.idle_driver_num for node in env.nodes])

    def test_fifo_and_shared_capacity_in_actual_environment(self):
        env, *_ = load_envs_NYU143()
        env.fleet_help = True
        env.i2_diagnostics_enabled = True
        network = NYCNetwork(env)
        env.reset_randomseed(1100000)
        env.reset(mode='PPO2')
        _, _, candidates, _ = env.step([[] for _ in env.nodes], generate_order=1, mode='PPO2')
        new_od_counts(env, network.od_index)
        supply, _, by_od, fleet = network.observe(env, candidates)
        od = next(od for od, choices in by_od.items()
                  if len({row[0] for row in choices}) > 1 and supply[0, network.origin[od]] >= 3)
        region = network.origin[od]
        edge = next(index for index, (i, j) in enumerate(network.fleet_arcs) if i == region and i != j)
        passengers = np.zeros(len(network.origin), dtype=int)
        rebalancing = np.zeros(len(network.fleet_arcs), dtype=int)
        passengers[od] = 1
        rebalancing[edge] = 2
        actions, expected = network.actions(env, Plan(passengers, rebalancing, {}), supply, by_od, fleet)
        oldest = min(by_od[od])[3]
        self.assertIs(actions[region][0], oldest)
        self.assertLess(oldest.get_begin_time(), env.city_time)
        self.assertIs(actions[region][1], actions[region][2])
        env.step(actions, generate_order=1, mode='PPO2')
        self.assertTrue(oldest.served)
        self.assertEqual(env.last_served_orders.sum(), 1)
        self.assertEqual(len(env.last_executed_relocation_od), 2)
        self.assertEqual(env.last_executed_relocation_od, env.last_arrived_relocation_od)
        np.testing.assert_array_equal(expected, [node.idle_driver_num for node in env.nodes])
        self.assertEqual(sum(expected) + sum(d.onservice for d in env.drivers.values()), 2000)
        rebalancing[edge] = supply[0, region]
        with self.assertRaises(RuntimeError):
            network.actions(env, Plan(passengers, rebalancing, {}), supply, by_od, fleet)


class EvaluationConfigTests(unittest.TestCase):
    def test_formal_passenger_first_rejects_changes_but_leaves_development_and_joint_available(self):
        formal = dict(FORMAL_PASSENGER_FIRST, execution_semantics='passenger_first', test_seed=1314520, test_iter=5)
        check_formal_protocol(formal)
        for key, value in (('solver_time_limit', 300), ('solver_gap', 0.01), ('forecaster_sha256', 'other'),
                           ('fleet_action_capacity_policy', 'uncapped'), ('dynamic_env', False)):
            with self.assertRaisesRegex(ValueError, key):
                check_formal_protocol(dict(formal, **{key: value}))
        check_formal_protocol(dict(formal, test_seed=1100000, solver_time_limit=300))
        check_formal_protocol(dict(formal, execution_semantics='joint', fleet_action_capacity_policy='uncapped'))

    def test_formal_entry_defaults_and_unique_test_directories(self):
        base = ['--mode', 'test', '--model_dir', 'checkpoint', '--test_seed', '1100000', '--test_iter', '1']
        joint = parse_args(base)
        passenger = parse_args(base + ['--execution_semantics', 'passenger_first'])
        audit = parse_args(['--mode', 'audit_solver', *base[2:], '--dynamic_env',
                            '--execution_semantics', 'passenger_first'])
        self.assertEqual((joint.execution_semantics, joint.action_capacity), ('joint', 'uncapped'))
        self.assertEqual(passenger.action_capacity, 'draw100')
        self.assertEqual(audit.action_capacity, 'uncapped')
        with TemporaryDirectory() as model_dir:
            checkpoint = Path(model_dir) / 'Forecaster.pt'
            first, second, legacy = [make_test_directory(checkpoint, args) for args in (passenger, passenger, joint)]
            self.assertEqual(len({first, second, legacy}), 3)
            self.assertTrue(all(path.parent == checkpoint.parent / 'test' for path in (first, second, legacy)))
            self.assertIn('passenger_first_draw100', first.name)
            self.assertIn('joint_uncapped', legacy.name)


if __name__ == '__main__':
    unittest.main()
