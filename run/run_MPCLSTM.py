"""Fit an OD LSTM or evaluate the paper-based MPC-LSTM comparator."""

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
import hashlib
from itertools import chain
import json
from pathlib import Path
import re
import sys
from tempfile import mkdtemp
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from highspy import Highs
import torch

from baselines.mpc_lstm.forecaster import (
    BACK, FORWARD, HORIZON, REFERENCE_STATIC_SEED, REFERENCE_TEST_SEED, STEPS,
    CausalHistory, DemandLSTM, demand_seeds, fit, forecast_validation, historical_days, integer_forecast,
    new_od_counts, require_disjoint_seeds,
)
from baselines.mpc_lstm.optimizer import Plan, solve_mpc
from run.run_mdp import (
    METRICS, TailServiceTracker, add_comparison_city_arguments, add_evaluation_arguments,
    configure_comparison_city, experiment_directory, load_comparison_env,
    load_envs_NYU143, observe_tail, save_settings, set_global_seed,
    validate_evaluation_arguments,
)

DEVELOPMENT_SEED = 1100000
DEVELOPMENT_SLOTS = (53, 58, 62, 71, 95, 101, 114, 133, 134)
DEVELOPMENT_BUDGETS = (30, 90, 180)
FORECAST_AUDIT_SEEDS = (920000, 921000, 922000)
MAPPO_DRAWS = 100
FORMAL_PASSENGER_FIRST = dict(solver_time_limit=30.0, solver_gap=0.001,
                              fleet_action_capacity_policy='draw100', dynamic_env=True,
                              forecaster_sha256='b7d0cf265e93a058683d7b1729d1419f355c5b37f6d890e7ca5ca651a23d8779',
                              solver_highs='1.16.0', drop_cost=1000.0, rebalance_cost=1.0, idle_cost=0.0)
MATRIX_INPUTS = ('supply', 'origin', 'destination', 'duration', 'fleet_arcs', 'forecast', 'waiting')
REGION_FIELDS = ('slot', 'region', 'idle', 'fleet_eligible', 'passenger_candidates',
                 'fleet_templates', 'all_candidates', 'planned_passenger', 'planned_fleet',
                 'actual_passenger', 'actual_fleet', 'idle_over_draw_cap', 'candidates_over_cap',
                 'executed_over_draw_cap', 'passenger_opportunity', 'capped_passenger_opportunity',
                 'passenger_opportunity_after_fleet', 'unused_passenger_opportunity_after_fleet',
                 'reserved_passenger', 'passenger_candidates_above_100', 'remaining_draw_budget')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', required=True,
                        choices=('train_forecaster', 'test', 'audit_solver', 'audit_forecaster'))
    parser.add_argument('--model_dir', type=Path)
    parser.add_argument('--forecast_seed', type=int, default=2026)
    parser.add_argument('--train_days', type=int, default=15)
    parser.add_argument('--validation_days', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--torch_threads', type=int, default=2)
    parser.add_argument('--drop_cost', type=float, default=1000.0)
    parser.add_argument('--rebalance_cost', type=float, default=1.0)
    parser.add_argument('--idle_cost', type=float, default=0.0)
    parser.add_argument('--solver_time_limit', type=float, default=30.0)
    parser.add_argument('--solver_gap', type=float, default=0.001)
    parser.add_argument('--audit_slots', nargs='*', type=int)
    parser.add_argument('--audit_budgets', nargs='+', type=int)
    parser.add_argument('--audit_reference', type=Path)
    parser.add_argument('--execution_semantics', choices=('joint', 'passenger_first'),
                        help='Defaults to passenger_first for Chengdu testing, joint otherwise')
    parser.add_argument('--action_capacity', choices=('draw100', 'uncapped'),
                        help='Passenger-first defaults to draw100 in test mode and uncapped in audits')
    add_evaluation_arguments(parser)
    add_comparison_city_arguments(parser)
    args = parser.parse_args(argv)
    try:
        validate_evaluation_arguments(args)
        configure_comparison_city(args, test=args.mode in ('test', 'audit_solver'))
        if args.execution_semantics is None:
            args.execution_semantics = ('passenger_first' if args.city == 'chengdu' and args.mode == 'test'
                                        else 'joint')
        args.train_seeds, args.validation_seeds = demand_seeds(args.train_days, args.validation_days)
        require_disjoint_seeds([REFERENCE_STATIC_SEED, *range(REFERENCE_TEST_SEED,
                                                            REFERENCE_TEST_SEED + 5)],
                               args.train_seeds + args.validation_seeds)
        if args.mode != 'train_forecaster' and args.model_dir is None:
            raise ValueError('Testing and diagnostics require --model_dir')
        if args.mode in ('test', 'audit_solver'):
            if not 0 <= args.test_seed <= args.test_seed + args.test_iter - 1 <= 2**32 - 1:
                raise ValueError('Invalid evaluation seed range')
        if args.mode == 'test' and args.exp_name is not None:
            raise ValueError('Testing writes beside the checkpoint without --exp_name')
        if args.mode == 'audit_solver':
            if args.city == 'chengdu' and args.audit_reference:
                raise ValueError('The frozen solver audit reference is for NYC Grid143')
            if not args.dynamic_env or args.test_seed != DEVELOPMENT_SEED or args.test_iter != 1:
                raise ValueError('Solver audit requires one dynamic development day')
            args.audit_slots = DEVELOPMENT_SLOTS if args.audit_slots is None else tuple(args.audit_slots)
            args.audit_budgets = tuple(args.audit_budgets or DEVELOPMENT_BUDGETS)
            if (tuple(sorted(set(args.audit_budgets))) != args.audit_budgets or args.audit_budgets[0] <= 0
                    or args.solver_time_limit != args.audit_budgets[0]
                    or tuple(sorted(set(args.audit_slots))) != args.audit_slots
                    or any(not 0 <= slot < STEPS for slot in args.audit_slots)
                    or (len(args.audit_budgets) > 1 and not args.audit_slots)):
                raise ValueError('Audit budgets and slots must be increasing and distinct, with the first budget used online')
            if args.audit_reference and (not args.audit_slots or args.execution_semantics != 'joint'):
                raise ValueError('Reference replay requires joint execution and snapshot slots')
        elif args.audit_slots is not None or args.audit_budgets is not None or args.audit_reference:
            raise ValueError('Development audit settings require --mode audit_solver')
        if args.mode not in ('test', 'audit_solver') and (args.execution_semantics != 'joint' or args.action_capacity):
            raise ValueError('Execution semantics and capacity are evaluation settings')
        if args.action_capacity is None:
            args.action_capacity = ('draw100' if args.mode == 'test' and args.execution_semantics == 'passenger_first'
                                    else 'uncapped')
        if args.action_capacity == 'draw100' and args.execution_semantics != 'passenger_first':
            raise ValueError('draw100 is the shared-action limit for passenger_first')
        if args.mode == 'train_forecaster' and args.model_dir is not None:
            raise ValueError('Forecast training starts with new weights')
        if (min(args.epochs, args.width, args.batch_size, args.torch_threads) < 1
                or not 0 <= args.forecast_seed <= 2**32 - 1):
            raise ValueError('Invalid forecast training parameter')
        positive = [args.learning_rate, args.drop_cost, args.rebalance_cost, args.solver_time_limit]
        if (not np.isfinite(positive).all() or min(positive) <= 0
                or not 0 <= args.idle_cost < args.rebalance_cost or not 0 <= args.solver_gap < 1):
            raise ValueError('Invalid cost, time limit or relative gap')
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return args


class NYCNetwork:
    def __init__(self, env):
        if env.n_intervals != STEPS or env.neighbor_dispatch:
            raise ValueError('MPC-LSTM requires 144 slots and local pickup')
        # This is physical travel topology, independent of the OD intensity template.
        self.origin, self.destination = np.nonzero((env.neighbor_dis >= 0)
                                                    & (env.neighbor_dis < len(env.order_price_dist)))
        self.duration = np.maximum(1, env.neighbor_dis[self.origin, self.destination]).astype(int)
        self.od_index = np.full((env.n_nodes, env.n_nodes), -1, dtype=int)
        self.od_index[self.origin, self.destination] = np.arange(len(self.origin))
        self.fleet_arcs = np.asarray([(i, j) for i, node in enumerate(env.nodes)
                                     for j in (i, *node.layers_neighbors_id[0])])

    def observe(self, env, candidates):
        supply = np.zeros((HORIZON, env.n_nodes), dtype=int)
        by_od = defaultdict(list)
        fleet = {}
        cohorts = Counter()
        for i, indices in enumerate(candidates):
            node = env.nodes[i]
            if node.fleet_driver_num != node.idle_driver_num:
                raise RuntimeError('MPC requires the standard fully Fleet-eligible RLmerge configuration')
            supply[0, i] = node.idle_driver_num
            for origin, index in indices:
                order = node.orders[index]
                destination = order.get_end_position_id()
                if origin != i or order.get_begin_position() is not node:
                    raise RuntimeError('Found a nonlocal simulator candidate')
                if order.get_service_type() > 0:
                    fleet[i, destination] = (i, index)
                elif order.get_service_type() == -1:
                    expires = order.get_begin_time() + order.get_wait_time()
                    if not order.get_begin_time() <= env.city_time <= expires or order.served:
                        raise RuntimeError('Found a passenger outside its pickup window')
                    od = self.od_index[i, destination]
                    if od < 0 or order.get_duration() != self.duration[od] or order.get_pickup_time():
                        raise RuntimeError('Unexpected passenger trip duration or topology')
                    latest = min(expires - env.city_time, STEPS - 1 - env.city_time, HORIZON - 1)
                    cohorts[od, latest] += 1
                    by_od[od].append((order.get_begin_time(), index, expires, order))
        if len(candidates) != env.n_nodes:
            raise RuntimeError('Missing simulator candidate rows')
        for driver in env.drivers.values():
            if driver.onservice:
                order = driver.order
                delay = (order.get_assigned_time() + order.get_duration()
                         + order.get_pickup_time() - env.city_time)
                if delay <= 0:
                    raise RuntimeError('An in-transit driver should already have arrived')
                if delay < HORIZON:
                    supply[delay, order.get_end_position_id()] += 1
        waiting = np.asarray([(od, latest, count) for (od, latest), count in sorted(cohorts.items())],
                             dtype=int).reshape(-1, 3)
        return supply, waiting, by_od, fleet

    def reserve_passengers(self, env, supply, waiting, by_od, draw_cap=None):
        """Reserve each origin's waiting queue before optimizing the remaining vehicles."""
        residual = supply.copy()
        cohorts = Counter({(od, latest): count for od, latest, count in waiting})
        queues = [[] for _ in env.nodes]
        for od, choices in by_od.items():
            queues[self.origin[od]].extend((begin, index, expires, od) for begin, index, expires, _ in choices)
        reserved = [[] for _ in env.nodes]
        capacity = supply[0] if draw_cap is None else np.minimum(supply[0], draw_cap)
        for i, queue in enumerate(queues):
            for _, index, expires, od in sorted(queue)[:capacity[i]]:
                reserved[i].append((i, index))
                residual[0, i] -= 1
                arrival = self.duration[od]
                if arrival < HORIZON:
                    residual[arrival, self.destination[od]] += 1
                latest = min(expires - env.city_time, STEPS - 1 - env.city_time, HORIZON - 1)
                cohorts[od, latest] -= 1
        residual_waiting = np.asarray([(od, latest, count) for (od, latest), count in sorted(cohorts.items())
                                       if count > 0], dtype=int).reshape(-1, 3)
        return residual, residual_waiting, reserved

    def actions(self, env, plan, supply, by_od, fleet, reserved=None):
        actions = [[] for _ in env.nodes]
        arrivals = supply[1].copy()
        if plan.passenger is not None:
            for od in np.flatnonzero(plan.passenger):
                count = plan.passenger[od]
                choices = sorted(by_od[od])
                if count > len(choices):
                    raise RuntimeError('Planned current passenger pickup exceeds real orders')
                region = self.origin[od]
                actions[region].extend((region, index) for _, index, _, _ in choices[:count])
                if self.duration[od] == 1:
                    arrivals[self.destination[od]] += count
            for (i, j), count in zip(self.fleet_arcs, plan.rebalancing):
                if i != j and count:
                    actions[i].extend([fleet[i, j]] * count)
                    arrivals[j] += count
        departures = np.fromiter(map(len, actions), dtype=int)
        if (departures > supply[0]).any():
            raise RuntimeError('MPC passenger and Fleet actions exceed shared idle capacity')
        if reserved is not None:
            if plan.passenger is not None and plan.passenger.any():
                raise RuntimeError('An exhausted current passenger queue has a second pickup plan')
            actions = [passengers + remaining for passengers, remaining in zip(reserved, actions)]
        return env.get_orders_by_id(actions), supply[0] - departures + arrivals


def matrix_snapshot(directory, slot, inputs, matrix, costs, rhs, upper, lower=None, *, draw_limit=None):
    # Canonical little-endian CSC arrays make the fingerprint independent of local integer widths.
    fields = dict(shape=np.asarray(matrix.shape, dtype='<i8'),
                  indptr=matrix.indptr.astype('<i8'), indices=matrix.indices.astype('<i8'),
                  data=matrix.data.astype('<f8'), costs=costs.astype('<f8'), rhs=rhs.astype('<f8'),
                  upper=upper.astype('<f8'))
    if lower is not None:
        fields['lower'] = lower.astype('<f8')
    hasher = hashlib.sha256()
    for values in fields.values():
        hasher.update(values.tobytes())
    sha = hasher.hexdigest()
    if inputs is not None:
        if draw_limit is not None:
            fields['input_first_step_draw_limit'] = draw_limit
        np.savez_compressed(directory / f'matrix_{slot:03d}.npz', fingerprint=sha, **fields,
                            **{f'input_{key}': value for key, value in zip(MATRIX_INPUTS, inputs)})
    return sha


def write_replay_row(log, slot, budget, sha, plan, *, vehicle_error=None, mapping_error=None):
    record = dict(plan.diagnostics, slot=slot, budget_s=budget, matrix_sha256=sha,
                  verified_incumbent=plan.passenger is not None,
                  would_fallback=plan.passenger is None,
                  vehicle_error=vehicle_error, mapping_error=mapping_error)
    print(json.dumps(record, allow_nan=False), file=log, flush=True)
    print(f'matrix slot={slot} budget={budget} status={record["status"]} '
          f'gap={record.get("gap")} time_s={record["solver_s"]:.3f}', flush=True)


def log_region_actions(writer, slot, env, network, plan, supply, candidate_counts, by_od, fleet, reserved,
                       draw_limit):
    passenger_orders = np.zeros(env.n_nodes, dtype=int)
    for od, choices in by_od.items():
        passenger_orders[network.origin[od]] += len(choices)
    fleet_candidates = Counter(i for i, _ in fleet)
    actual_fleet = Counter(i for i, _ in env.last_executed_relocation_od)
    reserved_p = np.asarray(list(map(len, reserved)), dtype=int) if reserved is not None else np.zeros(env.n_nodes, dtype=int)
    planned_p = reserved_p.copy()
    planned_f = np.zeros(env.n_nodes, dtype=int)
    if plan.passenger is not None:
        np.add.at(planned_p, network.origin, plan.passenger)
        moving = network.fleet_arcs[:, 0] != network.fleet_arcs[:, 1]
        np.add.at(planned_f, network.fleet_arcs[moving, 0], plan.rebalancing[moving])
    for i in range(env.n_nodes):
        idle, orders = int(supply[0, i]), int(passenger_orders[i])
        actual_p, actual_f = int(env.last_served_orders[i]), actual_fleet[i]
        if (actual_p, actual_f) != (planned_p[i], planned_f[i]):
            raise RuntimeError(f'Per-region plan/execution mismatch at slot {slot}, region {i}')
        writer.writerow((slot, i, idle, idle, orders, fleet_candidates[i], candidate_counts[i],
                         planned_p[i], planned_f[i], actual_p, actual_f,
                         int(idle > MAPPO_DRAWS), int(candidate_counts[i] > MAPPO_DRAWS),
                         max(0, actual_p + actual_f - MAPPO_DRAWS), min(idle, orders),
                         min(idle, orders, MAPPO_DRAWS), min(idle - actual_f, orders),
                         min(idle - actual_f, orders) - actual_p, reserved_p[i],
                         max(0, orders - MAPPO_DRAWS), None if draw_limit is None else draw_limit[i]))


def od_counts_text(counts):
    return ','.join(f'{i}:{j}:{n}' for (i, j), n in sorted(counts.items()))


def evaluate(env, network, model, args, diagnostics_log, *, audit=None, reference=None, region_writer=None):
    _, _, _, candidates, _, _ = env.reset(mode='PPO2')
    history = CausalHistory(len(network.origin))
    tracker = TailServiceTracker(args)
    pending = defaultdict(list)
    solver_times, gaps, counts = [], [], Counter()
    abs_error = square_error = predictions = gmv = 0
    fleet_size = len(env.drivers)
    if fleet_size != args.driver_num:
        raise RuntimeError('Unexpected initial fleet size')
    steps = max(args.audit_slots) + 1 if reference is not None else STEPS
    for slot in range(steps):
        if env.city_time != slot:
            raise RuntimeError('Expected one simulator step per MPC decision')
        new_counts = new_od_counts(env, network.od_index)
        for rates in pending.pop(slot, ()):
            error = rates - new_counts
            abs_error += np.abs(error).sum(dtype=np.float64)
            square_error += np.square(error).sum(dtype=np.float64)
            predictions += env.n_nodes**2
        supply, waiting, by_od, fleet = network.observe(env, candidates)
        observed_supply = supply
        open_requests = int(waiting[:, 2].sum())
        reserved = draw_limit = None
        if args.execution_semantics == 'passenger_first':
            draw_cap = MAPPO_DRAWS if args.action_capacity == 'draw100' else None
            supply, waiting, reserved = network.reserve_passengers(env, supply, waiting, by_od, draw_cap)
            if draw_cap is not None:
                draw_limit = draw_cap - np.fromiter(map(len, reserved), dtype=int)
        rates = history.predict(model, new_counts)
        future = min(FORWARD, STEPS - slot - 1)
        for lead in range(future):
            pending[slot + lead + 1].append(rates[lead])
        forecast = np.zeros((HORIZON, len(network.origin)), dtype=int)
        forecast[1:future + 1] = integer_forecast(rates[:future], network.origin)
        inputs = (supply, network.origin, network.destination, network.duration,
                  network.fleet_arcs, forecast, waiting)
        snapshots = []
        capture = None
        if region_writer is not None:
            candidate_counts = list(map(len, candidates))
        if audit is not None:
            if slot in args.audit_slots:
                def capture(*fields):
                    snapshots.append(matrix_snapshot(audit[0], slot, inputs, *fields, draw_limit=draw_limit))
        plan = solve_mpc(*inputs, drop_cost=args.drop_cost, rebalance_cost=args.rebalance_cost,
                         idle_cost=args.idle_cost, time_limit=args.solver_time_limit,
                         relative_gap=args.solver_gap, capture=capture, first_step_draw_limit=draw_limit)
        raw_plan = plan
        baseline = reference[slot] if reference is not None else None
        if baseline is not None and baseline['fallback'] and plan.passenger is not None:
            # Reconstruct the recorded state trajectory without mislabeling the fresh solve.
            plan = Plan(None, None, dict(plan.diagnostics, reference_applied_fallback=True,
                                         fresh_incumbent=True))
        diag = plan.diagnostics
        fallback = plan.passenger is None
        counts[diag['status']] += 1
        counts['fallback'] += fallback
        counts['feasible'] += not fallback
        counts['limit_feasible'] += diag['status'] == 'limit' and not fallback
        solver_times.append(diag['solver_s'])
        if diag.get('gap') is not None:
            gaps.append(diag['gap'])
        actions, expected_idle = network.actions(env, plan, supply, by_od, fleet, reserved)
        if draw_limit is not None and any(len(region) > MAPPO_DRAWS for region in actions):
            raise RuntimeError(f'The integer plan exceeds the combined regional draw limit at slot {slot}')
        selected_passengers = [o for o in chain.from_iterable(actions) if o.get_service_type() == -1]
        if reserved is not None:
            planned_passenger_od = Counter((o.get_begin_position_id(), o.get_end_position_id())
                                           for o in selected_passengers)
            planned_fleet_od = Counter({tuple(arc): int(count) for arc, count in zip(network.fleet_arcs, plan.rebalancing)
                                       if arc[0] != arc[1] and count}) if not fallback else Counter()
        reserved_passenger = sum(map(len, reserved)) if reserved is not None else 0
        planned_p = reserved_passenger if reserved is not None else (None if fallback else int(plan.passenger.sum()))
        planned_r = None if fallback else int(plan.rebalancing[
            network.fleet_arcs[:, 0] != network.fleet_arcs[:, 1]].sum())
        _, _, candidates, _ = env.step(actions, generate_order=1, mode='PPO2')
        observe_tail(tracker, env)
        gmv += env.gmv
        actual_p = int(env.last_served_orders.sum())
        actual_r = len(env.last_executed_relocation_od)
        expired = sum(expires == slot and not order.served
                      for choices in by_od.values() for _, _, expires, order in choices)
        idle = np.asarray([node.idle_driver_num for node in env.nodes])
        accounted = int(idle.sum()) + sum(driver.onservice or not driver.online
                                        for driver in env.drivers.values())
        fleet_error = max(abs(accounted - fleet_size), abs(len(env.drivers) - fleet_size),
                          int(np.max(np.abs(idle - expected_idle))))
        mapping_error = (abs((planned_p or 0) - actual_p) + abs((planned_r or 0) - actual_r)
                         + sum(not order.served for order in selected_passengers))
        if reserved is not None:
            passenger_od = Counter((order.get_begin_position_id(), order.get_end_position_id())
                                   for order in selected_passengers if order.served)
            fleet_od = Counter(env.last_executed_relocation_od)
            mapping_error += int(passenger_od != planned_passenger_od) + int(fleet_od != planned_fleet_od)
        diag.update(slot=slot, planned_passenger=planned_p, actual_passenger=actual_p,
                    planned_fleet=planned_r, actual_fleet=actual_r,
                    open_requests=open_requests, expired=expired,
                    terminal_unexpired=(open_requests - actual_p - expired if slot == STEPS - 1 else 0),
                    rounded_forecast=int(forecast.sum()), forecast_expected=float(rates[:future].sum()),
                    vehicle_error=fleet_error, mapping_error=mapping_error, fallback=int(fallback))
        if audit is not None or reserved is not None:
            diag.update(reserved_passenger=reserved_passenger,
                        fallback_action=('passenger_only' if reserved_passenger else 'all_idle') if fallback else None)
            if reserved is not None:
                diag.update(planned_passenger_od=od_counts_text(planned_passenger_od),
                            planned_fleet_od=od_counts_text(planned_fleet_od),
                            executed_passenger_od=od_counts_text(passenger_od), executed_fleet_od=od_counts_text(fleet_od))
        print(' '.join(f'{key}={value!r}' for key, value in diag.items()), file=diagnostics_log, flush=True)
        if audit is not None:
            if snapshots:
                write_replay_row(audit[1], slot, args.audit_budgets[0], snapshots[0], raw_plan,
                                 vehicle_error=fleet_error, mapping_error=mapping_error)
        if region_writer is not None:
            log_region_actions(region_writer, slot, env, network, plan, observed_supply,
                               candidate_counts, by_od, fleet, reserved, draw_limit)
        if baseline is not None:
            skipped = {'solver_s', 'build_s'}
            if baseline['fallback']:
                skipped.update(('status', 'mip_nodes', 'gap', 'solver_message'))
            differences = [key for key in baseline if key not in skipped and diag.get(key) != baseline[key]]
            if differences:
                raise RuntimeError(f'Reference rollout diverged at slot {slot}: {differences}')
        if fleet_error or mapping_error:
            raise RuntimeError(f'Simulator mapping or vehicle conservation failed at slot {slot}')
        if (slot + 1) % 12 == 0:
            print(f'  slot={slot + 1}/{steps} optimal={counts["optimal"]} '
                  f'limits={counts["limit"]} fallback={counts["fallback"]}', flush=True)
    solver_times = np.asarray(solver_times)
    solver_failed = steps - counts['optimal'] - counts['limit']
    result = dict(forecast_mae=abs_error / predictions, forecast_rmse=np.sqrt(square_error / predictions),
                  optimal=counts['optimal'], feasible=counts['feasible'], timed_out=counts['limit'],
                  limit_feasible=counts['limit_feasible'], failed=solver_failed, fallback=counts['fallback'],
                  solver_mean_s=solver_times.mean(), solver_p95_s=np.percentile(solver_times, 95),
                  solver_max_s=solver_times.max(), gap_max=max(gaps, default=None),
                  strict_solver_pass=int(counts['optimal'] == steps and not counts['fallback']))
    return dict(gmv=float(gmv), orr=float(env.order_response_rate), **tracker.episode_summary()), result


def digest(path):
    sha256 = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            sha256.update(block)
    return sha256.hexdigest()


def test_directory(checkpoint, args):
    root = checkpoint.parent / 'test'
    root.mkdir(exist_ok=True)
    prefix = f'{checkpoint.stem}_{args.execution_semantics}_{args.action_capacity}_seed{args.test_seed}_'
    return Path(mkdtemp(prefix=prefix, dir=root))


def check_formal_protocol(metadata):
    first, count = metadata['test_seed'], metadata['test_iter']
    if (metadata.get('city', 'nyc') == 'nyc' and metadata['execution_semantics'] == 'passenger_first'
            and first < REFERENCE_TEST_SEED + 5 and first + count > REFERENCE_TEST_SEED):
        mismatched = [key for key, value in FORMAL_PASSENGER_FIRST.items() if metadata[key] != value]
        if mismatched:
            raise ValueError(f'Passenger-first formal protocol differs in {", ".join(mismatched)}')


def save_forecast_validation(directory, model, train, held_out, network, args, provenance,
                             train_seeds, held_out_seeds, checkpoint_sha, selection):
    report = forecast_validation(model, train, held_out, network.origin, args.grid_num, args.batch_size)
    report.update(provenance=provenance, checkpoint_sha256=checkpoint_sha, selection=selection,
                  train_seeds=list(train_seeds), held_out_seeds=list(held_out_seeds),
                  data_array_sha256={name: hashlib.sha256(
                      memoryview(np.ascontiguousarray(days, dtype='<f4')).cast('B')).hexdigest()
                      for name, days in (('train', train), ('held_out', held_out))})
    with (directory / 'forecast_validation.json').open('x', encoding='utf-8') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f'Forecast validation {directory / "forecast_validation.json"}', flush=True)


def train_forecaster(env, network, args, provenance):
    name = 'chengdu_MPC_LSTM' if args.city == 'chengdu' else 'MPC_LSTM'
    directory = experiment_directory(args.exp_name or name, training=True, grid_num=args.grid_num)
    save_settings(directory, args)
    print(f'Forecast training directory {directory}', flush=True)
    train = historical_days(env, args.train_seeds, network.od_index)
    validation = historical_days(env, args.validation_seeds, network.od_index)
    with (directory / 'train.log').open('x', encoding='utf-8') as log:
        weights, metrics = fit(train, validation, seed=args.forecast_seed, width=args.width,
                               epochs=args.epochs, batch_size=args.batch_size,
                               learning_rate=args.learning_rate, grid_num=args.grid_num, log=log)
        print(f'best_validation={metrics}', file=log)
    temporary = directory / 'Forecaster.tmp'
    torch.save(dict(weights=weights, width=args.width, forecast_seed=args.forecast_seed,
                    train_seeds=args.train_seeds, validation_seeds=args.validation_seeds,
                    validation=metrics, provenance=provenance, back=BACK, forward=FORWARD), temporary)
    temporary.replace(directory / 'Forecaster.pt')
    model = DemandLSTM(len(network.origin), args.width)
    model.load_state_dict(weights)
    model.eval()
    save_forecast_validation(directory, model, train, validation, network, args, provenance,
                             args.train_seeds, args.validation_seeds, digest(directory / 'Forecaster.pt'),
                             'selected_by_all_grid_od_rmse_on_this_validation_split')
    print(f'Forecast checkpoint {directory / "Forecaster.pt"}', flush=True)


def audit_solver(env, network, model, args, metadata):
    reference = None
    if args.audit_reference:
        path = ROOT / args.audit_reference
        lines = path.read_text(encoding='utf-8').splitlines()
        archived = ast.literal_eval(lines[0])
        if any(archived.get(key) != metadata[key] for key in archived if key in metadata):
            raise ValueError('Reference metrics and current solver metadata do not agree')
        if lines[1] != f'test_episode=0 seed={DEVELOPMENT_SEED} simulator_seed={DEVELOPMENT_SEED}':
            raise ValueError('Reference is not the fixed development trajectory')
        reference = [{key: ast.literal_eval(value) for key, value in
                      re.findall(r"\b(\w+)=('.*?'|\S+)", line)} for line in lines[2:]]
        if [row.get('slot') for row in reference] != list(range(STEPS)):
            raise ValueError('Reference must contain one complete slot sequence')
        metadata = dict(metadata, audit_reference=str(args.audit_reference),
                        reference_sha256=digest(path), reference_through_slot=max(args.audit_slots))
    directory = experiment_directory(args.exp_name or 'MPC_LSTM_SOLVER_AUDIT', training=True,
                                     grid_num=args.grid_num)
    save_settings(directory, argparse.Namespace(mode=args.mode, model_dir=args.model_dir,
                                                torch_threads=args.torch_threads,
                                                audit_budgets=args.audit_budgets,
                                                audit_slots=args.audit_slots, **metadata))
    print(f'Development solver audit {directory}', flush=True)
    set_global_seed(DEVELOPMENT_SEED)
    env.reset_randomseed(DEVELOPMENT_SEED)
    replay = (directory / 'solver_replay.jsonl').open('x', encoding='utf-8') if args.audit_slots else nullcontext()
    with (directory / 'rollout.log').open('x', encoding='utf-8') as steps_log, replay as replay_log, (
            directory / 'region_actions.tsv').open('x', encoding='utf-8', newline='') as actions_log:
        print(repr(metadata), file=steps_log, flush=True)
        writer = csv.writer(actions_log, delimiter='\t', lineterminator='\n')
        writer.writerow(REGION_FIELDS)
        metrics, stats = evaluate(env, network, model, args, steps_log,
                                  audit=(directory, replay_log), reference=reference, region_writer=writer)
        print(('episode ' if reference is None else 'prefix_episode ')
              + repr({key: metrics[key] for key in METRICS}), file=steps_log)
        print('solver_summary ' + repr(stats), file=steps_log, flush=True)
        actions_log.flush()
        for slot in args.audit_slots:
            with np.load(directory / f'matrix_{slot:03d}.npz', allow_pickle=False) as saved:
                inputs = [saved[f'input_{key}'] for key in MATRIX_INPUTS]
                draw_limit = saved['input_first_step_draw_limit'] if 'input_first_step_draw_limit' in saved else None
                expected_sha = saved['fingerprint'].item()
            for budget in args.audit_budgets[1:]:
                fingerprints = []

                def capture(*fields):
                    sha = matrix_snapshot(directory, slot, None, *fields)
                    if sha != expected_sha:
                        raise RuntimeError(f'Replay matrix differs at slot {slot}')
                    fingerprints.append(sha)

                plan = solve_mpc(*inputs, drop_cost=args.drop_cost, rebalance_cost=args.rebalance_cost,
                                 idle_cost=args.idle_cost, time_limit=budget, relative_gap=args.solver_gap,
                                 capture=capture, first_step_draw_limit=draw_limit)
                write_replay_row(replay_log, slot, budget, fingerprints[0], plan)
    print(f'Completed development solver audit {directory}', flush=True)


def test(env, network, args, provenance):
    checkpoint = (ROOT / args.model_dir.expanduser()).resolve()
    if not checkpoint.is_relative_to(ROOT):
        raise ValueError('MPC evaluation writes beside the checkpoint inside the project root')
    if checkpoint.is_dir():
        checkpoint /= 'Forecaster.pt'
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if (saved['back'], saved['forward'], saved['provenance']) != (BACK, FORWARD, provenance):
        raise ValueError('Checkpoint forecast horizons, data or OD graph do not match')
    model = DemandLSTM(len(network.origin), saved['width'])
    model.load_state_dict(saved['weights'])
    model.eval()
    if args.mode == 'audit_forecaster':
        require_disjoint_seeds(saved['train_seeds'] + saved['validation_seeds'] +
                               [DEVELOPMENT_SEED, REFERENCE_STATIC_SEED,
                                *range(REFERENCE_TEST_SEED, REFERENCE_TEST_SEED + 5)],
                               FORECAST_AUDIT_SEEDS)
        directory = experiment_directory(args.exp_name or 'MPC_LSTM_FORECAST_AUDIT', training=True,
                                         grid_num=args.grid_num)
        checkpoint_sha = digest(checkpoint)
        save_settings(directory, argparse.Namespace(mode=args.mode, model_dir=args.model_dir,
                                                    torch_threads=args.torch_threads, batch_size=args.batch_size,
                                                    checkpoint_sha256=checkpoint_sha, provenance=provenance,
                                                    train_seeds=saved['train_seeds'],
                                                    selection_seeds=saved['validation_seeds'],
                                                    audit_seeds=FORECAST_AUDIT_SEEDS))
        train = historical_days(env, saved['train_seeds'], network.od_index)
        held_out = historical_days(env, FORECAST_AUDIT_SEEDS, network.od_index)
        save_forecast_validation(directory, model, train, held_out, network, args, provenance,
                                 saved['train_seeds'], FORECAST_AUDIT_SEEDS, checkpoint_sha,
                                 'fixed_checkpoint_independent_of_this_audit_split')
        return
    seeds = list(range(args.test_seed, args.test_seed + args.test_iter))
    sim_seeds = seeds if args.dynamic_env else [args.env_seed * 1000] * len(seeds)
    require_disjoint_seeds(saved['train_seeds'] + saved['validation_seeds'], sim_seeds)
    env.i2_diagnostics_enabled = True
    checkpoint_sha = digest(checkpoint)
    metadata = dict(city=args.city, grid_num=args.grid_num, driver_num=args.driver_num,
                    checkpoint=checkpoint.name, checkpoint_sha256=checkpoint_sha, forecaster_sha256=checkpoint_sha,
                    execution_semantics=args.execution_semantics, fleet_action_capacity_policy=args.action_capacity,
                    validation=saved['validation'], forecast_seed=saved['forecast_seed'],
                    train_seeds=saved['train_seeds'], validation_seeds=saved['validation_seeds'],
                    solver_highs=Highs().version(), horizon=HORIZON, **{
                        key: value for key, value in vars(args).items()
                        if key.startswith(('tail_', 'solver_', 'test_'))
                        or key in ('env_seed', 'dynamic_env', 'drop_cost', 'idle_cost', 'rebalance_cost')})
    chengdu = args.city == 'chengdu'
    if chengdu:
        metadata.update(city_price_protocol=args.city_price_protocol, city_data_sha256=args.city_data_sha256,
                        city_training_data_sha256=args.city_training_data_sha256)
    if args.mode == 'audit_solver':
        audit_solver(env, network, model, args, dict(metadata, provenance=provenance))
        return
    check_formal_protocol(metadata)
    directory = checkpoint.parent if chengdu else test_directory(checkpoint, args)
    print(f'Evaluation directory {directory}', flush=True)
    if not chengdu:
        save_settings(directory, argparse.Namespace(mode=args.mode, model_dir=str(checkpoint),
                                                    torch_threads=args.torch_threads,
                                                    provenance=provenance, **metadata))
    result_path = directory / f'{checkpoint.stem.lower()}.log'
    diagnostics_path = directory / f'{checkpoint.stem.lower()}_mpc_diagnostics.log'
    pending_suffix = f'.{uuid4().hex}.partial' if chengdu else '.partial'
    result_pending = result_path.with_suffix(pending_suffix)
    diagnostics_pending = diagnostics_path.with_suffix(pending_suffix)
    rows = []
    reproduce_ready = True
    region_log = (directory / 'region_actions.tsv').open('x', encoding='utf-8', newline='') if (
        args.execution_semantics == 'passenger_first' and not chengdu) else nullcontext()
    with result_pending.open('x', encoding='utf-8') as log, diagnostics_pending.open(
            'x', encoding='utf-8') as steps_log, region_log as region_file:
        writer = csv.writer(region_file, delimiter='\t', lineterminator='\n') if region_file is not None else None
        if writer is not None:
            writer.writerow(REGION_FIELDS)
        print(repr(metadata), file=log, flush=True)
        print(repr(metadata), file=steps_log, flush=True)
        for episode, (seed, sim_seed) in enumerate(zip(seeds, sim_seeds)):
            set_global_seed(seed)
            env.reset_randomseed(sim_seed)
            header = f'test_episode={episode} seed={seed} simulator_seed={sim_seed}'
            print(header, file=steps_log, flush=True)
            print(header, flush=True)
            if region_file is not None:
                print(f'# {header}', file=region_file)
            row, stats = evaluate(env, network, model, args, steps_log, region_writer=writer)
            rows.append(row)
            reproduce_ready &= bool(stats['strict_solver_pass'])
            fields = ' '.join(f'{key}={row[key]:.6f}' for key in METRICS)
            print(f'{header} {fields}', file=log, flush=True)
            print('mpc ' + ' '.join(f'{key}={value}' for key, value in stats.items()),
                  file=log, flush=True)
        summary = ' '.join(f'{key}_mean={np.mean([row[key] for row in rows]):.6f} '
                           f'{key}_std={np.std([row[key] for row in rows]):.6f}' for key in METRICS)
        print(f'summary strict_solver_pass={int(reproduce_ready)} {summary}', file=log, flush=True)
    diagnostics_pending.replace(diagnostics_path)
    result_pending.replace(result_path)
    print(f'summary strict_solver_pass={int(reproduce_ready)} {summary}', flush=True)
    print(f'Evaluation log {result_path}', flush=True)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.torch_threads)
    if args.city == 'chengdu':
        env = load_comparison_env(args, test=args.mode in ('test', 'audit_solver'))
    else:
        env, *_ = load_envs_NYU143(driver_num=args.driver_num)
    env.fleet_help = True
    network = NYCNetwork(env)
    graph_bytes = np.stack([network.origin, network.destination, network.duration]).astype('<i4').tobytes()
    graph_sha256 = hashlib.sha256(graph_bytes).hexdigest()
    if args.city == 'chengdu':
        provenance = dict(schema=2, city=args.city, grid_num=args.grid_num, driver_num=args.driver_num,
                          data_sha256=args.city_training_data_sha256, graph_sha256=graph_sha256,
                          city_preprocessing=args.city_preprocessing, city_price_protocol=args.city_price_protocol,
                          city_metadata_sha256=args.city_metadata_sha256)
    else:
        data = ROOT / 'data' / 'NYU' / 'NYU_grid143.pkl'
        if not data.exists():
            data = ROOT / 'data' / 'NYU_grid143.pkl'
        provenance = dict(schema=1, data_sha256=digest(data), graph_sha256=graph_sha256)
    if args.mode == 'train_forecaster':
        args.provenance = provenance
        args.versions = dict(torch=str(torch.__version__), numpy=np.__version__)
        train_forecaster(env, network, args, provenance)
    else:
        test(env, network, args, provenance)


if __name__ == '__main__':
    main()
