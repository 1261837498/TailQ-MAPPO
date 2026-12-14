"""One-slot, causal demand-gap relocation after KM passenger matching."""
from types import SimpleNamespace

import numpy as np

from run.run_KM import MAX_ORDER_NUM, km_action

DEMAND_HISTORY_SLOTS = 3
DONOR_RESERVE = 1
RELOCATION_COOLDOWN_SLOTS = 2
DEFAULT_BUDGET_RATIO = 0.10


def demand_gap_action(env, order_ids, expected_new, blocked_until, budget_ratio, final_slot=False):
    if len(order_ids) != len(env.nodes):
        raise ValueError('Expected one simulator candidate list per NYC region')
    passenger_candidates = order_ids
    matching_env = env
    if env.fleet_help:
        passenger_candidates = []
        for node, candidates in zip(env.nodes, order_ids):
            if len(candidates) > MAX_ORDER_NUM:
                raise ValueError(f'Candidate overflow at slot {env.city_time}, grid {node.get_node_index()}')
            passenger_candidates.append([
                pair for pair in candidates if node.orders[pair[1]].get_service_type() <= 0
            ])
        # Keep PPO2 IDs intact and reuse the original passenger matcher without changing the simulator mode.
        matching_env = SimpleNamespace(nodes=env.nodes, city_time=env.city_time,
                                       neighbor_dispatch=env.neighbor_dispatch, fleet_help=False)
    passengers = km_action(matching_env, passenger_candidates)
    passenger_counts = [len(pairs) for pairs in passengers]
    idle = np.asarray([node.idle_driver_num for node in env.nodes], dtype=int)
    remaining = np.minimum(idle, MAX_ORDER_NUM) - passenger_counts
    supply = idle - passenger_counts
    next_slot = env.city_time + 1
    for driver in env.drivers.values():
        if driver.onservice:
            order = driver.order
            if order.get_assigned_time() + order.get_duration() + order.get_pickup_time() == next_slot:
                supply[order.get_end_position_id()] += 1

    demand = np.array(expected_new, dtype=float, copy=True)
    for node, candidates, matched in zip(env.nodes, passenger_candidates, passengers):
        matched_ids = {index for _, index in matched}
        for _, index in candidates:
            order = node.orders[index]
            if index in matched_ids:
                if order.get_duration() + order.get_pickup_time() == 1:
                    supply[order.get_end_position_id()] += 1
            elif (order.get_service_type() == -1 and not order.served
                  and order.get_begin_position() is node and order.get_begin_time() <= env.city_time
                  and order.get_begin_time() + order.get_wait_time() >= next_slot):
                demand[node.get_node_index()] += 1

    gap = demand - supply
    deficit = np.maximum(np.floor(gap).astype(int), 0)
    surplus = np.maximum(np.floor(-gap).astype(int) - DONOR_RESERVE, 0)
    actions = [pairs.copy() for pairs in passengers]
    budget = int(budget_ratio * remaining.sum())
    if env.fleet_help and budget > 0 and not final_slot:
        # PPO2 consumes an ordered prefix of fleet drivers, so a blocked driver ends the usable prefix.
        donors = np.minimum(remaining, surplus)
        inbound = [[] for _ in env.nodes]
        for origin, (node, candidates) in enumerate(zip(env.nodes, order_ids)):
            if donors[origin] <= 0:
                continue
            prefix = 0
            for driver in node.drivers.values():
                if driver.online and not driver.onservice and driver.get_service_type():
                    if blocked_until.get(driver.get_driver_id(), 0) > env.city_time:
                        break
                    prefix += 1
                    if prefix == donors[origin]:
                        break
            donors[origin] = prefix
            if not prefix:
                continue
            for pair in candidates:
                order = node.orders[pair[1]]
                if order.get_service_type() <= 0:
                    continue
                if order.get_end_position() is None:
                    raise ValueError(f'Missing relocation destination from grid {origin}')
                destination = order.get_end_position_id()
                if (pair[0] != origin or order.get_begin_position() is not node
                        or destination not in node.layers_neighbors_id[0] or destination == origin):
                    raise ValueError(f'Invalid relocation candidate {origin}->{destination}')
                if order.get_duration() != 1 or order.get_pickup_time() != 0 or order.get_price() != 0:
                    raise ValueError('Expected the NYC PPO2 one-slot, zero-cost relocation candidate')
                if deficit[destination] > 0:
                    inbound[destination].append((origin, pair))

        for destination in sorted(np.flatnonzero(deficit), key=lambda i: (-deficit[i], i)):
            if budget == 0:
                break
            for origin, pair in sorted(inbound[destination], key=lambda edge: (-donors[edge[0]], edge[0])):
                count = min(donors[origin], deficit[destination], budget)
                if count:
                    actions[origin].extend([pair] * count)
                    donors[origin] -= count
                    deficit[destination] -= count
                    budget -= count
                if deficit[destination] == 0 or budget == 0:
                    break

    return actions, passengers, int(np.count_nonzero(gap < 0)), int(np.count_nonzero(gap > 0))
