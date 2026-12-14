"""Sparse integer time-expanded model for Iglesias et al., Eq. (5)."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from highspy import Highs, HighsLp, HighsModelStatus, HighsStatus, HighsVarType, MatrixFormat
from scipy.sparse import coo_matrix


@dataclass
class Plan:
    passenger: np.ndarray | None
    rebalancing: np.ndarray | None
    diagnostics: dict


def solve_mpc(supply, origin, destination, duration, fleet_arcs, forecast, waiting,
              *, drop_cost, rebalance_cost, idle_cost, time_limit, relative_gap, capture=None,
              first_step_draw_limit=None):
    """Forecast is indexed by (offset, OD); waiting rows are (OD, latest offset, count).

    Offset zero is the paper's t=1. Fleet arcs include one-step Stay.
    """
    started = perf_counter()
    horizon, regions = supply.shape
    od_count = len(origin)
    fleet_source, fleet_dest = fleet_arcs.T
    f_time, f_od = np.nonzero(forecast)
    w_time = np.concatenate([np.arange(latest + 1) for _, latest, _ in waiting]
                            ) if len(waiting) else np.empty(0, dtype=int)
    w_cohort = np.repeat(np.arange(len(waiting)), waiting[:, 1] + 1)
    w_od = waiting[w_cohort, 0]

    # A passenger cell exists exactly when forecast or some eligible cohort can supply it.
    cells, inverse = np.unique(np.r_[f_time * od_count + f_od, w_time * od_count + w_od],
                               return_inverse=True)
    p_time, p_od = np.divmod(cells, od_count)
    w_cell = inverse[len(f_od):]
    demand = np.zeros(len(cells), dtype=int)
    demand[inverse[:len(f_od)]] = forecast[f_time, f_od]
    passenger_upper = demand.copy()
    np.add.at(passenger_upper, w_cell, waiting[w_cohort, 2])

    n_vehicle = horizon * regions
    passenger_rows = n_vehicle + np.arange(len(cells))
    waiting_rows = n_vehicle + len(cells) + np.arange(len(waiting))
    rhs = np.r_[supply.ravel(), demand, waiting[:, 2]]
    p_cols = np.arange(len(cells))
    r_cols = len(cells) + np.arange(horizon * len(fleet_arcs))
    w_cols = len(cells) + len(r_cols) + np.arange(len(w_time))
    d_cols = len(cells) + len(r_cols) + len(w_cols) + np.arange(len(cells))
    r_time = np.repeat(np.arange(horizon), len(fleet_arcs))

    # Eq. (5c): add at departure, subtract at the destination at t + tau_ij.
    p_arrival = p_time + duration[p_od]
    p_inside = p_arrival < horizon
    r_inside = r_time + 1 < horizon
    rows = np.r_[p_time * regions + origin[p_od],
                 p_arrival[p_inside] * regions + destination[p_od[p_inside]],
                 r_time * regions + np.tile(fleet_source, horizon),
                 (r_time[r_inside] + 1) * regions + np.tile(fleet_dest, horizon - 1),
                 passenger_rows, passenger_rows, passenger_rows[w_cell], waiting_rows[w_cohort]]
    cols = np.r_[p_cols, p_cols[p_inside], r_cols, r_cols[r_inside],
                 p_cols, d_cols, w_cols, w_cols]
    signs = np.ones(len(rows))
    signs[len(p_cols):len(p_cols) + p_inside.sum()] = -1
    r_in_start = len(p_cols) + p_inside.sum() + len(r_cols)
    signs[r_in_start:r_in_start + r_inside.sum()] = -1
    signs[len(rows) - 2 * len(w_cols):len(rows) - len(w_cols)] = -1
    fleet_costs = np.where(fleet_source == fleet_dest, idle_cost, rebalance_cost)
    costs = np.r_[np.zeros(len(cells)), np.tile(fleet_costs, horizon),
                  (w_time + 1) * (drop_cost / horizon), np.full(len(cells), drop_cost)]
    fleet_upper = np.full((horizon, len(fleet_arcs)), supply.sum())
    # With no later passenger departures, one-step Fleet moves can only cost more than Stay.
    fleet_upper[int(p_time.max(initial=0)):, fleet_source != fleet_dest] = 0
    # A dropped waiting allocation costs less at offset zero than at a future offset.
    drop_upper = np.where(p_time == 0, passenger_upper, demand)
    upper = np.r_[passenger_upper, fleet_upper.ravel(),
                  waiting[w_cohort, 2], drop_upper]
    lower = np.zeros(len(costs))
    if first_step_draw_limit is not None:
        limit = np.asarray(first_step_draw_limit)
        stay = np.flatnonzero(fleet_source == fleet_dest)
        if (limit.shape != (regions,) or not np.issubdtype(limit.dtype, np.integer)
                or (limit < 0).any() or len(stay) != regions
                or not np.array_equal(np.sort(fleet_source[stay]), np.arange(regions))
                or (duration < 1).any()):
            raise ValueError('A current draw limit requires nonnegative integer caps, positive travel times and one Stay per region')
        # At t=0, conservation makes all other departures equal to supply minus Stay.
        lower[r_cols[stay]] = np.maximum(0, supply[0, fleet_source[stay]] - limit[fleet_source[stay]])
    matrix = coo_matrix((signs, (rows, cols)), shape=(len(rhs), len(costs))).tocsc()
    if capture is not None:
        fields = (matrix, costs, rhs, upper)
        capture(*fields) if first_step_draw_limit is None else capture(*fields, lower)
    solver_started = perf_counter()
    diagnostics = dict(variables=len(costs), constraints=len(rhs), nonzeros=matrix.nnz,
                       build_s=solver_started - started)
    solver = Highs()
    try:
        options = dict(output_flag=False, threads=1, time_limit=time_limit, mip_rel_gap=relative_gap)
        for key, value in options.items():
            if solver.setOptionValue(key, value) != HighsStatus.kOk:
                raise RuntimeError(f'HiGHS rejected {key}={value}')
        lp = HighsLp()
        lp.num_col_, lp.num_row_ = len(costs), len(rhs)
        lp.col_cost_, lp.col_lower_, lp.col_upper_ = costs, lower, upper
        lp.row_lower_, lp.row_upper_ = rhs, rhs
        lp.integrality_ = [HighsVarType.kInteger] * len(costs)
        lp.a_matrix_.format_ = MatrixFormat.kColwise
        lp.a_matrix_.start_ = matrix.indptr
        lp.a_matrix_.index_ = matrix.indices
        lp.a_matrix_.value_ = matrix.data
        if solver.passModel(lp) != HighsStatus.kOk or solver.run() == HighsStatus.kError:
            raise RuntimeError(f'HiGHS failed with status {solver.getModelStatus()}')
    except (ValueError, RuntimeError) as error:
        diagnostics.update(status='solver_error', solver_s=perf_counter() - solver_started,
                           solver_message=str(error))
        return Plan(None, None, diagnostics)

    model_status = solver.getModelStatus()
    info = solver.getInfo()
    status = {
        HighsModelStatus.kOptimal: 'optimal',
        HighsModelStatus.kTimeLimit: 'limit',
        HighsModelStatus.kInfeasible: 'infeasible',
        HighsModelStatus.kUnbounded: 'unbounded',
        HighsModelStatus.kUnboundedOrInfeasible: 'unbounded_or_infeasible',
    }.get(model_status, 'solver_error')
    diagnostics.update(status=status, solver_s=perf_counter() - solver_started,
                       gap=info.mip_gap if np.isfinite(info.mip_gap) else None,
                       solver_message=solver.modelStatusToString(model_status),
                       mip_nodes=info.mip_node_count)
    if capture is not None:
        diagnostics['dual_bound'] = info.mip_dual_bound if np.isfinite(info.mip_dual_bound) else None
    if status not in ('optimal', 'limit'):
        return Plan(None, None, diagnostics)
    solution = solver.getSolution()
    values = np.asarray(solution.col_value)
    if not solution.value_valid or not np.isfinite(values).all():
        if status == 'optimal' or solution.value_valid:
            diagnostics['status'] = 'invalid_incumbent'
        return Plan(None, None, diagnostics)
    integer = np.rint(values).astype(np.int64)
    residual = np.abs(matrix @ integer - rhs)
    integrality_error = float(np.max(np.abs(values - integer), initial=0))
    diagnostics.update(integrality_error=integrality_error,
                       flow_residual=int(np.max(residual[:n_vehicle], initial=0)),
                       constraint_residual=int(np.max(residual, initial=0)))
    if (integrality_error > 1e-5 or residual.any() or (integer < lower).any()
            or (integer > upper).any()):
        diagnostics['status'] = 'invalid_incumbent'
        return Plan(None, None, diagnostics)

    current_passenger = np.zeros(od_count, dtype=np.int64)
    current_passenger[p_od[p_time == 0]] = integer[p_cols[p_time == 0]]
    fleet = integer[r_cols[:len(fleet_arcs)]]
    current_drop = int(integer[d_cols[p_time == 0]].sum())
    diagnostics.update(objective=float(costs @ integer), horizon_passenger=int(integer[p_cols].sum()),
                       horizon_fleet=int(integer[r_cols].reshape(horizon, -1)[:,
                                                                 fleet_source != fleet_dest].sum()),
                       horizon_drop=int(integer[d_cols].sum()), planned_drop_now=current_drop,
                       planned_wait_later=int(integer[w_cols[w_time > 0]].sum()))
    return Plan(current_passenger, fleet, diagnostics)
