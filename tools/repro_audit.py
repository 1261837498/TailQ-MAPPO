"""Stage R2B seed, feature-normalization, and OD-graph diagnostics.

The optional calibration run uses only the simulator and a fixed random-feasible
dispatch rule. It never loads or trains a policy.
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import connected_components


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algo.MAPPO import Actor, UINT32_MASK, derive_env_seed, set_global_seed  # noqa: E402
from tools.load_data import load_envs_NYU143  # noqa: E402


CALIBRATION_ENV_SEEDS = (91001, 91002, 91003, 91004, 91005)
CALIBRATION_ACTION_STREAM = 0xCA11B
R1_THRESHOLD_30 = {
    "nonzero_edges": 595,
    "zero_in": 68,
    "zero_out": 68,
    "bilateral_isolated": 48,
}
R2D_THRESHOLD_10 = {
    "bilateral_isolated": 0,
    "largest_component": 143,
}


def fmt(value: object) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.9g}"
    return str(value)


def ids(values: Iterable[int]) -> str:
    result = list(int(value) for value in values)
    return ",".join(map(str, result)) if result else "none"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def actor_parameters(seed: int) -> list[torch.Tensor]:
    set_global_seed(seed)
    actor = Actor(3, 144, 16, 4, 6, init=True)
    return [parameter.detach().clone() for parameter in actor.parameters()]


def training_seed_smoke_test() -> None:
    seed0_a = actor_parameters(0)
    seed0_b = actor_parameters(0)
    seed1 = actor_parameters(1)
    same_seed_equal = all(torch.equal(left, right) for left, right in zip(seed0_a, seed0_b))
    different_seed_differs = any(not torch.equal(left, right) for left, right in zip(seed0_a, seed1))
    print("TRAIN_SEED_DIAGNOSTIC")
    print("  network_class=algo.MAPPO.Actor learned_training=False")
    print(f"  same_seed_parameters_equal={same_seed_equal}")
    print(f"  different_seed_has_different_tensor={different_seed_differs}")
    if not same_seed_equal or not different_seed_differs:
        raise RuntimeError("training-seed network initialization smoke test failed")
    print("TRAIN_SEED_TEST=PASS")


def seed_diagnostic() -> None:
    static = [326 * 1000 for _ in range(3)]
    dynamic0 = [derive_env_seed(326, 0, episode) for episode in range(3)]
    dynamic1 = [derive_env_seed(326, 1, episode) for episode in range(3)]
    repeat0 = [derive_env_seed(326, 0, episode) for episode in range(3)]
    evaluation = [(1314520 + iteration) & UINT32_MASK for iteration in range(5)]

    static_ok = static == [326000, 326000, 326000]
    dynamic_ok = (
        len(set(dynamic0)) == 3
        and len(set(dynamic1)) == 3
        and set(dynamic0).isdisjoint(dynamic1)
        and dynamic0 == repeat0
        and all(0 <= seed <= UINT32_MASK for seed in dynamic0 + dynamic1)
    )
    evaluation_ok = len(set(evaluation)) == 5

    print("SEED_DIAGNOSTIC")
    print("  STATIC train_seed=0 env_seed=326 dynamic_env=False")
    print(f"    episode_0_1_2={static}")
    print("    protocol=intentionally replays the same simulator random stream")
    print("  DYNAMIC_TRAINING env_seed=326 dynamic_env=True")
    print(f"    train_seed=0 episode_0_1_2={dynamic0}")
    print(f"    train_seed=1 episode_0_1_2={dynamic1}")
    print(f"    repeated_train_seed_0={repeat0}")
    print("  DYNAMIC_EVALUATION test_seed=1314520 test_iter=5")
    print(f"    simulator_seeds={evaluation}")
    print("  STATIC_EVALUATION simulator_seed=326000; test_seed affects policy/action RNG only")
    print("  DYNAMIC_EVALUATION test_seed affects RNGs and simulator realization")
    print(f"STATIC_ENV_SEED_TEST={'PASS' if static_ok else 'FAIL'}")
    print(f"DYNAMIC_ENV_SEED_TEST={'PASS' if dynamic_ok else 'FAIL'}")
    print(f"EVAL_ENV_SEED_TEST={'PASS' if evaluation_ok else 'FAIL'}")
    if not static_ok or not dynamic_ok or not evaluation_ok:
        raise RuntimeError("simulator-seed diagnostic failed")


def threshold_row(raw: np.ndarray, threshold: float) -> dict[str, float | int]:
    matrix = raw.copy()
    matrix[matrix < threshold] = 0
    nonzero = int(np.count_nonzero(matrix))
    out_degree = np.count_nonzero(matrix, axis=1)
    in_degree = np.count_nonzero(matrix, axis=0)
    zero_out = out_degree == 0
    zero_in = in_degree == 0
    components, labels = connected_components(
        sp.csr_matrix(matrix), directed=True, connection="weak", return_labels=True
    )
    component_sizes = np.bincount(labels, minlength=components)
    positive = matrix[matrix > 0]
    return {
        "threshold": threshold,
        "nonzero_edges": nonzero,
        "density": nonzero / matrix.size,
        "self_loops": int(np.count_nonzero(np.diag(matrix))),
        "zero_in": int(zero_in.sum()),
        "zero_out": int(zero_out.sum()),
        "bilateral_isolated": int(np.count_nonzero(zero_in & zero_out)),
        "weak_components": int(components),
        "largest_component": int(component_sizes.max()),
        "positive_min": float(positive.min()) if positive.size else float("nan"),
        "positive_max": float(positive.max()) if positive.size else float("nan"),
        "positive_mean": float(positive.mean()) if positive.size else float("nan"),
    }


def graph_sensitivity(env) -> list[dict[str, float | int]]:
    raw = env.order_param.sum(axis=-1).astype(np.float64)
    rows = [threshold_row(raw, threshold) for threshold in (0, 5, 10, 20, 30)]
    print("OD_THRESHOLD_SENSITIVITY")
    print(
        "  threshold | nonzero_edges | density | self_loops | zero_in | zero_out | "
        "bilateral_isolated | weak_components | largest_component | positive_min | "
        "positive_max | positive_mean"
    )
    for row in rows:
        print("  " + " | ".join(fmt(row[key]) for key in row))

    row30 = rows[-1]
    matches = all(row30[key] == expected for key, expected in R1_THRESHOLD_30.items())
    print(f"THRESHOLD_30_MATCHES_R1={'PASS' if matches else 'FAIL'}")
    if not matches:
        raise RuntimeError(f"threshold-30 graph metrics differ from Stage R1: {row30}")

    row10 = next(row for row in rows if row["threshold"] == 10)
    matches10 = all(row10[key] == expected for key, expected in R2D_THRESHOLD_10.items())
    print(f"THRESHOLD_10_PILOT_CHECK={'PASS' if matches10 else 'FAIL'}")
    if not matches10:
        raise RuntimeError(f"threshold-10 graph metrics differ from Stage R2D pilot criteria: {row10}")
    return rows


def feature_audit(label: str, feature_path: Path) -> dict[str, np.ndarray]:
    if not feature_path.is_file():
        raise FileNotFoundError(f"{label} feature file does not exist: {feature_path}")
    with feature_path.open("rb") as handle:
        feature = pickle.load(handle)
    if set(feature) != {"state", "order"}:
        raise ValueError(f"{feature_path} must contain exactly state and order")

    print(f"FEATURE_FILE {label}")
    print(f"  path={feature_path}")
    print(f"  size_bytes={feature_path.stat().st_size} sha256={sha256(feature_path)}")
    scales: dict[str, np.ndarray] = {}
    for name in ("state", "order"):
        value = feature[name]
        array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
        array = np.asarray(array, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != 2:
            raise ValueError(f"{name} must have shape (2, D), got {array.shape}")
        scale = np.max(np.abs(array), axis=0)
        effective = scale.copy()
        effective[effective == 0] = 5
        scales[name] = effective
        print(
            f"  {name}: shape={array.shape} nan={int(np.isnan(array).sum())} "
            f"inf={int(np.isinf(array).sum())} zero_scale={ids(np.flatnonzero(scale == 0))}"
        )
        print(f"FEATURE_TABLE {label} {name}")
        print("  dim | min | max | scale | effective_scale")
        for dim, (minimum, maximum, raw_scale, effective_scale) in enumerate(
            zip(array[0], array[1], scale, effective)
        ):
            print(
                f"  {dim} | {fmt(minimum)} | {fmt(maximum)} | "
                f"{fmt(raw_scale)} | {fmt(effective_scale)}"
            )
    return scales


def normalize_mode2(values: np.ndarray) -> np.ndarray:
    result = np.clip(values.copy(), -20, 20)
    result -= result.min(axis=0, keepdims=True)
    scale = result.max(axis=0, keepdims=True)
    scale[scale == 0] = 1
    return (result / scale - 0.5) * 2


def build_order_tensor(env, order_states: list[list[list[float]]]) -> tuple[np.ndarray, np.ndarray]:
    tensor = np.zeros((env.n_nodes, 100, 8), dtype=np.float32)
    mask = np.zeros((env.n_nodes, 100), dtype=bool)
    for node_id, node_orders in enumerate(order_states):
        count = len(node_orders)
        if count > 100:
            raise RuntimeError(f"node {node_id} has {count} orders; model maximum is 100")
        if count:
            tensor[node_id, :count, :6] = np.asarray(node_orders, dtype=np.float32)
            mask[node_id, :count] = True

    drivers = np.asarray([node.idle_driver_num for node in env.nodes], dtype=np.float32) + 1e-5
    orders = np.asarray([node.real_order_num for node in env.nodes], dtype=np.float32) + 1e-5
    balance = np.minimum(drivers, orders) / np.maximum(drivers, orders)
    origin = tensor[:, :, 0].astype(np.int64)
    destination = tensor[:, :, 1].astype(np.int64)
    tensor[:, :, 5] = balance[destination] - balance[origin]
    tensor[:, :, 6] = drivers[destination] - drivers[origin]
    tensor[:, :, 7] = orders[destination] - orders[origin]
    return tensor, mask


def random_feasible_actions(env, order_states, order_idx, rng: np.random.Generator):
    actions = []
    for node_id, (node_orders, indices) in enumerate(zip(order_states, order_idx)):
        driver_count = min(int(env.nodes[node_id].idle_driver_num), 100)
        stay = [position for position, order in enumerate(node_orders) if order[4] == 0]
        if len(stay) != 1:
            raise RuntimeError(f"node {node_id} has {len(stay)} stay-local orders; expected one")
        candidates = np.asarray(
            [position for position in range(len(node_orders)) if position != stay[0]], dtype=np.int64
        )
        rng.shuffle(candidates)
        chosen = candidates[:driver_count].tolist()
        if len(chosen) < driver_count:
            chosen.extend([stay[0]] * (driver_count - len(chosen)))
        actions.append([indices[position] for position in chosen])
    return actions


def collect_calibration_samples(steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw_states: list[np.ndarray] = []
    raw_orders: list[np.ndarray] = []
    mode2_states: list[np.ndarray] = []
    mode2_orders: list[np.ndarray] = []
    print("CALIBRATION_PROTOCOL")
    print(f"  environment_seeds={list(CALIBRATION_ENV_SEEDS)} transformation=direct_uint32")
    print("  behavior=random_feasible learned_policy=False checkpoint=None")
    print(f"  steps_per_seed={steps} maximum_total_steps={len(CALIBRATION_ENV_SEEDS) * steps}")

    for simulator_seed in CALIBRATION_ENV_SEEDS:
        env, _, _, _, grid_count = load_envs_NYU143(driver_num=2000)
        if grid_count != 143:
            raise RuntimeError(f"expected 143 grids, got {grid_count}")
        env.fleet_help = True
        env.reset_randomseed(simulator_seed)
        action_seed = derive_env_seed(simulator_seed, CALIBRATION_ACTION_STREAM, 0)
        action_rng = np.random.default_rng(action_seed)
        states, _, order_states, order_idx, _, _ = env.reset(mode="PPO2")

        for _ in range(steps):
            raw_state = np.stack(states).astype(np.float32)
            raw_order, mask = build_order_tensor(env, order_states)
            raw_states.append(raw_state)
            raw_orders.append(raw_order[mask])
            mode2_states.append(normalize_mode2(raw_state[:, 1:]))
            normalized_order = raw_order.copy()
            flattened = normalized_order[:, :, 2:].reshape(-1, 6)
            normalized_order[:, :, 2:] = normalize_mode2(flattened).reshape(143, 100, 6)
            mode2_orders.append(normalized_order[mask][:, 2:])

            action_ids = random_feasible_actions(env, order_states, order_idx, action_rng)
            dispatch = env.get_orders_by_id(action_ids)
            states, order_states, order_idx, _ = env.step(dispatch, generate_order=1, mode="PPO2")
        print(f"  seed={simulator_seed} action_seed={action_seed} steps={steps} status=PASS")

    return (
        np.concatenate(raw_states, axis=0),
        np.concatenate(raw_orders, axis=0),
        np.concatenate(mode2_states, axis=0),
        np.concatenate(mode2_orders, axis=0),
    )


def write_calibrated_feature(path: Path, raw_state: np.ndarray, raw_order: np.ndarray) -> None:
    feature = {
        "state": torch.from_numpy(np.stack([raw_state.min(axis=0), raw_state.max(axis=0)])).float(),
        "order": torch.from_numpy(np.stack([raw_order.min(axis=0), raw_order.max(axis=0)])).float(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(feature, handle)
    print(f"CALIBRATED_FEATURE_PATH={path}")
    print(f"CALIBRATED_FEATURE_SHA256={sha256(path)}")


def stat_row(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p1": float(np.percentile(values, 1)),
        "p50": float(np.percentile(values, 50)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
        "zero_ratio": float(np.mean(values == 0)),
    }


def print_distribution_comparison(
    name: str, mode2: np.ndarray, current: np.ndarray, calibrated: np.ndarray
) -> None:
    modes = (("mode2", mode2), ("mode3_current", current), ("mode3_calibrated", calibrated))
    mode2_std = np.std(mode2, axis=0)
    print(f"NORMALIZATION_COMPARISON {name}")
    print("  dim | mode | mean | std | min | p1 | p50 | p99 | max | zero_ratio | flags")
    for dim in range(mode2.shape[1]):
        for mode, matrix in modes:
            stats = stat_row(matrix[:, dim])
            flags = []
            if abs(stats["std"]) < 0.01:
                flags.append("LOW_STD")
            if mode != "mode2" and mode2_std[dim] >= 0.01 and stats["std"] < mode2_std[dim] * 0.1:
                flags.append("COMPRESSED_VS_MODE2")
            print(
                f"  {dim} | {mode} | "
                + " | ".join(fmt(stats[key]) for key in stats)
                + f" | {','.join(flags) if flags else '-'}"
            )


def compare_normalization(
    raw_state: np.ndarray,
    raw_order: np.ndarray,
    mode2_state: np.ndarray,
    mode2_order: np.ndarray,
    current: dict[str, np.ndarray],
    calibrated: dict[str, np.ndarray],
) -> None:
    state_raw_continuous = raw_state[:, 1:]
    order_raw_continuous = raw_order[:, 2:]
    print("NORMALIZER_INTERPRETATION")
    print("  Current mode-3 file: policy-dependent approximate artifact")
    print("  Calibrated mode-3 file: method-independent calibration candidate")
    print("  Neither is claimed to be the missing author file")
    print_distribution_comparison(
        "state_continuous",
        mode2_state,
        state_raw_continuous / current["state"][None, 1:],
        state_raw_continuous / calibrated["state"][None, 1:],
    )
    print_distribution_comparison(
        "order_continuous",
        mode2_order,
        order_raw_continuous / current["order"][None, 2:],
        order_raw_continuous / calibrated["order"][None, 2:],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate", action="store_true", help="Generate the method-independent candidate")
    parser.add_argument("--rollout-steps", type=int, default=144, help="Steps per fixed calibration seed (1-144)")
    parser.add_argument(
        "--calibrated-feature-path",
        type=Path,
        default=ROOT / "save" / "feature_143_calibrated.pkl",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 1 <= args.rollout_steps <= 144:
        raise ValueError("--rollout-steps must be between 1 and 144")

    print("STAGE_R2B_REPRO_AUDIT")
    print(
        f"ENV python={sys.version.split()[0]} numpy={np.__version__} "
        f"scipy={scipy.__version__} torch={torch.__version__}"
    )
    training_seed_smoke_test()
    seed_diagnostic()

    data_path = ROOT / "data" / "NYU" / "NYU_grid143.pkl"
    print(f"DATA path={data_path} size_bytes={data_path.stat().st_size} sha256={sha256(data_path)}")
    env, _, _, _, grid_count = load_envs_NYU143(driver_num=2000)
    if grid_count != 143:
        raise RuntimeError(f"expected 143 grids, got {grid_count}")
    graph_sensitivity(env)

    current_path = ROOT / "save" / "feature_143.pkl"
    current = feature_audit("CURRENT_POLICY_DEPENDENT_APPROXIMATION", current_path)
    raw_state, raw_order, mode2_state, mode2_order = collect_calibration_samples(args.rollout_steps)
    if args.calibrate:
        write_calibrated_feature(args.calibrated_feature_path, raw_state, raw_order)
    elif not args.calibrated_feature_path.is_file():
        raise FileNotFoundError(
            f"calibrated candidate missing: {args.calibrated_feature_path}; run with --calibrate"
        )
    calibrated = feature_audit("CALIBRATED_METHOD_INDEPENDENT_CANDIDATE", args.calibrated_feature_path)
    compare_normalization(raw_state, raw_order, mode2_state, mode2_order, current, calibrated)
    print("CALIBRATION_ROLLOUT=PASS")
    print("STAGE_R2B_DIAGNOSTIC_OK")


if __name__ == "__main__":
    main()
