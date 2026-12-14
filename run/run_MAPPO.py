import os
os.environ['MKL_NUM_THREADS'] = '1'
import argparse
import csv
import gzip
import json
import hashlib
import math
import shlex
import uuid
from copyreg import pickle
import os.path as osp
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulator.envs import *
from tools.create_envs import *
from tools.load_data import *
from algo.MAPPO import *
from tools import logfile
import torch
import pickle
import time
import random
from collections import deque
try:
    import setproctitle
except ImportError:
    setproctitle = None
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    class SummaryWriter:
        def __init__(self, *args, **kwargs):
            raise RuntimeError('TensorBoard is required for training but is not installed')

os.environ["CUDA_VISIBLE_DEVICES"]='0'
if setproctitle is not None:
    setproctitle.setproctitle("didi@wjw")


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in ('true', '1', 'yes'):
        return True
    if normalized in ('false', '0', 'no'):
        return False
    raise argparse.ArgumentTypeError('expected true or false')


def format_launch_command(argv):
    command_parts = ['python run/run_MAPPO.py']
    index = 0
    while index < len(argv):
        part = shlex.quote(argv[index])
        if (argv[index].startswith('--') and '=' not in argv[index]
                and index + 1 < len(argv) and not argv[index + 1].startswith('--')):
            part += ' ' + shlex.quote(argv[index + 1])
            index += 1
        command_parts.append('  ' + part)
        index += 1
    return ' \\\n'.join(command_parts) + '\n'


class TailServiceTracker:
    def __init__(self, args):
        self.grid_num = args.grid_num
        self.window = args.tail_service_window
        self.target = args.tail_service_target
        self.min_active_demand = args.tail_service_min_requests
        self.alpha = args.tail_service_cvar_alpha
        self.budget = args.tail_service_budget
        self.use_cvar = args.tail_use_cvar
        self.active_demand_history = deque(maxlen=self.window)
        self.served_history = deque(maxlen=self.window)
        self.episode_new_orders = np.zeros(self.grid_num, dtype=np.float64)
        self.episode_served = np.zeros(self.grid_num, dtype=np.float64)
        self.step_metrics = []

    @staticmethod
    def _worst_fraction_mean(values, fraction):
        if values.size == 0:
            return 0.0
        k = max(1, int(np.ceil(fraction * values.size)))
        return float(np.sort(values)[:k].mean())

    def observe(self, active_demand, new_orders, served):
        active_demand = np.asarray(active_demand, dtype=np.float64)
        new_orders = np.asarray(new_orders, dtype=np.float64)
        served = np.asarray(served, dtype=np.float64)
        expected_shape = (self.grid_num,)
        if (active_demand.shape != expected_shape or new_orders.shape != expected_shape
                or served.shape != expected_shape):
            raise ValueError(
                'Regional active-demand/new-order/served counts must have shape ({},)'.format(
                    self.grid_num))
        self.active_demand_history.append(active_demand.copy())
        self.served_history.append(served.copy())
        self.episode_new_orders += new_orders
        self.episode_served += served

        rolling_active_demand = np.sum(self.active_demand_history, axis=0)
        rolling_served = np.sum(self.served_history, axis=0)
        active = rolling_active_demand >= self.min_active_demand
        active_count = int(active.sum())
        if active_count == 0:
            metrics = dict(risk=0.0, active_regions=0, service_p10=0.0,
                           service_worst10_mean=0.0)
        else:
            service_rate = rolling_served[active] / (rolling_active_demand[active] + 1e-8)
            shortfall = np.maximum(0.0, self.target - service_rate)
            k = max(1, int(np.ceil((1.0 - self.alpha) * active_count)))
            metrics = dict(
                risk=float(np.sort(shortfall)[-k:].mean() if self.use_cvar else shortfall.mean()),
                active_regions=active_count,
                service_p10=float(np.percentile(service_rate, 10)),
                service_worst10_mean=self._worst_fraction_mean(service_rate, 0.10),
            )
        self.step_metrics.append(metrics)
        return metrics

    def regional_snapshot(self):
        if self.active_demand_history:
            rolling_active_demand = np.sum(self.active_demand_history, axis=0)
            rolling_served = np.sum(self.served_history, axis=0)
        else:
            rolling_active_demand = np.zeros(self.grid_num, dtype=np.float64)
            rolling_served = np.zeros(self.grid_num, dtype=np.float64)
        active = rolling_active_demand >= self.min_active_demand
        service_rate = np.full(self.grid_num, np.nan, dtype=np.float64)
        risk = np.full(self.grid_num, np.nan, dtype=np.float64)
        service_rate[active] = (
            rolling_served[active] / (rolling_active_demand[active] + 1e-8))
        risk[active] = np.maximum(0.0, self.target - service_rate[active])
        return dict(
            rolling_active_demand=rolling_active_demand,
            rolling_served=rolling_served,
            service_rate=service_rate,
            risk=risk,
            active=active,
        )

    def rolling_summary(self):
        risks = np.asarray([item['risk'] for item in self.step_metrics], dtype=np.float64)
        if risks.size == 0:
            return dict(tail_risk=0.0, tail_risk_mean=0.0, tail_risk_max=0.0,
                        tail_violation_rate=0.0, tail_active_regions_mean=0.0,
                        tail_service_p10=0.0, tail_service_worst10_mean=0.0)
        active_steps = [item for item in self.step_metrics if item['active_regions'] > 0]
        return dict(
            tail_risk=float(risks[-1]),
            tail_risk_mean=float(risks.mean()),
            tail_risk_max=float(risks.max()),
            tail_violation_rate=float(np.mean(risks > self.budget)),
            tail_active_regions_mean=float(np.mean([item['active_regions'] for item in self.step_metrics])),
            tail_service_p10=float(np.mean([
                item['service_p10'] for item in active_steps])) if active_steps else 0.0,
            tail_service_worst10_mean=float(np.mean([
                item['service_worst10_mean'] for item in active_steps])) if active_steps else 0.0,
        )

    def episode_summary(self):
        demanded = self.episode_new_orders > 0
        grid_ids = np.flatnonzero(demanded)
        rates = self.episode_served[demanded] / self.episode_new_orders[demanded]
        if rates.size == 0:
            p10 = worst10 = cvar = 0.0
        else:
            p10 = float(np.percentile(rates, 10))
            worst10 = self._worst_fraction_mean(rates, 0.10)
            shortfall = np.maximum(0.0, self.target - rates)
            k = max(1, int(np.ceil((1.0 - self.alpha) * rates.size)))
            cvar = float(np.sort(shortfall)[-k:].mean())
        result = self.rolling_summary()
        result.update(
            regional_service_p10=p10,
            regional_service_worst10_mean=worst10,
            tail_service_cvar=cvar,
            regional_service_rates=list(zip(grid_ids.tolist(), rates.tolist())),
        )
        return result


def pre_decision_quota_risk_features(snapshot, env, grid_num, target):
    risk = np.asarray(snapshot['risk'], dtype=np.float64).copy()
    active = np.asarray(snapshot['active'], dtype=np.bool_).copy()
    if risk.shape != (grid_num,) or active.shape != (grid_num,):
        raise RuntimeError('I2-V2 regional risk snapshot shape mismatch')
    if (len(env.nodes) != grid_num or any(
            node.get_node_index() != i for i, node in enumerate(env.nodes))):
        raise RuntimeError('I2-V2 region IDs do not match Actor and quota indices')
    if (not np.isfinite(risk[active]).all()
            or (risk[active] < -1e-8).any()
            or (risk[active] > target + 1e-8).any()):
        raise RuntimeError('I2-V2 active regional risk is invalid')
    features = np.stack((np.where(active, risk, 0.0) / target,
                         active.astype(np.float64)), axis=-1).astype(np.float32)
    return torch.from_numpy(features.copy())


class I2V2ProbabilityDiagnostics:
    GROUPS = ('high', 'medium', 'low', 'invalid')
    POSITIONS = ('first', 'quarter', 'half', 'three_quarters', 'last')

    def __init__(self, output_dir, quota_ratio, train_seed):
        self.output_dir = Path(output_dir)
        self.quota_ratio = quota_ratio
        self.steps = []
        self.groups = []
        self.train_seed = train_seed
        self.regions = []

    def _record_regions(self, episode, timestep, environment_seed, state, snapshot):
        eligible = np.asarray(state['eligible'])
        base, residual, full = (np.asarray(state[key], dtype=np.float64)
                                for key in ('base_score', 'risk_score', 'total_score'))
        valid = np.asarray(snapshot['active'], dtype=bool)
        shortfall = np.asarray(snapshot['risk'], dtype=np.float64)
        positive_quota = len(state['token_region']) > 0
        p_full = self._distribution(full, eligible)[0] if positive_quota else np.full_like(full, np.nan)
        p_base = self._distribution(base, eligible)[0] if positive_quota else np.full_like(base, np.nan)
        delta = p_full - p_base
        for region in range(len(base)):
            self.regions.append(dict(
                train_seed=self.train_seed, test_environment_seed=environment_seed,
                episode=episode, timestep=timestep, region_id=region,
                eligible_capacity=int(eligible[region]), historical_shortfall=float(shortfall[region]),
                risk_valid=int(valid[region]), base_score=float(base[region]),
                risk_residual_score=float(residual[region]), full_score=float(full[region]),
                full_first_token_probability=float(p_full[region]),
                base_first_token_probability=float(p_base[region]), delta_probability=float(delta[region])))
        support = eligible > 0
        historical_support = support & valid
        return dict(train_seed=self.train_seed, test_environment_seed=environment_seed,
                    spearman_historical_shortfall_delta_p=(self._spearman(
                        shortfall[historical_support], delta[historical_support]) if positive_quota else np.nan),
                    spearman_learned_risk_residual_delta_p=(self._spearman(
                        residual[support], delta[support]) if positive_quota else np.nan))

    def _finish_regions(self):
        with gzip.open(self.output_dir / 'probability_by_region.csv.gz', 'xt',
                       newline='', encoding='utf-8') as output:
            writer = csv.DictWriter(output, fieldnames=list(self.regions[0]))
            writer.writeheader()
            writer.writerows(self.regions)
        keys = ('spearman_historical_shortfall_delta_p',
                'spearman_learned_risk_residual_delta_p')
        rows = []
        for episode in sorted({row['episode'] for row in self.steps}):
            steps = [row for row in self.steps if row['episode'] == episode]
            row = dict(train_seed=self.train_seed, episode=episode,
                       test_environment_seed=steps[0]['test_environment_seed'])
            for key in keys:
                values = [step[key] for step in steps if np.isfinite(step[key])]
                row[key] = float(np.mean(values)) if values else np.nan
                row[key + '_valid_steps'] = len(values)
            rows.append(row)
        with open(self.output_dir / 'attribution_by_episode.csv', 'x', newline='', encoding='utf-8') as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _distribution(score, remaining):
        positive = remaining > 0
        if not positive.any():
            raise RuntimeError('I2-V2 probability support is empty')
        logits = score[positive] + np.log(remaining[positive])
        log_values = logits - np.logaddexp.reduce(logits)
        result = np.zeros_like(score, dtype=np.float64)
        result[positive] = np.exp(log_values)
        log_result = np.full_like(score, -np.inf, dtype=np.float64)
        log_result[positive] = log_values
        if not np.isfinite(result).all() or not np.isclose(result.sum(), 1.0, atol=1e-12):
            raise RuntimeError('I2-V2 probability is nonfinite or unnormalized')
        return result, log_result

    @staticmethod
    def _spearman(a, b):
        if len(a) < 2:
            return np.nan
        def ranks(values):
            order = np.argsort(values, kind='mergesort')
            sorted_values = values[order]
            edges = np.r_[0, np.flatnonzero(np.diff(sorted_values) != 0) + 1, len(values)]
            result = np.empty(len(values), dtype=np.float64)
            for start, end in zip(edges[:-1], edges[1:]):
                result[order[start:end]] = (start + end - 1) / 2
            return result
        x, y = ranks(a), ranks(b)
        x -= x.mean()
        y -= y.mean()
        denominator = np.linalg.norm(x) * np.linalg.norm(y)
        return float(x.dot(y) / denominator) if denominator else np.nan

    def record_step(self, episode, timestep, state, risk_features, snapshot, environment_seed):
        eligible = np.asarray(state['eligible'], dtype=np.int64)
        tokens = np.asarray(state['token_region'], dtype=np.int64)
        base = np.asarray(state['base_score'], dtype=np.float64)
        branch = np.asarray(state['risk_score'], dtype=np.float64)
        full = np.asarray(state['total_score'], dtype=np.float64)
        active = np.asarray(snapshot['active'], dtype=bool)
        risk = np.asarray(snapshot['risk'], dtype=np.float64)
        if (eligible.shape != base.shape or base.shape != branch.shape or base.shape != full.shape
                or base.shape != active.shape or risk_features.shape != (len(base), 2)
                or not np.array_equal(active, risk_features[:, 1].numpy().astype(bool))
                or not np.isfinite(full).all() or not np.isfinite(risk[active]).all()
                or not np.allclose(full, base + branch, rtol=1e-6, atol=1e-6)):
            raise RuntimeError('I2-V2 diagnostic state or risk snapshot mismatch')
        if len(tokens) != int(np.floor(self.quota_ratio * eligible.sum())):
            raise RuntimeError('I2-V2 diagnostic token count differs from city quota')
        attribution = self._record_regions(episode, timestep, environment_seed, state, snapshot)
        if not len(tokens):
            self.steps.append(dict(episode=episode, timestep=timestep,
                                   eligible_total=int(eligible.sum()), quota_total=0, **attribution))
            return
        support = eligible > 0
        remaining = eligible.copy()
        positions = np.rint(np.linspace(0, len(tokens) - 1, 5)).astype(int)
        position_values = {}
        loglik_difference = 0.0
        loglik_full = loglik_base = 0.0
        first_full = first_base = first_full_log = first_base_log = None
        for index, region in enumerate(tokens):
            if region < 0 or region >= len(base) or remaining[region] <= 0:
                raise RuntimeError('I2-V2 diagnostic token exceeds remaining capacity')
            p_full, log_full = self._distribution(full, remaining)
            p_base, log_base = self._distribution(base, remaining)
            loglik_difference += log_full[region] - log_base[region]
            loglik_full += log_full[region]
            loglik_base += log_base[region]
            for label, position in zip(self.POSITIONS, positions):
                if index == position:
                    position_values['tv_' + label] = float(0.5 * np.abs(p_full - p_base).sum())
                    position_values['observed_logratio_' + label] = float(
                        log_full[region] - log_base[region])
            if index == 0:
                first_full, first_base = p_full, p_base
                first_full_log, first_base_log = log_full, log_base
            remaining[region] -= 1
        if not np.array_equal(remaining + np.bincount(tokens, minlength=len(base)), eligible):
            raise RuntimeError('I2-V2 diagnostic prefix capacity update failed')
        delta_p = first_full - first_base
        positive = first_full > 0
        kl = float(np.sum(first_full[positive] *
                          (first_full_log[positive] - first_base_log[positive])))
        groups = np.full(len(base), 'invalid', dtype=object)
        ranked = sorted(np.flatnonzero(active), key=lambda i: (risk[i], i))
        for rank, region in enumerate(ranked):
            fraction = (rank + 1) / len(ranked)
            groups[region] = 'low' if fraction <= 1 / 3 else (
                'medium' if fraction <= 2 / 3 else 'high')
        row = dict(episode=episode, timestep=timestep, eligible_total=int(eligible.sum()),
                   quota_total=len(tokens), tv_first_token=position_values['tv_first'],
                   kl_first_token=kl, base_score_std=float(base[support].std()),
                   risk_branch_score_std=float(branch[support].std()),
                   total_score_std=float(full[support].std()),
                   risk_branch_centered_std=float((branch[support] - branch[support].mean()).std()),
                   valid_risk_ratio=float(active[support].mean()),
                   spearman_base_delta_p=self._spearman(base[support], delta_p[support]),
                   spearman_risk_delta_p=self._spearman(branch[support], delta_p[support]),
                   spearman_total_delta_p=self._spearman(full[support], delta_p[support]),
                   sequence_loglik_full_minus_base=float(loglik_difference))
        row.update(position_values)
        row.update(attribution)
        row.update(observed_sequence_loglik_full=float(loglik_full),
                   observed_sequence_loglik_base=float(loglik_base))
        for group in self.GROUPS:
            members = support & (groups == group)
            eligible_share = float(eligible[members].sum() / eligible.sum())
            p_full_mass = float(first_full[members].sum())
            p_base_mass = float(first_base[members].sum())
            group_row = dict(episode=episode, timestep=timestep, group=group,
                             eligible_share=eligible_share, p_full_mass=p_full_mass,
                             p_base_mass=p_base_mass,
                             delta_probability_mass=p_full_mass - p_base_mass,
                             risk_branch_score_mean=float(branch[members].mean()) if members.any() else np.nan,
                             base_score_mean=float(base[members].mean()) if members.any() else np.nan,
                             total_score_mean=float(full[members].mean()) if members.any() else np.nan)
            self.groups.append(group_row)
            row[group + '_risk_delta_probability'] = group_row['delta_probability_mass']
        self.steps.append(row)

    def finish(self):
        if not self.groups:
            raise RuntimeError('I2-V2 probability diagnostic has no positive-quota steps')
        self._finish_regions()
        def mean(rows, key):
            values = np.asarray([item.get(key, np.nan) for item in rows], dtype=np.float64)
            return float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
        group_fields = ('eligible_share', 'p_full_mass', 'p_base_mass',
                        'delta_probability_mass', 'risk_branch_score_mean',
                        'base_score_mean', 'total_score_mean')
        group_rows = []
        for group in self.GROUPS:
            rows = [item for item in self.groups if item['group'] == group]
            group_rows.append(dict(group=group, steps=len(rows),
                                   **{key: mean(rows, key) for key in group_fields}))
        for name, rows in (('probability_by_timestep.csv', self.steps),
                           ('probability_by_group.csv', group_rows)):
            with open(self.output_dir / name, 'w', newline='', encoding='utf-8') as output:
                fieldnames = list(dict.fromkeys(key for row in rows for key in row))
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        lines = ['# Same-state I2-V2 probability diagnostics', '',
                 'Checkpoint: same V2 model for full and base scores. Base removes only the saved risk residual; it is not a trained ablation.',
                 'Positive-quota city steps: {} / {}'.format(
                     sum(item['quota_total'] > 0 for item in self.steps), len(self.steps)), '',
                 '| Metric | Mean |', '|---|---:|']
        for key in ('tv_first_token', 'kl_first_token', 'base_score_std',
                    'risk_branch_score_std', 'total_score_std', 'valid_risk_ratio',
                    'tv_quarter', 'tv_half', 'tv_three_quarters', 'tv_last',
                    'sequence_loglik_full_minus_base', 'spearman_risk_delta_p',
                    'spearman_historical_shortfall_delta_p',
                    'spearman_learned_risk_residual_delta_p'):
            lines.append('| {} | {:.8f} |'.format(key, mean(self.steps, key)))
        lines.extend(['', '| Risk group | Eligible share | Full mass | Base mass | Delta mass | Risk score | Base score | Full score |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for row in group_rows:
            lines.append('| {} | {} |'.format(row['group'], ' | '.join(
                '{:.8f}'.format(row[key]) for key in group_fields)))
        lines.extend(['', 'Conditional token probabilities use the same observed prefix and remaining capacity; they do not form a counterfactual rollout.', ''])
        (self.output_dir / 'probability_summary.md').write_text('\n'.join(lines), encoding='utf-8')


class I2V2ComponentDiagnostics(I2V2ProbabilityDiagnostics):
    PAIRS = (('f', 'n'), ('v', 'n'), ('i', 'n'), ('f', 'v'), ('f', 'i'))
    STAGES = ((0, 5), (6, 19), (20, 59), (60, 143))

    def __init__(self, output_dir, quota_ratio, train_seed):
        super().__init__(output_dir, quota_ratio, train_seed)

    @staticmethod
    def _summary(rows, key):
        values = np.asarray([row.get(key, np.nan) for row in rows], dtype=np.float64)
        values = values[np.isfinite(values)]
        if not values.size:
            return (np.nan,) * 6
        return (float(values.mean()), float(values.std()), float(np.median(values)),
                *[float(x) for x in np.percentile(values, (10, 90, 95))])

    @staticmethod
    def _write_csv(path, rows):
        with open(path, 'w', newline='', encoding='utf-8') as output:
            writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(
                key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)

    def record_step(self, episode, timestep, state, risk_features, snapshot, environment_seed):
        eligible = np.asarray(state['eligible'], dtype=np.int64)
        tokens = np.asarray(state['token_region'], dtype=np.int64)
        base = np.asarray(state['base_score'], dtype=np.float64)
        branch = np.asarray(state['risk_score'], dtype=np.float64)
        full = np.asarray(state['total_score'], dtype=np.float64)
        active = np.asarray(snapshot['active'], dtype=bool)
        risk = np.asarray(snapshot['risk'], dtype=np.float64)
        features = np.asarray(risk_features.cpu(), dtype=np.float64)
        if (base.ndim != 1 or any(x.shape != base.shape for x in
                (eligible, branch, full, active, risk)) or features.shape != (len(base), 2)
                or not np.array_equal(active, features[:, 1].astype(bool))
                or (eligible < 0).any() or not np.isfinite(base).all()
                or not np.isfinite(branch).all() or not np.isfinite(full).all()
                or not np.isfinite(risk[active]).all()
                or not np.allclose(full, base + branch, rtol=1e-6, atol=1e-6)):
            raise RuntimeError('I2-V2 component state, capacity, or score mismatch')
        city_quota = int(np.floor(self.quota_ratio * int(eligible.sum())))
        if len(tokens) != city_quota:
            raise RuntimeError('I2-V2 component token count differs from city quota')
        stage = next(('{}-{}'.format(a, b) for a, b in self.STAGES if a <= timestep <= b), None)
        if stage is None:
            raise RuntimeError('I2-V2 component timestep is outside 0-143')
        row = dict(episode=episode, timestep=timestep, stage=stage,
                   eligible_total=int(eligible.sum()), quota_total=city_quota,
                   valid_token=bool(city_quota))
        row.update(self._record_regions(episode, timestep, environment_seed, state, snapshot))
        if not city_quota:
            self.steps.append(row)
            return
        support = eligible > 0
        scores = dict(n=base, v=base + active * branch,
                      i=base + (~active) * branch, f=full)
        if not np.allclose(scores['v'] + scores['i'] - base, full,
                           rtol=1e-6, atol=1e-6):
            raise RuntimeError('I2-V2 component scores do not reconstruct Full')
        row.update(valid_risk_ratio=float(active[support].mean()),
                   risk_branch_score_std=float(branch[support].std()),
                   valid_risk_branch_score_std=(float(branch[support & active].std())
                                                if (support & active).any() else np.nan),
                   invalid_risk_branch_score_mean=(float(branch[support & ~active].mean())
                                                   if (support & ~active).any() else np.nan),
                   invalid_risk_branch_score_std=(float(branch[support & ~active].std())
                                                  if (support & ~active).any() else np.nan))
        groups = np.full(len(base), 'invalid', dtype=object)
        ranked = sorted(np.flatnonzero(active), key=lambda j: (risk[j], j))
        for rank, region in enumerate(ranked):
            fraction = (rank + 1) / len(ranked)
            groups[region] = 'low' if fraction <= 1 / 3 else (
                'medium' if fraction <= 2 / 3 else 'high')
        remaining = eligible.copy()
        positions = np.rint(np.linspace(0, len(tokens) - 1, 5)).astype(int)
        sequence_loglik = {mode: 0.0 for mode in scores}
        for index, region in enumerate(tokens):
            if region < 0 or region >= len(base) or remaining[region] <= 0:
                raise RuntimeError('I2-V2 component token exceeds remaining capacity')
            distributions = {mode: self._distribution(score, remaining)
                             for mode, score in scores.items()}
            if index == 0:
                first = {mode: pair[0] for mode, pair in distributions.items()}
                for left, right in self.PAIRS:
                    row['tv_{}{}'.format(left, right)] = float(
                        0.5 * np.abs(first[left] - first[right]).sum())
                for left in ('f', 'v', 'i'):
                    p, logp = distributions[left]
                    row['kl_{}n'.format(left)] = float(np.sum(
                        p[support] * (logp[support] - distributions['n'][1][support])))
                for group in self.GROUPS:
                    members = support & (groups == group)
                    mass = {mode: float(first[mode][members].sum()) for mode in scores}
                    valid_contribution = 0.5 * ((mass['v'] - mass['n']) +
                                                (mass['f'] - mass['i']))
                    invalid_contribution = 0.5 * ((mass['i'] - mass['n']) +
                                                  (mass['f'] - mass['v']))
                    if not np.isclose(valid_contribution + invalid_contribution,
                                      mass['f'] - mass['n'], atol=1e-12):
                        raise RuntimeError('I2-V2 Shapley additivity failed')
                    prefix = group + '_'
                    row[prefix + 'eligible_share'] = float(eligible[members].sum() / eligible.sum())
                    for mode in scores:
                        row[prefix + 'mass_' + mode] = mass[mode]
                    row[prefix + 'delta_fn'] = mass['f'] - mass['n']
                    row[prefix + 'delta_vn'] = mass['v'] - mass['n']
                    row[prefix + 'delta_in'] = mass['i'] - mass['n']
                    row[prefix + 'interaction'] = (mass['f'] - mass['i']) - (mass['v'] - mass['n'])
                    row[prefix + 'shapley_valid'] = valid_contribution
                    row[prefix + 'shapley_invalid'] = invalid_contribution
            for label, position in zip(self.POSITIONS, positions):
                if index == position:
                    for left, right in self.PAIRS:
                        row['tv_{}_{}{}'.format(label, left, right)] = float(
                            0.5 * np.abs(distributions[left][0] - distributions[right][0]).sum())
            for mode, (_, logp) in distributions.items():
                sequence_loglik[mode] += float(logp[region])
            remaining[region] -= 1
        for mode, value in sequence_loglik.items():
            row['observed_sequence_loglik_' + mode] = value
        self.steps.append(row)

    def finish(self):
        positive = [row for row in self.steps if row['valid_token']]
        self._finish_regions()
        group_keys = ('eligible_share', 'mass_n', 'mass_v', 'mass_i', 'mass_f',
                      'delta_fn', 'delta_vn', 'delta_in', 'interaction',
                      'shapley_valid', 'shapley_invalid')
        group_rows = [dict(group=group, steps=len(positive), **{
            key: self._summary(positive, group + '_' + key)[0] for key in group_keys})
                      for group in self.GROUPS]
        self._write_csv(self.output_dir / 'component_by_timestep.csv', self.steps)
        self._write_csv(self.output_dir / 'component_by_group.csv', group_rows)
        lines = ['# I2-V2 valid/invalid branch probability attribution', '',
                 'Same V2 checkpoint and observed decisions; all statistics below use positive-quota city steps only.',
                 'Valid steps: {} / {}; empty-token steps have blank probability fields.'.format(
                     len(positive), len(self.steps)),
                 'Overall and stage means weight each eligible city timestep equally. Stages are never averaged equally to form the overall mean.',
                 'All four distributions share the actual eligible counts and observed prefix. N=base, V=base+valid residual, I=base+invalid residual, F=actual full score.',
                 '', '## First-token distribution differences', '',
                 '| Metric | Mean | Std | Median | P10 | P90 | P95 |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        metrics = ['tv_{}{}'.format(*pair) for pair in self.PAIRS] + [
            'kl_fn', 'kl_vn', 'kl_in', 'risk_branch_score_std',
            'valid_risk_branch_score_std', 'invalid_risk_branch_score_mean',
            'invalid_risk_branch_score_std', 'valid_risk_ratio']
        for key in metrics:
            lines.append('| {} | {} |'.format(key, ' | '.join(
                '{:.8f}'.format(value) for value in self._summary(positive, key))))
        lines.extend(['', '## Group probability mass and two-factor Shapley contributions', '',
                      '| Group | Eligible | N | V | I | F | F−N | V−N | I−N | Interaction | Valid Shapley | Invalid Shapley |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for group_row in group_rows:
            lines.append('| {} | {} |'.format(group_row['group'], ' | '.join(
                '{:+.8f}'.format(group_row[key]) for key in group_keys)))
        lines.extend(['', 'Interaction = (F−I)−(V−N); its signed value is shared equally by the two Shapley terms.',
                      'Shapley valid + invalid = F−N at each valid-token step. Signed group values are probability shares, not GMV or service-risk effects.',
                      '', '## Time stages', '',
                      '| Stage | Valid steps | All steps | TV(F,N) | TV(V,N) | TV(I,N) | Invalid F−N | Invalid valid Shapley | Invalid invalid Shapley |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for a, b in self.STAGES:
            stage = '{}-{}'.format(a, b)
            rows = [row for row in positive if row['stage'] == stage]
            all_count = sum(row['stage'] == stage for row in self.steps)
            values = [self._summary(rows, key)[0] for key in (
                'tv_fn', 'tv_vn', 'tv_in', 'invalid_delta_fn',
                'invalid_shapley_valid', 'invalid_shapley_invalid')]
            lines.append('| {} | {} | {} | {} |'.format(
                stage, len(rows), all_count, ' | '.join('{:+.8f}'.format(x) for x in values)))
        lines.extend(['', '| Stage | Group | N | V | I | F | Valid Shapley | Invalid Shapley |',
                      '|---|---|---:|---:|---:|---:|---:|---:|'])
        for a, b in self.STAGES:
            stage = '{}-{}'.format(a, b)
            rows = [row for row in positive if row['stage'] == stage]
            for group in self.GROUPS:
                values = [self._summary(rows, group + '_' + key)[0] for key in (
                    'mass_n', 'mass_v', 'mass_i', 'mass_f',
                    'shapley_valid', 'shapley_invalid')]
                lines.append('| {} | {} | {} |'.format(stage, group, ' | '.join(
                    '{:+.8f}'.format(x) for x in values)))
        lines.extend(['', '## Observed-prefix sequential token probabilities', '',
                      '| Position | TV(F,N) | TV(V,N) | TV(I,N) | TV(F,V) | TV(F,I) |',
                      '|---|---:|---:|---:|---:|---:|'])
        for position in self.POSITIONS:
            lines.append('| {} | {} |'.format(position, ' | '.join(
                '{:.8f}'.format(self._summary(positive, 'tv_{}_{}{}'.format(
                    position, *pair))[0]) for pair in self.PAIRS)))
        lines.extend(['', 'Observed sequence log likelihood uses the actual token sequence; no alternative quota or environment trajectory is generated.',
                      '', '## Interpretation and limits', '',
                      'Invalid-region mass can rise from lower valid-region scores through softmax normalization even when invalid scores do not rise.',
                      'The Shapley split shares interaction symmetrically and is a fixed-state score attribution, not temporal order or a causal effect on GMV, ORR, or tail risk.',
                      'Compare Seed0, Seed1, and Seed2 only after their matching five-episode runs. TV and KL contributions are not additive.', ''])
        (self.output_dir / 'component_summary.md').write_text('\n'.join(lines), encoding='utf-8')


def format_i2_quota_metrics(steps):
    count = len(steps)
    eligible = sum(item['eligible_draws'] for item in steps)
    violations = sum(item['quota_violation'] for item in steps)
    return (
        'city_quota_mean={:.6f} selected_relocation_mean={:.6f} '
        'quota_utilization_mean={:.6f} quota_violation_steps={} '
        'quota_violation_rate={:.6f} projection_activation_rate={:.6f}'
    ).format(
        sum(item['city_quota'] for item in steps) / count if count else 0.0,
        sum(item['selected_relocation'] for item in steps) / count if count else 0.0,
        sum(item['quota_utilization'] for item in steps) / count if count else 0.0,
        violations, violations / count if count else 0.0,
        sum(item['projection_activated_draws'] for item in steps) / eligible if eligible else 0.0)


def format_i2_allocator_metrics(steps, update_info=None):
    count = len(steps)
    rollout = (
        'allocator_score_std={:.6f} allocator_token_entropy_mean={:.6f} '
        'allocation_deviation_l1_mean={:.6f}'
    ).format(
        sum(item['allocator_score_std'] for item in steps) / count if count else 0.0,
        sum(item['allocator_token_entropy'] for item in steps) / count if count else 0.0,
        sum(item['allocation_deviation_l1'] for item in steps) / count if count else 0.0)
    if update_info is None:
        return rollout
    return (
        'allocator_loss={allocator_loss:.6f} '
        'allocator_clip_fraction={allocator_clip_fraction:.6f} '
        'allocator_logratio_mean={allocator_logratio_mean:.6f} '
        'allocator_logratio_std={allocator_logratio_std:.6f} '
        'allocator_logratio_abs_max={allocator_logratio_abs_max:.6f} '
    ).format(**update_info) + rollout


class I2RiskAllocationDiagnostics:
    FUTURE_HORIZONS = (1, 3, 6)
    FIELDNAMES = [
        'train_seed', 'test_environment_seed', 'episode_new_orders', 'episode_served',
        'episode_regional_service_rate', 'net_relocation_flow',
        'episode', 'time_step', 'region_id', 'risk_stage', 'risk_group',
        'eligible_relocation_draws', 'allocated_quota', 'city_quota',
        'selected_relocation_commands', 'quota_utilization',
        'quota_to_eligible_ratio', 'current_order_demand', 'available_vehicles',
        'i1_rolling_active_demand', 'i1_rolling_served',
        'i1_rolling_service_rate', 'i1_tail_service_risk', 'i1_active_region',
        'allocator_delta', 'selected_relocation_in',
        'executed_relocation_out', 'executed_relocation_in',
        'arrived_relocation_out', 'arrived_relocation_in',
        'net_arrived_vehicles', 'relocation_delay_steps',
        'selected_relocation_destinations', 'executed_relocation_destinations',
        'arrived_relocation_origins',
        'risk_t_plus_1', 'risk_change_t_plus_1',
        'risk_t_plus_3', 'risk_change_t_plus_3',
        'risk_t_plus_6', 'risk_change_t_plus_6',
        'rolling_demand_t_plus_1', 'available_vehicles_t_plus_1',
        'rolling_demand_t_plus_3', 'available_vehicles_t_plus_3',
        'rolling_demand_t_plus_6', 'available_vehicles_t_plus_6',
    ]

    def __init__(self, args):
        self.args = args
        self.output_dir = Path(args.i2_diagnostic_output_dir)
        self.csv_path = self.output_dir / 'i2_risk_allocation_regions.csv.gz'
        self.summary_path = self.output_dir / 'i2_risk_allocation_summary.md'
        self._stream = gzip.open(self.csv_path, 'xt', encoding='utf-8', newline='')
        self._writer = csv.DictWriter(self._stream, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()
        self.group_stats = {}
        self.total_stats = self._empty_stats()
        self.risk_concentration = []
        self.worst_region_changes = {h: [] for h in self.FUTURE_HORIZONS}
        self.step_count = 0
        self.quota_violation_steps = 0
        self.episode_group_stats = []

    @staticmethod
    def _empty_stats():
        result = dict(rows=0, risk_sum=0.0, risk_count=0, delta_sum=0.0,
                      delta_count=0, eligible=0, quota=0, selected_out=0,
                      selected_in=0, executed_out=0, executed_in=0,
                      arrived_out=0, arrived_in=0)
        for horizon in I2RiskAllocationDiagnostics.FUTURE_HORIZONS:
            result['risk_change_{}_sum'.format(horizon)] = 0.0
            result['risk_change_{}_count'.format(horizon)] = 0
        return result

    @staticmethod
    def _count_by_region(od_pairs, index):
        counts = {}
        for pair in od_pairs:
            region = int(pair[index])
            counts[region] = counts.get(region, 0) + 1
        return counts

    @staticmethod
    def _od_map(od_pairs, key_index, value_index):
        mapping = {}
        for pair in od_pairs:
            key = int(pair[key_index])
            value = int(pair[value_index])
            counts = mapping.setdefault(key, {})
            counts[value] = counts.get(value, 0) + 1
        return mapping

    @staticmethod
    def _format_counts(counts):
        return ';'.join('{}:{}'.format(key, counts[key]) for key in sorted(counts))

    @staticmethod
    def _risk_groups(risk, active):
        groups = np.full(risk.shape, 'inactive', dtype=object)
        ranked = sorted(np.flatnonzero(active), key=lambda i: (risk[i], i))
        count = len(ranked)
        for rank, region in enumerate(ranked):
            fraction = (rank + 1) / count
            groups[region] = 'low' if fraction <= 1 / 3 else (
                'middle' if fraction <= 2 / 3 else 'high')
        return groups

    def record_step(self, episode, time_step, demand, available, tail_snapshot,
                    policy_diagnostics, selected_od, executed_od, arrived_od,
                    episode_rows, environment_seed):
        eligible = np.asarray(policy_diagnostics['eligible'], dtype=np.int64)
        quota = np.asarray(policy_diagnostics['regional_quota'], dtype=np.int64)
        selected = np.asarray(policy_diagnostics['selected_relocation'], dtype=np.int64)
        delta = np.asarray(policy_diagnostics['allocator_delta'], dtype=np.float64)
        if not (eligible.shape == quota.shape == selected.shape == delta.shape
                == (self.args.grid_num,)):
            raise RuntimeError('I2 diagnostic regional arrays have inconsistent shapes')
        if int(quota.sum()) != int(policy_diagnostics['city_quota']):
            raise RuntimeError('I2 diagnostic regional quota sum differs from city quota')
        if np.any(selected > quota):
            raise RuntimeError('I2 diagnostic selected relocation exceeds regional quota')

        selected_out = self._count_by_region(selected_od, 0)
        selected_in = self._count_by_region(selected_od, 1)
        if any(selected_out.get(i, 0) != int(selected[i]) for i in range(self.args.grid_num)):
            raise RuntimeError('I2 diagnostic selected OD counts differ from policy selections')
        executed_out = self._count_by_region(executed_od, 0)
        executed_in = self._count_by_region(executed_od, 1)
        arrived_out = self._count_by_region(arrived_od, 0)
        arrived_in = self._count_by_region(arrived_od, 1)
        selected_dest = self._od_map(selected_od, 0, 1)
        executed_dest = self._od_map(executed_od, 0, 1)
        arrived_origin = self._od_map(arrived_od, 1, 0)
        risk = tail_snapshot['risk']
        active = tail_snapshot['active']
        groups = self._risk_groups(risk, active)

        active_risk_sum = float(np.nansum(risk[active]))
        high_risk_sum = float(np.nansum(risk[groups == 'high']))
        if active_risk_sum > 0:
            self.risk_concentration.append(high_risk_sum / active_risk_sum)
        for region in range(self.args.grid_num):
            selected_count = selected_out.get(region, 0)
            row = {
                'train_seed': self.args.train_seed,
                'test_environment_seed': environment_seed,
                'episode': episode,
                'time_step': int(time_step),
                'region_id': region,
                'risk_stage': 'pre_decision_history_through_t_minus_1',
                'risk_group': groups[region],
                'eligible_relocation_draws': int(eligible[region]),
                'allocated_quota': int(quota[region]),
                'city_quota': int(policy_diagnostics['city_quota']),
                'selected_relocation_commands': selected_count,
                'quota_utilization': (selected_count / quota[region]
                                      if quota[region] else np.nan),
                'quota_to_eligible_ratio': (quota[region] / eligible[region]
                                             if eligible[region] else np.nan),
                'current_order_demand': int(demand[region]),
                'available_vehicles': int(available[region]),
                'i1_rolling_active_demand': float(
                    tail_snapshot['rolling_active_demand'][region]),
                'i1_rolling_served': float(tail_snapshot['rolling_served'][region]),
                'i1_rolling_service_rate': float(tail_snapshot['service_rate'][region]),
                'i1_tail_service_risk': float(risk[region]),
                'i1_active_region': int(active[region]),
                'allocator_delta': float(delta[region]),
                'selected_relocation_in': selected_in.get(region, 0),
                'executed_relocation_out': executed_out.get(region, 0),
                'executed_relocation_in': executed_in.get(region, 0),
                'arrived_relocation_out': arrived_out.get(region, 0),
                'arrived_relocation_in': arrived_in.get(region, 0),
                'net_arrived_vehicles': (arrived_in.get(region, 0)
                                         - arrived_out.get(region, 0)),
                'net_relocation_flow': arrived_in.get(region, 0) - executed_out.get(region, 0),
                'relocation_delay_steps': 1 if executed_out.get(region, 0) else '',
                'selected_relocation_destinations': self._format_counts(
                    selected_dest.get(region, {})),
                'executed_relocation_destinations': self._format_counts(
                    executed_dest.get(region, {})),
                'arrived_relocation_origins': self._format_counts(
                    arrived_origin.get(region, {})),
            }
            episode_rows.append(row)
        self.step_count += 1
        self.quota_violation_steps += int(policy_diagnostics['quota_violation'])

    def finish_episode(self, episode_rows, tracker):
        lookup = {(row['time_step'], row['region_id']): row for row in episode_rows}
        for row in episode_rows:
            region = row['region_id']
            requests = float(tracker.episode_new_orders[region])
            served = float(tracker.episode_served[region])
            row.update(episode_new_orders=requests, episode_served=served,
                       episode_regional_service_rate=served / requests if requests > 0 else np.nan)
            risk_now = row['i1_tail_service_risk']
            for horizon in self.FUTURE_HORIZONS:
                future = lookup.get((row['time_step'] + horizon, row['region_id']))
                future_risk = future['i1_tail_service_risk'] if future is not None else np.nan
                change = (future_risk - risk_now
                          if np.isfinite(risk_now) and np.isfinite(future_risk) else np.nan)
                row['risk_t_plus_{}'.format(horizon)] = future_risk
                row['risk_change_t_plus_{}'.format(horizon)] = change
                row['rolling_demand_t_plus_{}'.format(horizon)] = (
                    future['i1_rolling_active_demand'] if future is not None else np.nan)
                row['available_vehicles_t_plus_{}'.format(horizon)] = (
                    future['available_vehicles'] if future is not None else np.nan)

            stats = self.group_stats.setdefault(row['risk_group'], self._empty_stats())
            for target in (stats, self.total_stats):
                target['rows'] += 1
                for source, destination in (
                        ('eligible_relocation_draws', 'eligible'),
                        ('allocated_quota', 'quota'),
                        ('selected_relocation_commands', 'selected_out'),
                        ('selected_relocation_in', 'selected_in'),
                        ('executed_relocation_out', 'executed_out'),
                        ('executed_relocation_in', 'executed_in'),
                        ('arrived_relocation_out', 'arrived_out'),
                        ('arrived_relocation_in', 'arrived_in')):
                    target[destination] += row[source]
                if np.isfinite(row['i1_tail_service_risk']):
                    target['risk_sum'] += row['i1_tail_service_risk']
                    target['risk_count'] += 1
                if np.isfinite(row['allocator_delta']):
                    target['delta_sum'] += row['allocator_delta']
                    target['delta_count'] += 1
                for horizon in self.FUTURE_HORIZONS:
                    value = row['risk_change_t_plus_{}'.format(horizon)]
                    if np.isfinite(value):
                        target['risk_change_{}_sum'.format(horizon)] += value
                        target['risk_change_{}_count'.format(horizon)] += 1
            self._writer.writerow(row)

        for group in ('high', 'middle', 'low', 'inactive'):
            rows = [row for row in episode_rows if row['risk_group'] == group]
            rates = [row['episode_regional_service_rate'] for row in rows
                     if np.isfinite(row['episode_regional_service_rate'])]
            self.episode_group_stats.append(dict(
                episode=episode_rows[0]['episode'],
                environment_seed=episode_rows[0]['test_environment_seed'], group=group,
                service_rate=float(np.mean(rates)) if rates else np.nan,
                rows=len(rows), valid_service_rows=len(rates),
                eligible=sum(row['eligible_relocation_draws'] for row in rows),
                quota=sum(row['allocated_quota'] for row in rows),
                selected=sum(row['selected_relocation_commands'] for row in rows),
                executed_out=sum(row['executed_relocation_out'] for row in rows),
                arrived_in=sum(row['arrived_relocation_in'] for row in rows),
                net_flow=sum(row['net_relocation_flow'] for row in rows)))

        for time_step in sorted({row['time_step'] for row in episode_rows}):
            active_rows = [row for row in episode_rows
                           if row['time_step'] == time_step
                           and np.isfinite(row['i1_tail_service_risk'])]
            if not active_rows:
                continue
            worst = max(active_rows, key=lambda row: (
                row['i1_tail_service_risk'], -row['region_id']))
            for horizon in self.FUTURE_HORIZONS:
                change = worst['risk_change_t_plus_{}'.format(horizon)]
                if np.isfinite(change):
                    self.worst_region_changes[horizon].append(change)
        self._stream.flush()

    @staticmethod
    def _safe_ratio(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    def finish(self, record_gmv, record_orr, record_tail):
        if self.quota_violation_steps:
            raise RuntimeError('I2 diagnostic observed a nonzero quota violation rate')
        lines = [
            '# I2 Risk Allocation Diagnostic Summary', '',
            '- Checkpoint: `{}`'.format(Path(self.args.model_dir).name),
            '- Allocator: `{}`'.format(
                ('risk_aware_v3_no_od' if self.args.i2_v3_no_od_residual
                 else 'risk_aware_v3_od') if self.args.use_i2_v3_od_quota else (
                'risk_aware_v2_gated' if self.args.i2_v2_gate_invalid_risk_residual
                else 'risk_aware_v2') if self.args.use_risk_aware_quota_allocator else (
                    'learned' if self.args.use_learned_quota_allocator else (
                    'stochastic_proportional'
                    if self.args.use_stochastic_quota_allocator else 'fixed'))),
            '- Evaluation episodes: `{}`'.format(len(record_gmv)),
            '- Recorded city timesteps: `{}`'.format(self.step_count),
            '- Risk timestamp: decision-time snapshot using I1 history through `t-1`.',
            '- I1 configuration: `window={}`, `target={}`, `min_requests={}`, `CVaR alpha={}`.'.format(
                self.args.tail_service_window,
                str(self.args.tail_service_target) if self.args.allow_i2_v2_sensitivity else '0.60',
                self.args.tail_service_min_requests,
                str(self.args.tail_service_cvar_alpha) if self.args.allow_i2_v2_sensitivity else '0.90'),
            '- Quota violations: `0`.',
            '- Relocation execution/arrival: fleet commands execute at origin and arrive one simulator step later; both are recorded separately.',
            '', '## Evaluation metrics', '',
            '- GMV mean/std: `{:.6f}` / `{:.6f}`'.format(
                float(np.mean(record_gmv)), float(np.std(record_gmv))),
            '- ORR mean/std: `{:.6f}` / `{:.6f}`'.format(
                float(np.mean(record_orr)), float(np.std(record_orr))),
        ]
        if record_tail:
            lines.extend([
                '- Worst10-SR mean: `{:.6f}`'.format(float(np.mean([
                    item['regional_service_worst10_mean'] for item in record_tail]))),
                '- SS-CVaR mean: `{:.6f}`'.format(float(np.mean([
                    item['tail_service_cvar'] for item in record_tail]))),
                '- Mean ST Risk: `{:.6f}`'.format(float(np.mean([
                    item['tail_risk_mean'] for item in record_tail]))),
            ])

        lines.extend(['', '## Allocation by pre-decision risk group', '',
                      '| Group | Rows | Eligible share | Quota share | Selected-out share | Quota / eligible | Selected / quota | Selected in | Executed out | Executed in | Arrived in | Net relocation arrivals | Mean risk | Mean delta |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for group in ('high', 'middle', 'low', 'inactive'):
            stats = self.group_stats.get(group, self._empty_stats())
            lines.append(
                '| {} | {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {} | {} | {} | {} | {} | {} | {} |'.format(
                    group, stats['rows'],
                    self._safe_ratio(stats['eligible'], self.total_stats['eligible']),
                    self._safe_ratio(stats['quota'], self.total_stats['quota']),
                    self._safe_ratio(stats['selected_out'], self.total_stats['selected_out']),
                    self._safe_ratio(stats['quota'], stats['eligible']),
                    self._safe_ratio(stats['selected_out'], stats['quota']),
                    stats['selected_in'], stats['executed_out'], stats['executed_in'],
                    stats['arrived_in'],
                    stats['arrived_in'] - stats['arrived_out'],
                    '{:.6f}'.format(self._safe_ratio(stats['risk_sum'], stats['risk_count']))
                    if stats['risk_count'] else 'NA',
                    '{:.6f}'.format(self._safe_ratio(stats['delta_sum'], stats['delta_count']))
                    if stats['delta_count'] else 'NA'))

        lines.extend(['', '## Forward-aligned risk changes', '',
                      'Values are observational associations, not causal effects.', '',
                      '| Group | Δrisk t+1 | Δrisk t+3 | Δrisk t+6 |',
                      '|---|---:|---:|---:|'])
        for group in ('high', 'middle', 'low'):
            stats = self.group_stats.get(group, self._empty_stats())
            values = []
            for horizon in self.FUTURE_HORIZONS:
                count = stats['risk_change_{}_count'.format(horizon)]
                values.append('{:.6f}'.format(
                    self._safe_ratio(stats['risk_change_{}_sum'.format(horizon)], count))
                    if count else 'NA')
            lines.append('| {} | {} | {} | {} |'.format(group, *values))
        lines.extend([
            '',
            '- Mean high-group share of active regional risk: `{}`'.format(
                '{:.6f}'.format(float(np.mean(self.risk_concentration)))
                if self.risk_concentration else 'NA'),
            '- Worst current-risk region mean Δrisk at t+1/t+3/t+6: `{}` / `{}` / `{}`'.format(*[
                '{:.6f}'.format(float(np.mean(self.worst_region_changes[h])))
                if self.worst_region_changes[h] else 'NA'
                for h in self.FUTURE_HORIZONS]),
            '', '## Interpretation limits', '',
            '- Allocated quota is an origin-side cap; it is not a selected command, executed relocation, destination inflow, or arrival.',
            '- Risk groups are within-timestep tertiles among I1-active regions; eligibility-normalized columns control for available draws.',
            '- Future risk uses later decision snapshots. Association with current allocation cannot establish causality.',
            '- Real passenger-trip OD and non-relocation arrivals are outside this diagnostic.',
            '', '## Files', '',
            '- `i2_risk_allocation_regions.csv.gz`: region-level records.',
            '- `evaluation.log`: unchanged evaluation log format, redirected here to protect the experiment directory.',
        ])
        lines.extend(['', '## Episode-level dynamic-group summaries', '',
                      'Groups are within-timestep relative ranks. Episode SR is total served / total new orders; zero-demand regions are NA.',
                      'Group SR weights each region by its time spent in that group; it is not rolling SR or a fixed reference group.',
                      'Rows are descriptive observations, not independent training replicates.', '',
                      '| Train seed | Episode | Environment seed | Group | Rows | Valid SR rows | Episode SR | Eligible | Quota | Selected | Executed out | Arrived in | Net flow |',
                      '|---|---|---|---|---|---|---|---|---|---|---|---|---|'])
        for item in self.episode_group_stats:
            lines.append('| {} | {} | {} | {} | {} | {} | {:.8f} | {} | {} | {} | {} | {} | {} |'.format(
                self.args.train_seed, item['episode'], item['environment_seed'], item['group'],
                item['rows'], item['valid_service_rows'], item['service_rate'], item['eligible'],
                item['quota'], item['selected'], item['executed_out'], item['arrived_in'], item['net_flow']))
        lines.extend(['', '## Checkpoint: equal-episode means (five seeds in the formal protocol)', '',
                      '| Group | Episodes with SR | Episode SR | Eligible | Quota | Selected | Executed out | Arrived in | Net flow |',
                      '|---|---|---|---|---|---|---|---|---|'])
        for group in ('high', 'middle', 'low', 'inactive'):
            items = [item for item in self.episode_group_stats if item['group'] == group]
            rates = [item['service_rate'] for item in items if np.isfinite(item['service_rate'])]
            values = [float(np.mean([item[key] for item in items])) for key in
                      ('eligible', 'quota', 'selected', 'executed_out', 'arrived_in', 'net_flow')]
            lines.append('| {} | {} | {:.8f} | {} |'.format(
                group, len(rates), float(np.mean(rates)) if rates else np.nan,
                ' | '.join('{:.6f}'.format(value) for value in values)))
        lines.append('\nAcross checkpoints, aggregate the three training-seed means; do not pool region-time rows as training repeats.')
        self.summary_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        self._stream.close()


def get_parameter(argv=None, *, configure_output=True):
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('train', 'test'), default='train',
                        help='Train a new model or evaluate a saved checkpoint')
    parser.add_argument('--city', choices=('nyc', 'chicago', 'sf', 'chengdu'), default='nyc',
                        help='Dataset city; default preserves the released NYC loading path')
    parser.add_argument('--chengdu_price_model', choices=('legacy_gaussian', 'tits_time_duration'), default=None,
                        help='Chengdu pricing: new training defaults to TITS-style; evaluation follows checkpoint args')
    parser.add_argument('--driver_num', type=int, default=None,
                        help='Optional fleet size; new cities otherwise use the training-only recommendation')
    parser.add_argument('--max_order_num', type=int, default=None,
                        help='Candidate and per-region driver-draw capacity; default keeps legacy 60/100, test follows saved args')
    parser.add_argument('--batch_size', type=int, default=1000,
                        help='Training batch size in regional samples; centralized batches divide by grid_num')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='Custom training experiment directory name')
    parser.add_argument('--model_dir', type=str, default=None,
                        help='Path to Best.pkl, Latest.pkl, or another checkpoint; required with --mode test')
    parser.add_argument('--test_output_dir', type=str, default=None,
                        help='Unused project-local directory for isolated test logs; refuses existing paths')
    parser.add_argument('--test_iter', type=int, default=5,
                        help='Number of evaluation episodes')
    parser.add_argument('--test_seed', type=int, default=1314520,
                        help='First random seed used for evaluation')
    parser.add_argument('--train_seed', type=int, default=0,
                        help='Python/NumPy/Torch seed used before network initialization')
    parser.add_argument('--dynamic_env', action='store_true',
                        help='Derive a different deterministic simulator seed for each episode')
    parser.add_argument('--env_seed', type=int, default=None,
                        help='Base simulator seed (default: NYC/Chicago/SF 326; Chengdu121 6)')
    parser.add_argument('--feature_normal', type=int, choices=(2, 3), default=2,
                        help='Feature normalization mode (official MAPPO baseline default: 2)')
    parser.add_argument('--feature_scope_path', type=str, default=None,
                        help='Mode-3 feature scope pickle; no fallback if explicitly specified')
    parser.add_argument('--od_edge_threshold', type=float, default=30,
                        help='Minimum OD edge weight retained by DGCN')
    parser.add_argument('--max_iter', type=int, default=3000,
                        help='Number of training rounds (official MAPPO baseline default: 3000)')
    parser.add_argument('--use_tail_service_constraint', action='store_true',
                        help='Enable Spatio-Temporal Tail-Service Constrained MAPPO V1')
    parser.add_argument('--report_tail_service_metrics', action='store_true',
                        help='Report tail-service metrics without enabling constrained MAPPO')
    parser.add_argument('--report_relocation_quota_metrics', action='store_true',
                        help='Report selected virtual relocation counts during evaluation')
    parser.add_argument('--report_i2_risk_allocation_diagnostics', action='store_true',
                        help='Write default-off I2 regional risk/allocation diagnostics during testing')
    parser.add_argument('--i2_diagnostic_output_dir', type=str, default=None,
                        help='Project-local output directory for I2 regional diagnostics')
    parser.add_argument('--report_i2_v2_probability_diagnostics', action='store_true',
                        help='Test-only same-state V2 risk-branch probability diagnostic (default: off)')
    parser.add_argument('--i2_v2_probability_output_dir', type=str, default=None,
                        help='Project-local output directory for V2 probability diagnostics')
    parser.add_argument('--report_i2_v2_component_diagnostics', action='store_true',
                        help='Test-only V2 valid/invalid risk-branch probability attribution (default: off)')
    parser.add_argument('--i2_v2_component_output_dir', type=str, default=None,
                        help='Project-local output directory for V2 component diagnostics')
    parser.add_argument('--use_relocation_quota_projection', action='store_true',
                        help='Enable I2 fixed regional quotas and sequential policy projection (default: off)')
    parser.add_argument('--use_stochastic_quota_allocator', action='store_true',
                        help='Use stochastic proportional I2 quotas with fixed zero regional scores (default: off)')
    parser.add_argument('--use_learned_quota_allocator', action='store_true',
                        help='Replace fixed I2 regional quotas with the learned city allocator (default: off)')
    parser.add_argument('--use_risk_aware_quota_allocator', action='store_true',
                        help='Learned-I2 quota scores plus pre-decision I1 risk residual (default: off)')
    parser.add_argument('--allow_i2_v2_sensitivity', action='store_true',
                        help='Allow numerical I2-V2 hyperparameter changes while retaining I1 Full structure (default: off)')
    parser.add_argument('--i2_v2_gate_invalid_risk_residual', action='store_true',
                        help='Zero the V2 risk residual where the existing risk-validity mask is zero (default: off)')
    parser.add_argument('--use_i2_v3_od_quota', action='store_true',
                        help='Use Gated V2 quota scores with pre-decision feasible Fleet OD residual (default: off)')
    parser.add_argument('--i2_v3_no_od_residual', action='store_true',
                        help='V3 ablation with exactly zero OD residual (default: off)')
    parser.add_argument('--relocation_quota_ratio', type=float, default=0.31,
                        help='I2 city quota / eligible draws in [0, 1]; used only with projection (default: 0.31)')
    parser.add_argument('--tail_service_window', type=int, default=6)
    parser.add_argument('--tail_service_target', type=float, default=0.60)
    parser.add_argument('--tail_service_min_requests', type=int, default=5)
    parser.add_argument('--tail_service_cvar_alpha', type=float, default=0.90)
    parser.add_argument('--tail_use_cvar', type=parse_bool, default=True)
    parser.add_argument('--tail_use_cost_critic', type=parse_bool, default=True)
    parser.add_argument('--tail_service_budget', type=float, default=0.10)
    parser.add_argument('--tail_use_dual', type=parse_bool, default=True)
    parser.add_argument('--tail_fixed_penalty_beta', type=float, default=0.1)
    parser.add_argument('--tail_service_dual_lr', type=float, default=0.01)
    parser.add_argument('--tail_service_lambda_init', type=float, default=0.0)
    parser.add_argument('--tail_service_lambda_max', type=float, default=10.0)
    parser.add_argument('--use_counterfactual_credit', action='store_true',
                        help='Rejected legacy exploration; incompatible with Tail-Service V1')
    parser.add_argument('--use_dynamic_graph', action='store_true',
                        help='Rejected legacy exploration; incompatible with Tail-Service V1')
    args= parser.parse_args(argv)
    if args.driver_num is not None and args.driver_num < 1:
        parser.error('--driver_num must be positive')
    if args.allow_i2_v2_sensitivity and (not args.use_risk_aware_quota_allocator
            or args.use_i2_v3_od_quota or args.i2_v2_gate_invalid_risk_residual):
        parser.error('--allow_i2_v2_sensitivity requires ordinary I2-V2, not V3 or Gated V2')
    if args.i2_v3_no_od_residual and not args.use_i2_v3_od_quota:
        parser.error('--i2_v3_no_od_residual requires --use_i2_v3_od_quota')
    if args.use_i2_v3_od_quota:
        if (args.use_stochastic_quota_allocator or args.use_learned_quota_allocator
                or args.use_risk_aware_quota_allocator
                or args.i2_v2_gate_invalid_risk_residual
                or args.report_i2_v2_probability_diagnostics
                or args.report_i2_v2_component_diagnostics):
            parser.error('V3 is an independent mode and excludes explicit older I2 allocator/diagnostic flags')
        args.use_risk_aware_quota_allocator = True
        args.i2_v2_gate_invalid_risk_residual = True
    if not 0 <= args.relocation_quota_ratio <= 1:
        parser.error('--relocation_quota_ratio must be in [0, 1]')
    if args.use_stochastic_quota_allocator and args.use_learned_quota_allocator:
        parser.error('--use_stochastic_quota_allocator and --use_learned_quota_allocator are mutually exclusive')
    if ((args.use_stochastic_quota_allocator or args.use_learned_quota_allocator)
            and not args.use_relocation_quota_projection):
        parser.error('stochastic/learned quota allocation requires --use_relocation_quota_projection')
    if args.use_risk_aware_quota_allocator:
        if (not args.use_relocation_quota_projection
                or args.use_stochastic_quota_allocator or args.use_learned_quota_allocator):
            parser.error('risk-aware quota allocation requires projection and excludes other allocator modes')
        if args.mode == 'train' and not args.use_tail_service_constraint:
            parser.error('I2-V2 training requires --use_tail_service_constraint')
        if args.mode == 'test' and (not args.report_tail_service_metrics
                                   or args.use_tail_service_constraint):
            parser.error('I2-V2 testing requires report-only tail metrics')
        if (not args.allow_i2_v2_sensitivity and
                (args.tail_service_window, args.tail_service_target,
             args.tail_service_min_requests, args.tail_service_cvar_alpha,
             args.tail_service_budget, args.tail_use_cvar,
             args.tail_use_cost_critic, args.tail_use_dual,
             args.tail_fixed_penalty_beta, args.relocation_quota_ratio)
                != (6, 0.60, 5, 0.90, 0.36, True, True, False, 0.18, 0.31)):
            parser.error('I2-V2 requires frozen I1 Full parameters and relocation quota ratio 0.31')
        if (args.allow_i2_v2_sensitivity and
                (not args.tail_use_cvar or not args.tail_use_cost_critic or args.tail_use_dual)):
            parser.error('I2-V2 sensitivity requires I1 Full: CVaR=true, Cost Critic=true, Dual=false')
    if (args.i2_v2_gate_invalid_risk_residual
            and (not args.use_risk_aware_quota_allocator
                 or not args.use_relocation_quota_projection)):
        parser.error('gated V2 requires risk-aware quota allocation and projection')
    args.track_tail_metrics = (
        args.use_tail_service_constraint or args.report_tail_service_metrics)
    if args.report_i2_risk_allocation_diagnostics:
        if args.mode != 'test':
            parser.error('--report_i2_risk_allocation_diagnostics is only valid with --mode test')
        if args.i2_diagnostic_output_dir is None:
            parser.error('--i2_diagnostic_output_dir is required for I2 diagnostics')
        if not args.track_tail_metrics or not args.use_relocation_quota_projection:
            parser.error('I2 diagnostics require tail metric reporting and I2 projection')
        frozen_i1 = (args.tail_service_window, args.tail_service_target,
                     args.tail_service_min_requests, args.tail_service_cvar_alpha)
        a2_report = (args.use_learned_quota_allocator
                     and not args.use_risk_aware_quota_allocator
                     and args.report_tail_service_metrics
                     and not args.use_tail_service_constraint
                     and frozen_i1 == (9, 0.60, 5, 0.90)
                     and (args.tail_fixed_penalty_beta, args.relocation_quota_ratio,
                          args.tail_service_budget, args.tail_use_cvar,
                          args.tail_use_cost_critic, args.tail_use_dual)
                     == (0.45, 0.40, 0.36, True, True, False))
        if (not args.allow_i2_v2_sensitivity and not a2_report
                and frozen_i1 != (6, 0.60, 5, 0.90)):
            parser.error('I2 diagnostics require frozen H6, ordinary V2 sensitivity, or report-only A2 H9/beta0.45/rho0.40 with the formal I1 parameters')
    elif args.i2_diagnostic_output_dir is not None:
        parser.error('--i2_diagnostic_output_dir requires --report_i2_risk_allocation_diagnostics')
    if args.report_i2_v2_probability_diagnostics:
        if (args.mode != 'test' or not args.use_risk_aware_quota_allocator
                or not args.use_relocation_quota_projection
                or args.i2_v2_probability_output_dir is None
                or args.report_i2_risk_allocation_diagnostics):
            parser.error('V2 probability diagnostics require test mode, V2, projection, an output directory, and no I2-3A diagnostic')
    elif args.i2_v2_probability_output_dir is not None:
        parser.error('--i2_v2_probability_output_dir requires --report_i2_v2_probability_diagnostics')
    if args.report_i2_v2_component_diagnostics:
        if (args.mode != 'test' or not args.use_risk_aware_quota_allocator
                or not args.use_relocation_quota_projection
                or not args.report_tail_service_metrics
                or args.i2_v2_component_output_dir is None
                or args.report_i2_risk_allocation_diagnostics
                or args.report_i2_v2_probability_diagnostics):
            parser.error('V2 component diagnostics require report-only V2 test mode, projection, an output directory, and no other I2 diagnostic')
    elif args.i2_v2_component_output_dir is not None:
        parser.error('--i2_v2_component_output_dir requires --report_i2_v2_component_diagnostics')
    if args.mode == 'test' and args.model_dir is None:
        parser.error('--model_dir is required with --mode test')
    if args.mode != 'test' and args.test_output_dir is not None:
        parser.error('--test_output_dir requires --mode test')
    if args.test_output_dir is not None and (args.report_i2_risk_allocation_diagnostics
            or args.report_i2_v2_probability_diagnostics
            or args.report_i2_v2_component_diagnostics):
        parser.error('--test_output_dir cannot be combined with a diagnostic output directory')
    if args.exp_name is not None:
        if (not args.exp_name.strip() or args.exp_name in ('.', '..')
                or Path(args.exp_name).name != args.exp_name):
            parser.error('--exp_name must be a single non-empty directory name')
    if args.max_iter < 1:
        parser.error('--max_iter must be at least 1')
    if args.tail_service_window < 1:
        raise ValueError('tail_service_window must be at least 1')
    if not 0 < args.tail_service_target <= 1:
        raise ValueError('tail_service_target must be in (0, 1]')
    if args.tail_service_min_requests < 1:
        raise ValueError('tail_service_min_requests must be at least 1')
    if not 0 < args.tail_service_cvar_alpha < 1:
        raise ValueError('tail_service_cvar_alpha must be in (0, 1)')
    if args.tail_service_budget < 0:
        raise ValueError('tail_service_budget must be non-negative')
    if args.tail_fixed_penalty_beta < 0:
        raise ValueError('tail_fixed_penalty_beta must be non-negative')
    if args.tail_service_dual_lr < 0:
        raise ValueError('tail_service_dual_lr must be non-negative')
    if args.tail_service_lambda_init < 0:
        raise ValueError('tail_service_lambda_init must be non-negative')
    if args.tail_service_lambda_max < args.tail_service_lambda_init:
        raise ValueError('tail_service_lambda_max must be at least tail_service_lambda_init')
    if args.allow_i2_v2_sensitivity:
        numeric_values = (args.tail_service_target, args.tail_service_cvar_alpha,
                          args.tail_service_budget, args.tail_fixed_penalty_beta,
                          args.relocation_quota_ratio, args.od_edge_threshold)
        if not all(math.isfinite(value) for value in numeric_values):
            parser.error('I2-V2 sensitivity numerical parameters must be finite')
        if args.od_edge_threshold < 0 or args.test_iter < 1:
            parser.error('I2-V2 sensitivity requires non-negative OD threshold and positive test iterations')
        if args.mode == 'test':
            if args.model_dir is None:
                parser.error('--model_dir is required with --mode test')
            training_args_path = Path(args.model_dir).resolve().parent / 'args.json'
            if not training_args_path.is_file():
                parser.error('I2-V2 sensitivity testing requires the training args.json beside the checkpoint')
            with open(training_args_path, encoding='utf-8') as training_file:
                training_args = json.load(training_file)
            policy_keys = ('tail_service_window', 'tail_service_target',
                           'tail_service_min_requests', 'tail_service_cvar_alpha',
                           'tail_service_budget', 'tail_use_cvar',
                           'tail_use_cost_critic', 'tail_use_dual',
                           'tail_fixed_penalty_beta', 'relocation_quota_ratio',
                           'od_edge_threshold', 'feature_normal',
                           'use_relocation_quota_projection',
                           'use_risk_aware_quota_allocator',
                           'i2_v2_gate_invalid_risk_residual', 'use_i2_v3_od_quota')
            mismatched = [key for key in policy_keys
                          if training_args.get(key) != getattr(args, key)]
            if mismatched:
                parser.error('I2-V2 sensitivity test differs from training args.json: {}'.format(
                    ', '.join(mismatched)))
    if args.use_tail_service_constraint and getattr(args, 'use_counterfactual_credit', False):
        raise ValueError('Tail-service constraint cannot be combined with counterfactual credit')
    if args.use_tail_service_constraint and getattr(args, 'use_dynamic_graph', False):
        raise ValueError('Tail-service constraint cannot be combined with dynamic graph')
    if args.use_counterfactual_credit:
        raise ValueError('Counterfactual credit is not available on the official MAPPO baseline path')
    if args.use_dynamic_graph:
        raise ValueError('Dynamic graph is not available on the official MAPPO baseline path')

    # parameter
    args.MAX_ITER=args.max_iter

    # 测试相关
    args.test = args.mode == 'test'
    args.TEST_ITER = args.test_iter
    args.TEST_SEED = args.test_seed

    args.resume_iter=0
    args.neighbor_dispatch=False        # 是否考虑相邻网格接单
    args.onoff_driver=False             # 不考虑车辆的随机下线
    #args.log_name='M2_a0.01_reward2_t2_gamma0_value_noprice_noentropy'
    #args.log_name='advnormal_gradMean_iter10_lr3e-4_step144_clipno_batchall3_parallel1_minibatch1'
    args.log_name='debug'

    # 环境相关
    args.device='gpu'
    args.dispatch_interval= 10   # 决策间隔/min
    args.speed=args.dispatch_interval
    args.wait_time=args.dispatch_interval
    args.TIME_LEN = int(1440//args.dispatch_interval)   # 一天的总决策次数
    args.grid_num = 121 if args.city == 'chengdu' else 143
    if args.city != 'chengdu' and args.chengdu_price_model is not None:
        parser.error('--chengdu_price_model is valid only with --city chengdu')
    driver_dict = {
        143:2000,
        121:1500,
        100:1000
    }
    if args.city == 'nyc':
        args.driver_num = args.driver_num if args.driver_num is not None else driver_dict[args.grid_num]
    else:
        city_dir = PROJECT_ROOT / 'data' / ('chengdu121' if args.city == 'chengdu' else args.city)
        city_metadata = json.loads((city_dir / 'metadata.json').read_text(encoding='utf-8'))
        default_drivers = (city_metadata['fleet_size_reference'] if args.city == 'chengdu'
                           else city_metadata['statistics']['recommended_driver_num'])
        args.driver_num = args.driver_num if args.driver_num is not None else default_drivers
        if args.city == 'chengdu':
            if (city_metadata['schema'] != 'chengdu121_approximate_coopride_v1'
                    or city_metadata['shape'] != [11, 11] or args.driver_num < 1):
                parser.error('Chengdu requires the approved 11x11 dataset and a positive fleet size')
            if args.feature_normal == 3 and args.feature_scope_path is None:
                parser.error('Chengdu mode 3 requires an explicit training-only --feature_scope_path')
            args.city_preprocessing = CHENGDU121_PREPROCESSING
            args.city_metadata_sha256 = hashlib.sha256((city_dir / 'metadata.json').read_bytes()).hexdigest()
            try:
                args.chengdu_price_model = resolve_chengdu_price_model(
                    args.chengdu_price_model, test=args.test, model_dir=args.model_dir)
            except ValueError as error:
                parser.error(str(error))
            args.city_price_protocol = CHENGDU121_PRICE_PROTOCOLS[args.chengdu_price_model]
        args.city_data_path = str(city_dir / city_metadata['files'][args.mode]['name'])
        args.city_data_sha256 = city_metadata['files'][args.mode]['sha256']
        args.city_training_data_sha256 = city_metadata['files']['train']['sha256']
        if args.test:
            training_args_path = Path(args.model_dir).resolve().parent / 'args.json'
            if not training_args_path.is_file():
                parser.error('New-city evaluation requires args.json beside the checkpoint')
            training_args = json.loads(training_args_path.read_text(encoding='utf-8'))
            if (training_args.get('city') != args.city
                    or training_args.get('driver_num') != args.driver_num
                    or training_args.get('city_training_data_sha256') != args.city_training_data_sha256):
                parser.error('City, fleet size and training dataset must match the checkpoint training args.json')
            if args.city == 'chengdu' and any(training_args.get(key) != getattr(args, key) for key in (
                    'grid_num', 'city_preprocessing', 'city_metadata_sha256')):
                parser.error('Chengdu grid, preprocessing and metadata must match checkpoint training args.json')
    legacy_capacity = 60 if args.grid_num == 100 else 100
    if args.test:
        capacity_args_path = Path(args.model_dir).resolve().parent / 'args.json'
        if capacity_args_path.is_file():
            saved_capacity_args = json.loads(capacity_args_path.read_text(encoding='utf-8'))
            saved_capacity = saved_capacity_args.get('max_order_num') or legacy_capacity
            if args.max_order_num is not None and args.max_order_num != saved_capacity:
                parser.error('--max_order_num must match the checkpoint training configuration')
            args.max_order_num = saved_capacity
    if args.max_order_num is None:
        args.max_order_num = legacy_capacity
    if args.max_order_num < 1 or args.batch_size < args.grid_num:
        parser.error('Capacity must be positive and batch_size must be at least grid_num')
    if args.city == 'chicago' and args.max_order_num <= 100:
        parser.error('Chicago exceeds 100 candidates; use an explicit larger --max_order_num for engineering trials')
    if args.max_order_num > 100:
        print('candidate_capacity={} driver_draw_capacity={} packed_replay_masks=true '
              'order_replay=cpu batch_size={} runtime_unvalidated=true'.format(
                  args.max_order_num, args.max_order_num, args.batch_size))
    args.city_time_start=0      # 一天的开始时间，时间的总长度是TIME_LEN
    seed_dict = {
        143:326,
        121:6,
        100:16
    }
    if args.env_seed is None:
        args.env_seed = seed_dict[args.grid_num]

    args.batch_size=int(args.batch_size)
    args.actor_lr=1e-3
    args.critic_lr=1e-3
    args.meta_lr = 1e-3
    args.train_actor_iters=1
    args.train_critic_iters=1
    args.train_phi_iters=1
    args.batch_size= int(args.batch_size)
    args.gamma=0.97
    args.lam=0.95
    args.max_grad_norm = 10
    args.clip_ratio=0.2
    args.ent_factor=0.005
    args.adv_normal=True
    args.clip=True
    args.steps_per_epoch=144
    args.grad_multi='mean'   # sum or mean
    #args.minibatch_num= int(round(args.steps_per_epoch*args.grid_num/args.batch_size))
    args.minibatch_num=5
    args.parallel_episode=5
    args.parallel_way='mix'    # mix, mean
    args.parallel_queue=True
    args.return_scale=False
    args.use_orthogonal=True
    args.use_value_clip=True
    args.use_valuenorm=True
    args.use_huberloss=False
    args.use_lr_anneal=False
    args.use_GAEreturn=True
    args.use_rnn=False
    args.use_GAT=False
    args.use_GCN=False
    args.use_DGCN = True
    args.use_dropout=False
    args.global_emb = False
    args.use_auxi = False
    args.auxi_loss = ['huber','mse','cos'] [1]
    args.auxi_effi=0.01
    args.use_fake_auxi=0
    args.use_regularize = ['None','L1','L2', 'L1state', 'L2state'] [0]
    args.regularize_alpha = 1e-1

    args.activate_fun='relu'
    
    args.use_neighbor_state = False     # 表示使用固定的多少阶邻居的信息作为状态
    args.adj_rank = 3
    args.merge_method = 'cat' # ['cat','res']
    args.actor_centralize = True
    args.critic_centralize = True

    args.reward_scale=5
    args.memory_size = int(args.TIME_LEN*args.parallel_episode)
    args.FM_mode = ['local','RLmerge','RLsplit' ][1]
    args.remove_fake_order=False
    args.ORR_reward=False
    args.ORR_reward_effi=1
    args.only_ORR=False

    # 特征相关
    # The released code omits save/feature_143.pkl required by mode 3.
    # Match CoTa's self-contained, current-step normalization protocol.
    args.use_state_diff = False  # 将前后两状态的差值作为状态补充
    args.use_order_time = False
    args.new_order_entropy=True
    args.order_grid=True
    args.use_mdp = 0        # 0表示无，1表示表格，2表示deep
    args.update_value=True
    args.rm_state = []        # 在特征里去除 ['fea','time','id']
    args.state_remove = ''    # 在网络里去除 AC0123

    # 状态表征
    args.state_emb_choose = 2

    # 控制Logs
    args.log_feature = not args.test
    args.log_distribution = False
    args.log_phi = False

    # 控制合作
    '''
    meta_choose : 0
        无meta 此时看team rank 和 global share
    meta_choose : 1,2,3
        都是圆环加权,1,2,3是不同的归一化方法
    meta_choose : 4, 5
        圆饼加权
        4 是 0~K阶
        5 是 1~K阶
    meta_choose : 6,7
        圆环和圆饼结合, 低阶圆饼, 高阶圆环
        6 是 前1阶圆饼
        7 是 前2阶圆饼
    '''
    # meta choose 0:无meta 此时看team rank 和 global share
    args.meta_choose =0
    args.meta_scope = 4
    args.team_rank=0
    args.global_share=True

    if not configure_output:
        return args

    log_name_dict={
        'OD': args.grid_num,
        'FM': args.FM_mode,
        'Batch': args.batch_size,
        #'Advnorm': '' if args.adv_normal else 'NO',
        #'Grad': args.grad_multi,
        'Gamma':args.gamma,
        'Lambda':args.lam,
        'Iter': args.train_actor_iters,
        'Ir': args.actor_lr,
        'Step': args.steps_per_epoch,
        #'Clipnew': args.clip_ratio if args.clip else 'NO',
        'Ent': args.ent_factor,
        'Minibatch': args.minibatch_num,
        'Parallel': str(args.parallel_episode)+args.parallel_way,
        #'Rscale':args.reward_scale,
        'MDP': str(args.use_mdp),
        #'queue': '' if args.parallel_queue else 'NO',
        #'TeamR': 'share' if args.full_share else args.team_reward_factor,
        #'TeamRank': 'global' if args.global_share else args.team_rank,
        #'ORR': args.ORR_reward_effi if args.ORR_reward else 'NO' ,
        #'Actor': 'Cen' if args.actor_centralize else 'Decen',
        #'Critic': 'Cen' if args.critic_centralize else 'Decen',
        #'Auxi': args.auxi_loss+str(args.auxi_effi) if args.use_auxi else 'No',
        #'FakeNewAuxi': args.use_fake_auxi
        'StateEmb': str(args.state_emb_choose),
        #'Meta': str(args.meta_choose)+'+'
    }
    args.log_name=''
    if args.dynamic_env:
        args.log_name+= 'EnvDyna_'
    else:
        args.log_name+= 'EnvStat{}_'.format(args.env_seed)
    for k,v in log_name_dict.items():
        args.log_name+= k+str(v)+'_'
    args.log_name+='Meta'+str(args.meta_choose)
    if args.meta_choose==0:
        if args.global_share:
            args.log_name+='global'
        else:
            args.log_name+=str(args.team_rank)
    else:
        args.log_name+=str(args.meta_scope)
        args.log_name+= '_LR'+str(args.meta_lr)
    #args.log_name+='seed0'
    #args.log_name+='_car50'
    if args.order_grid==False:
        args.log_name+='_RmGrid'
    if args.only_ORR:
        args.log_name+='_onlyORR'
    if args.update_value:
        pass
        #args.log_name+='_UpVal'
    if args.state_remove != '':
        args.log_name += '_StateRm'+args.state_remove
    #args.log_name+='_KLNEW'
    if args.new_order_entropy:
        #args.log_name+='_NewEntropy'
        pass
    if args.use_state_diff :
        args.log_name+='_StateDiff'
    if args.use_orthogonal==True:
        pass
        #args.log_name+='_OrthoInit'
    if args.use_value_clip:
        pass
        #args.log_name+='_ValueClip'
    if args.use_valuenorm:
        pass
        #args.log_name+='_ValueNorm'
    if args.use_huberloss:
        pass
        #args.log_name+='_Huberloss'
    if args.use_lr_anneal:
        args.log_name+='_LRAnneal'
    if args.use_GAEreturn:
        pass
        #args.log_name+='_GAEreturn'
    if args.use_rnn:
        args.log_name+='_GRU2'
    if args.use_GAT:
        args.log_name+='_GATnew'
    if args.use_GCN:
        args.log_name+='_GCN'+str(args.adj_rank)
    if args.use_DGCN:
        args.log_name+='_DGCN'
        if args.actor_centralize:
            args.log_name+='A'
        if args.critic_centralize:
            args.log_name+='C'
    if args.use_neighbor_state:
        args.log_name+='_Statenew'+str(args.adj_rank)
    if args.use_regularize != 'None':
        args.log_name+='_'+args.use_regularize+str(args.regularize_alpha)
    if args.use_auxi:
        args.log_name+= 'Auxi'+args.auxi_loss+str(args.auxi_effi)
    if args.use_fake_auxi >0:
        args.log_name+= 'FakeNewAuxi'+str(args.use_fake_auxi)
    args.log_name+= '_'+args.activate_fun
    args.log_name+= 'feaNor'+str(args.feature_normal)
    if len(args.rm_state)>0:
        args.log_name+='_RM'
        for s in args.rm_state:
            args.log_name+=s
        

    #args.log_name+= '_'+args.merge_method
    #args.log_name+='_GAE'

    #args.log_name='advnormal_gradMean_iter10_lr3e-4_step144_clipno_batchall3_parallel1_minibatch1'
    #args.log_name='debug'

    current_time = time.strftime("%Y%m%d_%H-%M-%S")
    if args.test:
        log_dir = Path(args.model_dir).resolve().parent
        checkpoint_stem = Path(args.model_dir).stem.lower()
        isolated_test_dir = None
        if args.test_output_dir is not None:
            isolated_test_dir = Path(args.test_output_dir)
            if not isolated_test_dir.is_absolute():
                isolated_test_dir = PROJECT_ROOT / isolated_test_dir
            isolated_test_dir = isolated_test_dir.resolve()
            try:
                isolated_test_dir.relative_to(PROJECT_ROOT)
            except ValueError:
                parser.error('--test_output_dir must be inside the project root')
            if isolated_test_dir.exists():
                parser.error('--test_output_dir already exists; choose a new directory')
            isolated_test_dir.mkdir(parents=True, exist_ok=False)
        if (args.report_i2_risk_allocation_diagnostics
                or args.report_i2_v2_probability_diagnostics
                or args.report_i2_v2_component_diagnostics):
            diagnostic_dir = Path(
                args.i2_diagnostic_output_dir if args.report_i2_risk_allocation_diagnostics else
                args.i2_v2_probability_output_dir if args.report_i2_v2_probability_diagnostics else
                args.i2_v2_component_output_dir)
            if not diagnostic_dir.is_absolute():
                diagnostic_dir = PROJECT_ROOT / diagnostic_dir
            diagnostic_dir = diagnostic_dir.resolve()
            try:
                diagnostic_dir.relative_to(PROJECT_ROOT)
            except ValueError:
                parser.error('I2 diagnostic output directory must be inside the project root')
            if args.report_i2_v2_component_diagnostics and diagnostic_dir == log_dir:
                parser.error('V2 component output directory must differ from the checkpoint directory')
            diagnostic_dir.mkdir(parents=True, exist_ok=True)
            protected_outputs = ((
                diagnostic_dir / 'i2_risk_allocation_regions.csv.gz',
                diagnostic_dir / 'i2_risk_allocation_summary.md',
                diagnostic_dir / 'evaluation.log') if args.report_i2_risk_allocation_diagnostics else (
                diagnostic_dir / 'probability_summary.md',
                diagnostic_dir / 'probability_by_timestep.csv',
                diagnostic_dir / 'probability_by_group.csv',
                diagnostic_dir / 'evaluation.log') if args.report_i2_v2_probability_diagnostics else (
                diagnostic_dir / 'component_summary.md',
                diagnostic_dir / 'component_by_timestep.csv',
                diagnostic_dir / 'component_by_group.csv',
                diagnostic_dir / 'evaluation.log'))
            if (args.report_i2_v2_probability_diagnostics
                    or args.report_i2_v2_component_diagnostics):
                protected_outputs += (diagnostic_dir / 'probability_by_region.csv.gz',
                                      diagnostic_dir / 'attribution_by_episode.csv')
            if any(path.exists() for path in protected_outputs):
                parser.error('I2 diagnostic output files already exist; choose a new directory')
            if args.report_i2_risk_allocation_diagnostics:
                args.i2_diagnostic_output_dir = str(diagnostic_dir)
            elif args.report_i2_v2_probability_diagnostics:
                args.i2_v2_probability_output_dir = str(diagnostic_dir)
            else:
                args.i2_v2_component_output_dir = str(diagnostic_dir)
            args.test_log_path = str(diagnostic_dir / 'evaluation.log')
        else:
            if args.allow_i2_v2_sensitivity and isolated_test_dir is None:
                test_log_name = '{}_sensitivity_{}_{}.log'.format(
                    checkpoint_stem, current_time, uuid.uuid4().hex[:8])
            else:
                test_log_name = '{}.log'.format(checkpoint_stem)
            test_dir = isolated_test_dir or log_dir / 'test'
            test_dir.mkdir(parents=True, exist_ok=True)
            test_log_path = test_dir / test_log_name
            if test_log_path.exists():
                timestamped_stem = '{}_{}'.format(test_log_path.stem, current_time)
                test_log_path = test_dir / (timestamped_stem + '.log')
                suffix = 1
                while test_log_path.exists():
                    test_log_path = test_dir / '{}_{}.log'.format(timestamped_stem, suffix)
                    suffix += 1
            args.test_log_path = str(test_log_path)
    else:
        method_name = 'TailServiceMAPPOV1' if args.use_tail_service_constraint else 'MAPPO'
        if args.use_relocation_quota_projection:
            method_name += '_I2QuotaRho{:g}'.format(args.relocation_quota_ratio)
        if args.use_stochastic_quota_allocator:
            method_name += '_StochasticAllocator'
        if args.use_learned_quota_allocator:
            method_name += '_LearnedAllocator'
        if args.use_risk_aware_quota_allocator:
            method_name += (('_RiskAwareV3NoOD' if args.i2_v3_no_od_residual else '_RiskAwareV3OD')
                            if args.use_i2_v3_od_quota else
                            '_RiskAwareV2Gated' if args.i2_v2_gate_invalid_risk_residual
                            else '_RiskAwareV2')
        run_name = args.exp_name or '{}_feaNor{}'.format(method_name, args.feature_normal)
        if args.city == 'chengdu' and args.chengdu_price_model == 'tits_time_duration':
            run_name = 'TITSPrice_' + run_name
        if args.city != 'nyc':
            run_name = '{}_{}'.format(args.city, run_name)
        log_dir = PROJECT_ROOT / 'logs' / 'synthetic' / 'grid{}'.format(args.grid_num) / run_name
        if log_dir.exists():
            log_dir = log_dir.with_name(log_dir.name + '_' + current_time)
        if args.allow_i2_v2_sensitivity:
            candidate = log_dir
            suffix = 1
            while candidate.exists():
                candidate = log_dir.with_name('{}_{}'.format(log_dir.name, suffix))
                suffix += 1
            log_dir = candidate
        log_dir.mkdir(parents=True, exist_ok=False)
        args.test_log_path = None
    args.log_dir = str(log_dir)

    args.writer_logs = not args.test
    if not args.test:
        display_log_dir = log_dir.relative_to(PROJECT_ROOT).as_posix() + '/'
        print(
            '====================================\n'
            'Experiment:\n{}\n\n'
            'Save Dir:\n{}\n\n'
            'Config:\n'
            'beta={}\nwindow={}\nCVaR={}\nseed={}\n'
            '===================================='.format(
                args.exp_name or log_dir.name,
                display_log_dir,
                args.tail_fixed_penalty_beta,
                args.tail_service_window,
                args.tail_use_cvar,
                args.train_seed))
        args_dict = vars(args)
        with open(log_dir / 'setting.txt','w') as f:
            for key, value in args_dict.items():
                f.writelines(key+' : '+str(value)+'\n')
        with open(log_dir / 'command.txt', 'w', encoding='utf-8', newline='\n') as f:
            f.write(format_launch_command(sys.argv[1:]))
        with open(log_dir / 'args.json', 'w', encoding='utf-8', newline='\n') as f:
            json.dump(args_dict, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write('\n')
        with open(log_dir / 'train.log', 'w'):
            pass

    return args


def train(env, agent , writer=None,args=None,device='cpu'):

    best_gmv=0
    best_orr=0
    if args.return_scale:
        record_return=test(env,agent, test_iter=1,args=args,device=device)/20
        record_return[record_return==0]=1
    for iteration in np.arange(args.resume_iter,args.MAX_ITER):
        t_begin=time.time()
        print('\n---- ROUND: #{} ----'.format(iteration))
        if args.dynamic_env:
            simulator_seed = derive_env_seed(args.env_seed, args.train_seed, iteration)
        else:
            simulator_seed = args.env_seed * 1000
        env.reset_randomseed(simulator_seed)

        gmv = []
        fake_orr = []
        fleet_orr = []
        kl = []
        entropy = []
        order_response_rates = []
        tail_tracker = TailServiceTracker(args) if args.track_tail_metrics else None
        if args.use_relocation_quota_projection:
            i2_quota_steps = []
        if (args.use_stochastic_quota_allocator or args.use_learned_quota_allocator
                or args.use_risk_aware_quota_allocator):
            i2_allocator_steps = []
        update_info = dict(
            cost_critic_loss=0.0 if args.tail_use_cost_critic else None,
            tail_lambda=agent.lambda_dual,
            allocator_loss=0.0,
            allocator_clip_fraction=0.0,
            allocator_logratio_mean=0.0,
            allocator_logratio_std=0.0,
            allocator_logratio_abs_max=0.0)
        T = 0

        states_node, _, order_states, order_idx, order_feature, global_order_states = env.reset(mode='PPO2')
        state=agent.process_state(states_node,T)  # state dim= (grid_num, 119)
        state_rnn_actor = torch.zeros((1,agent.agent_num,agent.hidden_dim),dtype=torch.float)
        state_rnn_critic = torch.zeros((1,agent.agent_num,agent.hidden_dim),dtype=torch.float)
        order,mask_order=agent.process_order(order_states,T)
        order=agent.remove_order_grid(order)
        mask_order= agent.mask_fake(order, mask_order)


        for T in np.arange(args.TIME_LEN):
            assert len(order_idx)==args.grid_num ,'dim error'
            assert len(order_states)==args.grid_num ,'dim error'
            for i in range(len(order_idx)):
                assert len(order_idx[i])==len(order_states[i]), 'dim error'

            #t0=time.time()
            risk_features = (pre_decision_quota_risk_features(
                tail_tracker.regional_snapshot(), env, args.grid_num, args.tail_service_target)
                if args.use_risk_aware_quota_allocator else None)
            action, local_value, global_value ,logp, mask_agent, mask_order_multi, mask_action ,  mask_entropy ,next_state_rnn_actor, next_state_rnn_critic ,action_ids, selected_ids = agent.action(state,order,state_rnn_actor, state_rnn_critic,mask_order,order_idx ,device,sample=True,random_action=False, FM_mode = args.FM_mode, risk_features=risk_features)
            if args.use_relocation_quota_projection:
                i2_quota_steps.append(agent.last_i2_quota_metrics)
            if (args.use_stochastic_quota_allocator or args.use_learned_quota_allocator
                    or args.use_risk_aware_quota_allocator):
                i2_allocator_steps.append(agent.last_i2_allocator_metrics)
            cost_value = agent.get_cost_value(state, state_rnn_critic, device) if args.use_tail_service_constraint else None
            
            if args.use_mdp>0 and args.update_value:
                agent.MDP.push(order_states,selected_ids)
                #MDP.update_value(order_states,selected_ids,env)

            #t1=time.time()
            orders = env.get_orders_by_id(action_ids)

            next_states_node,  next_order_states, next_order_idx, next_order_feature= env.step(orders, generate_order=1, mode='PPO2')
            if args.track_tail_metrics:
                tail_step = tail_tracker.observe(
                    env.last_active_real_demand,
                    env.last_new_real_orders,
                    env.last_served_orders)

            #t2=time.time()

            # distribution should gotten after step
            dist = env.step_get_distribution()
            entr_value = env.step_get_entropy()
            order_dist, driver_dist = dist[:, 0], dist[:, 1]
            kl_value = np.sum(order_dist * np.log(order_dist / driver_dist))
            entropy.append(entr_value)
            kl.append(kl_value)
            gmv.append(env.gmv)
            fake_orr.append(env.fake_response_rate)
            fleet_orr.append(env.fleet_response_rate)
            if env.order_response_rate >= 0:
                order_response_rates.append(env.order_response_rate)

            # store transition
            if T==args.TIME_LEN-1:
                done=True
            else:
                done=False

            reward = torch.Tensor([ node.gmv for node in env.nodes] ) 
            if args.log_distribution:
                driver_num= torch.Tensor([node.idle_driver_num for node in env.nodes])
                order_num= torch.Tensor([node.real_order_num for node in env.nodes])
                agent.logs.push_log_distribution(T,reward, driver_num,order_num)

            if args.ORR_reward==True:
                ORR_reward=torch.zeros_like(reward)
                driver_num= torch.Tensor([node.idle_driver_num for node in env.nodes])+1e-5
                order_num= torch.Tensor([node.real_order_num for node in env.nodes])+1e-5
                driver_order=torch.stack([driver_num,order_num],dim=1)
                ORR_entropy= torch.min(driver_order,dim=1)[0]/torch.max(driver_order,dim=1)[0]
                '''
                ORR_entropy= ORR_entropy*torch.log(ORR_entropy)

                global_entropy= torch.min(torch.sum(driver_order,dim=0))/torch.max(torch.sum(driver_order,dim=0))
                global_entropy = global_entropy*torch.log(global_entropy)
                ORR_entropy= torch.abs(ORR_entropy-global_entropy)
                order_num/=torch.sum(order_num)
                driver_num/=torch.sum(driver_num)
                ORR_KL = torch.sum(order_num * torch.log(order_num / driver_num))
                '''
                for i in range(args.grid_num):
                    num=1
                    ORR_reward[i]=ORR_entropy[i]
                    for rank in range(args.team_rank):
                        neighb= env.nodes[i].layers_neighbors_id[rank]
                        num+=len(neighb)
                        ORR_reward[i]+= torch.sum(ORR_entropy[neighb])
                    ORR_reward[i]/=num
                #ORR_reward= -ORR_reward*10-ORR_KL+2.5
                reward+= ORR_reward*args.ORR_reward_effi
                if args.only_ORR:
                    reward= ORR_reward*args.ORR_reward_effi

            #print(0)
            if args.return_scale:
                reward/=record_return
            else:
                reward/=args.reward_scale

            next_state=agent.process_state(next_states_node,T+1)  # state dim= (grid_num, 119)
            next_order,next_order_mask=agent.process_order(next_order_states, T+1)
            next_order=agent.remove_order_grid(next_order)
            next_order_mask= agent.mask_fake(next_order, next_order_mask)

            if args.use_tail_service_constraint:
                agent.buffer.push(
                    state, next_state, order, action, reward[:, None], local_value,
                    global_value, logp, mask_order_multi, mask_action, mask_agent,
                    mask_entropy, state_rnn_actor.squeeze(0), state_rnn_critic.squeeze(0),
                    risk_cost=tail_step['risk'], cost_value=cost_value,
                    allocator_transition=(agent.last_allocator_transition
                                          if (args.use_learned_quota_allocator or args.use_risk_aware_quota_allocator) else None))
            else:
                agent.buffer.push(
                    state, next_state, order, action, reward[:, None], local_value,
                    global_value, logp, mask_order_multi, mask_action, mask_agent,
                    mask_entropy, state_rnn_actor.squeeze(0), state_rnn_critic.squeeze(0),
                    allocator_transition=(agent.last_allocator_transition
                                          if (args.use_learned_quota_allocator or args.use_risk_aware_quota_allocator) else None))

            epoch_ended = (T%args.steps_per_epoch)== (args.steps_per_epoch-1)
            done = T==args.TIME_LEN-1
            if done or epoch_ended:
                if done:
                    next_local_value = torch.zeros((agent.agent_num,agent.meta_scope+1))
                    next_global_value = torch.zeros((1,1))
                    next_cost_value = torch.zeros((agent.agent_num, 1))
                elif epoch_ended:
                    with torch.no_grad():
                        next_local_value,_ = agent.critic(next_state.to(device), agent.adj , next_state_rnn_critic.to(device))
                        next_global_value, _ = agent.critic.get_global_value(next_state.to(device), agent.adj , next_state_rnn_critic.to(device))
                    next_local_value = next_local_value.detach().cpu()
                    next_global_value = next_global_value.detach().cpu()
                    if args.use_tail_service_constraint:
                        next_cost_value = agent.get_cost_value(
                            next_state, next_state_rnn_critic, device)
                agent.buffer.finish_path_local(next_local_value)
                if args.use_tail_service_constraint:
                    agent.buffer.finish_path_cost(next_cost_value)
                if args.meta_choose >0:
                    agent.buffer.path_start_idx = agent.buffer.record_start_idx
                    agent.buffer.finish_path_global(next_global_value)
                #agent.update(device,writer)

            #t3=time.time()
            #print(t1-t0,t2-t0,t3-t0)

            states_node=next_states_node
            order_idx=next_order_idx
            order_states=next_order_states
            order_feature=next_order_feature
            state=next_state
            order=next_order
            mask_order=next_order_mask
            state_rnn_actor = next_state_rnn_actor
            state_rnn_critic = next_state_rnn_critic
            T += 1


        if args.parallel_queue==False:
            if (iteration+1)%args.parallel_episode==0:
                update_info = agent.update(device,writer)
        else:
            if (iteration+1)>=args.parallel_episode:
                update_info = agent.update(device,writer)
                #agent.buffer

        if args.log_feature:
            agent.logs.save_feature()
        if args.log_distribution and iteration%50==0:
            agent.logs.save_log_distribution(name=iteration,dir='distribution')
        if args.log_phi and iteration%50==0:
            agent.logs.save_full_phi(name=iteration,dir='phi')

        if args.use_mdp==2:
            writer.add_scalar('train mdp value',agent.MDP.update(device),iteration) 

        t_end=time.time()

        if np.sum(gmv)> best_gmv:
            best_gmv=np.sum(gmv)
            best_orr=order_response_rates[-1]
            agent.save_param(args.log_dir,'Best')
        print('>>> Time: [{0:<.4f}] Mean_ORR: [{1:<.4f}] GMV: [{2:<.4f}] Best_ORR: [{3:<.4f}] Best_GMV: [{4:<.4f}]'.format(
            t_end-t_begin,order_response_rates[-1], np.sum(gmv),best_orr,best_gmv ))
        agent.save_param(args.log_dir,'Latest')
        if args.use_mdp>0:
            agent.MDP.save_param(args.log_dir)
        writer.add_scalar('train ORR',order_response_rates[-1],iteration)
        writer.add_scalar('train GMV',np.sum(gmv),iteration)
        fields = [
            'episode={}'.format(iteration),
            'gmv={:.4f}'.format(np.sum(gmv)),
            'orr={:.6f}'.format(order_response_rates[-1]),
            'best_gmv={:.4f}'.format(best_gmv),
            'orr_at_best_gmv={:.6f}'.format(best_orr),
        ]
        if args.track_tail_metrics:
            tail_summary = tail_tracker.rolling_summary()
            fields.extend([
                'tail_risk={:.6f}'.format(tail_summary['tail_risk']),
                'tail_risk_mean={:.6f}'.format(tail_summary['tail_risk_mean']),
                'tail_risk_max={:.6f}'.format(tail_summary['tail_risk_max']),
                'tail_violation_rate={:.6f}'.format(tail_summary['tail_violation_rate']),
                'tail_active_regions_mean={:.4f}'.format(tail_summary['tail_active_regions_mean']),
                'tail_service_p10={:.6f}'.format(tail_summary['tail_service_p10']),
                'tail_service_worst10_mean={:.6f}'.format(tail_summary['tail_service_worst10_mean']),
            ])
        if args.use_tail_service_constraint:
            fields.extend([
                'tail_lambda={:.6f}'.format(agent.lambda_dual),
                'cost_critic_loss={}'.format(
                    '{:.6f}'.format(update_info['cost_critic_loss'])
                    if update_info['cost_critic_loss'] is not None else 'disabled'),
            ])
        if args.use_relocation_quota_projection:
            i2_line = 'I2_QUOTA ' + format_i2_quota_metrics(i2_quota_steps)
            fields.append(i2_line)
            print(i2_line)
        if args.use_learned_quota_allocator or args.use_risk_aware_quota_allocator:
            allocator_line = 'I2_ALLOCATOR ' + format_i2_allocator_metrics(
                i2_allocator_steps, update_info)
            if args.use_risk_aware_quota_allocator:
                allocator_line += (' quota_allocator_mode={}'
                                   ' quota_risk_branch_score_std={:.6f}'
                                   ' quota_risk_valid_ratio={:.6f}').format(
                    ('risk_aware_v3_no_od' if args.i2_v3_no_od_residual else 'risk_aware_v3_od')
                    if args.use_i2_v3_od_quota else
                    'risk_aware_v2_gated' if args.i2_v2_gate_invalid_risk_residual else 'risk_aware_v2',
                    np.mean([step['quota_risk_branch_score_std'] for step in i2_allocator_steps]),
                    np.mean([step['quota_risk_valid_ratio'] for step in i2_allocator_steps]))
                if args.use_i2_v3_od_quota:
                    allocator_line += ' quota_od_score_std={:.6f} quota_od_mass_mean={:.6f}'.format(
                        np.mean([step['quota_od_score_std'] for step in i2_allocator_steps]),
                        np.mean([step['quota_od_mass_mean'] for step in i2_allocator_steps]))
                    allocator_line += ' allocator_initial_logratio_abs_max={:.6g} quota_od_grad_norm={:.6g}'.format(
                        update_info.get('allocator_initial_logratio_abs_max', 0.0),
                        update_info.get('quota_od_grad_norm', 0.0))
            fields.append(allocator_line)
            print(allocator_line)
        elif args.use_stochastic_quota_allocator:
            stochastic_line = 'I2_STOCHASTIC ' + format_i2_allocator_metrics(
                i2_allocator_steps)
            fields.append(stochastic_line)
            print(stochastic_line)
        with open(Path(args.log_dir) / 'train.log', 'a') as train_log:
            train_log.write(' '.join(fields) + '\n')
        #writer.add_scalar('train KL',np.mean(kl),iteration)
        #writer.add_scalar('train Suply/demand',np.mean(entropy),iteration)


def test(env, agent , writer=None,args=None,device='cpu'):
    best_gmv=0
    best_orr=0
    record_gmv=[]
    record_orr=[]
    record_tail=[]
    diagnostics = (I2RiskAllocationDiagnostics(args)
                   if args.report_i2_risk_allocation_diagnostics else None)
    probability_diagnostics = (I2V2ProbabilityDiagnostics(
        args.i2_v2_probability_output_dir, args.relocation_quota_ratio, args.train_seed)
                               if args.report_i2_v2_probability_diagnostics else None)
    component_diagnostics = (I2V2ComponentDiagnostics(
        args.i2_v2_component_output_dir, args.relocation_quota_ratio, args.train_seed)
        if args.report_i2_v2_component_diagnostics else None)
    env.i2_diagnostics_enabled = diagnostics is not None
    if args.use_relocation_quota_projection:
        i2_quota_steps = []
    if (args.use_stochastic_quota_allocator or args.use_learned_quota_allocator
            or args.use_risk_aware_quota_allocator):
        i2_allocator_steps = []
    if args.report_relocation_quota_metrics:
        relocation_eligible = []
        relocation_selected = []
        relocation_ratios = []
        zero_eligible_steps = 0
    with open(args.test_log_path, 'x') as test_log:
        test_log.write('checkpoint={}\n'.format(Path(args.model_dir).name))
    for iteration in range(args.TEST_ITER):
        episode_seed = set_global_seed(args.TEST_SEED + iteration)
        t_begin=time.time()
        print('\n---- ROUND: #{} (seed {}) ----'.format(iteration, episode_seed))
        if args.dynamic_env:
            simulator_seed = episode_seed & UINT32_MASK
        else:
            simulator_seed = args.env_seed * 1000
        env.reset_randomseed(simulator_seed)

        gmv = []
        fake_orr = []
        fleet_orr = []
        kl = []
        entropy = []
        order_response_rates = []
        tail_tracker = TailServiceTracker(args) if args.track_tail_metrics else None
        diagnostic_rows = []
        T = 0

        states_node, _, order_states, order_idx, order_feature, global_order_states = env.reset(mode='PPO2')
        state=agent.process_state(states_node,T)  # state dim= (grid_num, 119)
        state_rnn_actor = torch.zeros((1,agent.agent_num,agent.hidden_dim),dtype=torch.float)
        state_rnn_critic = torch.zeros((1,agent.agent_num,agent.hidden_dim),dtype=torch.float)
        order,mask_order=agent.process_order(order_states,T)
        order=agent.remove_order_grid(order)
        mask_order= agent.mask_fake(order, mask_order)


        for T in np.arange(args.TIME_LEN):
            assert len(order_idx)==args.grid_num ,'dim error'
            assert len(order_states)==args.grid_num ,'dim error'
            for i in range(len(order_idx)):
                assert len(order_idx[i])==len(order_states[i]), 'dim error'

            if (diagnostics is not None or probability_diagnostics is not None
                    or component_diagnostics is not None):
                pre_decision_tail = tail_tracker.regional_snapshot()
                if diagnostics is not None:
                    pre_decision_demand = np.asarray(
                        [node.real_order_num for node in env.nodes], dtype=np.int64)
                    pre_decision_available = np.asarray(
                        [node.idle_driver_num for node in env.nodes], dtype=np.int64)

            #t0=time.time()
            risk_features = (pre_decision_quota_risk_features(
                pre_decision_tail if (diagnostics is not None or probability_diagnostics is not None
                                      or component_diagnostics is not None)
                else tail_tracker.regional_snapshot(),
                env, args.grid_num, args.tail_service_target)
                if args.use_risk_aware_quota_allocator else None)
            action, local_value, global_value ,logp, mask_agent, mask_order_multi, mask_action ,  mask_entropy ,next_state_rnn_actor, next_state_rnn_critic ,action_ids, selected_ids = agent.action(state,order,state_rnn_actor, state_rnn_critic,mask_order,order_idx ,device,sample=True,random_action=False, FM_mode = args.FM_mode, risk_features=risk_features)
            if probability_diagnostics is not None:
                probability_diagnostics.record_step(
                    iteration, int(T), agent.last_i2_v2_probability_state,
                    risk_features, pre_decision_tail, simulator_seed)
            if component_diagnostics is not None:
                component_diagnostics.record_step(
                    iteration, int(T), agent.last_i2_v2_probability_state,
                    risk_features, pre_decision_tail, simulator_seed)
            if args.use_relocation_quota_projection:
                i2_quota_steps.append(agent.last_i2_quota_metrics)
            if (args.use_stochastic_quota_allocator or args.use_learned_quota_allocator
                    or args.use_risk_aware_quota_allocator):
                i2_allocator_steps.append(agent.last_i2_allocator_metrics)
            if args.report_relocation_quota_metrics:
                eligible_count = int(mask_action.sum().item())
                selected_count = sum(
                    int((action[i, mask_action[i]] < node.fleet_order_num).sum().item())
                    for i, node in enumerate(env.nodes))
                relocation_eligible.append(eligible_count)
                relocation_selected.append(selected_count)
                if eligible_count:
                    relocation_ratios.append(selected_count / eligible_count)
                else:
                    zero_eligible_steps += 1
            
            #t1=time.time()
            orders = env.get_orders_by_id(action_ids)
            if diagnostics is not None:
                selected_relocation_od = []
                for region, region_orders in enumerate(orders):
                    valid_draws = int(mask_action[region].sum().item())
                    selected_relocation_od.extend([
                        (region, selected_order.get_end_position_id())
                        for selected_order in region_orders[:valid_draws]
                        if selected_order.get_service_type() > 0])

            next_states_node,  next_order_states, next_order_idx, next_order_feature= env.step(orders, generate_order=1, mode='PPO2')
            if args.track_tail_metrics:
                tail_tracker.observe(
                    env.last_active_real_demand,
                    env.last_new_real_orders,
                    env.last_served_orders)
            if diagnostics is not None:
                diagnostics.record_step(
                    iteration, T, pre_decision_demand, pre_decision_available,
                    pre_decision_tail, agent.last_i2_region_diagnostics,
                    selected_relocation_od, env.last_executed_relocation_od,
                    env.last_arrived_relocation_od, diagnostic_rows, simulator_seed)

            #t2=time.time()

            # distribution should gotten after step
            dist = env.step_get_distribution()
            entr_value = env.step_get_entropy()
            order_dist, driver_dist = dist[:, 0], dist[:, 1]
            kl_value = np.sum(order_dist * np.log(order_dist / driver_dist))
            entropy.append(entr_value)
            kl.append(kl_value)
            gmv.append(env.gmv)
            fake_orr.append(env.fake_response_rate)
            fleet_orr.append(env.fleet_response_rate)
            if env.order_response_rate >= 0:
                order_response_rates.append(env.order_response_rate)

            # store transition
            if T==args.TIME_LEN-1:
                done=True
            else:
                done=False

            reward = torch.Tensor([ node.gmv for node in env.nodes] ) 

            if args.ORR_reward==True:
                ORR_reward=torch.zeros_like(reward)
                driver_num= torch.Tensor([node.idle_driver_num for node in env.nodes])+1e-5
                order_num= torch.Tensor([node.real_order_num for node in env.nodes])+1e-5
                driver_order=torch.stack([driver_num,order_num],dim=1)
                ORR_entropy= torch.min(driver_order,dim=1)[0]/torch.max(driver_order,dim=1)[0]
                '''
                ORR_entropy= ORR_entropy*torch.log(ORR_entropy)

                global_entropy= torch.min(torch.sum(driver_order,dim=0))/torch.max(torch.sum(driver_order,dim=0))
                global_entropy = global_entropy*torch.log(global_entropy)
                ORR_entropy= torch.abs(ORR_entropy-global_entropy)
                order_num/=torch.sum(order_num)
                driver_num/=torch.sum(driver_num)
                ORR_KL = torch.sum(order_num * torch.log(order_num / driver_num))
                '''
                for i in range(args.grid_num):
                    num=1
                    ORR_reward[i]=ORR_entropy[i]
                    for rank in range(args.team_rank):
                        neighb= env.nodes[i].layers_neighbors_id[rank]
                        num+=len(neighb)
                        ORR_reward[i]+= torch.sum(ORR_entropy[neighb])
                    ORR_reward[i]/=num
                #ORR_reward= -ORR_reward*10-ORR_KL+2.5
                reward+= ORR_reward*args.ORR_reward_effi
                if args.only_ORR:
                    reward= ORR_reward*args.ORR_reward_effi

            next_state=agent.process_state(next_states_node,T+1)  # state dim= (grid_num, 119)
            next_order,next_order_mask=agent.process_order(next_order_states, T+1)
            next_order=agent.remove_order_grid(next_order)
            next_order_mask= agent.mask_fake(next_order, next_order_mask)

            # Evaluation does not update the replay buffer, so reward scaling is unused here.
            '''
            agent.buffer.push(state, next_state ,order, action, reward[:,None], local_value, global_value ,logp , mask_order_multi, mask_action, mask_agent, mask_entropy ,state_rnn_actor.squeeze(0), state_rnn_critic.squeeze(0))

            epoch_ended = (T%args.steps_per_epoch)== (args.steps_per_epoch-1)
            done = T==args.TIME_LEN-1
            if done or epoch_ended:
                if done:
                    next_local_value = torch.zeros((agent.agent_num,agent.meta_scope+1))
                    next_global_value = torch.zeros((1,1))
                elif epoch_ended:
                    with torch.no_grad():
                        next_local_value,_ = agent.critic(next_state.to(device), agent.adj , next_state_rnn_critic.to(device))
                        next_global_value, _ = agent.critic.get_global_value(next_state.to(device), agent.adj , next_state_rnn_critic.to(device))
                    next_local_value = next_local_value.detach().cpu()
                    next_global_value = next_global_value.detach().cpu()
                agent.buffer.finish_path_local(next_local_value)
                if args.meta_choose >0:
                    agent.buffer.path_start_idx = agent.buffer.record_start_idx
                    agent.buffer.finish_path_global(next_global_value)
                #agent.update(device,writer)
            '''

            #t3=time.time()
            #print(t1-t0,t2-t0,t3-t0)

            states_node=next_states_node
            order_idx=next_order_idx
            order_states=next_order_states
            order_feature=next_order_feature
            state=next_state
            order=next_order
            mask_order=next_order_mask
            state_rnn_actor = next_state_rnn_actor
            state_rnn_critic = next_state_rnn_critic
            T += 1

        '''
        if args.log_feature:
            agent.logs.save_feature()

        if args.parallel_queue==False:
            if (iteration+1)%args.parallel_episode==0:
                agent.update(device,writer)
        else:
            if (iteration+1)>=args.parallel_episode:
                agent.update(device,writer)
                #agent.buffer

        if args.use_mdp==2:
            writer.add_scalar('train mdp value',agent.MDP.update(device),iteration) 
        '''

        t_end=time.time()

        if np.sum(gmv)> best_gmv:
            best_gmv=np.sum(gmv)
            best_orr=order_response_rates[-1]
        record_gmv.append(np.sum(gmv))
        record_orr.append(order_response_rates[-1])
        if diagnostics is not None:
            diagnostics.finish_episode(diagnostic_rows, tail_tracker)
        episode_fields = [
            'test_episode={}'.format(iteration),
            'gmv={:.4f}'.format(np.sum(gmv)),
            'orr={:.6f}'.format(order_response_rates[-1]),
        ]
        if args.track_tail_metrics:
            tail_summary = tail_tracker.episode_summary()
            record_tail.append(tail_summary)
            episode_fields.extend([
                'regional_service_p10={:.6f}'.format(tail_summary['regional_service_p10']),
                'regional_service_worst10_mean={:.6f}'.format(tail_summary['regional_service_worst10_mean']),
                'tail_service_cvar={:.6f}'.format(tail_summary['tail_service_cvar']),
                'tail_risk_mean={:.6f}'.format(tail_summary['tail_risk_mean']),
                'tail_risk_max={:.6f}'.format(tail_summary['tail_risk_max']),
                'tail_violation_rate={:.6f}'.format(tail_summary['tail_violation_rate']),
            ])
            regional_rates = ','.join(
                '{}:{:.6f}'.format(grid_id, rate)
                for grid_id, rate in tail_summary['regional_service_rates'])
            episode_fields.append('regional_service_rates=[{}]'.format(regional_rates))
        with open(args.test_log_path, 'a') as test_log:
            test_log.write(' '.join(episode_fields) + '\n')
        print('>>> Time: [{0:<.4f}] Mean_ORR: [{1:<.4f}] GMV: [{2:<.4f}] Best_ORR: [{3:<.4f}] Best_GMV: [{4:<.4f}]'.format(
            t_end-t_begin,order_response_rates[-1], np.sum(gmv),best_orr,best_gmv ))
        #writer.add_scalar('train ORR',order_response_rates[-1],iteration)
        #writer.add_scalar('train GMV',np.sum(gmv),iteration)
        #writer.add_scalar('train KL',np.mean(kl),iteration)
        #writer.add_scalar('train Suply/demand',np.mean(entropy),iteration)
    record_gmv=np.array(record_gmv)
    record_orr=np.array(record_orr)
    print('EVAL_RESULT GMV mean: {:.6f}, std: {:.6f}'.format(record_gmv.mean(), record_gmv.std()))
    print('EVAL_RESULT ORR mean: {:.6f}, std: {:.6f}'.format(record_orr.mean(), record_orr.std()))
    summary_fields = [
        'summary',
        'gmv_mean={:.6f}'.format(record_gmv.mean()),
        'gmv_std={:.6f}'.format(record_gmv.std()),
        'orr_mean={:.6f}'.format(record_orr.mean()),
        'orr_std={:.6f}'.format(record_orr.std()),
    ]
    if record_tail:
        for key in ('regional_service_p10', 'regional_service_worst10_mean',
                    'tail_service_cvar', 'tail_risk_mean', 'tail_risk_max',
                    'tail_violation_rate'):
            summary_fields.append('{}={:.6f}'.format(
                key, np.mean([item[key] for item in record_tail])))
        print('EVAL_TAIL ' + ' '.join(summary_fields[5:]))
    with open(args.test_log_path, 'a') as test_log:
        test_log.write(' '.join(summary_fields) + '\n')
    if args.report_relocation_quota_metrics:
        ratios = np.asarray(relocation_ratios, dtype=float)
        percentiles = np.percentile(ratios, [25, 50, 75, 90]) if ratios.size else np.zeros(4)
        relocation_line = (
            'EVAL_RELOCATION eligible_mean={:.6f} selected_relocation_mean={:.6f} '
            'relocation_ratio_mean={:.6f} relocation_ratio_std={:.6f} '
            'relocation_ratio_p25={:.6f} relocation_ratio_p50={:.6f} '
            'relocation_ratio_p75={:.6f} relocation_ratio_p90={:.6f} '
            'relocation_ratio_max={:.6f} zero_eligible_steps={}'
        ).format(
            np.mean(relocation_eligible) if relocation_eligible else 0.0,
            np.mean(relocation_selected) if relocation_selected else 0.0,
            ratios.mean() if ratios.size else 0.0,
            ratios.std() if ratios.size else 0.0,
            *percentiles, ratios.max() if ratios.size else 0.0,
            zero_eligible_steps)
        print(relocation_line)
        with open(args.test_log_path, 'a') as test_log:
            test_log.write(relocation_line + '\n')
    if args.use_relocation_quota_projection:
        i2_line = 'EVAL_I2_QUOTA ' + format_i2_quota_metrics(i2_quota_steps)
        print(i2_line)
        with open(args.test_log_path, 'a') as test_log:
            test_log.write(i2_line + '\n')
    if args.use_learned_quota_allocator or args.use_risk_aware_quota_allocator:
        allocator_line = 'EVAL_I2_ALLOCATOR ' + format_i2_allocator_metrics(
            i2_allocator_steps)
        if args.use_risk_aware_quota_allocator:
            allocator_line += (' quota_allocator_mode={}'
                               ' quota_risk_branch_score_std={:.6f}'
                               ' quota_risk_valid_ratio={:.6f}').format(
                ('risk_aware_v3_no_od' if args.i2_v3_no_od_residual else 'risk_aware_v3_od')
                if args.use_i2_v3_od_quota else
                'risk_aware_v2_gated' if args.i2_v2_gate_invalid_risk_residual else 'risk_aware_v2',
                np.mean([step['quota_risk_branch_score_std'] for step in i2_allocator_steps]),
                np.mean([step['quota_risk_valid_ratio'] for step in i2_allocator_steps]))
            if args.use_i2_v3_od_quota:
                allocator_line += ' quota_od_score_std={:.6f} quota_od_mass_mean={:.6f}'.format(
                    np.mean([step['quota_od_score_std'] for step in i2_allocator_steps]),
                    np.mean([step['quota_od_mass_mean'] for step in i2_allocator_steps]))
        print(allocator_line)
        with open(args.test_log_path, 'a') as test_log:
            test_log.write(allocator_line + '\n')
    elif args.use_stochastic_quota_allocator:
        stochastic_line = 'EVAL_I2_STOCHASTIC ' + format_i2_allocator_metrics(
            i2_allocator_steps)
        print(stochastic_line)
        with open(args.test_log_path, 'a') as test_log:
            test_log.write(stochastic_line + '\n')
    if diagnostics is not None:
        diagnostics.finish(record_gmv, record_orr, record_tail)
        print('I2_DIAGNOSTICS {}'.format(diagnostics.output_dir))
    if probability_diagnostics is not None:
        probability_diagnostics.finish()
        print('I2_V2_PROBABILITY_DIAGNOSTICS {}'.format(probability_diagnostics.output_dir))
    if component_diagnostics is not None:
        component_diagnostics.finish()
        print('I2_V2_COMPONENT_DIAGNOSTICS {}'.format(component_diagnostics.output_dir))
    if writer is not None:
        writer.add_scalar('eval/GMV_mean', record_gmv.mean(), 0)
        writer.add_scalar('eval/GMV_std', record_gmv.std(), 0)
        writer.add_scalar('eval/ORR_mean', record_orr.mean(), 0)
        writer.add_scalar('eval/ORR_std', record_orr.std(), 0)
        writer.flush()


if __name__ == "__main__":
    args=get_parameter()

    if args.device=='gpu':
        device=torch.device('cuda')
    else:
        device=torch.device('cpu')

    '''
    dataset=kdd18(args)
    dataset.build_dataset(args)
    env=CityReal(dataset=dataset,args=args)
    '''
    if args.city == 'chengdu':
        env, M, N, _, args.grid_num = load_envs_chengdu121(
            test=args.test, driver_num=args.driver_num, price_model=args.chengdu_price_model)
    elif args.city != 'nyc':
        env, M, N, _, args.grid_num = load_envs_city143(args.city, test=args.test, driver_num=args.driver_num)
    elif args.grid_num==100:
        env, args.M, args.N, _, args.grid_num=create_OD()
    elif args.grid_num==36:
        env, args.M, args.N, _, args.grid_num=create_OD_36()
    elif args.grid_num == 121:
        env, M, N, _, args.grid_num=load_envs_DiDi121(driver_num=args.driver_num)
    elif args.grid_num == 143:
        env, M, N, _, args.grid_num=load_envs_NYU143(driver_num=args.driver_num)
    
    env.fleet_help= args.FM_mode != 'local'

    if args.writer_logs:
        writer=SummaryWriter(args.log_dir)
    else:
        writer=None

    agent=PPO(env,args,device)

    #MDP=MdpAgent(args.TIME_LEN,args.grid_num,args.gamma)
    #if args.order_value:
        #MDP.load_param('../logs/synthetic/MDP/OD+localFM/MDPsave.pkl')
                        #logs/synthetic/MDP/OD+randomFM/MDP.pkl
    #agent.MDP=MDP
    #agent=None
    agent.move_device(device)
    
    if args.test:
        agent.load_param(args.model_dir)
        test(env,agent,writer=writer, args=args,device=device)
    else:
        logs = logfile.logs(args.log_dir, args)
        agent.logs = logs
        train(env,agent,writer=writer,args=args,device=device)

    #agent.step=args.resume_iter
'''111'''
