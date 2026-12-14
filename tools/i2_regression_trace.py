"""Trace paired I2 training runs without changing the algorithm implementation."""
import argparse
import hashlib
import json
import math
import os
import random
import runpy
import sys
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from algo.MAPPO import PPO


ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--variant', choices=('v2', 'v3_no_od', 'v3'), required=True)
parser.add_argument('--exp_name', required=True)
parser.add_argument('--trace', type=Path, required=True)
parser.add_argument('--max_iter', type=int, default=5)
parser.add_argument('--train_seed', type=int, default=29)
parser.add_argument('--env_seed', type=int, default=326)
args = parser.parse_args()
experiment_dir = ROOT / 'logs' / 'synthetic' / 'grid143' / args.exp_name
if experiment_dir.exists() or args.trace.exists():
    parser.error('Experiment or trace already exists; choose unused paths')
args.trace.parent.mkdir(parents=True, exist_ok=True)


def digest(value):
    h = hashlib.sha256()
    def add(obj):
        if isinstance(obj, torch.Tensor):
            tensor = obj.detach().cpu().contiguous()
            h.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
            h.update(tensor.numpy().tobytes())
        elif isinstance(obj, np.ndarray):
            h.update(str((obj.shape, str(obj.dtype))).encode())
            h.update(obj.tobytes())
        elif isinstance(obj, dict):
            for key in sorted(obj):
                add(key)
                add(obj[key])
        elif isinstance(obj, (list, tuple)):
            h.update(str(len(obj)).encode())
            for item in obj:
                add(item)
        else:
            h.update(repr(obj).encode())
    add(value)
    return h.hexdigest()


def rng_digest():
    return digest((random.getstate(), np.random.get_state(), torch.get_rng_state(),
                   torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []))


trace = {'variant': args.variant, 'initial': {}, 'streams': {}, 'updates': [],
         'od_reads': 0, 'od_rng_changes': 0}
streams = {}
rollout = []
update_index = 0


def allocator_scores(agent, state_emb, risk_features, od_prob, od_features, od_mask):
    base = agent.quota_allocator(state_emb)
    risk = agent.quota_risk_residual(risk_features)
    od_input = agent.quota_od_input(od_prob, od_features, od_mask)
    od = agent.quota_od_branch(od_input) * (od_input[..., -1:] > 0)
    if agent.i2_v3_no_od_residual:
        od = od * 0
    return {'base_score': base, 'gated_risk_score': risk,
            'od_score': od, 'delta': base + risk - od, 'od_input': od_input}


def tensor_summary(a, b):
    d = (a.detach().cpu().double() - b.detach().cpu().double()).abs()
    return {'same_bytes': digest(a) == digest(b), 'max_abs': float(d.max())}


def raw_sample(value):
    if not isinstance(value, torch.Tensor):
        return {'value': value}
    flat = value.detach().cpu().reshape(-1)
    return {'shape': list(value.shape), 'dtype': str(value.dtype),
            'first_16': flat[:16].tolist(), 'last_16': flat[-16:].tolist()}


def optimizer_steps(optimizer):
    return sorted({int(state['step']) for state in optimizer.state.values()
                   if 'step' in state})


def selected_terms(delta, eligible, token_region, token_count):
    if delta.ndim == 2:
        delta, eligible, token_region = delta[None], eligible[None], token_region[None]
        token_count = token_count.reshape(1)
    n = int(token_count.max())
    sequence = token_region[:, :n].long()
    valid = torch.arange(n, device=delta.device)[None, :] < token_count[:, None]
    one_hot = F.one_hot(sequence.clamp(0, eligible.shape[-1] - 1),
                        num_classes=eligible.shape[-1]).to(delta.dtype) * valid[..., None]
    remaining = eligible.to(delta.dtype)[:, None] - (one_hot.cumsum(1) - one_hot)
    logits = delta.squeeze(-1)[:, None] + torch.log(remaining.clamp_min(1))
    logits = logits.masked_fill(valid[..., None] & (remaining <= 0), -math.inf)
    logits = torch.where(valid[..., None], logits, torch.zeros_like(logits))
    return torch.gather(F.log_softmax(logits, -1), -1, sequence[..., None]).squeeze(-1)


def record(name, value):
    if name not in streams:
        streams[name] = [hashlib.sha256(), 0]
    streams[name][0].update(bytes.fromhex(digest(value)))
    streams[name][1] += 1


original_init = PPO.__init__
def traced_init(self, *a, **kw):
    original_init(self, *a, **kw)
    trace['initial'] = {
        'actor': digest(self.actor.state_dict()),
        'critic': digest(self.critic.state_dict()),
        'cost_critic': digest(self.cost_critic.state_dict()),
        'allocator': digest(self.quota_allocator.state_dict()),
        'risk_branch': digest(self.quota_risk_branch.state_dict()),
        'rng': rng_digest(),
    }
PPO.__init__ = traced_init

original_od = PPO.pre_decision_quota_od
def traced_od(self, *a, **kw):
    before = rng_digest()
    result = original_od(self, *a, **kw)
    trace['od_reads'] += 1
    trace['od_rng_changes'] += before != rng_digest()
    return result
PPO.pre_decision_quota_od = traced_od

original_action = PPO.action
def traced_action(self, *a, **kw):
    record('rng_before_action', rng_digest())
    result = original_action(self, *a, **kw)
    record('rng_after_action', rng_digest())
    record('actor_action', (result[0], result[10], result[11]))
    record('actor_old_probability', result[3])
    transition = self.last_allocator_transition
    record('quota_tokens', (transition['eligible'], transition['token_region'],
                            transition['token_count']))
    record('allocator_old_logprob', transition['old_logprob'])
    if args.variant == 'v3':
        fields = ('state_emb', 'risk_features', 'od_prob', 'od_features', 'od_mask',
                  'eligible', 'token_region', 'token_count')
        device = next(self.quota_allocator.parameters()).device
        with torch.no_grad():
            scores = allocator_scores(
                self, *(transition[key].to(device) for key in fields[:5]))
        score_terms = selected_terms(scores['delta'], transition['eligible'].to(device),
                                     transition['token_region'].to(device),
                                     torch.tensor([transition['token_count']], device=device))
        rollout.append({
            'fields': {key: digest(transition[key]) for key in fields + ('old_logprob',)},
            'field_meta': {key: {'shape': list(transition[key].shape),
                                 'dtype': str(transition[key].dtype),
                                 'device': str(transition[key].device)}
                           for key in fields if isinstance(transition[key], torch.Tensor)},
            'field_samples': {key: raw_sample(transition[key]) for key in fields},
            'parameter_hashes': {name: digest(getattr(self, name).state_dict())
                                 for name in ('quota_allocator', 'quota_risk_branch',
                                              'quota_od_branch')},
            'optimizer_steps': optimizer_steps(self.quota_allocator_optimizer),
            'scores': {key: value.detach().cpu() for key, value in scores.items()},
            'selected_terms': score_terms.detach().cpu().reshape(-1),
            'old_logprob': transition['old_logprob'],
            'old_token_count': transition['token_count'],
        })
    return result
PPO.action = traced_action

original_allocator_update = PPO.update_quota_allocator
def traced_allocator_update(self, data, advantage):
    global update_index
    update_index += 1
    record('rng_before_allocator_update', rng_digest())
    old_values, logratios = [], []
    sample = {
        'state_emb': data['allocator_state_emb'],
        'eligible': data['allocator_eligible'],
        'token_region': data['allocator_token_region'],
        'token_count': data['allocator_token_count'],
        'old_logprob': data['allocator_old_logprob'],
        'valid': data['allocator_valid'],
        'advantage': advantage,
        'risk_features': data['allocator_risk_features'],
    }
    if self.use_i2_v3_od_quota:
        sample.update(od_prob=data['allocator_od_prob'],
                      od_features=data['allocator_od_features'],
                      od_mask=data['allocator_od_mask'])
    if args.variant == 'v3':
        if len(rollout) != sample['state_emb'].shape[0]:
            trace.setdefault('v3_replay_updates', []).append({
                'update_index': update_index, 'current_rollout_rows': len(rollout),
                'replay_rows': int(sample['state_emb'].shape[0]),
                'stale_replay_rows': int(sample['state_emb'].shape[0] - len(rollout)),
                'error': 'PPO update includes replay rows from an earlier allocator parameter version'})
            raise RuntimeError('Tracer Rollout and current PPO update row counts differ: '
                               f'{len(rollout)} vs {sample["state_emb"].shape[0]}')
        steps_per_episode = self.buffer.capacity // self.parallel_episode
        episode_end = self.parallel_episode + update_index - 2
        episode_start = episode_end - len(rollout) // steps_per_episode + 1
        field_names = ('state_emb', 'risk_features', 'od_prob', 'od_features',
                       'od_mask', 'eligible', 'token_region', 'token_count')
        field_checks = {name: {'mismatch': 0} for name in field_names}
        old_logprob_mismatches = 0
        score_checks = {name: {'max_abs': 0.0, 'mismatch': 0}
                        for name in ('base_score', 'gated_risk_score', 'od_score',
                                     'delta', 'od_input')}
        old_parts, new_parts, token_counts, eligible_totals = [], [], [], []
        param_now = {name: digest(getattr(self, name).state_dict())
                     for name in ('quota_allocator', 'quota_risk_branch', 'quota_od_branch')}
        parameter_mismatches = sum(record['parameter_hashes'] != param_now for record in rollout)
        step_mismatches = sum(record['optimizer_steps'] != optimizer_steps(
            self.quota_allocator_optimizer) for record in rollout)
        with torch.no_grad():
            for start in range(0, sample['state_emb'].shape[0], 6):
                batch = self.split_batch(slice(start, start + 6), sample)
                scores = allocator_scores(self, *(batch[name] for name in field_names[:5]))
                new, _ = self.allocator_sequence_logprob(
                    scores['delta'], batch['eligible'], batch['token_region'], batch['token_count'])
                old_parts.append(batch['old_logprob'].detach().cpu())
                new_parts.append(new.detach().cpu())
                token_counts.append(batch['token_count'].detach().cpu())
                eligible_totals.append(batch['eligible'].sum(-1).detach().cpu())
                for j in range(new.shape[0]):
                    k = start + j
                    old_logprob_mismatches += (
                        float(batch['old_logprob'][j]) != rollout[k]['old_logprob'])
                    for name in field_names:
                        current = batch[name][j]
                        if name == 'token_region':
                            current = current[:int(batch['token_count'][j])]
                        if name == 'token_count':
                            same = int(current) == rollout[k]['old_token_count']
                        else:
                            same = digest(current) == rollout[k]['fields'][name]
                        field_checks[name]['mismatch'] += not same
                    for name, value in scores.items():
                        diff = (value[j].detach().cpu() - rollout[k]['scores'][name]).abs().max().item()
                        score_checks[name]['max_abs'] = max(score_checks[name]['max_abs'], diff)
                        score_checks[name]['mismatch'] += diff != 0
        old = torch.cat(old_parts).reshape(-1)
        new = torch.cat(new_parts).reshape(-1)
        count = torch.cat(token_counts).reshape(-1)
        eligible_total = torch.cat(eligible_totals).reshape(-1)
        absdiff = (new - old).abs()
        tolerance = 4 * torch.finfo(old.dtype).eps * old.abs().clamp_min(1)
        ratio = absdiff / tolerance
        worst = int(absdiff.argmax())
        single = self.split_batch(slice(worst, worst + 1), sample)
        batch_start = (worst // 6) * 6
        worst_batch = self.split_batch(slice(batch_start, batch_start + 6), sample)
        with torch.no_grad():
            single_scores = allocator_scores(self, *(single[name][0] for name in field_names[:5]))
            worst_batch_scores = allocator_scores(
                self, *(worst_batch[name] for name in field_names[:5]))
            single_terms = selected_terms(single_scores['delta'], single['eligible'][0],
                                          single['token_region'][0], single['token_count'][0])
            batch_terms_full = selected_terms(
                worst_batch_scores['delta'], worst_batch['eligible'],
                worst_batch['token_region'], worst_batch['token_count'])[
                    worst - batch_start]
            batch_terms = batch_terms_full[:int(count[worst])]
            batch_terms_padded = torch.cat((
                batch_terms, torch.zeros_like(batch_terms_full[int(count[worst]):])))
            single_lp, _ = self.allocator_sequence_logprob(
                single_scores['delta'], single['eligible'][0],
                single['token_region'][0], single['token_count'][0])
            double_lp, _ = self.allocator_sequence_logprob(
                single_scores['delta'].double(), single['eligible'][0],
                single['token_region'][0], single['token_count'][0])
            cpu_lp, _ = self.allocator_sequence_logprob(
                single_scores['delta'].cpu(), single['eligible'][0].cpu(),
                single['token_region'][0].cpu(), single['token_count'][0].cpu())
        replay_report = {
            'update_index': update_index,
            'episode_range': [episode_start, episode_end],
            'rows': int(old.numel()), 'parameter_mismatches': parameter_mismatches,
            'optimizer_step_mismatches': step_mismatches,
            'parameter_hashes_pre_update': param_now,
            'optimizer_state_entries_pre_update': len(self.quota_allocator_optimizer.state),
            'optimizer_steps_pre_update': optimizer_steps(self.quota_allocator_optimizer),
            'field_checks': field_checks, 'score_checks': score_checks,
            'old_logprob_mismatches': old_logprob_mismatches,
            'max_abs': float(absdiff.max()), 'mean_abs': float(absdiff.mean()),
            'p95_abs': float(torch.quantile(absdiff, 0.95)),
            'p99_abs': float(torch.quantile(absdiff, 0.99)),
            'exceed_count': int((absdiff > tolerance).sum()),
            'exceed_fraction': float((absdiff > tolerance).float().mean()),
            'max_tolerance_multiple': float(ratio.max()),
            'max_tolerance_multiple_index': int(ratio.argmax()),
            'worst': {'index': worst, 'episode': episode_start + worst // steps_per_episode,
                      'timestep': worst % steps_per_episode,
                      'old_logprob': float(old[worst]), 'new_logprob': float(new[worst]),
                      'logratio': float(new[worst] - old[worst]),
                      'abs_logratio': float(absdiff[worst]),
                      'tolerance': float(tolerance[worst]),
                      'multiple': float(ratio[worst]),
                      'token_count': int(count[worst]),
                      'eligible_total': int(eligible_total[worst]),
                      'single_logprob': float(single_lp),
                      'double_sequence_logprob': float(double_lp),
                      'cpu_sequence_logprob': float(cpu_lp),
                      'selected_term_max_abs': float((
                          single_terms.reshape(-1) - batch_terms).abs().max()),
                      'selected_term_mean_abs': float((
                          single_terms.reshape(-1) - batch_terms).abs().mean()),
                      'rollout_selected_term_max_abs': float((
                          rollout[worst]['selected_terms'] - single_terms.cpu().reshape(-1)).abs().max()),
                      'rollout_selected_term_mean_abs': float((
                          rollout[worst]['selected_terms'] - single_terms.cpu().reshape(-1)).abs().mean()),
                      'rollout_selected_terms_sum_fp64': float(rollout[worst]['selected_terms'].double().sum()),
                      'single_terms_sum_fp64': float(single_terms.double().sum()),
                      'batch_terms_sum_fp64': float(batch_terms_padded.double().sum()),
                      'single_terms_sum_fp32': float(single_terms.sum()),
                      'batch_terms_sum_fp32': float(batch_terms_padded.sum()),
                      'batch_terms_sum_fp32_active': float(batch_terms.sum()),
                      'field_meta': {name: {
                          'rollout': rollout[worst]['field_meta'].get(name, {
                              'shape': [], 'dtype': 'int', 'device': 'python'}),
                          'replay_shape': (list(single[name][0][:int(count[worst])].shape)
                                           if name == 'token_region'
                                           else list(single[name][0].shape)),
                          'replay_stored_shape': list(single[name][0].shape),
                          'replay_dtype': str(single[name].dtype),
                          'replay_device': str(single[name].device),
                          'rollout_sha256': rollout[worst]['fields'][name],
                          'replay_sha256': digest(single[name][0][:int(count[worst])]
                                                  if name == 'token_region'
                                                  else int(single[name][0])
                                                  if name == 'token_count'
                                                  else single[name][0])
                      } for name in field_names},
                      'field_samples': {name: {
                          'rollout': rollout[worst]['field_samples'][name],
                          'replay': raw_sample(single[name][0][:int(count[worst])]
                                               if name == 'token_region' else single[name][0])}
                          for name in field_names},
                      'old_logprob_rollout': rollout[worst]['old_logprob'],
                      'old_logprob_replay': float(single['old_logprob'][0]),
                      'old_logprob_sha256_rollout': rollout[worst]['fields']['old_logprob'],
                      'old_logprob_sha256_replay': digest(float(single['old_logprob'][0])),
                      'parameter_hashes_rollout': rollout[worst]['parameter_hashes'],
                      'optimizer_steps_rollout': rollout[worst]['optimizer_steps'],
                      'selected_terms_rollout': rollout[worst]['selected_terms'].tolist(),
                      'selected_terms_replay_single': single_terms.cpu().reshape(-1).tolist(),
                      'selected_terms_replay_batch': batch_terms.cpu().tolist(),
                      'scores_rollout': {name: value.tolist()
                                         for name, value in rollout[worst]['scores'].items()},
                      'scores_replay_single': {name: value.cpu().tolist()
                                               for name, value in single_scores.items()},
                      'scores_replay_batch': {name: value[worst - batch_start].cpu().tolist()
                                              for name, value in worst_batch_scores.items()},
                      'single_score_checks': {name: tensor_summary(
                          value, rollout[worst]['scores'][name])
                          for name, value in single_scores.items()},
                      'batch_single_score_checks': {name: tensor_summary(
                          value, worst_batch_scores[name][worst - batch_start])
                          for name, value in single_scores.items()},
                      },
            'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda,
                            'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32},
        }
        sources = []
        if old_logprob_mismatches or any(value['mismatch'] for value in field_checks.values()):
            sources.append('input')
        if parameter_mismatches or step_mismatches:
            sources.append('parameters')
        if any(value['mismatch'] for value in score_checks.values()):
            sources.append('network_scores')
        if replay_report['worst']['selected_term_max_abs'] != 0 and 'network_scores' not in sources:
            sources.append('softmax')
        if replay_report['worst']['selected_term_max_abs'] == 0 and float(absdiff[worst]) != 0:
            sources.append('joint_sum')
        replay_report['source_flags'] = sources
        replay_report['source_classification'] = (
            'multiple' if len(sources) > 1 else sources[0] if sources else 'exact')
        trace.setdefault('v3_replay_updates', []).append(replay_report)
        row = {key: value[0] for key, value in single.items()}
        try:
            self.check_v3_single_allocator_replay(row)
        except RuntimeError as exc:
            replay_report['diagnostic_single_state_error'] = str(exc)
        negative = {}
        def rejected(changed):
            try:
                self.check_v3_single_allocator_replay(changed)
            except RuntimeError as exc:
                return {'rejected': True, 'error': str(exc)}
            return {'rejected': False}
        negative['old_logprob'] = rejected({**row, 'old_logprob': row['old_logprob'] + 0.01})
        tokens = row['token_region'].clone()
        token_hist = torch.bincount(tokens[:int(row['token_count'])].long(),
                                    minlength=row['eligible'].numel())
        spare = torch.nonzero((row['eligible'] > token_hist) &
                              (torch.arange(row['eligible'].numel(), device=tokens.device)
                               != tokens[0])).reshape(-1)
        negative['token_region'] = {'rejected': False}
        for candidate in spare:
            tokens[0] = candidate
            result = rejected({**row, 'token_region': tokens})
            if result['rejected']:
                negative['token_region'] = {**result, 'replacement_region': int(candidate)}
                break
        od_weight = self.quota_od_branch.fc2.weight.detach().clone()
        od_bias = self.quota_od_branch.fc2.bias.detach().clone()
        try:
            with torch.no_grad():
                self.quota_od_branch.fc2.weight.fill_(0.1)
                self.quota_od_branch.fc2.bias.zero_()
                s = allocator_scores(self, *(row[name] for name in field_names[:5]))
                reference, _ = self.allocator_sequence_logprob(
                    s['delta'], row['eligible'], row['token_region'], row['token_count'].reshape(1))
                od_row = {**row, 'old_logprob': reference.reshape_as(row['old_logprob']),
                          'od_features': row['od_features'].clone()}
                od_row['od_features'][row['od_mask']] += 10
            negative['od_features'] = rejected(od_row)
        finally:
            with torch.no_grad():
                self.quota_od_branch.fc2.weight.copy_(od_weight)
                self.quota_od_branch.fc2.bias.copy_(od_bias)
        negative['parameters_restored'] = param_now == {
            name: digest(getattr(self, name).state_dict())
            for name in ('quota_allocator', 'quota_risk_branch', 'quota_od_branch')}
        replay_report['negative_tests'] = negative
    with torch.no_grad():
        for start in range(0, sample['state_emb'].shape[0], 7):
            batch = self.split_batch(slice(start, start + 7), sample)
            _, info = self.compute_loss_quota_allocator(batch)
            valid = batch['valid'].reshape(-1)
            old_values.append(batch['old_logprob'][valid].detach().cpu())
            logratios.append(info['logratio'])
    old = torch.cat(old_values)
    logratio = torch.cat(logratios)
    record('ppo_old_logprob', old)
    record('ppo_new_logprob', old + logratio)
    record('ppo_logratio', logratio)
    trace['updates'].append({'pre_update_logratio_abs_max': float(logratio.abs().max())})
    if args.variant == 'v3':
        replay_report['production_initial_logratio_abs_max'] = float(logratio.abs().max())
        replay_report['production_initial_exceed_count'] = int((
            logratio.abs() > 4 * torch.finfo(old.dtype).eps * old.abs().clamp_min(1)).sum())
    try:
        result = original_allocator_update(self, data, advantage)
        record('rng_after_allocator_update', rng_digest())
        if args.variant == 'v3':
            replay_report['parameter_hashes_post_update'] = {
                name: digest(getattr(self, name).state_dict()) for name in
                ('quota_allocator', 'quota_risk_branch', 'quota_od_branch')}
            replay_report['optimizer_steps_post_update'] = optimizer_steps(
                self.quota_allocator_optimizer)
        return result
    except Exception as exc:
        if args.variant == 'v3':
            replay_report['update_error'] = repr(exc)
        raise
    finally:
        if args.variant == 'v3':
            rollout.clear()
PPO.update_quota_allocator = traced_allocator_update

original_update = PPO.update
def traced_update(self, *a, **kw):
    result = original_update(self, *a, **kw)
    trace['updates'][-1].update({
        'actor': digest(self.actor.state_dict()),
        'critic': digest(self.critic.state_dict()),
        'cost_critic': digest(self.cost_critic.state_dict()),
        'allocator': digest(self.quota_allocator.state_dict()),
        'risk_branch': digest(self.quota_risk_branch.state_dict()),
        'rng': rng_digest(),
    })
    return result
PPO.update = traced_update

flags = ['--mode', 'train', '--exp_name', args.exp_name, '--feature_normal', '2',
         '--max_iter', str(args.max_iter), '--train_seed', str(args.train_seed),
         '--env_seed', str(args.env_seed), '--use_tail_service_constraint',
         '--tail_use_cvar', 'true', '--tail_use_cost_critic', 'true',
         '--tail_use_dual', 'false', '--tail_fixed_penalty_beta', '0.18',
         '--tail_service_window', '6', '--tail_service_target', '0.60',
         '--tail_service_min_requests', '5', '--tail_service_cvar_alpha', '0.90',
         '--tail_service_budget', '0.36', '--tail_service_dual_lr', '0.001',
         '--tail_service_lambda_init', '0.0', '--tail_service_lambda_max', '1.0',
         '--use_relocation_quota_projection', '--relocation_quota_ratio', '0.31']
flags += (['--use_risk_aware_quota_allocator', '--i2_v2_gate_invalid_risk_residual']
          if args.variant == 'v2' else
          ['--use_i2_v3_od_quota', '--i2_v3_no_od_residual']
          if args.variant == 'v3_no_od' else ['--use_i2_v3_od_quota'])
sys.argv = [str(ROOT / 'run' / 'run_MAPPO.py')] + flags
try:
    runpy.run_path(sys.argv[0], run_name='__main__')
except Exception as exc:
    trace['run_error'] = repr(exc)
    raise
finally:
    trace['streams'] = {name: {'sha256': h.hexdigest(), 'count': count}
                        for name, (h, count) in streams.items()}
    train_log = experiment_dir / 'train.log'
    trace['train_log'] = train_log.read_text(encoding='utf-8').splitlines() if train_log.exists() else []
    args.trace.write_text(json.dumps(trace, indent=2, sort_keys=True) + '\n', encoding='utf-8')
''''''