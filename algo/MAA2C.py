import os
from typing import NamedTuple

import torch
import torch.nn.functional as F

from algo.MAPPO import PPO


class Transition(NamedTuple):
    state: torch.Tensor
    orders: torch.Tensor
    candidates: torch.Tensor
    regions: torch.Tensor
    chosen: torch.Tensor
    feasible: torch.Tensor
    value: torch.Tensor
    reward: float


@torch.no_grad()
def gae(rewards, values, next_value, gamma, lam, *, terminal):
    # Values and bootstrap are already in reward units.
    bootstrap = torch.zeros_like(next_value) if terminal else next_value
    following = torch.cat((values[1:], bootstrap.unsqueeze(0)))
    deltas = rewards[:, None, None] + gamma * following - values
    advantage = torch.empty_like(values)
    running = torch.zeros_like(bootstrap)
    for t in reversed(range(len(values))):
        running = deltas[t] + gamma * lam * running
        advantage[t] = running
    return advantage, advantage + values


def sequential_terms(logits, feasible, chosen):
    logp = F.log_softmax(logits.masked_fill(~feasible, -torch.inf), dim=-1)
    selected_logp = logp.gather(-1, chosen[:, None]).squeeze(-1)
    entropy = -(logp.exp() * logp.masked_fill(~feasible, 0)).sum(-1)
    return selected_logp, entropy


class MAA2C(PPO):
    CHECKPOINT_FORMAT = 'CoopRide-NYC-MAA2C-v1'
    POLICY_CONFIG = ('city', 'grid_num', 'driver_num', 'TIME_LEN', 'max_order_num',
                     'feature_normal', 'od_edge_threshold', 'env_seed', 'train_seed')

    def __init__(self, env, args, device):
        if (args.meta_choose or not args.global_share or args.use_tail_service_constraint
                or args.use_relocation_quota_projection or args.use_learned_quota_allocator
                or args.use_risk_aware_quota_allocator or args.use_stochastic_quota_allocator):
            raise ValueError('MAA2C requires the global-return MAPPO backbone with I1/I2 disabled')
        super().__init__(env, args, device, build_buffer=False)
        self.move_device(device)
        self.rollout = []

    @torch.no_grad()
    def _normalize_targets(self, returns):
        norm = self.value_local_normalizer
        old_mean, old_var = norm.running_mean_var()
        norm.update(returns)
        new_mean, new_var = norm.running_mean_var()
        # Re-express the value head in the new units while preserving raw V(s).
        head = self.critic.local_value_layer
        head.weight.mul_((old_var / new_var).sqrt()[:, None])
        head.bias.copy_((old_var.sqrt() * head.bias + old_mean - new_mean) / new_var.sqrt())
        return norm.normalize(returns)

    def update(self, *, terminal, next_value=None):
        if not self.rollout:
            raise RuntimeError('A2C update requires a fresh rollout')
        if not terminal and next_value is None:
            raise ValueError('Truncated A2C rollout requires a next-state value')

        trajectory, self.rollout = self.rollout, []
        values = torch.stack([row.value for row in trajectory])
        values = self.value_local_normalizer.denormalize(values)
        bootstrap = (torch.zeros_like(values[0]) if terminal else
                     self.value_local_normalizer.denormalize(next_value))
        rewards = values.new_tensor([row.reward for row in trajectory])
        advantage, returns = gae(rewards, values, bootstrap, self.gamma, self.lam,
                                 terminal=terminal)
        adv_mean, adv_std = advantage.mean(), advantage.std(unbiased=False)
        actor_advantage = ((advantage - adv_mean) / adv_std.clamp_min(1e-8)).to(self.device)
        targets = self._normalize_targets(returns.to(self.device))
        active_region_steps = sum(row.regions.unique().numel() for row in trajectory)
        draws = sum(row.chosen.numel() for row in trajectory)

        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(3, device=self.device)
        for start in range(0, len(trajectory), 8):
            rows = trajectory[start:start + 8]
            states = torch.stack([row.state for row in rows]).to(self.device)
            predictions, _ = self.critic(states, self.adj)
            target = targets[start:start + len(rows)]
            value_loss = F.mse_loss(predictions, target, reduction='sum') / targets.numel()
            policy_loss = torch.zeros((), device=self.device)
            entropy = torch.zeros_like(policy_loss)
            for offset, row in enumerate(rows):
                if not row.chosen.numel():
                    continue
                logits, _ = self.actor(states[offset], row.orders.to(self.device),
                                       row.candidates.to(self.device), self.adj, return_logit=True)
                regions = row.regions.to(self.device)
                logp, draw_entropy = sequential_terms(
                    logits[regions], row.feasible.to(self.device), row.chosen.to(self.device))
                # Repeated region indices sum conditional log probabilities into one joint log probability.
                policy_loss = policy_loss - (logp * actor_advantage[start + offset, regions, 0]).sum()
                entropy = entropy + draw_entropy.sum()
            policy_loss = policy_loss / max(1, active_region_steps)
            entropy = entropy / max(1, draws)
            losses = torch.stack((policy_loss, value_loss, entropy))
            if not torch.isfinite(losses).all():
                raise FloatingPointError('Non-finite MAA2C loss')
            (policy_loss + self.args.value_loss_coef * value_loss - self.ent_factor * entropy).backward()
            totals += losses.detach()

        actor_norm = torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), self.max_grad_norm, error_if_nonfinite=True)
        critic_norm = torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.max_grad_norm, error_if_nonfinite=True)
        if draws:
            self.actor_optimizer.step()
        self.critic_optimizer.step()
        self.step += 1
        actor_loss, critic_loss, entropy = totals.tolist()
        return dict(actor_loss=actor_loss, critic_loss=critic_loss, policy_entropy=entropy,
                    actor_grad_norm=actor_norm.item(), critic_grad_norm=critic_norm.item(),
                    advantage_mean=adv_mean.item(), advantage_std=adv_std.item(),
                    value_mean=values.mean().item(), value_std=values.std(unbiased=False).item())

    def save_checkpoint(self, path, *, episode, gmv, orr, selection):
        checkpoint = dict(
            format=self.CHECKPOINT_FORMAT,
            config={key: getattr(self.args, key) for key in self.POLICY_CONFIG},
            experiment=path.parent.name, episode=episode, updates=self.step,
            selection=selection, rollout_gmv=gmv, rollout_orr=orr,
            actor=self.actor.state_dict(), critic=self.critic.state_dict(),
            value_norm=self.value_local_normalizer.state_dict())
        temporary = path.with_suffix('.pkl.tmp')
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)

    def load_param(self, load_dir):
        checkpoint = torch.load(load_dir, map_location='cpu', weights_only=True)
        if checkpoint.get('format') != self.CHECKPOINT_FORMAT:
            raise ValueError('Expected a CoopRide MAA2C checkpoint')
        for key in self.POLICY_CONFIG:
            if checkpoint['config'].get(key) != getattr(self.args, key):
                raise ValueError(f'MAA2C checkpoint configuration mismatch: {key}')
        self.actor.load_state_dict(checkpoint['actor'], strict=True)
        self.critic.load_state_dict(checkpoint['critic'], strict=True)
        self.value_local_normalizer.load_state_dict(checkpoint['value_norm'], strict=True)
        self.step = checkpoint['updates']
        return checkpoint
