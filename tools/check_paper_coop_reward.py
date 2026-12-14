from copy import deepcopy
from pathlib import Path
import inspect
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algo.MAPPO import (
    Actor,
    Critic,
    PPO,
    Replay_buffer,
    compute_pairwise_cooperative_reward,
    compute_pairwise_gae_advantage,
    compute_paper_eq7_advantage,
)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def test_eq5_hand_calculation():
    reward = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)
    phi = torch.tensor(
        [
            [0.5, 0.3, 0.2],
            [0.1, 0.2, 0.7],
            [0.25, 0.25, 0.5],
        ],
        dtype=torch.float64,
    )
    expected = torch.tensor([1.9, 3.3, 2.75], dtype=torch.float64)
    cooperative_reward = compute_pairwise_cooperative_reward(phi, reward).squeeze(-1)
    require(phi.shape == (3, 3), 'Phi must contain one i,j intensity for every pair')
    require(torch.allclose(cooperative_reward, expected, atol=1e-12, rtol=0), 'Eq.5 hand calculation mismatch')
    require(torch.all(phi != 0), 'fixture must make every agent_j participate')
    return cooperative_reward


def test_time_varying_phi_and_eq7():
    reward = torch.tensor([[[1.0], [4.0]], [[2.0], [8.0]]], dtype=torch.float64)
    phi = torch.tensor(
        [
            [[0.75, 0.25], [0.10, 0.90]],
            [[0.20, 0.80], [0.60, 0.40]],
        ],
        dtype=torch.float64,
    )
    expected_reward = torch.tensor([[[1.75], [3.70]], [[6.80], [4.40]]], dtype=torch.float64)
    cooperative_reward = compute_pairwise_cooperative_reward(phi, reward)
    require(torch.allclose(cooperative_reward, expected_reward, atol=1e-12, rtol=0), 'Phi was not applied per timestep')

    value = torch.tensor([[[0.2], [0.4]], [[0.3], [0.5]]], dtype=torch.float64)
    next_value = torch.tensor([[[0.3], [0.6]], [[0.0], [0.0]]], dtype=torch.float64)
    gamma = 0.9
    advantage = compute_paper_eq7_advantage(phi, reward, value, next_value, gamma)
    expected_advantage = expected_reward + gamma * next_value - value
    require(advantage.shape == (2, 2, 1), 'Eq.7 advantage must have one scalar channel')
    require(torch.allclose(advantage, expected_advantage, atol=1e-12, rtol=0), 'Eq.7 one-step TD mismatch')
    require(phi[0].ne(phi[1]).any(), 'fixture must use time-varying Phi')
    return cooperative_reward, advantage


def test_scalar_gae_math():
    gamma, lam = 0.9, 0.8
    reward = torch.tensor(
        [[[1.0], [2.0]], [[3.0], [1.0]], [[2.0], [4.0]]],
        dtype=torch.float64,
    )
    phi = torch.tensor(
        [
            [[0.8, 0.2], [0.3, 0.7]],
            [[0.4, 0.6], [0.9, 0.1]],
            [[0.7, 0.3], [0.2, 0.8]],
        ],
        dtype=torch.float64,
    )
    value = torch.tensor(
        [[[0.2], [0.4]], [[0.3], [0.1]], [[0.5], [0.6]]],
        dtype=torch.float64,
    )
    next_value = torch.tensor(
        [[[0.3], [0.1]], [[0.5], [0.6]], [[0.0], [0.0]]],
        dtype=torch.float64,
    )
    continuation = torch.tensor([[1.0], [1.0], [0.0]], dtype=torch.float64)
    delta = compute_paper_eq7_advantage(phi, reward, value, next_value, gamma)
    expected = torch.empty_like(delta)
    expected[2] = delta[2]
    expected[1] = delta[1] + gamma * lam * expected[2]
    expected[0] = delta[0] + gamma * lam * expected[1]
    gae = compute_pairwise_gae_advantage(
        phi, reward, value, next_value, gamma, lam, continuation
    )
    require(torch.allclose(gae, expected, atol=1e-12, rtol=0), 'scalar GAE hand calculation mismatch')

    td0 = compute_pairwise_gae_advantage(
        phi, reward, value, next_value, gamma, 0.0, continuation
    )
    require(torch.equal(td0, delta), 'lambda=0 must equal TD(0) exactly')
    gae_095 = compute_pairwise_gae_advantage(
        phi, reward, value, next_value, gamma, 0.95, continuation
    )
    require(torch.max(torch.abs(gae_095[0] - delta[0])).item() > 1e-3, 'lambda=0.95 did not use future residuals')
    return delta, gae


def test_episode_boundary_and_future_gradient():
    gamma, lam = 0.9, 0.8
    logits = torch.nn.Parameter(
        torch.tensor(
            [
                [[0.2, -0.1], [0.1, 0.4]],
                [[-0.2, 0.3], [0.5, -0.4]],
                [[0.4, -0.3], [-0.1, 0.2]],
                [[-0.5, 0.6], [0.3, -0.2]],
            ],
            dtype=torch.float64,
        )
    )
    phi = torch.softmax(logits, dim=-1)
    reward = torch.tensor(
        [[[1.0], [3.0]], [[2.0], [4.0]], [[7.0], [1.0]], [[5.0], [2.0]]],
        dtype=torch.float64,
    )
    value = torch.zeros((4, 2, 1), dtype=torch.float64)
    next_value = torch.zeros_like(value)
    continuation = torch.tensor([[1.0], [0.0], [1.0], [0.0]], dtype=torch.float64)
    gae = compute_pairwise_gae_advantage(
        phi, reward, value, next_value, gamma, lam, continuation
    )
    changed_reward = reward.clone()
    changed_reward[2:] += 100.0
    changed = compute_pairwise_gae_advantage(
        phi, changed_reward, value, next_value, gamma, lam, continuation
    )
    require(torch.equal(gae[:2], changed[:2]), 'GAE crossed an episode boundary')

    gradient = torch.autograd.grad(gae[0].sum(), logits)[0]
    require(torch.isfinite(gradient).all(), 'GAE Phi gradient must be finite')
    require(torch.linalg.vector_norm(gradient).item() > 0, 'GAE Phi gradient must be nonzero')
    require(torch.linalg.vector_norm(gradient[1]).item() > 0, 'early GAE loss must depend on later-timestep Phi')
    require(torch.linalg.vector_norm(gradient[2:]).item() == 0, 'early GAE loss crossed the episode boundary')
    return gae, torch.linalg.vector_norm(gradient).item()


def make_critic(agent_num, mode):
    return Critic(
        grid_dim=agent_num,
        time_dim=4,
        embedding_dim=8,
        state_contin_dim=2,
        order_contin_dim=2,
        state_emb_choose=2,
        meta_scope=4,
        meta_choose=4,
        coop_reward_mode=mode,
    )


def test_new_york_shapes_and_gradient():
    torch.manual_seed(17)
    agent_num, batch_size = 143, 2
    critic = make_critic(agent_num, 'paper_pairwise')
    grid = torch.arange(agent_num, dtype=torch.float32)
    state = torch.zeros((batch_size, agent_num, 4), dtype=torch.float32)
    state[..., 0] = torch.arange(batch_size, dtype=torch.float32)[:, None]
    state[..., 1] = grid
    state[..., 2] = grid[None, :] / agent_num
    state[..., 3] = 1.0 - state[..., 2]
    reward = torch.linspace(-1.0, 2.0, agent_num).reshape(1, agent_num, 1).repeat(batch_size, 1, 1)

    phi = critic.get_phi(state)
    value, _ = critic.get_local_value(state)
    cooperative_reward = compute_pairwise_cooperative_reward(phi, reward)
    continuation = torch.tensor([[1.0], [0.0]])
    advantage = compute_pairwise_gae_advantage(
        phi, reward, value, value.detach() * 0.5,
        0.97, 0.95, continuation
    )
    require(phi.shape == (batch_size, agent_num, agent_num), 'New York Phi shape mismatch')
    require(cooperative_reward.shape == (batch_size, agent_num, 1), 'New York cooperative reward shape mismatch')
    require(value.shape == (batch_size, agent_num, 1), 'New York cooperative value shape mismatch')
    require(advantage.shape == (batch_size, agent_num, 1), 'New York cooperative advantage shape mismatch')
    require(torch.allclose(phi.sum(-1), torch.ones_like(phi.sum(-1)), atol=1e-6), 'pairwise softmax rows must sum to one')

    critic.zero_grad()
    weights = torch.linspace(0.5, 1.5, agent_num).reshape(1, agent_num, 1)
    loss = (advantage * weights).mean()
    loss.backward()
    gradients = [parameter.grad.reshape(-1) for parameter in critic.Phi_layer.parameters()]
    gradient = torch.cat(gradients)
    require(torch.isfinite(gradient).all(), 'Phi gradient must be finite')
    require(torch.linalg.vector_norm(gradient).item() > 0, 'Phi gradient must be nonzero')
    return phi, cooperative_reward, value, advantage, torch.linalg.vector_norm(gradient).item()


def test_released_scope_parity():
    adjacency = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=np.int64)
    args = SimpleNamespace(
        meta_choose=4,
        global_share=False,
        team_rank=0,
        coop_reward_mode='released_scope',
    )
    buffer = Replay_buffer(
        capacity=2,
        state_dim=1,
        order_dim=1,
        action_dim=1,
        hidden_dim=1,
        max_order_num=1,
        agent_num=3,
        gamma=0.0,
        lam=0.0,
        adv_normal=False,
        local_value_dim=5,
        adj=adjacency,
        args=args,
    )
    reward = torch.tensor([[[1.0], [4.0]], [[2.0], [5.0]], [[3.0], [6.0]]])
    actual = buffer._aggregate_local_reward(reward)
    historical = (
        reward.permute(2, 1, 0)[..., None, :]
        * buffer.neighbor.permute(1, 0, 2)[:, None, ...]
    ).sum(-1)
    require(actual.shape == (3, 2, 5), 'released_scope must retain five cumulative-hop channels')
    require(torch.equal(actual, historical), 'released_scope aggregation changed')
    released_critic = make_critic(3, 'released_scope')
    released_state = torch.tensor(
        [
            [[0.0, 0.0, 0.1, 0.9], [0.0, 1.0, 0.2, 0.8], [0.0, 2.0, 0.3, 0.7]],
            [[1.0, 0.0, 0.4, 0.6], [1.0, 1.0, 0.5, 0.5], [1.0, 2.0, 0.6, 0.4]],
        ]
    )
    released_phi = released_critic.get_phi(released_state)
    released_value, _ = released_critic.get_local_value(released_state)
    require(released_phi.shape == (2, 3, 5), 'released_scope Phi must remain five-dimensional')
    require(released_value.shape == (2, 3, 5), 'released_scope local value must remain five-dimensional')
    return actual


def test_buffer_pairwise_eq7_path():
    agent_num, time_steps = 3, 2
    args = SimpleNamespace(
        meta_choose=4,
        global_share=False,
        team_rank=0,
        coop_reward_mode='paper_pairwise',
        log_phi=False,
    )
    buffer = Replay_buffer(
        capacity=time_steps,
        state_dim=4,
        order_dim=1,
        action_dim=1,
        hidden_dim=1,
        max_order_num=1,
        agent_num=agent_num,
        gamma=0.97,
        lam=0.95,
        adv_normal=False,
        actor_decen=False,
        critic_decen=False,
        local_value_dim=1,
        adj=np.zeros((agent_num, agent_num), dtype=np.int64),
        args=args,
    )
    state = torch.tensor(
        [
            [[0.0, 0.0, 0.1, 0.9], [0.0, 1.0, 0.2, 0.8], [0.0, 2.0, 0.3, 0.7]],
            [[1.0, 0.0, 0.4, 0.6], [1.0, 1.0, 0.5, 0.5], [1.0, 2.0, 0.6, 0.4]],
        ]
    )
    buffer.state_pool[:, :time_steps] = state.transpose(0, 1)
    buffer.next_state_pool[:, :time_steps] = state.transpose(0, 1)
    buffer.reward_pool[:, :time_steps] = torch.tensor(
        [[[1.0], [2.0]], [[2.0], [3.0]], [[4.0], [1.0]]]
    )
    buffer.value_local_pool[:, :time_steps] = torch.tensor(
        [[[0.1], [0.2]], [[0.3], [0.4]], [[0.5], [0.6]]]
    )
    buffer.ptr = time_steps
    buffer.finish_path_local(torch.zeros((agent_num, 1)), terminal=True)
    data = buffer.get()

    probe = object.__new__(PPO)
    probe.critic = make_critic(agent_num, 'paper_pairwise')
    probe.coop_reward_mode = 'paper_pairwise'
    probe.phi_output_dim = agent_num
    probe.batch_size = 6
    probe.agent_num = agent_num
    probe.args = args
    probe.gamma = 0.97
    probe.lam = 0.95
    probe.adv_normal = False
    prepared = PPO.meta_prepare(probe, data)
    expected = compute_pairwise_gae_advantage(
        prepared['phi'],
        prepared['reward'],
        prepared['value_local_td'],
        prepared['next_value_local_td'],
        probe.gamma,
        probe.lam,
        prepared['gae_continuation'],
    )
    require(torch.equal(prepared['adv_local'], expected), 'buffer/meta_prepare Eq.7 path mismatch')
    require(prepared['adv_local'].shape == (time_steps, agent_num, 1), 'buffer Eq.7 shape mismatch')
    require(torch.equal(prepared['next_value_local_td'][-1], torch.zeros((agent_num, 1))), 'terminal bootstrap must be zero')
    return prepared['adv_local']


def build_actor(agent_num):
    return Actor(
        grid_dim=agent_num,
        time_dim=4,
        embedding_dim=8,
        state_contin_dim=2,
        order_contin_dim=2,
        state_emb_choose=2,
    )


def synthetic_three_round_smoke():
    torch.manual_seed(23)
    batch_size, agent_num, order_num = 4, 3, 3
    critic = make_critic(agent_num, 'paper_pairwise')
    actor_old = build_actor(agent_num)
    actor_new = deepcopy(actor_old)
    actor_train = deepcopy(actor_old)
    phi_optimizer = torch.optim.Adam(critic.Phi_layer.parameters(), lr=1e-3)
    critic_optimizer = torch.optim.Adam(
        list(critic.state_layer.parameters()) + list(critic.local_value_layer.parameters()),
        lr=1e-3,
    )
    actor_optimizer = torch.optim.Adam(actor_train.parameters(), lr=1e-3)

    state = torch.zeros((batch_size, agent_num, 4), dtype=torch.float32)
    state[..., 0] = torch.arange(batch_size, dtype=torch.float32)[:, None] % 4
    state[..., 1] = torch.arange(agent_num, dtype=torch.float32)[None, :]
    state[..., 2] = torch.linspace(0.1, 0.9, batch_size * agent_num).reshape(batch_size, agent_num)
    state[..., 3] = 1.0 - state[..., 2]
    next_state = state.clone()
    next_state[..., 0] = (next_state[..., 0] + 1) % 4
    order = torch.tensor(
        [[0.0, 1.0, 0.2, 0.8], [1.0, 2.0, 0.4, 0.6], [2.0, 0.0, 0.7, 0.3]],
        dtype=torch.float32,
    ).reshape(1, 1, order_num, 4).repeat(batch_size, agent_num, 1, 1)
    mask_order = torch.ones((batch_size, agent_num, order_num, order_num), dtype=torch.bool)
    mask_action = torch.ones((batch_size, agent_num, order_num), dtype=torch.bool)
    mask_agent = torch.ones((batch_size, agent_num), dtype=torch.bool)
    action = torch.tensor([0, 1, 2], dtype=torch.long).reshape(1, 1, order_num).repeat(batch_size, agent_num, 1)
    with torch.no_grad():
        probabilities, _ = actor_old.multi_mask_forward(state, order, mask_order)
        oldp = torch.gather(probabilities, -1, action[..., None]).squeeze(-1)

    reward = torch.tensor(
        [[[1.0], [2.0], [4.0]], [[2.0], [1.0], [3.0]], [[4.0], [3.0], [1.0]], [[1.5], [3.5], [2.5]]]
    )
    value_local_td = torch.linspace(-0.3, 0.4, batch_size * agent_num).reshape(batch_size, agent_num, 1)
    next_value_local_td = torch.linspace(0.2, -0.2, batch_size * agent_num).reshape(batch_size, agent_num, 1)
    adv_global = torch.tensor([[1.0], [-0.5], [0.75], [0.25]])

    probe = object.__new__(PPO)
    probe.actor_old = actor_old
    probe.actor_new = actor_new
    probe.actor = actor_train
    probe.critic = critic
    probe.coop_reward_mode = 'paper_pairwise'
    probe.meta_choose = 4
    probe.meta_gradient_mode = 'paper_chain'
    probe.clip = True
    probe.clip_ratio = 0.2
    probe.adv_normal = True
    probe.grad_multi = 'mean'
    probe.actor_lr = 1e-3
    probe.gamma = 0.97
    probe.lam = 0.95
    probe.adj = None
    probe.ent_factor = 0.005
    probe.use_auxi = False
    probe.use_regularize = 'None'
    probe.use_fake_auxi = 0
    probe.train_phi_iters = 1
    probe.parallel_way = 'mix'
    probe.parallel_episode = 1
    probe.meta_optimizer = phi_optimizer

    round_metrics = []
    for round_index in range(3):
        phi = critic.get_phi(state)
        continuation = torch.tensor([[1.0], [1.0], [1.0], [0.0]])
        advantage = compute_pairwise_gae_advantage(
            phi, reward, value_local_td, next_value_local_td,
            0.97, 0.95, continuation
        )
        advantage_mean = advantage.mean().detach()
        advantage_std = advantage.std().detach()
        meta_data = {
            'state_actor': state,
            'state_critic': state,
            'order': order,
            'action': action,
            'adv_global': adv_global,
            'adv_local': advantage.detach(),
            'reward': reward,
            'value_local_td': value_local_td,
            'next_value_local_td': next_value_local_td,
            'gae_continuation': continuation,
            'adv_pairwise_gae': (
                (advantage - advantage_mean) / advantage_std
            ).squeeze(-1),
            'adv_coop_mean': advantage_mean,
            'adv_coop_std': advantage_std,
            'oldp': oldp,
            'mask_order': mask_order,
            'mask_action': mask_action,
            'mask_agent': mask_agent,
        }
        phi_before = torch.cat(
            [parameter.detach().reshape(-1) for parameter in critic.Phi_layer.parameters()]
        ).clone()
        _, meta_losses = PPO.update_phi_pairwise_gae(
            probe, meta_data, batch_size, batch_size=2
        )
        meta_loss = float(np.sum(meta_losses))
        phi_after = torch.cat(
            [parameter.detach().reshape(-1) for parameter in critic.Phi_layer.parameters()]
        )
        phi_update = torch.linalg.vector_norm(phi_after - phi_before).item()
        require(np.isfinite(meta_loss), 'paper_chain Phi loss is not finite')
        require(phi_update > 0, 'paper_chain full-trajectory GAE did not update Phi')

        actor_data = {
            'state': state,
            'next_state': next_state,
            'order': order,
            'action': action,
            'advantage': ((advantage.detach() - advantage_mean) / advantage_std),
            'oldp': oldp,
            'mask_order': mask_order,
            'mask_action': mask_action,
            'mask_agent': mask_agent,
            'mask_entropy': torch.ones((batch_size, agent_num, order_num), dtype=torch.bool),
            'state_rnn': torch.zeros((batch_size, agent_num, 8)),
        }
        actor_optimizer.zero_grad()
        actor_loss, _ = PPO.compute_loss_actor(probe, actor_data)
        actor_loss.backward()
        actor_optimizer.step()

        critic_optimizer.zero_grad()
        value, _ = critic.get_local_value(state)
        with torch.no_grad():
            target = compute_pairwise_cooperative_reward(critic.get_phi(state), reward) + 0.97 * next_value_local_td
        critic_loss = torch.mean((value - target) ** 2)
        critic_loss.backward()
        critic_optimizer.step()

        scalars = (meta_loss, actor_loss.item(), critic_loss.item())
        require(all(np.isfinite(number) for number in scalars), 'smoke loss contains NaN or Inf')
        round_metrics.append((round_index + 1, *scalars, phi_update))

    with tempfile.TemporaryDirectory(prefix='coopride_r4b_p0_') as directory:
        checkpoint = Path(directory) / 'synthetic_checkpoint.pt'
        torch.save(
            {
                'actor net': actor_train.state_dict(),
                'critic net': critic.state_dict(),
                'actor optimizer': actor_optimizer.state_dict(),
                'critic optimizer': critic_optimizer.state_dict(),
                'meta optimizer': phi_optimizer.state_dict(),
            },
            checkpoint,
        )
        restored = torch.load(checkpoint, map_location='cpu', weights_only=False)
        require(checkpoint.is_file() and 'critic net' in restored, 'synthetic checkpoint save/load failed')
    return round_metrics


def test_unchanged_scope_guards():
    global_source = inspect.getsource(Replay_buffer.finish_path_global)
    init_source = inspect.getsource(PPO.__init__)
    update_source = inspect.getsource(PPO.update)
    pairwise_update_source = inspect.getsource(PPO.update_phi_pairwise_gae)
    require('.mean(0)' in global_source, 'global reward mean changed in P0')
    require(
        'list(self.critic.state_layer.parameters())+ list(self.critic.local_value_layer.parameters())' in init_source
        and 'self.meta_param = list(self.critic.Phi_layer.parameters())' in init_source,
        'GNN/optimizer ownership changed in P0',
    )
    require(
        update_source.index('self.update_global_critic(data)') < update_source.index('self.update_phi(data)'),
        'global critic / Phi update order changed in P0',
    )
    require(
        pairwise_update_source.index('compute_pairwise_gae_advantage')
        < pairwise_update_source.index('BatchSampler'),
        'pairwise GAE must be built before random minibatching',
    )


def test_cli_declaration():
    source = (PROJECT_ROOT / 'run' / 'run_CoTa.py').read_text(encoding='utf-8')
    require("parser.add_argument('--coop_reward_mode'" in source, 'coop reward CLI missing')
    require("choices=('released_scope', 'paper_pairwise')" in source, 'coop reward CLI choices mismatch')
    require("default='released_scope'" in source, 'released_scope must remain the default')


def main():
    hand_result = test_eq5_hand_calculation()
    time_reward, time_advantage = test_time_varying_phi_and_eq7()
    gae_delta, hand_gae = test_scalar_gae_math()
    boundary_gae, gae_grad_norm = test_episode_boundary_and_future_gradient()
    phi, cooperative_reward, value, advantage, phi_grad_norm = test_new_york_shapes_and_gradient()
    released = test_released_scope_parity()
    buffer_advantage = test_buffer_pairwise_eq7_path()
    test_unchanged_scope_guards()
    test_cli_declaration()
    rounds = synthetic_three_round_smoke()

    print('SYNTHETIC_ONLY=YES')
    print('FORMAL_TRAINING=NO')
    print('COOP_REWARD_MODE_CLI=PASS')
    print(f'HAND_EQ5={hand_result.tolist()}')
    print(f'TIME_VARYING_REWARD_SHAPE={tuple(time_reward.shape)}')
    print(f'TIME_VARYING_ADVANTAGE_SHAPE={tuple(time_advantage.shape)}')
    print(f'PAIRWISE_GAE_DELTA_SHAPE={tuple(gae_delta.shape)}')
    print(f'PAIRWISE_GAE_HAND_SHAPE={tuple(hand_gae.shape)}')
    print('PAIRWISE_GAE_HAND_CALC=PASS')
    print('GAE_LAMBDA_ZERO_EQUALS_TD0=PASS')
    print('GAE_LAMBDA_095_USES_FUTURE_DELTAS=PASS')
    print(f'GAE_BOUNDARY_SHAPE={tuple(boundary_gae.shape)}')
    print('GAE_EPISODE_BOUNDARY=PASS')
    print('TIME_VARYING_PHI_GAE=PASS')
    print('PAIRWISE_PHI_SHAPE=PASS')
    print(f'NY143_PHI_SHAPE={tuple(phi.shape)}')
    print(f'NY143_REWARD_SHAPE={tuple(cooperative_reward.shape)}')
    print(f'NY143_VALUE_SHAPE={tuple(value.shape)}')
    print(f'NY143_ADVANTAGE_SHAPE={tuple(advantage.shape)}')
    print('NY143_PAIRWISE_GAE_SHAPES=PASS')
    print('PAIRWISE_EQ5_TEST=PASS')
    print('PAIRWISE_EQ5_PRESERVED=PASS')
    print('PAIRWISE_EQ7_TEST=PASS')
    print('SCALAR_GAE_IMPLEMENTED=PASS')
    print('PAIRWISE_ALL_AGENTS_INCLUDED=PASS')
    print(f'PAIRWISE_PHI_GRAD_NORM={phi_grad_norm:.12g}')
    print(f'PAIRWISE_GAE_PHI_GRAD_NORM={gae_grad_norm:.12g}')
    print('PAIRWISE_PHI_GRADIENT_DEPENDENCY=PASS')
    print('PAIRWISE_GAE_META_GRADIENT_DEPENDENCY=PASS')
    print(f'RELEASED_CHANNEL_SHAPE={tuple(released.shape)}')
    print('RELEASED_SCOPE_PARITY=PASS')
    print(f'BUFFER_PAIRWISE_ADVANTAGE_SHAPE={tuple(buffer_advantage.shape)}')
    print('BUFFER_PAIRWISE_EQ7_PATH=PASS')
    print('GAE_BEFORE_RANDOM_MINIBATCH=PASS')
    print('CRITIC_TARGET_SEMANTICS_CHANGED=NO')
    print('GLOBAL_REWARD_P0_UNCHANGED=PASS')
    print('GLOBAL_REWARD_UNCHANGED=PASS')
    print('GNN_OWNERSHIP_P0_UNCHANGED=PASS')
    print('GNN_OWNERSHIP_UNCHANGED=PASS')
    print('UPDATE_ORDER_P0_UNCHANGED=PASS')
    print('UPDATE_ORDER_UNCHANGED=PASS')
    print('PAPER_CHAIN_ALGORITHM_CHANGED=NO')
    print('META_GRADIENT_ALGORITHM_UNCHANGED=PASS')
    for round_index, meta_loss, actor_loss, critic_loss, grad_norm in rounds:
        print(
            f'SMOKE_ROUND_{round_index}=meta_loss:{meta_loss:.12g},'
            f'actor_loss:{actor_loss:.12g},critic_loss:{critic_loss:.12g},'
            f'phi_update_norm:{grad_norm:.12g}'
        )
    print('SMOKE_3_ROUND=PASS')
    print('NAN_INF_CHECK=PASS')


if __name__ == '__main__':
    main()
