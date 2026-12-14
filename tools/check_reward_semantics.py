from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algo.MAPPO import Critic, Replay_buffer


SMALL_ADJ = np.array(
    [
        [0, 1, 2],
        [1, 0, 1],
        [2, 1, 0],
    ],
    dtype=np.int64,
)


def make_buffer(agent_num, time_steps, meta_choose, global_share, team_rank, local_value_dim, adj, gamma=0.0, lam=0.0, use_gae=False):
    args = SimpleNamespace(
        meta_choose=meta_choose,
        global_share=global_share,
        team_rank=team_rank,
    )
    return Replay_buffer(
        capacity=time_steps,
        state_dim=1,
        order_dim=1,
        action_dim=1,
        hidden_dim=1,
        max_order_num=1,
        agent_num=agent_num,
        gamma=gamma,
        lam=lam,
        adv_normal=False,
        use_GAEreturn=use_gae,
        local_value_dim=local_value_dim,
        adj=adj,
        args=args,
    )


def finish_with_rewards(buffer, rewards):
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    buffer.reward_pool[:, : rewards.shape[1], 0] = rewards
    buffer.ptr = rewards.shape[1]
    reward_local = buffer._aggregate_local_reward(buffer.reward_pool[:, : buffer.ptr])
    buffer.finish_path_local(torch.zeros((buffer.agent_num, buffer.local_value_dim)))
    return reward_local


def test_a_mappo_global_return():
    buffer = make_buffer(3, 1, meta_choose=0, global_share=True, team_rank=0, local_value_dim=1, adj=SMALL_ADJ)
    reward_local = finish_with_rewards(buffer, [[1.0], [2.0], [3.0]])
    expected = torch.tensor([[[6.0]], [[6.0]], [[6.0]]])
    assert torch.equal(reward_local, expected)
    assert torch.equal(buffer.return_local_pool[:, :1], expected)
    assert torch.equal(buffer.advantage_local_pool[:, :1], expected)


def test_b_ippo_self_return():
    buffer = make_buffer(3, 1, meta_choose=0, global_share=False, team_rank=0, local_value_dim=1, adj=SMALL_ADJ)
    reward_local = finish_with_rewards(buffer, [[1.0], [2.0], [3.0]])
    expected = torch.tensor([[[1.0]], [[2.0]], [[3.0]]])
    assert torch.equal(reward_local, expected)
    assert torch.equal(buffer.return_local_pool[:, :1], expected)
    assert torch.equal(buffer.advantage_local_pool[:, :1], expected)


def test_c_local_cooperative_rank():
    buffer = make_buffer(3, 1, meta_choose=0, global_share=False, team_rank=1, local_value_dim=1, adj=SMALL_ADJ)
    reward_local = finish_with_rewards(buffer, [[1.0], [2.0], [3.0]])
    expected = torch.tensor([[[1.5]], [[2.0]], [[2.5]]])
    assert torch.equal(reward_local, expected)


def test_d_cota_unchanged():
    buffers = [
        make_buffer(3, 1, meta_choose=4, global_share=flag, team_rank=0, local_value_dim=3, adj=SMALL_ADJ)
        for flag in (False, True)
    ]
    results = [finish_with_rewards(buffer, [[1.0], [2.0], [3.0]]) for buffer in buffers]
    expected = torch.tensor(
        [
            [[1.0, 1.5, 2.0]],
            [[2.0, 2.0, 2.0]],
            [[3.0, 2.5, 2.0]],
        ]
    )
    assert torch.allclose(results[0], expected)
    assert torch.equal(results[0], results[1])
    assert torch.equal(buffers[0].neighbor, buffers[1].neighbor)

    critic = Critic(
        grid_dim=3,
        time_dim=2,
        embedding_dim=8,
        state_contin_dim=2,
        order_contin_dim=1,
        state_emb_choose=2,
        meta_scope=2,
        meta_choose=4,
    )
    state = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 2.0, 1.0, 1.0],
        ]
    )
    phi = critic.get_phi(state)
    assert hasattr(critic, 'Phi_layer')
    assert phi.shape == (3, 3)
    assert torch.isfinite(phi).all()
    assert torch.allclose(phi.sum(dim=-1), torch.ones(3))


def test_e_shapes_and_finiteness():
    agent_num = 143
    time_steps = 2
    adj = np.ones((agent_num, agent_num), dtype=np.int64)
    np.fill_diagonal(adj, 0)
    buffer = make_buffer(
        agent_num,
        time_steps,
        meta_choose=0,
        global_share=True,
        team_rank=0,
        local_value_dim=1,
        adj=adj,
        gamma=0.97,
        lam=0.95,
        use_gae=True,
    )
    rewards = torch.arange(1, agent_num * time_steps + 1, dtype=torch.float32).reshape(agent_num, time_steps)
    reward_local = finish_with_rewards(buffer, rewards)
    expected_immediate = rewards.sum(dim=0).reshape(1, time_steps, 1).expand(agent_num, -1, -1)

    assert reward_local.shape == (agent_num, time_steps, 1)
    assert buffer.return_local_pool[:, :time_steps].shape == (agent_num, time_steps, 1)
    assert buffer.advantage_local_pool[:, :time_steps].shape == (agent_num, time_steps, 1)
    assert torch.equal(reward_local, expected_immediate)
    assert torch.isfinite(reward_local).all()
    assert torch.isfinite(buffer.return_local_pool[:, :time_steps]).all()
    assert torch.isfinite(buffer.advantage_local_pool[:, :time_steps]).all()


def main():
    tests = [
        ('TEST_A_MAPPO_GLOBAL_RETURN', test_a_mappo_global_return),
        ('TEST_B_IPPO_SELF_RETURN', test_b_ippo_self_return),
        ('TEST_C_LOCAL_RETURN', test_c_local_cooperative_rank),
        ('TEST_D_COTA_UNCHANGED', test_d_cota_unchanged),
        ('TEST_E_SHAPE', test_e_shapes_and_finiteness),
    ]
    passed = True
    for name, test in tests:
        try:
            test()
        except Exception as error:
            passed = False
            print(f'{name}=FAIL: {type(error).__name__}: {error}')
        else:
            print(f'{name}=PASS')
    if not passed:
        raise SystemExit(1)
    print('STAGE_R2A_SEMANTIC_TESTS_PASS')


if __name__ == '__main__':
    main()
