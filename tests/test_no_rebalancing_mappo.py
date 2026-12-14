import gc
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import run_NoRebalancingMAPPO as nr
import torch
from torch import nn


CUDA_SMOKE = '--cuda-smoke' in sys.argv
if CUDA_SMOKE:
    sys.argv.remove('--cuda-smoke')


class StubCritic(nn.Module):
    def forward(self, state, adj, hidden):
        return state[:, :1], hidden

    get_global_value = forward


class MaskAndReplayTests(unittest.TestCase):
    def setUp(self):
        agent = nr.NoRebalancingPPO.__new__(nr.NoRebalancingPPO)
        agent.action_counts = dict.fromkeys(nr.COUNT_FIELDS, 0)
        agent.agent_num, agent.max_order_num = 4, 100
        agent.env = SimpleNamespace(nodes=[
            SimpleNamespace(fleet_order_num=fleet, idle_driver_num=idle, real_order_num=passengers)
            for fleet, idle, passengers in [(2, 0, 2), (0, 3, 0), (2, 4, 0), (2, 117, 95)]])
        for flag in ('remove_fake_order', 'use_relocation_quota_projection',
                     'report_i2_risk_allocation_diagnostics', 'use_i2_v3_od_quota',
                     'train_quota_allocator', 'use_auxi', 'use_fake_auxi'):
            setattr(agent, flag, False)
        agent.adj, agent.grad_multi, agent.use_regularize = None, 'mean', 'None'
        agent.clip, agent.clip_ratio, agent.ent_factor = True, 0.2, 0.005
        actor = nr.mappo.Actor.__new__(nr.mappo.Actor)
        nn.Module.__init__(actor)
        actor.state_remove, actor.global_emb = '', False
        actor.state_layer, actor.order_layer = nn.Identity(), nn.Identity()
        agent.actor, agent.critic = actor, StubCritic()
        self.agent = agent
        self.state = torch.ones(4, 1)
        self.hidden = torch.zeros(1, 4, 1)
        self.order = torch.full((4, 100, 1), -2.)
        self.order[[0, 2, 3], :2] = 30.  # A masked Fleet logit would otherwise dominate.
        self.order[3, 4] = 5.
        self.order[3, 5] = 3.
        self.base_mask = torch.arange(100) < torch.tensor([5, 1, 3, 99])[:, None]
        self.base_mask[3, [3, 8]] = False  # An infeasible Passenger amidst feasible candidates.
        self.ids = [[(i, j) for j in range(count)] for i, count in enumerate((5, 1, 3, 99))]

    def rollout(self, sample):
        mask = self.agent.mask_fake(self.order, self.base_mask)
        return self.agent.action(self.state, self.order, self.hidden, self.hidden, mask,
                                 self.ids, sample=sample, FM_mode='RLmerge')

    def test_fleet_stay_passenger_padding_and_softmax(self):
        mask = self.agent.mask_fake(self.order, self.base_mask)
        expected = self.base_mask.clone()
        expected[[0, 2, 3], :2] = False
        self.assertTrue(torch.equal(mask, expected))
        self.assertTrue(self.base_mask[3, 0])
        probs, _ = self.agent.actor(self.state, self.order, mask)
        torch.testing.assert_close(probs.sum(-1), torch.ones(4))
        self.assertTrue((probs[~expected] == 0).all())
        self.assertTrue((probs[torch.arange(4), [2, 0, 2, 2]] > 0).all())
        self.assertTrue(torch.isfinite(probs).all())

    def test_original_indices_and_capped_driver_draws(self):
        action, _, _, oldp, active, mask, drawn, _, _, _, ids, _ = self.rollout(sample=False)
        self.assertEqual(drawn.sum(dim=-1).tolist(), [0, 3, 4, 100])
        self.assertEqual(active.tolist(), [False, True, True, True])
        self.assertEqual(ids[:3], [[], [(1, 0)] * 3, [(2, 2)] * 4])
        self.assertEqual(ids[3][:3], [(3, 4), (3, 5), (3, 2)])
        self.assertTrue((action[0] == 2).all())
        self.assertTrue((oldp[~drawn] == 0).all())
        self.assertFalse(mask[3, 1, 4])
        self.assertFalse(mask[3, 2, 5])
        self.assertTrue(mask[3, :, 2].all())
        self.assertEqual(self.agent.action_counts['selected_fleet_actions'], 0)
        self.assertEqual(self.agent.action_counts['selected_stay_actions'], 105)

    def test_replay_probability_and_masked_gradient(self):
        torch.manual_seed(1)
        action, _, _, oldp, active, mask, drawn, entropy, *_ = self.rollout(sample=True)
        candidate = torch.arange(100)
        safe_mask = mask | (~drawn.unsqueeze(-1) & (candidate == action.unsqueeze(-1)))
        order = self.order.clone().requires_grad_()
        probs, _ = self.agent.actor.multi_mask_forward(self.state, order, safe_mask,
                                                       detach_logit_shift=True)
        chosen = probs.gather(-1, action.long().unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(chosen[drawn], oldp[drawn])
        self.assertTrue((probs[~safe_mask] == 0).all())
        data = dict(state=self.state, next_state=self.state, order=order, action=action.long(),
                    advantage=torch.ones(4, 1), oldp=oldp, mask_order=mask,
                    mask_action=drawn, mask_agent=active, mask_entropy=entropy,
                    state_rnn=self.hidden.squeeze(0))
        loss, info = self.agent.compute_loss_actor(data)
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(info['ratio_max'], 0., places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(order.grad).all())
        self.assertTrue((order.grad[~self.agent.mask_fake(self.order, self.base_mask)] == 0).all())
        self.assertGreater(order.grad[3].abs().sum(), 0.)
        for node in self.agent.env.nodes:
            node.idle_driver_num = 0
        action, _, _, oldp, active, mask, drawn, entropy, *_ = self.rollout(sample=False)
        data.update(order=order.detach().requires_grad_(), action=action.long(), oldp=oldp,
                    mask_order=mask, mask_action=drawn, mask_agent=active, mask_entropy=entropy)
        empty_loss, empty_info = self.agent.compute_loss_actor(data)
        empty_loss.backward()
        self.assertEqual(empty_loss.item(), 0.)
        self.assertTrue(all(value == 0 for value in empty_info.values()))


@unittest.skipUnless(CUDA_SMOKE, 'pass --cuda-smoke for five NYC training episodes and two evaluations')
class CudaSmokeTests(unittest.TestCase):
    def test_nyc_rollout_update_and_both_dynamic_checkpoints(self):
        self.assertTrue(torch.cuda.is_available())
        args = nr.get_parameter(['--max_iter', '5', '--train_seed', '0', '--exp_name',
                                 nr.METHOD + '_eng_' + uuid4().hex[:8]])
        env, agent, device = nr.build(args)
        nr.configure_output(args)
        path = Path(args.log_dir)
        print('ENGINEERING_OUTPUT', path, flush=True)
        agent.logs = nr.mappo.logfile.logs(args.log_dir, args)
        self.assertIs(type(agent.actor), nr.mappo.Actor)
        self.assertIs(type(agent.critic), nr.mappo.Critic)
        self.assertIs(type(agent.buffer), nr.mappo.Replay_buffer)
        self.assertTrue(args.global_share and args.use_valuenorm and args.use_DGCN)
        self.assertFalse(any(getattr(args, key) for key in nr.DISABLED))
        initial = [{key: value.detach().cpu().clone() for key, value in net.named_parameters()}
                   for net in (agent.actor, agent.critic)]
        action_fn, push_fn = agent.action, agent.buffer.push
        checked_steps = replay_probes = 0
        last_action = None

        def check_action(state, order, hidden_actor, hidden_critic, mask, order_idx, *rest, **kwargs):
            nonlocal last_action, replay_probes
            last_action = result = action_fn(state, order, hidden_actor, hidden_critic,
                                             mask, order_idx, *rest, **kwargs)
            action, value, _, oldp, _, available, drawn = result[:7]
            self.assertTrue(torch.isfinite(value).all())
            self.assertTrue((torch.isfinite(oldp[drawn]) & (oldp[drawn] > 0)).all())
            self.assertTrue(available.gather(-1, action.long().unsqueeze(-1)).squeeze(-1)[drawn].all())
            if checked_steps % 144 == 0:
                with torch.no_grad():
                    candidate = torch.arange(agent.max_order_num)
                    safe = available | (~drawn.unsqueeze(-1) & (candidate == action.unsqueeze(-1)))
                    probs, _ = agent.actor.multi_mask_forward(
                        state.to(device), order.to(device), safe.to(device), agent.adj,
                        hidden_actor.to(device), detach_logit_shift=True)
                    proposed = probs.cpu().gather(-1, action.long().unsqueeze(-1)).squeeze(-1)
                    torch.testing.assert_close(proposed[drawn], oldp[drawn], rtol=2e-5, atol=1e-7)
                    self.assertTrue((probs.cpu()[~safe] == 0).all())
                replay_probes += 1
            return result

        def check_push(state, next_state, order, action, reward, value, value_global, oldp,
                       mask, drawn, active, entropy, *rnn, **kwargs):
            nonlocal checked_steps
            expected = torch.tensor([node.gmv for node in env.nodes], dtype=torch.float32)[:, None] / 5
            self.assertTrue(torch.equal(reward, expected))
            torch.testing.assert_close(reward.sum(dtype=torch.float64) * 5,
                                       torch.tensor(env.gmv, dtype=torch.float64))
            self.assertTrue(torch.equal(mask, last_action[5]))
            self.assertTrue(torch.equal(oldp, last_action[3]))
            ptr = agent.buffer.ptr
            push_fn(state, next_state, order, action, reward, value, value_global,
                    oldp, mask, drawn, active, entropy, *rnn, **kwargs)
            self.assertTrue(torch.equal(agent.buffer.mask_order_pool[:, ptr], mask))
            self.assertTrue(torch.equal(agent.buffer.oldp_pool[:, ptr], oldp))
            self.assertTrue(torch.equal(agent.buffer.action_pool[:, ptr], action))
            checked_steps += 1

        def check_gradient(optimizer, _positional, _kwargs):
            grads = [param.grad for group in optimizer.param_groups for param in group['params']
                     if param.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(torch.stack([torch.isfinite(grad).all() for grad in grads]).all())

        agent.action, agent.buffer.push = check_action, check_push
        for optimizer in (agent.actor_optimizer, agent.critic_optimizer):
            optimizer.register_step_pre_hook(check_gradient)
        with nr.mappo.SummaryWriter(args.log_dir) as writer:
            add_scalar = writer.add_scalar

            def finite_scalar(tag, value, *rest, **kwargs):
                self.assertTrue(math.isfinite(float(value)), tag)
                add_scalar(tag, value, *rest, **kwargs)

            writer.add_scalar = finite_scalar
            nr.mappo.train(env, agent, writer=writer, args=args, device=device)
        self.assertEqual((checked_steps, replay_probes, agent.step), (720, 5, 1))
        self.assertEqual((agent.dispatch_steps, len(agent.episode_counts)), (720, 5))
        for day in agent.episode_counts:
            self.assertEqual((day['selected_fleet_actions'], day['executed_fleet_actions']), (0, 0))
            self.assertGreater(day['executed_passenger_matches'], 0)
            self.assertGreater(day['selected_stay_actions'], 0)
        print('ENGINEERING_TRAIN_COUNTS', agent.episode_counts, flush=True)
        for net, initial_parameters in zip((agent.actor, agent.critic), initial):
            self.assertTrue(any(not torch.equal(initial_parameters[key], value.detach().cpu())
                                for key, value in net.named_parameters()))
        for checkpoint in ('Best.pkl', 'Latest.pkl'):
            saved = torch.load(path / checkpoint, map_location='cpu', weights_only=True)
            self.assertEqual(saved['method'], nr.METHOD)
            self.assertEqual(set(saved), {'method', 'step', 'actor net', 'critic net',
                                          'actor optimizer', 'critic optimizer'})
            self.assertTrue(all(torch.isfinite(value).all() for key in ('actor net', 'critic net')
                                for value in saved[key].values()))
        self.assertEqual(saved['step'], 1)

        # Simulate a foreign checkpoint inside a directory with valid NR settings.
        foreign = path / 'Foreign.pkl'
        for marker in (None, 'FR-MAPPO'):
            nr.mappo.PPO.save_param(agent, str(path), 'Foreign', checkpoint_method=marker)
            with self.assertRaisesRegex(ValueError, 'Checkpoint method'):
                agent.load_param(foreign)
        foreign.unlink()
        agent.action, agent.buffer.push = action_fn, push_fn
        del agent, env, action_fn, push_fn, check_action, check_push, optimizer, net, saved
        gc.collect()
        torch.cuda.empty_cache()

        for checkpoint in ('Best.pkl', 'Latest.pkl'):
            command = ['--mode', 'test', '--model_dir', str(path / checkpoint),
                       '--dynamic_env', '--test_iter', '1', '--test_seed', '246815']
            nr.main(command)
            log = path / 'test' / (Path(checkpoint).stem.lower() + '.log')
            results = log.read_text(encoding='utf-8').splitlines()
            summary = next(line for line in results if line.startswith('summary '))
            metrics = dict(field.split('=') for field in summary.split()[1:])
            self.assertTrue({'gmv_mean', 'gmv_std', 'orr_mean', 'orr_std', 'regional_service_p10',
                             'regional_service_worst10_mean', 'tail_service_cvar', 'tail_risk_mean',
                             'tail_risk_max', 'tail_violation_rate'} <= metrics.keys())
            self.assertTrue(all(math.isfinite(float(value)) for value in metrics.values()))
            counts = dict(field.split('=') for field in results[-1].split()[1:])
            self.assertEqual((counts['selected_fleet_actions'], counts['executed_fleet_actions']), ('0', '0'))
            self.assertGreater(int(counts['executed_passenger_matches']), 0)
            self.assertGreater(int(counts['selected_stay_actions']), 0)
            next_test = nr.get_parameter(command)
            nr.configure_output(next_test)
            self.assertNotEqual(Path(next_test.test_log_path), log)
            self.assertEqual(log.read_text(encoding='utf-8').splitlines(), results)


if __name__ == '__main__':
    unittest.main()
