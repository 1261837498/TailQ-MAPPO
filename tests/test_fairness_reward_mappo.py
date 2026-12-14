import contextlib
import gc
import hashlib
import io
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import run_FairnessRewardMAPPO as fr


mappo = fr.mappo
torch = mappo.torch
CUDA_SMOKE = '--cuda-smoke' in sys.argv
if CUDA_SMOKE:
    sys.argv.remove('--cuda-smoke')


class RewardTests(unittest.TestCase):
    def test_city_penalty_and_identity(self):
        for regions in (3, 143):
            original = torch.linspace(0, 5, regions).reshape(regions, 1)
            unchanged = original.clone()
            self.assertIs(fr.shape_reward(original, 0.4, 0), original)
            self.assertIs(fr.shape_reward(original, 0, 30), original)
            shaped = fr.shape_reward(original, 0.4, 30)
            self.assertEqual(shaped.shape, original.shape)
            self.assertEqual(shaped.dtype, original.dtype)
            self.assertTrue(torch.all(shaped < original))
            self.assertTrue(torch.equal(original, unchanged))
            torch.testing.assert_close(shaped.sum(dtype=torch.float64),
                                       original.sum(dtype=torch.float64) - 12, rtol=0, atol=3e-5)

    def test_shared_reward_and_gae_target(self):
        buffer = object.__new__(mappo.Replay_buffer)
        buffer.global_share = True
        buffer.agent_num = 3
        buffer.gamma, buffer.lam = 0.97, 0.95
        buffer.use_GAEreturn = True
        buffer.coop_reward_mode = 'released_scope'
        buffer.value_local_normalizer = None
        buffer.path_start_idx, buffer.ptr = 0, 2
        for key in ('value_local', 'value_local_td', 'next_value_local_td', 'advantage_local', 'return_local'):
            setattr(buffer, key + '_pool', torch.zeros(3, 2, 1))
        original = torch.tensor([[[3.0], [4.0]], [[5.0], [6.0]], [[7.0], [8.0]]])
        buffer.reward_pool = torch.stack([fr.shape_reward(original[:, 0], 0.3, 10),
                                          fr.shape_reward(original[:, 1], 0.0, 10)], dim=1)
        buffer.finish_path_local(torch.zeros(3, 1))
        expected = torch.tensor([[[12.0 + 0.97 * 0.95 * 18.0], [18.0]]]).expand(3, -1, -1)
        torch.testing.assert_close(buffer.return_local_pool, expected)
        torch.testing.assert_close(buffer.advantage_local_pool, expected)

    def test_configuration_rejects_invalid_options(self):
        for argv in ([], ['--fairness_reward_weight', '-1'], ['--fairness_reward_weight', 'inf'],
                     ['--fairness_reward_weight', 'nan'], ['--fairness_reward_weigh', '30'],
                     ['--fairness_reward_weight', '30', '--use_tail_service_constraint'],
                     ['--fairness_reward_weight', '30', '--test_output_dir', 'forbidden'],
                     ['--fairness_reward_weight', '30', '--dynamic_env'],
                     ['--fairness_reward_weight', '30', '--exp_name', '../escape']):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as rejected:
                    fr.get_parameter(argv)
                self.assertEqual(rejected.exception.code, 2)
        args = fr.get_parameter(['--fairness_reward_weight', '0'])
        self.assertTrue(args.fairness_reward_equivalence)
        self.assertTrue(all(not getattr(args, flag) for flag in fr.DISABLED))
        self.assertFalse(args.tail_use_cost_critic or args.tail_use_dual)
        self.assertEqual({key: getattr(args, key) for key in fr.TAIL_CONFIG}, fr.TAIL_CONFIG)


def tensor_digest(digest, tensor):
    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())


def model_digest(agent):
    digest = hashlib.sha256()
    for module in (agent.actor, agent.critic):
        for tensor in module.state_dict().values():
            tensor_digest(digest, tensor)
    return digest.hexdigest()


@unittest.skipUnless(CUDA_SMOKE, 'pass --cuda-smoke to opt in to three five-episode NYC rolls')
class CudaSmokeTests(unittest.TestCase):
    def run_training(self, kind, weight, run_id):
        baseline = kind == 'baseline'
        name = 'FRMAPPO_eng_{}_{}'.format(kind, run_id)
        command = ['--max_iter', '5', '--exp_name', name]
        if baseline:
            args = mappo.get_parameter(command, configure_output=False)
        else:
            command += ['--fairness_reward_weight', str(weight)]
            args = fr.get_parameter(command)
        env, agent, device = fr.build(args)
        self.assertIsNone(agent.cost_critic)
        self.assertIsNone(agent.cost_critic_optimizer)
        self.assertIsNone(agent.quota_allocator)
        self.assertIsNone(agent.quota_allocator_optimizer)
        self.assertFalse(hasattr(agent.buffer, 'risk_cost_pool'))
        self.assertFalse(any(getattr(args, flag) for flag in fr.DISABLED))

        fr.configure_output(args, command)
        path = Path(args.log_dir)
        print('ENGINEERING RUN {}'.format(path), flush=True)
        agent.logs = mappo.logfile.logs(args.log_dir, args)
        initial = model_digest(agent)
        traces = {key: hashlib.sha256() for key in ('action', 'raw', 'reward', 'target')}
        targets = []
        steps = updates = 0
        risk_sum = penalty_sum = 0.0
        risk_tracker = None
        action_fn, push_fn, update_fn = agent.action, agent.buffer.push, agent.update
        finish_fn = agent.buffer.finish_path_local
        read_fn = agent.buffer.get
        active_scalars = {'train actor loss', 'train critic local loss', 'train entropy'}
        finite_scalar_tags = set()

        def check_action(*positional, **kwargs):
            self.assertIsNone(kwargs['risk_features'])
            result = action_fn(*positional, **kwargs)
            action, values, _, probs, _, available, drawn = result[:7]
            self.assertTrue(bool((torch.isfinite(values)).all()))
            self.assertTrue(bool((torch.isfinite(probs[drawn]) & (probs[drawn] > 0)).all()))
            selected = action[drawn].long()
            self.assertTrue(bool(((selected >= 0) & (selected < agent.max_order_num)).all()))
            self.assertTrue(bool(available[drawn].gather(1, selected[:, None]).all()))
            tensor_digest(traces['action'], action)
            tensor_digest(traces['action'], drawn)
            tensor_digest(traces['action'], available)
            traces['action'].update(repr(result[10]).encode('utf-8'))
            return result

        def check_push(state, next_state, order, action, reward, *transition, **kwargs):
            nonlocal steps, risk_tracker, risk_sum, penalty_sum
            self.assertIsNone(kwargs.get('risk_cost'))
            self.assertIsNone(kwargs.get('allocator_transition'))
            if steps % args.TIME_LEN == 0 and not baseline:
                risk_tracker = mappo.TailServiceTracker(args)
            risk = (0.0 if baseline else risk_tracker.observe(env.last_active_real_demand,
                                                             env.last_new_real_orders,
                                                             env.last_served_orders)['risk'])
            gmv = env.gmv
            raw = torch.tensor([node.gmv for node in env.nodes], dtype=torch.float32)
            original = raw[:, None] / args.reward_scale
            self.assertEqual(tuple(reward.shape), (143, 1))
            self.assertTrue(bool(torch.isfinite(reward).all()))
            self.assertAlmostEqual(raw.sum(dtype=torch.float64).item(), gmv, delta=3e-3)
            if not weight:
                self.assertTrue(torch.equal(reward, original))
            else:
                torch.testing.assert_close(reward, original - (weight * risk / len(env.nodes)), rtol=0, atol=1e-6)
            expected_sum = original.sum(dtype=torch.float64).item() - weight * risk
            self.assertAlmostEqual(reward.sum(dtype=torch.float64).item(), expected_sum, delta=3e-5)
            ptr = agent.buffer.ptr
            push_fn(state, next_state, order, action, reward, *transition, **kwargs)
            self.assertTrue(torch.equal(agent.buffer.reward_pool[:, ptr], reward))
            self.assertEqual(gmv, env.gmv)
            self.assertTrue(torch.equal(raw, torch.tensor([node.gmv for node in env.nodes], dtype=torch.float32)))
            tensor_digest(traces['raw'], raw)
            traces['raw'].update(repr(gmv).encode('utf-8'))
            tensor_digest(traces['reward'], reward)
            risk_sum += risk
            penalty_sum += weight * risk
            steps += 1

        def check_finish(last_value):
            buffer = agent.buffer
            indices = slice(buffer.path_start_idx, buffer.ptr)
            values = torch.cat((buffer.value_local_pool[:, indices], last_value[:, None]), dim=1)
            values = buffer.value_local_normalizer.denormalize(values)
            rewards = buffer.reward_pool[:, indices].sum(dim=0, keepdim=True)
            gae = rewards + buffer.gamma * values[:, 1:] - values[:, :-1]
            for index in range(gae.shape[1] - 2, -1, -1):
                gae[:, index] += buffer.gamma * buffer.lam * gae[:, index + 1]
            finish_fn(last_value)
            result = buffer.return_local_pool[:, indices]
            torch.testing.assert_close(result, gae + values[:, :-1])
            self.assertTrue(bool(torch.isfinite(result).all()))
            tensor_digest(traces['target'], result)
            targets.append(result.clone())

        def check_read(device):
            buffer = agent.buffer
            expected = buffer.condition_reshape(buffer.return_local_pool[:, :buffer.ptr],
                                                (-1, buffer.local_value_dim), buffer.critic_decen)
            result = read_fn(device)
            self.assertTrue(torch.equal(result['ret_local'].cpu(), expected))
            return result

        def check_update(*positional, **kwargs):
            nonlocal updates
            result = update_fn(*positional, **kwargs)
            updates += 1
            return result

        def finite_gradients(optimizer, positional, kwargs):
            grads = [param.grad for group in optimizer.param_groups for param in group['params']
                     if param.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(bool(torch.stack([torch.isfinite(grad).all() for grad in grads]).all()))

        def check_scalar(tag, value, global_step=None):
            if tag in active_scalars or tag.startswith('fr/'):
                self.assertTrue(math.isfinite(float(value)), tag)
                finite_scalar_tags.add(tag)
            write_scalar(tag, value, global_step=global_step)

        agent.action, agent.buffer.push, agent.update = check_action, check_push, check_update
        agent.buffer.finish_path_local, agent.buffer.get = check_finish, check_read
        handles = [optimizer.register_step_pre_hook(finite_gradients)
                   for optimizer in (agent.actor_optimizer, agent.critic_optimizer)]
        try:
            with mappo.SummaryWriter(args.log_dir) as writer:
                write_scalar = writer.add_scalar
                writer.add_scalar = check_scalar
                if baseline:
                    mappo.train(env, agent, writer=writer, args=args, device=device)
                else:
                    fr.train(env, agent, args, device, writer)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(steps, 720)
        self.assertEqual(updates, 1)
        self.assertTrue(active_scalars <= finite_scalar_tags)
        if weight:
            self.assertGreater(risk_sum, 0)
            self.assertGreater(penalty_sum, 0)
            self.assertIn('fr/fairness_penalty_sum', finite_scalar_tags)
        final = model_digest(agent)
        self.assertNotEqual(initial, final)
        result = (initial, {key: digest.hexdigest() for key, digest in traces.items()}, final)
        print('ENGINEERING TRACE {} steps={} updates={} risk_sum={:.6f} penalty_sum={:.6f} {}'.format(
            kind, steps, updates, risk_sum, penalty_sum, result), flush=True)
        for filename in ('Best.pkl', 'Latest.pkl'):
            state = torch.load(path / filename, map_location='cpu', weights_only=True)
            self.assertTrue({'actor net', 'critic net', 'actor optimizer', 'critic optimizer'} <= state.keys())
            self.assertFalse(any('cost' in key or 'quota' in key for key in state))
            self.assertTrue(all(bool(torch.isfinite(tensor).all()) for key in ('actor net', 'critic net')
                                for tensor in state[key].values()))
            agent.load_param(path / filename)
        self.assertEqual(model_digest(agent), final)
        return path, result, torch.cat(targets, dim=1), {key: state[key] for key in ('actor net', 'critic net')}

    def test_real_nyc_rollouts_and_checkpoint_evaluation(self):
        self.assertTrue(torch.cuda.is_available(), 'requires working CUDA')
        run_id = uuid4().hex[:8]
        _, baseline, baseline_target, baseline_nets = self.run_training('baseline', 0, run_id)
        gc.collect()
        torch.cuda.empty_cache()
        _, zero, zero_target, zero_nets = self.run_training('zero', 0, run_id)
        self.assertEqual(zero[0], baseline[0])
        for key in ('action', 'raw', 'reward'):
            self.assertEqual(zero[1][key], baseline[1][key])
        target_delta = (zero_target - baseline_target).abs().max().item()
        torch.testing.assert_close(zero_target, baseline_target, rtol=0, atol=5e-4)
        print('ZERO CONTROL target_max_abs={:.9g}'.format(target_delta), flush=True)
        for network in ('actor net', 'critic net'):
            base_state, zero_state = baseline_nets[network], zero_nets[network]
            self.assertEqual(base_state.keys(), zero_state.keys())
            delta = max((zero_state[key] - base_state[key]).abs().max().item() for key in base_state)
            for key in base_state:
                torch.testing.assert_close(zero_state[key], base_state[key], rtol=0, atol=1e-4)
            print('ZERO CONTROL {} param_max_abs={:.9g}'.format(network, delta), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        path, positive, _, _ = self.run_training('positive', 30, run_id)
        self.assertEqual(positive[0], baseline[0])
        self.assertEqual(positive[1]['action'], baseline[1]['action'])
        self.assertEqual(positive[1]['raw'], baseline[1]['raw'])
        self.assertNotEqual(positive[1]['reward'], baseline[1]['reward'])
        self.assertNotEqual(positive[1]['target'], baseline[1]['target'])
        self.assertNotEqual(positive[2], baseline[2])
        gc.collect()
        torch.cuda.empty_cache()
        command = ['--mode', 'test', '--model_dir', str(path / 'Best.pkl'), '--dynamic_env', '--test_iter', '1']
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                fr.get_parameter(command + ['--fairness_reward_weight', '10'])
        self.assertFalse((path / 'test').exists())
        self.assertEqual(fr.get_parameter(command).fairness_reward_weight, 30)
        fr.main(command)
        summary = (path / 'test' / 'best.log').read_text().splitlines()[-1].split()
        self.assertEqual(summary[0], 'summary')
        metrics = dict(field.split('=') for field in summary[1:])
        self.assertTrue({'gmv_mean', 'gmv_std', 'orr_mean', 'orr_std', 'regional_service_p10',
                         'regional_service_worst10_mean', 'tail_service_cvar', 'tail_risk_mean',
                         'tail_risk_max', 'tail_violation_rate'} <= metrics.keys())
        self.assertTrue(all(math.isfinite(float(value)) for value in metrics.values()))


if __name__ == '__main__':
    unittest.main()
