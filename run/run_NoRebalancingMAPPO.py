import argparse
import json
import math
from pathlib import Path
import re
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import run_MAPPO as mappo
import torch


METHOD = 'MAPPO_NoRebalancing'
LOG_ROOT = mappo.PROJECT_ROOT / 'logs' / 'synthetic' / 'grid143'
COUNT_FIELDS = ('selected_fleet_actions', 'executed_fleet_actions',
                'executed_passenger_matches', 'selected_stay_actions')
DISABLED = ('use_tail_service_constraint', 'tail_use_cost_critic', 'tail_use_dual',
            'use_relocation_quota_projection', 'use_learned_quota_allocator',
            'use_risk_aware_quota_allocator', 'use_stochastic_quota_allocator',
            'use_i2_v3_od_quota', 'use_counterfactual_credit', 'use_dynamic_graph')
TAIL_CONFIG = dict(tail_service_window=9, tail_service_target=0.60,
                   tail_service_min_requests=5, tail_service_cvar_alpha=0.90,
                   tail_use_cvar=True, tail_service_budget=0.36)


class NoRebalancingPPO(mappo.PPO):
    def __init__(self, env, args, device, *, build_buffer=True):
        super().__init__(env, args, device, build_buffer=build_buffer)
        self.action_counts = dict.fromkeys(COUNT_FIELDS, 0)
        self.episode_counts = []
        self.dispatch_steps = 0

    def mask_fake(self, order, mask):
        base_mask = super().mask_fake(order, mask)
        stay = torch.tensor([node.fleet_order_num for node in self.env.nodes],
                            device=base_mask.device)
        if (stay >= base_mask.shape[1]).any() or not base_mask.gather(1, stay[:, None]).all():
            raise RuntimeError('NoRebalancing requires a valid Stay candidate in every region')
        candidates = torch.arange(base_mask.shape[1], device=base_mask.device)
        return base_mask & (candidates >= stay[:, None])

    def action(self, *args, **kwargs):
        result = super().action(*args, **kwargs, preserve_candidate_indices=True)
        action, mask_action = result[0], result[6]
        stay = torch.tensor([node.fleet_order_num for node in self.env.nodes])[:, None]
        selected_fleet = int(((action < stay) & mask_action).sum().item())
        self.action_counts['selected_fleet_actions'] += selected_fleet
        self.action_counts['selected_stay_actions'] += int(((action == stay) & mask_action).sum().item())
        if selected_fleet:
            raise RuntimeError('NoRebalancing selected a Fleet action')
        return result

    def record_dispatch(self, served_drivers):
        # Observe assigned orders before env.step advances time and completes one-step trips.
        drivers = (self.env.drivers[driver_id] for _, driver_id in served_drivers)
        executed_fleet = sum(driver.onservice and driver.order.get_service_type() > 0
                             for driver in drivers)
        self.action_counts['executed_fleet_actions'] += executed_fleet
        self.action_counts['executed_passenger_matches'] += int(self.env.last_served_orders.sum())
        if executed_fleet:
            raise RuntimeError('NoRebalancing executed a Fleet action')
        self.dispatch_steps += 1
        if self.dispatch_steps % self.args.TIME_LEN == 0:
            self.episode_counts.append(self.action_counts)
            self.action_counts = dict.fromkeys(COUNT_FIELDS, 0)

    def compute_loss_actor(self, data):
        return super().compute_loss_actor(data, strict_action_mask=True)

    def save_param(self, save_dir, save_name='param'):
        super().save_param(save_dir, save_name, checkpoint_method=METHOD)

    def load_param(self, load_dir, resume=False):
        super().load_param(load_dir, resume=resume, checkpoint_method=METHOD)


def get_parameter(argv=None):
    parser = argparse.ArgumentParser(description='NYC Grid143 MAPPO without Fleet rebalancing',
                                     allow_abbrev=False)
    parser.add_argument('--mode', choices=('train', 'test'), default='train')
    parser.add_argument('--city', choices=('nyc',), default='nyc')
    parser.add_argument('--driver_num', type=int, default=2000)
    parser.add_argument('--feature_normal', type=int, choices=(2,), default=2)
    parser.add_argument('--od_edge_threshold', type=float, default=30)
    parser.add_argument('--env_seed', type=int, default=326)
    parser.add_argument('--train_seed', type=int)
    parser.add_argument('--max_iter', type=int, default=3000)
    parser.add_argument('--exp_name')
    parser.add_argument('--model_dir', type=Path)
    parser.add_argument('--dynamic_env', action='store_true')
    parser.add_argument('--test_iter', type=int, default=5)
    parser.add_argument('--test_seed', type=int, default=1314520)
    cli = parser.parse_args(argv)
    if (min(cli.max_iter, cli.test_iter, cli.driver_num) < 1
            or not math.isfinite(cli.od_edge_threshold) or cli.od_edge_threshold < 0
            or not 0 <= cli.env_seed * 1000 <= mappo.UINT32_MASK
            or not 0 <= cli.test_seed <= cli.test_seed + cli.test_iter - 1 <= mappo.UINT32_MASK):
        parser.error('Invalid episode count, fleet size, OD threshold or simulator seed')

    if cli.mode == 'train':
        if cli.dynamic_env or cli.model_dir is not None:
            parser.error('training starts fresh in the static environment')
        cli.train_seed = 0 if cli.train_seed is None else cli.train_seed
        if cli.exp_name is None:
            cli.exp_name = '{}_s{}'.format(METHOD, cli.train_seed)
        if not re.fullmatch(METHOD + r'_[A-Za-z0-9][A-Za-z0-9_.-]*', cli.exp_name):
            parser.error('--exp_name must be a single directory name beginning with ' + METHOD + '_')
    else:
        if cli.model_dir is None or cli.exp_name is not None:
            parser.error('testing requires --model_dir and does not accept --exp_name')
        checkpoint = (mappo.PROJECT_ROOT / cli.model_dir.expanduser()).resolve()
        if (checkpoint.parent.parent != LOG_ROOT.resolve()
                or not checkpoint.parent.name.startswith(METHOD + '_')
                or checkpoint.suffix != '.pkl' or not checkpoint.is_file()):
            parser.error('--model_dir must reference an existing {} checkpoint'.format(METHOD))
        cli.model_dir = checkpoint
        try:
            config = json.loads(checkpoint.with_name('args.json').read_text(encoding='utf-8'))
            if (not isinstance(config, dict) or config.get('method') != METHOD
                    or config.get('no_rebalancing') is not True or config.get('mode') != 'train'
                    or type(config.get('train_seed')) is not int):
                raise ValueError('expected a MAPPO-NoRebalancing training configuration')
        except (OSError, ValueError) as error:
            parser.error('invalid checkpoint args.json: {}'.format(error))
        if cli.train_seed is None:
            cli.train_seed = config['train_seed']
    if not 0 <= cli.train_seed <= mappo.UINT32_MASK:
        parser.error('--train_seed must be a uint32')

    shared_argv = ['--{}={}'.format(key, value) for key, value in vars(cli).items()
                   if value is not None and key != 'dynamic_env']
    if cli.dynamic_env:
        shared_argv.append('--dynamic_env')
    if cli.mode == 'test':
        shared_argv.append('--report_tail_service_metrics')
    args = mappo.get_parameter(shared_argv, configure_output=False)
    vars(args).update(TAIL_CONFIG, method=METHOD, no_rebalancing=True,
                      tail_use_cost_critic=False, tail_use_dual=False, writer_logs=not args.test)
    if (any(getattr(args, flag) for flag in DISABLED) or args.FM_mode != 'RLmerge'
            or args.remove_fake_order or args.global_emb or not args.global_share
            or args.meta_choose != 0 or args.return_scale or args.ORR_reward or args.reward_scale != 5
            or not args.use_DGCN or args.max_order_num != 100):
        parser.error('canonical MAPPO configuration is incompatible with NoRebalancing')
    if args.test:
        matched = ('city', 'grid_num', 'driver_num', 'feature_normal', 'od_edge_threshold',
                   'env_seed', 'train_seed', 'reward_scale', 'global_share', 'meta_choose',
                   'max_order_num', 'use_DGCN', 'FM_mode', *TAIL_CONFIG, *DISABLED)
        mismatches = [key for key in matched if config.get(key) != getattr(args, key)]
        if config.get('dynamic_env') is not False:
            mismatches.append('dynamic_env')
        if mismatches:
            parser.error('checkpoint configuration mismatch: ' + ', '.join(mismatches))
    return args


def configure_output(args):
    if args.test:
        checkpoint = Path(args.model_dir)
        test_dir = checkpoint.parent / 'test'
        if test_dir.resolve() != test_dir:
            raise ValueError('test directory must stay with its checkpoint')
        test_dir.mkdir(exist_ok=True)
        log_path = test_dir / (checkpoint.stem.lower() + '.log')
        while log_path.exists():
            log_path = test_dir / '{}_{}.log'.format(checkpoint.stem.lower(), uuid4().hex[:8])
        args.log_dir, args.test_log_path = str(checkpoint.parent), str(log_path)
        return

    log_dir = LOG_ROOT / args.exp_name
    while True:
        try:
            log_dir.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            log_dir = LOG_ROOT / '{}_{}'.format(args.exp_name, uuid4().hex[:8])
    args.log_dir, args.test_log_path = str(log_dir), None
    (log_dir / 'setting.txt').write_text(''.join('{} : {}\n'.format(key, value)
                                               for key, value in vars(args).items()), encoding='utf-8')
    (log_dir / 'args.json').write_text(json.dumps(vars(args), indent=2, sort_keys=True) + '\n',
                                      encoding='utf-8')
    (log_dir / 'train.log').touch(exist_ok=False)


def build(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required by the released MAPPO DGCN')
    device = torch.device('cuda')
    env, _, _, _, grid_num = mappo.load_envs_NYU143(driver_num=args.driver_num)
    if grid_num != args.grid_num or len(env.nodes) != grid_num:
        raise RuntimeError('Unexpected NYC Grid143 geometry')
    env.fleet_help = True
    agent = NoRebalancingPPO(env, args, device, build_buffer=not args.test)
    agent.move_device(device)
    dispatch = env.step_assign_order_broadcast_neighbor_reward_update

    def observed_dispatch(*dispatch_args, **dispatch_kwargs):
        served_drivers, rewards = dispatch(*dispatch_args, **dispatch_kwargs)
        agent.record_dispatch(served_drivers)
        return served_drivers, rewards

    env.step_assign_order_broadcast_neighbor_reward_update = observed_dispatch
    return env, agent, device


def evaluate(env, agent, args, device):
    mappo.test(env, agent, args=args, device=device)
    totals = {key: sum(day[key] for day in agent.episode_counts) for key in COUNT_FIELDS}
    summary = 'EVAL_NO_REBALANCING ' + ' '.join('{}={}'.format(key, value)
                                               for key, value in totals.items())
    with open(args.test_log_path, 'a', encoding='utf-8') as log:
        for episode, day in enumerate(agent.episode_counts):
            log.write('nr_episode={} '.format(episode) + ' '.join(
                '{}={}'.format(key, value) for key, value in day.items()) + '\n')
        log.write(summary + '\n')
    print(summary)


def main(argv=None):
    args = get_parameter(argv)
    env, agent, device = build(args)
    if args.test:
        agent.load_param(args.model_dir)
        configure_output(args)
        print('{} test_log={}'.format(METHOD, args.test_log_path))
        evaluate(env, agent, args, device)
    else:
        configure_output(args)
        print('{} log_dir={}'.format(METHOD, args.log_dir))
        agent.logs = mappo.logfile.logs(args.log_dir, args)
        with mappo.SummaryWriter(args.log_dir) as writer:
            mappo.train(env, agent, writer=writer, args=args, device=device)


if __name__ == '__main__':
    main()
