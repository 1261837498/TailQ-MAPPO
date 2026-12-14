import argparse
import json
import math
import re
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import run_MAPPO as mappo
from run.run_mdp import (add_comparison_city_arguments, add_tail_evaluation_arguments,
                         configure_comparison_city, load_comparison_env, mappo_comparison_test)


METHOD = 'FR-MAPPO'
LOG_ROOT = mappo.PROJECT_ROOT / 'logs' / 'synthetic' / 'grid143'
TAIL_CONFIG = dict(tail_service_window=9, tail_service_target=0.60,
                   tail_service_min_requests=5, tail_service_cvar_alpha=0.90,
                   tail_use_cvar=True, tail_service_budget=0.36,
                   tail_use_cost_critic=False, tail_use_dual=False)
DISABLED = ('use_tail_service_constraint', 'use_relocation_quota_projection',
            'use_learned_quota_allocator', 'use_risk_aware_quota_allocator',
            'use_stochastic_quota_allocator', 'use_i2_v3_od_quota',
            'use_counterfactual_credit', 'use_dynamic_graph')


def weight_value(value):
    try:
        weight = float(value)
    except (TypeError, ValueError, OverflowError):
        weight = math.nan
    if isinstance(value, bool) or not math.isfinite(weight) or weight < 0:
        raise argparse.ArgumentTypeError('fairness reward weight must be finite and nonnegative')
    return weight


def shape_reward(reward, risk, weight):
    if weight == 0 or risk == 0:
        return reward
    penalty = weight * risk
    if penalty > mappo.torch.finfo(reward.dtype).max:
        raise FloatingPointError('city fairness penalty exceeds the reward tensor dtype')
    return reward - penalty / reward.shape[0]


class FairnessRewardRollout:
    def __init__(self, env, buffer, args, writer):
        self.env = env
        self.push_reward = buffer.push
        self.args = args
        self.writer = writer
        self.reset_episode()

    def reset_episode(self):
        self.tracker = mappo.TailServiceTracker(self.args)
        self.original_sum = self.shaped_sum = self.penalty_sum = 0.0

    def push(self, state, next_state, order, action, reward, *transition, **kwargs):
        risk = self.tracker.observe(self.env.last_active_real_demand,
                                    self.env.last_new_real_orders,
                                    self.env.last_served_orders)['risk']
        weight = self.args.fairness_reward_weight
        shaped = shape_reward(reward, risk, weight)
        self.original_sum += reward.sum(dtype=mappo.torch.float64).item()
        self.shaped_sum += shaped.sum(dtype=mappo.torch.float64).item()
        self.penalty_sum += weight * risk
        return self.push_reward(state, next_state, order, action, shaped, *transition, **kwargs)

    def add_scalar(self, tag, scalar_value, global_step):
        self.writer.add_scalar(tag, scalar_value, global_step)
        if tag == 'train GMV':
            for name, value in (
                ('original_city_reward_sum', self.original_sum),
                ('shaped_city_reward_sum', self.shaped_sum),
                ('fairness_penalty_sum', self.penalty_sum),
                ('fairness_reward_weight', self.args.fairness_reward_weight),
            ):
                self.writer.add_scalar('fr/' + name, value, global_step)
            self.reset_episode()


def get_parameter(argv):
    parser = argparse.ArgumentParser(description='Fairness-Reward MAPPO', allow_abbrev=False)
    parser.add_argument('--mode', choices=('train', 'test'), default='train')
    add_comparison_city_arguments(parser)
    parser.add_argument('--exp_name')
    parser.add_argument('--model_dir')
    parser.add_argument('--feature_normal', type=int, choices=(2,), default=2)
    parser.add_argument('--od_edge_threshold', type=float, default=30)
    parser.add_argument('--env_seed', type=int, default=326)
    parser.add_argument('--train_seed', type=int)
    parser.add_argument('--max_iter', type=int, default=3000)
    parser.add_argument('--dynamic_env', action='store_true')
    parser.add_argument('--test_iter', type=int, default=5)
    parser.add_argument('--test_seed', type=int, default=1314520)
    add_tail_evaluation_arguments(parser, use_defaults=False)
    parser.add_argument('--fairness_reward_weight', type=weight_value,
                        help='Required for training; 0 is an equivalence control; test defaults to the saved value')
    cli = parser.parse_args(argv)
    weight = cli.fairness_reward_weight
    if cli.max_iter < 1 or cli.test_iter < 1 or not math.isfinite(cli.od_edge_threshold):
        parser.error('episode counts must be positive and OD threshold must be finite')
    cli.TIME_LEN = 144
    try:
        configure_comparison_city(cli, test=cli.mode == 'test')
    except (OSError, ValueError) as error:
        parser.error(str(error))
    log_root = LOG_ROOT.with_name(f'grid{cli.grid_num}')
    report_args = [f'--{key}={getattr(cli, key)}' for key in TAIL_CONFIG
                   if getattr(cli, key, None) is not None]
    if cli.mode == 'train':
        if cli.model_dir or cli.dynamic_env:
            parser.error('FR training starts fresh and uses the static MAPPO environment')
        if report_args:
            parser.error('Tail reporting overrides are available in test mode; FR shaping uses its original configuration')
        if weight is None:
            parser.error('training requires --fairness_reward_weight (explicitly use 0 for the control)')
        if cli.train_seed is None:
            cli.train_seed = 0
        if cli.exp_name is None:
            city = 'chengdu_' if cli.city == 'chengdu' else ''
            cli.exp_name = 'FRMAPPO_{}s{}{}'.format(city, cli.train_seed, '_lambda0' if weight == 0 else '')
        if not re.fullmatch(r'FRMAPPO_[A-Za-z0-9][A-Za-z0-9_.-]*', cli.exp_name):
            parser.error('--exp_name must be a single directory name starting with FRMAPPO_')
    else:
        if not cli.model_dir or cli.exp_name is not None:
            parser.error('testing requires --model_dir and does not accept --exp_name')
        checkpoint = Path(cli.model_dir).expanduser()
        if cli.city == 'chengdu':
            checkpoint = mappo.PROJECT_ROOT / checkpoint
        checkpoint = checkpoint.resolve()
        if (checkpoint.parent.parent != log_root.resolve()
                or not checkpoint.parent.name.startswith('FRMAPPO_')
                or checkpoint.suffix != '.pkl' or not checkpoint.is_file()):
            parser.error(f'--model_dir must be an existing FR checkpoint under {log_root}/FRMAPPO_*/')
        cli.model_dir = str(checkpoint)
        try:
            config = json.loads(checkpoint.with_name('args.json').read_text(encoding='utf-8'))
            if not isinstance(config, dict) or config.get('method') != METHOD or config.get('mode') != 'train':
                raise ValueError('expected an FR-MAPPO training configuration')
            saved_weight = weight_value(config['fairness_reward_weight'])
            if type(config['train_seed']) is not int:
                raise ValueError('expected an integer training seed')
        except (OSError, ValueError, KeyError, argparse.ArgumentTypeError) as error:
            parser.error('invalid checkpoint args.json: {}'.format(error))
        if weight is not None and weight != saved_weight:
            parser.error('--fairness_reward_weight differs from checkpoint args.json')
        weight = saved_weight
        if cli.train_seed is None:
            cli.train_seed = config['train_seed']

    shared_keys = ('mode', 'city', 'driver_num', 'chengdu_price_model', 'feature_normal', 'od_edge_threshold', 'env_seed',
                   'train_seed', 'max_iter', 'test_iter', 'test_seed', 'model_dir', 'exp_name')
    shared_argv = ['--{}={}'.format(key, getattr(cli, key)) for key in shared_keys
                   if getattr(cli, key) is not None]
    if cli.dynamic_env:
        shared_argv.append('--dynamic_env')
    args = mappo.get_parameter(shared_argv + ['--report_tail_service_metrics'] + report_args,
                               configure_output=False)
    report_config = {key: getattr(cli, key) for key in TAIL_CONFIG if getattr(cli, key, None) is not None}
    if (any(not math.isfinite(value) for value in report_config.values())
            or args.tail_service_window < 1 or args.tail_service_min_requests < 1
            or not 0 < args.tail_service_target <= 1 or not 0 < args.tail_service_cvar_alpha < 1
            or args.tail_service_budget < 0):
        parser.error('Invalid tail reporting parameters')
    for key, value in TAIL_CONFIG.items():
        setattr(args, key, value)
    args.method = METHOD
    args.fairness_reward_weight = weight
    args.fairness_reward_equivalence = weight == 0
    args.writer_logs = not args.test
    if (any(getattr(args, flag) for flag in DISABLED) or not args.global_share or args.meta_choose != 0
            or args.return_scale or args.ORR_reward or args.reward_scale != 5):
        parser.error('canonical MAPPO configuration is incompatible with FR-MAPPO')
    if args.test:
        matched = ('city', 'grid_num', 'driver_num', 'feature_normal', 'od_edge_threshold',
                   'env_seed', 'train_seed', 'reward_scale', 'global_share', 'meta_choose',
                   'max_order_num', 'use_DGCN', 'fairness_reward_equivalence', *TAIL_CONFIG, *DISABLED)
        mismatched = [key for key in matched if config.get(key) != getattr(args, key)]
        if mismatched or config.get('dynamic_env') is not False:
            parser.error('checkpoint configuration mismatch: {}'.format(', '.join(mismatched) or 'dynamic_env'))
        vars(args).update(report_config)
    return args


def configure_output(args, argv):
    if args.test:
        checkpoint = Path(args.model_dir)
        args.log_dir = str(checkpoint.parent)
        test_dir = checkpoint.parent / 'test'
        test_dir.mkdir(exist_ok=True)
        if test_dir.resolve().parent != checkpoint.parent:
            raise ValueError('FR test directory must stay with its checkpoint')
        log_path = test_dir / (checkpoint.stem.lower() + '.log')
        while log_path.exists():
            log_path = test_dir / '{}_{}.log'.format(checkpoint.stem.lower(), uuid4().hex[:8])
        args.test_log_path = str(log_path)
        return

    log_root = LOG_ROOT.with_name(f'grid{args.grid_num}')
    log_dir = log_root / args.exp_name
    while True:
        try:
            log_dir.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            log_dir = log_root / '{}_{}'.format(args.exp_name, uuid4().hex[:8])
    args.log_dir = str(log_dir)
    args.test_log_path = None
    (log_dir / 'setting.txt').write_text(''.join('{} : {}\n'.format(key, value)
                                                for key, value in vars(args).items()), encoding='utf-8')
    (log_dir / 'args.json').write_text(json.dumps(vars(args), indent=2, sort_keys=True) + '\n', encoding='utf-8')
    command = mappo.format_launch_command(argv).replace('run/run_MAPPO.py', 'run/run_FairnessRewardMAPPO.py', 1)
    (log_dir / 'command.txt').write_text(command, encoding='utf-8')
    (log_dir / 'train.log').touch(exist_ok=False)


def build(args):
    if not mappo.torch.cuda.is_available():
        raise RuntimeError('CUDA is required by the released MAPPO DGCN')
    device = mappo.torch.device('cuda')
    env = load_comparison_env(args, test=args.test)
    env.fleet_help = args.FM_mode != 'local'
    agent = mappo.PPO(env, args, device)
    agent.move_device(device)
    return env, agent, device


def train(env, agent, args, device, writer):
    rollout = FairnessRewardRollout(env, agent.buffer, args, writer)
    agent.buffer.push = rollout.push
    try:
        mappo.train(env, agent, writer=rollout, args=args, device=device)
    finally:
        agent.buffer.push = rollout.push_reward


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = get_parameter(argv)
    env, agent, device = build(args)
    if args.test:
        agent.load_param(args.model_dir)
        if args.city == 'chengdu':
            print(f'{METHOD} lambda={args.fairness_reward_weight:g} checkpoint={args.model_dir}', flush=True)
            mappo_comparison_test(env, agent, args, device)
            return
        configure_output(args, argv)
        print('{} lambda={:g} test_log={}'.format(METHOD, args.fairness_reward_weight, args.test_log_path))
        mappo.test(env, agent, args=args, device=device)
    else:
        configure_output(args, argv)
        print('{} lambda={:g} equivalence_control={} log_dir={}'.format(
            METHOD, args.fairness_reward_weight, args.fairness_reward_equivalence, args.log_dir))
        agent.logs = mappo.logfile.logs(args.log_dir, args)
        with mappo.SummaryWriter(args.log_dir) as writer:
            train(env, agent, args, device, writer)


if __name__ == '__main__':
    main()
