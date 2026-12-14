import os
os.environ['MKL_NUM_THREADS'] = '1'
import argparse
import json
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
from run.run_mdp import (add_evaluation_arguments, validate_evaluation_arguments,
                         experiment_directory, checkpoint_path, save_settings,
                         EvaluationLog, TailServiceTracker, observe_tail,
                         PROJECT_ROOT, add_comparison_city_arguments, configure_comparison_city,
                         load_comparison_env, check_comparison_checkpoint)
import torch
import pickle
import time
import random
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


def get_parameter():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--mode', choices=('train', 'test'), default='train',
                        help='Train a new model or evaluate a saved checkpoint')
    parser.add_argument('--model_dir', type=str, default=None,
                        help='Path to Best.pkl; required with --mode test')
    add_evaluation_arguments(parser)
    add_comparison_city_arguments(parser)
    parser.add_argument('--train_seed', type=int, default=0,
                        help='Python/NumPy/Torch seed used before network initialization')
    parser.add_argument('--feature_normal', type=int, choices=(2, 3), default=2,
                        help='Feature normalization mode (default: 2)')
    parser.add_argument('--feature_scope_path', type=str, default=None,
                        help='Mode-3 feature scope pickle; no fallback if explicitly specified')
    parser.add_argument('--od_edge_threshold', type=float, default=30,
                        help='Minimum OD edge weight retained by DGCN')
    parser.add_argument('--max_iter', type=int, default=3000,
                        help='Number of training rounds (default: 3000)')
    parser.add_argument('--on_policy_rollout', action='store_true',
                        help='Collect five episodes under one policy, update, then discard the batch (default: off)')
    parser.add_argument('--safe_ppo_update', action='store_true',
                        help='Use padding-safe policy loss and scale-aligned value clipping (default: off)')
    parser.add_argument('--actor_lr', type=float, default=1e-3,
                        help='Actor Adam learning rate (default: 1e-3); critic learning rate stays fixed')
    parser.add_argument('--fix_terminal_bootstrap', action='store_true',
                        help='Encode a raw terminal value of zero before buffer ValueNorm decoding (default: off)')
    parser.add_argument('--device', choices=('gpu', 'cpu'), default='gpu')
    args= parser.parse_args()
    try:
        validate_evaluation_arguments(args)
        configure_comparison_city(args, test=args.mode == 'test')
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.mode == 'test' and args.model_dir is None:
        parser.error('--model_dir is required with --mode test')
    if args.max_iter < 1:
        parser.error('--max_iter must be at least 1')
    if not np.isfinite(args.od_edge_threshold) or args.od_edge_threshold < 0:
        parser.error('--od_edge_threshold must be finite and nonnegative')
    if args.city == 'chengdu' and args.feature_normal == 3 and args.feature_scope_path is None:
        parser.error('Chengdu mode 3 requires an explicit training-only --feature_scope_path')
    if not np.isfinite(args.actor_lr) or args.actor_lr <= 0:
        parser.error('--actor_lr must be finite and positive')

    if args.safe_ppo_update and not (args.on_policy_rollout and args.fix_terminal_bootstrap):
        parser.error('--safe_ppo_update requires --on_policy_rollout and --fix_terminal_bootstrap')
    args.ppo_update_protocol = 'safe_v1' if args.safe_ppo_update else 'released'

    # parameter
    args.MAX_ITER=args.max_iter
    args.terminal_bootstrap_mode = 'zero_encoded_v1' if args.fix_terminal_bootstrap else 'released'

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
    args.dispatch_interval= 10   # 决策间隔/min
    args.speed=args.dispatch_interval
    args.wait_time=args.dispatch_interval
    args.TIME_LEN = int(1440//args.dispatch_interval)   # 一天的总决策次数
    args.city_time_start=0      # 一天的开始时间，时间的总长度是TIME_LEN
    args.method = 'IPPO'
    args.max_order_num = 100

    args.batch_size=int(1000)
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
    args.parallel_queue = not args.on_policy_rollout
    args.rollout_protocol = 'fresh_five_episode' if args.on_policy_rollout else 'released_queue'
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
    args.actor_centralize = False
    args.critic_centralize = False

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
    args.log_feature = args.city == 'nyc' or not args.test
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
    args.global_share=False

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

    if args.test:
        model_path = Path(args.model_dir).expanduser()
        if args.city == 'chengdu':
            model_path = (PROJECT_ROOT / model_path).resolve()
            if not model_path.is_relative_to(PROJECT_ROOT):
                parser.error('Chengdu checkpoint must be inside the project root')
        try:
            checkpoint = checkpoint_path(model_path, 'Best.pkl')
            check_comparison_checkpoint(args, checkpoint, args.method)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        saved_mode = 'released'
        saved_rollout = 'released_queue'
        saved_update = 'released'
        settings = checkpoint.parent / 'setting.txt'
        if settings.is_file():
            for line in settings.read_text(encoding='utf-8-sig').splitlines():
                key, separator, value = line.partition(':')
                if separator and key.strip() == 'terminal_bootstrap_mode':
                    saved_mode = value.strip()
                if separator and key.strip() == 'rollout_protocol':
                    saved_rollout = value.strip()
                if separator and key.strip() == 'ppo_update_protocol':
                    saved_update = value.strip()
        if saved_update != args.ppo_update_protocol:
            parser.error('Match --safe_ppo_update to checkpoint-side setting.txt')
        if saved_rollout != args.rollout_protocol:
            parser.error('Match --on_policy_rollout to checkpoint-side setting.txt')
        if saved_mode != args.terminal_bootstrap_mode:
            parser.error('Match --fix_terminal_bootstrap to checkpoint-side setting.txt; missing marker means released')
        args.model_dir = str(checkpoint)
        args.log_dir = str(checkpoint.parent if args.city == 'chengdu' else checkpoint.parent / 'test')
        Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    else:
        default_name = 'IPPO_onpolicy_' if args.on_policy_rollout else 'IPPO_'
        if args.safe_ppo_update:
            default_name += 'safe_'
        default_name += 'terminal0_s{}' if args.fix_terminal_bootstrap else 's{}'
        if args.city == 'chengdu':
            default_name = 'chengdu_' + default_name
        args.log_dir = str(experiment_directory(
            args.exp_name or default_name.format(args.train_seed), training=True, grid_num=args.grid_num))
    args.writer_logs = not args.test
    if not args.test:
        save_settings(args.log_dir, args)
        if args.city == 'chengdu':
            (Path(args.log_dir) / 'args.json').write_text(
                json.dumps(vars(args), indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print('Experiment directory: {}'.format(args.log_dir))

    return args


class SafeIPPO(PPO):
    def update(self, device='cpu', writer=None):
        # All five episodes were sampled with these same ValueNorm statistics.
        mean, var = self.value_local_normalizer.running_mean_var()
        self._rollout_value_mean = mean
        self._rollout_value_std = var.sqrt()
        return super().update(device, writer)

    def compute_loss_actor(self, data):
        active = data['mask_agent'] & data['mask_action'].any(dim=-1)
        if not active.any():
            loss = next(self.actor.parameters()).sum() * 0
            return loss, dict(kl=0.0, auxi_loss=0.0, entropy=0.0, ratio_max=0.0, ratio_mean=0.0)

        batch = {key: value[active] for key, value in data.items()}
        valid = batch['mask_action']
        mask_order = batch['mask_order']
        chosen = mask_order.gather(-1, batch['action'].unsqueeze(-1)).squeeze(-1)
        behavior_prob = batch['oldp']
        if not ((chosen & torch.isfinite(behavior_prob) & (behavior_prob > 0)) | ~valid).all():
            raise FloatingPointError('IPPO replay has an invalid sampled action or behavior probability')

        # Softmax and division need finite inputs even for draws masked out of the loss.
        batch['mask_order'] = mask_order | ~valid.unsqueeze(-1)
        batch['oldp'] = behavior_prob.masked_fill(~valid, 1)
        batch['mask_entropy'] = batch['mask_entropy'] & valid
        loss, info = super().compute_loss_actor(batch)
        if not torch.isfinite(loss) or not all(np.isfinite(v) for v in info.values()):
            raise FloatingPointError('Nonfinite IPPO policy loss or update statistics')
        return loss, info

    def compute_loss_critic(self, data, critic_fun, value_normalizer):
        returns = data['ret']
        prediction, _ = critic_fun(data['state'], self.adj, data['state_rnn'].unsqueeze(0))
        with torch.no_grad():
            old_raw = data['value'] * self._rollout_value_std + self._rollout_value_mean
            value_normalizer.update(returns)
            target = value_normalizer.normalize(returns)
            clip_center = value_normalizer.normalize(old_raw)
        clipped = clip_center + (prediction - clip_center).clamp(-self.clip_ratio, self.clip_ratio)
        loss = torch.maximum(mse_loss(target - prediction), mse_loss(target - clipped)).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite IPPO value loss')
        return loss, dict(ret=returns.mean().item(), auxi_loss=0.0)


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
            action, local_value, global_value ,logp, mask_agent, mask_order_multi, mask_action ,  mask_entropy ,next_state_rnn_actor, next_state_rnn_critic ,action_ids, selected_ids = agent.action(state,order,state_rnn_actor, state_rnn_critic,mask_order,order_idx ,device,sample=True,random_action=False, FM_mode = args.FM_mode)
            
            if args.use_mdp>0 and args.update_value:
                agent.MDP.push(order_states,selected_ids)
                #MDP.update_value(order_states,selected_ids,env)

            #t1=time.time()
            orders = env.get_orders_by_id(action_ids)

            next_states_node,  next_order_states, next_order_idx, next_order_feature= env.step(orders, generate_order=1, mode='PPO2')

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

            agent.buffer.push(state, next_state ,order, action, reward[:,None], local_value, global_value ,logp , mask_order_multi, mask_action, mask_agent, mask_entropy ,state_rnn_actor.squeeze(0), state_rnn_critic.squeeze(0))

            epoch_ended = (T%args.steps_per_epoch)== (args.steps_per_epoch-1)
            done = T==args.TIME_LEN-1
            if done or epoch_ended:
                if done:
                    next_local_value = torch.zeros((agent.agent_num,agent.meta_scope+1))
                    next_global_value = torch.zeros((1,1))
                    with torch.no_grad():
                        normalizer = agent.value_local_normalizer
                        terminal_value_before = 0.0
                        terminal_value_after = 0.0
                        if normalizer is not None:
                            terminal_value_before = normalizer.denormalize(next_local_value).abs().max().item()
                            if args.fix_terminal_bootstrap:
                                # The shared buffer decodes this value before computing GAE.
                                next_local_value = normalizer.normalize(next_local_value).detach().cpu()
                            terminal_value_after = normalizer.denormalize(next_local_value).abs().max().item()
                        if not np.isfinite(terminal_value_before) or not np.isfinite(terminal_value_after):
                            raise FloatingPointError('Nonfinite IPPO terminal value')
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
                agent.update(device,writer)
        else:
            if (iteration+1)>=args.parallel_episode:
                agent.update(device,writer)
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
        if args.city == 'nyc':
            agent.save_param(args.log_dir,'param')
        with open(Path(args.log_dir) / 'train.log', 'a', encoding='utf-8') as log:
            log.write(('episode={} gmv={:.6f} orr={:.6f} best_gmv={:.6f} '
                       'orr_at_best_gmv={:.6f} terminal_value_before={:.6e} '
                       'terminal_value_after={:.6e} ppo_updates={}\n').format(
                           iteration, np.sum(gmv), order_response_rates[-1], best_gmv, best_orr,
                           terminal_value_before, terminal_value_after, agent.step))
        if args.use_mdp>0:
            agent.MDP.save_param(args.log_dir)
        writer.add_scalar('train ORR',order_response_rates[-1],iteration)
        writer.add_scalar('train GMV',np.sum(gmv),iteration)
        #writer.add_scalar('train KL',np.mean(kl),iteration)
        #writer.add_scalar('train Suply/demand',np.mean(entropy),iteration)


@torch.no_grad()
def test(env, agent, writer=None, args=None, device='cpu'):
    agent.actor.eval()
    agent.critic.eval()
    checkpoint = Path(args.model_dir)
    log = EvaluationLog(checkpoint.parent, checkpoint.stem, args)
    log.handle.write('terminal_bootstrap_mode={}\n'.format(args.terminal_bootstrap_mode))
    log.handle.write('rollout_protocol={}\n'.format(args.rollout_protocol))
    log.handle.write('ppo_update_protocol={}\n'.format(args.ppo_update_protocol))
    try:
        for iteration in range(args.TEST_ITER):
            episode_seed = set_global_seed(args.TEST_SEED + iteration)
            env.reset_randomseed(episode_seed & UINT32_MASK if args.dynamic_env
                                 else args.env_seed * 1000)
            states, _, orders, order_idx, _, _ = env.reset(mode='PPO2')
            state = agent.process_state(states, 0)
            order, mask = agent.process_order(orders, 0)
            order = agent.remove_order_grid(order)
            mask = agent.mask_fake(order, mask)
            rnn_actor = torch.zeros((1, agent.agent_num, agent.hidden_dim))
            rnn_critic = torch.zeros_like(rnn_actor)
            tracker = TailServiceTracker(args)
            gmv = 0.0
            for step in range(args.TIME_LEN):
                result = agent.action(state, order, rnn_actor, rnn_critic, mask,
                                      order_idx, device, sample=True,
                                      random_action=False, FM_mode=args.FM_mode)
                rnn_actor, rnn_critic, action_ids = result[8:11]
                states, orders, order_idx, _ = env.step(
                    env.get_orders_by_id(action_ids), generate_order=1, mode='PPO2')
                observe_tail(tracker, env)
                gmv += env.gmv
                if step + 1 < args.TIME_LEN:
                    state = agent.process_state(states, step + 1)
                    order, mask = agent.process_order(orders, step + 1)
                    order = agent.remove_order_grid(order)
                    mask = agent.mask_fake(order, mask)
            log.episode(iteration, episode_seed, gmv, env.order_response_rate, tracker)
        log.finish()
    finally:
        log.close()


if __name__ == "__main__":
    args=get_parameter()

    if args.device=='gpu':
        device=torch.device('cuda')
    else:
        device=torch.device('cpu')

    env = load_comparison_env(args, test=args.test)
    
    env.fleet_help= args.FM_mode != 'local'

    if args.writer_logs:
        writer=SummaryWriter(args.log_dir)
    else:
        writer=None

    agent_type = SafeIPPO if args.safe_ppo_update and not args.test else PPO
    agent = agent_type(env, args, device)

    #MDP=MdpAgent(args.TIME_LEN,args.grid_num,args.gamma)
    #if args.order_value:
        #MDP.load_param('../logs/synthetic/MDP/OD+localFM/MDPsave.pkl')
                        #logs/synthetic/MDP/OD+randomFM/MDP.pkl
    #agent.MDP=MDP
    #agent=None
    agent.move_device(device)
    
    if args.test:
        if args.city == 'nyc':
            agent.logs = logfile.logs(args.log_dir, args)
        agent.load_param(args.model_dir)
        test(env,agent,writer=writer, args=args,device=device)
    else:
        logs = logfile.logs(args.log_dir, args)
        agent.logs = logs
        train(env,agent,writer=writer,args=args,device=device)

    #agent.step=args.resume_iter
