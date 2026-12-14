from operator import index
import random, os
import pickle
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from torch.distributions import Categorical, Normal,MultivariateNormal,Beta
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
from torch import distributions as pyd, float32
from algo.utils.valuenorm import ValueNorm
from algo.utils.layers import GraphAttentionLayer, GraphConvolutionLayer , DCGRUCell
#from algo.utils.GNN import GraphConvolution
from copy import deepcopy
from collections import namedtuple
import math
import scipy.signal


UINT32_MASK = (1 << 32) - 1


def set_global_seed(seed):
    """Seed Python, NumPy, and Torch from one NumPy-compatible seed."""
    seed = int(seed) & UINT32_MASK
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return seed


def derive_env_seed(base_env_seed, run_seed, episode_index):
    """Derive a stable uint32 simulator seed for a dynamic training episode."""
    words = [int(value) & UINT32_MASK for value in (base_env_seed, run_seed, episode_index)]
    return int(np.random.SeedSequence(words).generate_state(1, dtype=np.uint32)[0])


def compute_pairwise_cooperative_reward(phi, reward):
    """Apply paper Eq.5 over every source-agent reward at each timestep."""
    if reward.ndim == phi.ndim - 1:
        reward = reward.unsqueeze(-1)
    if phi.ndim < 2 or reward.ndim != phi.ndim:
        raise ValueError('phi and reward must have shapes (..., agent_i, agent_j) and (..., agent_j, 1)')
    if phi.shape[-1] != phi.shape[-2]:
        raise ValueError('paper_pairwise phi must be square over agent_i and agent_j')
    if reward.shape[-2] != phi.shape[-1] or reward.shape[-1] != 1:
        raise ValueError('reward must contain one raw scalar reward for every agent_j')
    return torch.matmul(phi, reward)


def compute_paper_eq7_advantage(phi, reward, value, next_value, gamma):
    """Compute the scalar one-step cooperative TD advantage from paper Eq.7."""
    cooperative_reward = compute_pairwise_cooperative_reward(phi, reward)
    if value.shape != cooperative_reward.shape or next_value.shape != cooperative_reward.shape:
        raise ValueError('paper_pairwise value and advantage must be scalar per agent')
    return cooperative_reward + gamma * next_value - value


def compute_pairwise_gae_advantage(
        phi, raw_local_reward, value, next_value, gamma, lam,
        continuation=None):
    """Compute scalar pairwise GAE along time dimension 0 before sampling."""
    delta = compute_paper_eq7_advantage(
        phi, raw_local_reward, value, next_value, gamma
    )
    if delta.ndim < 2:
        raise ValueError('pairwise GAE requires a time-major sequence')
    if continuation is None:
        continuation = torch.ones(
            (delta.shape[0],) + (1,) * (delta.ndim - 1),
            dtype=delta.dtype,
            device=delta.device,
        )
    else:
        continuation = continuation.to(dtype=delta.dtype, device=delta.device)
        while continuation.ndim < delta.ndim:
            continuation = continuation.unsqueeze(-1)
        if continuation.shape[0] != delta.shape[0]:
            raise ValueError('continuation must align with the time dimension')

    next_advantage = torch.zeros_like(delta[-1])
    reversed_advantages = []
    for time_index in range(delta.shape[0] - 1, -1, -1):
        next_advantage = (
            delta[time_index]
            + gamma * lam * continuation[time_index] * next_advantage
        )
        reversed_advantages.append(next_advantage)
    return torch.stack(reversed_advantages[::-1], dim=0)


def layer_init(layer, std=np.sqrt(2), bias_const=0.0, init=True):
    if init==False:
        return layer
    torch.nn.init.orthogonal_(layer.weight, std)
    if 'bias' in dir(layer):
        torch.nn.init.constant_(layer.bias, bias_const)
    return layer

def normalize(input,flag):
    if flag==False:
        return input
    else:
        mean=torch.mean(input).detach()
        #std=torch.sqrt(torch.mean((input-mean)**2)).detach()
        std = input.std().detach()
        if std==0:
            std=1
        return (input-mean)/std


def normalize_masked(input, mask, flag, eps=1e-8):
    output = torch.zeros_like(input)
    if not torch.any(mask):
        return output
    valid = input[mask]
    if flag:
        mean = valid.mean().detach()
        std = torch.sqrt(torch.mean((valid - mean) ** 2)).detach().clamp_min(eps)
        valid = (valid - mean) / std
    output[mask] = valid
    return output

def huber_loss(e, d):
    a = (torch.abs(e) <= d).float()
    b = (torch.abs(e) > d).float()
    return a*e**2/2 + b*d*(torch.abs(e)-d/2)

def mse_loss(e):
    return e**2/2

def cos_loss(pred, label):
    return torch.sum(pred*label,dim=-1)/torch.sqrt(torch.sum(pred**2, dim=-1)*torch.sum(label**2, dim=-1))

def update_linear_schedule(optimizer, epoch, total_num_epochs, initial_lr):
    """Decreases the learning rate linearly"""
    lr = initial_lr - (initial_lr-(0.5e-4)) * (epoch / float(total_num_epochs))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

class order_embedding(nn.Module):
    def __init__(self,grid_dim,time_dim,embedding_dim, contin_dim, activate_fun=F.relu , gain=1 ,init=True):
        super(order_embedding,self).__init__()
        self.grid_dim=grid_dim
        self.time_dim=time_dim
        self.embedding_dim=embedding_dim
        self.contin_dim = int(contin_dim)
        self.activate = activate_fun

        self.grid_embedding= layer_init(nn.Embedding(grid_dim,embedding_dim),std=gain, bias_const=0, init=init)
        self.contin_embedding= layer_init(nn.Linear(self.contin_dim,embedding_dim),std=gain, bias_const=0, init=init)
        self.order_layer2= layer_init( nn.Linear(3*embedding_dim,1*embedding_dim), std=gain, bias_const=0, init=init )
        self.order_layer3= layer_init( nn.Linear(1*embedding_dim,1*embedding_dim), std=1, bias_const=0, init=init )

    def forward(self,order):
        '''
        grid= order[:,:,:2].long()
        contin=order[:,:,2:].float()
        '''
        grid= order[...,:2].long()
        contin=order[...,2:].float()
        grid_emb= self.activate(self.grid_embedding(grid))
        contin_emb = self.activate(self.contin_embedding(contin))
        #order_emb=torch.cat([grid_emb[:,:,0,:],grid_emb[:,:,1,:],contin_emb],dim=-1)
        order_emb=torch.cat([grid_emb[...,0,:],grid_emb[...,1,:],contin_emb],dim=-1)
        order_emb= self.activate(self.order_layer2(order_emb))
        order_emb = self.order_layer3(order_emb)
        return order_emb

class order_embedding2(nn.Module):
    def __init__(self,grid_dim,time_dim,embedding_dim, contin_dim, activate_fun=F.relu , gain=1 ,init=True):
        super(order_embedding2,self).__init__()
        self.grid_dim=grid_dim
        self.time_dim=time_dim
        self.embedding_dim=embedding_dim
        self.contin_dim = int(contin_dim)
        self.activate = activate_fun

        self.grid_embedding= layer_init(nn.Embedding(grid_dim,embedding_dim),std=gain, bias_const=0, init=init)
        self.time_embedding= layer_init(nn.Embedding(time_dim,embedding_dim),std=gain, bias_const=0, init=init)
        self.contin_embedding= layer_init(nn.Linear(self.contin_dim,embedding_dim),std=gain, bias_const=0, init=init)
        self.order_layer2= layer_init( nn.Linear(4*embedding_dim,1*embedding_dim), std=gain, bias_const=0, init=init )
        self.order_layer3= layer_init( nn.Linear(1*embedding_dim,1*embedding_dim), std=1, bias_const=0, init=init )

    def forward(self,order):
        '''
        grid= order[:,:,:2].long()
        contin=order[:,:,2:].float()
        '''
        grid= order[...,1:3].long()
        time = order[...,0].long()
        contin=order[...,3:].float()
        grid_emb= self.activate(self.grid_embedding(grid))
        time_emb = self.activate(self.time_embedding(time))
        contin_emb = self.activate(self.contin_embedding(contin))
        #order_emb=torch.cat([grid_emb[:,:,0,:],grid_emb[:,:,1,:],contin_emb],dim=-1)
        order_emb=torch.cat([time_emb ,grid_emb[...,0,:],grid_emb[...,1,:],contin_emb],dim=-1)
        order_emb= self.activate(self.order_layer2(order_emb))
        order_emb = self.order_layer3(order_emb)
        return order_emb

class state_embedding(nn.Module):
    def __init__(self,grid_dim,time_dim,embedding_dim ,contin_dim, activate_fun=F.relu , gain=1 ,init=True):
        super(state_embedding,self).__init__()
        self.grid_dim=grid_dim
        self.time_dim=time_dim
        self.embedding_dim=embedding_dim
        self.contin_dim = int(contin_dim)
        self.activate = activate_fun

        self.grid_embedding = layer_init( nn.Embedding(grid_dim,embedding_dim), std=gain, bias_const=0, init=init)
        self.time_embedding = layer_init( nn.Embedding(time_dim,embedding_dim), std=gain, bias_const=0, init=init )
        self.contin_embedding = layer_init( nn.Linear(self.contin_dim,embedding_dim), std=gain, bias_const=0, init=init)
        self.state_layer2 = layer_init( nn.Linear(3*embedding_dim,1*embedding_dim), std=gain, bias_const=0, init=init)

    def forward(self,state):
        '''
        time=state[:,0].long()
        grid= state[:,1].long()
        contin=state[:,2:].float()
        '''
        time=state[...,0].long()
        grid= state[...,1].long()
        contin=state[...,2:].float()
        time_emb= self.activate(self.time_embedding(time))
        grid_emb= self.activate(self.grid_embedding(grid))
        contin_emb = self.activate(self.contin_embedding(contin))
        state_emb=torch.cat([time_emb,grid_emb,contin_emb],dim=-1)
        state_emb= self.activate(self.state_layer2(state_emb))
        return state_emb


class RNNLayer(nn.Module):
    def __init__(self, input_dim, output_dim, layer_num, init=True):
        super(RNNLayer, self).__init__()
        self.input_dim = input_dim
        self.output_dim= output_dim
        self.layer_num=layer_num
        self.init=init

        self.rnn = nn.GRU(input_dim, output_dim, num_layers=layer_num)
        #self.norm = nn.LayerNorm(outputs_dim)
        if self.init:
            for name, param in self.rnn.named_parameters():
                if 'bias' in name:
                    nn.init.constant_(param, 0)
                elif 'weight' in name:
                    nn.init.orthogonal_(param)

    def forward(self, input,hidden):
        '''
        input: (seq length, batch size, feature dim)
        hidden:(layer num,  batch size, hidden dim)
        output:(seq length, batch size, output dim)
        '''
        output,hidden= self.rnn(input.unsqueeze(0),hidden)
        return output.squeeze(0), hidden

class GATLayer(nn.Module):
    def __init__(self, nfeat, nhid, output_dim, dropout, alpha, nheads, use_dropout=False, activate_fun=F.relu , gain=1 ,init=True):
        """Dense version of GAT."""
        super(GATLayer, self).__init__()
        self.dropout = dropout
        self.use_dropout= use_dropout

        self.attentions = [GraphAttentionLayer(nfeat, nhid, dropout=dropout, alpha=alpha, concat=True, use_dropout=use_dropout) for _ in range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)
        self.activate = activate_fun
        self.out_att = GraphAttentionLayer(nhid * nheads, output_dim, dropout=dropout, alpha=alpha, concat=False, use_dropout=use_dropout)
        self.fc = layer_init( nn.Linear(output_dim,output_dim), std=gain, bias_const=0, init=init)

    def forward(self, x, adj):
        if self.use_dropout:
            x = F.dropout(x, self.dropout, training=self.training)
        x = torch.cat([att(x, adj) for att in self.attentions], dim=-1)
        if self.use_dropout:
            x = F.dropout(x, self.dropout, training=self.training)
        x = F.elu(self.out_att(x,adj))
        return self.activate( self.fc(x) )
        #x = F.elu(self.out_att(x, adj))
        #return F.log_softmax(x, dim=1)


class DGCNLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim ,output_dim,num_nodes, adj, activate_fun=F.relu , gain=1 ,init=True):
        super(DGCNLayer, self).__init__()
        self.input_dim = input_dim # 1433
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.GCN1 = DCGRUCell(self.input_dim, self.hidden_dim , adj, max_diffusion_step=1, num_nodes=num_nodes) #torch.tanh
        self.GCN2 = DCGRUCell(self.hidden_dim, self.output_dim , adj, max_diffusion_step=1, num_nodes=num_nodes)
        self.activate = activate_fun
        self.fc = layer_init( nn.Linear(output_dim,output_dim), std=gain, bias_const=0, init=init)

    def forward(self, x):
        x = self.GCN1(x)
        x = self.GCN2(x)
        x =  self.fc(x) 
        return x

    
class GCNLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim ,output_dim, activate_fun=F.relu , gain=1 ,init=True):
        super(GCNLayer, self).__init__()
        self.input_dim = input_dim # 1433
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.GCN1 = GraphConvolutionLayer(self.input_dim, self.hidden_dim ,activation=F.relu) #torch.tanh
        self.GCN2 = GraphConvolutionLayer(self.hidden_dim, output_dim, activation=F.relu)
        self.activate = activate_fun
        self.fc = layer_init( nn.Linear(output_dim,output_dim), std=gain, bias_const=0, init=init)

    def forward(self, x, support):
        x = self.GCN1(x, support)
        x = self.GCN2(x, support)
        x = self.activate( self.fc(x) )
        return x

    def l2_loss(self):

        layer = self.layers.children()
        layer = next(iter(layer))

        loss = None

        for p in layer.parameters():
            if loss is None:
                loss = p.pow(2).sum()
            else:
                loss += p.pow(2).sum()

        return loss
    

class NeighborLayer(nn.Module):
    def __init__(self, input_dim, output_dim, activate_fun=F.relu , gain=1 , init=True):
        super(NeighborLayer, self).__init__()  
        self.input_dim = input_dim
        self.output_dim= output_dim
        self.init=init    
        self.activate = activate_fun
        self.fc = layer_init( nn.Linear(input_dim,output_dim), std=gain, bias_const=0, init=init)

    def forward(self, x, adj):
        output = torch.matmul(adj,x)/torch.sum(adj,dim=-1,keepdim=True)
        output = self.activate( self.fc(output) )
        return output


class state_representation1(nn.Module):
    def __init__(self,grid_dim,time_dim,embedding_dim , state_contin_dim ,  init=True, use_rnn=False, use_GAT=False, use_GCN=False , use_DGCN=False, adj=None , use_neighbor_state=False , merge_method = 'cat' , use_auxi = False , use_dropout=False, activate_fun='relu', global_emb = False):
        super(state_representation1,self).__init__()
        self.grid_dim=grid_dim
        self.time_dim=time_dim
        self.embedding_dim=embedding_dim
        self.use_rnn=use_rnn
        self.use_GAT=use_GAT
        self.use_GCN=use_GCN
        self.use_DGCN=use_DGCN
        self.adj = adj
        self.use_neighbor_state = use_neighbor_state
        self.use_dropout=use_dropout
        self.merge_method = merge_method
        self.use_auxi = use_auxi
        self.global_emb = global_emb
        if activate_fun =='tanh':
            self.activate = torch.tanh
        elif activate_fun=='relu':
            self.activate = F.relu
        gain = nn.init.calculate_gain(activate_fun)
        self.state_layer = state_embedding(grid_dim,time_dim,embedding_dim, state_contin_dim, self.activate, gain ,init)
        self.key_embedding_dim=embedding_dim
        if self.use_neighbor_state:
            self.neighbor_layer = NeighborLayer(embedding_dim, embedding_dim,  self.activate, gain ,init)
            self.key_embedding_dim=embedding_dim*2
        if self.use_rnn:
            self.rnn_layer=RNNLayer(embedding_dim, embedding_dim,1)
            self.key_embedding_dim=embedding_dim*2
        if self.use_GAT:
            self.gnn_layer= GATLayer(nfeat=embedding_dim, nhid= int(embedding_dim/8), output_dim=embedding_dim, dropout=0, alpha=0.2, nheads=8, use_dropout=use_dropout, activate_fun=self.activate, gain=gain ,init=init)
            self.key_embedding_dim=embedding_dim*2
        if self.use_GCN:
            self.gnn_layer = GCNLayer( input_dim=embedding_dim, hidden_dim=embedding_dim, output_dim=embedding_dim, activate_fun=self.activate, gain=gain ,init=init )
            self.key_embedding_dim=embedding_dim*2
        if self.use_DGCN:
            self.gnn_layer = DGCNLayer(input_dim=embedding_dim, hidden_dim=embedding_dim, output_dim=embedding_dim, num_nodes=grid_dim, adj=adj)
        if self.merge_method == 'res':
            self.key_embedding_dim=embedding_dim
        self.key_layer = layer_init( nn.Linear(self.key_embedding_dim,embedding_dim), std=1, bias_const=0, init=init)
        if self.use_auxi:
            self.auxiliary_layer = layer_init( nn.Linear(self.embedding_dim,embedding_dim), std=gain, bias_const=0, init=init)

    def forward(self, state, adj=None, hidden_state=None):
        if adj is None:
            adj = self.adj
        state_emb = self.state_layer(state)
        if self.use_neighbor_state:
            neighbor_emb = self.neighbor_layer(state_emb, adj)
            if self.merge_method == 'cat':
                state_emb = torch.cat([state_emb, neighbor_emb], dim=-1)
            elif self.merge_method == 'res':
                state_emb = state_emb+neighbor_emb
        if self.use_rnn:
            rnn_emb, hidden_state = self.rnn_layer(state_emb,hidden_state)
            if self.merge_method == 'cat':
                state_emb = torch.cat([state_emb,rnn_emb],dim=-1)     #shape=(agent num, 2*embedding dim)
            elif self.merge_method == 'res':
                state_emb = state_emb+rnn_emb
        if self.use_GAT or self.use_GCN:
            # adj= (N,N)
            gnn_embedding = self.gnn_layer(state_emb, adj)  #shape=(agent num, embedding dim)
            if self.merge_method == 'cat':
                state_emb = torch.cat([state_emb,gnn_embedding],dim=-1)     #shape=(agent num, 2*embedding dim)
            elif self.merge_method == 'res':
                state_emb = state_emb+gnn_embedding
        if self.use_DGCN:
            state_emb = self.gnn_layer(state_emb).squeeze(0)
        state_emb = self.key_layer(state_emb)
        return state_emb


class state_representation2(nn.Module):
    def __init__(self,grid_dim,time_dim,embedding_dim ,contin_dim, use_DGCN=False, adj=None):
        super(state_representation2,self).__init__()
        self.grid_dim=grid_dim
        self.time_dim=time_dim
        self.embedding_dim=embedding_dim
        self.contin_dim = int(contin_dim)
        self.use_DGCN = use_DGCN
        self.activate = F.relu
        gain = nn.init.calculate_gain('relu')
        self.grid_embedding = layer_init( nn.Embedding(grid_dim,embedding_dim//2), std=gain, bias_const=0, init=True)
        self.time_embedding = layer_init( nn.Embedding(time_dim,embedding_dim//2), std=gain, bias_const=0, init=True )
        self.contin_embedding = layer_init( nn.Linear(self.contin_dim,embedding_dim//2), std=gain, bias_const=0, init=True)
        if self.use_DGCN:
            self.gnn_layer = DGCNLayer(input_dim=embedding_dim//2, hidden_dim=embedding_dim//2, output_dim=embedding_dim//2, num_nodes=grid_dim, adj=adj)
        self.state_fc1 = layer_init( nn.Linear(embedding_dim//2*3,embedding_dim), std=gain, bias_const=0, init=True)
        self.state_fc2 = layer_init( nn.Linear(embedding_dim,embedding_dim), std=1, bias_const=0, init=True)

    def forward(self, state):
        time=state[...,0].long()
        grid= state[...,1].long()
        contin=state[...,2:].float()

        time_emb= self.time_embedding(time)
        grid_emb= self.grid_embedding(grid)
        contin_emb = self.contin_embedding(contin)
        if self.use_DGCN:
            contin_emb = self.gnn_layer(contin_emb)
            if len(state.shape)==2:
                contin_emb = contin_emb.squeeze(0)
        state_emb = torch.cat([time_emb, grid_emb, contin_emb],dim=-1)
        state_emb = self.activate( self.state_fc1(state_emb) )
        state_emb = self.state_fc2(state_emb)
        return state_emb

    def global_emb(self,state):
        time=state[...,0].long()
        contin=state[...,2:].float()
        time_emb= self.time_embedding(time)
        contin_emb = self.contin_embedding(contin)
        if self.use_DGCN:
            contin_emb = self.gnn_layer(contin_emb)
        return time_emb, contin_emb


class Actor(nn.Module):
    def __init__(self,grid_dim,time_dim,embedding_dim , state_contin_dim , order_contin_dim, init=True, use_rnn=False, use_GAT=False, use_GCN=False , use_DGCN=False, adj=None , use_neighbor_state=False , merge_method = 'cat' , use_auxi = False , use_dropout=False, activate_fun='relu', global_emb = False, order_emb_choose=1 , state_emb_choose=1, state_remove =''):
        super(Actor, self).__init__()
        # order : [origin grid id, des grid id, pickup time ,duration, price ]
        self.grid_dim=grid_dim
        self.time_dim=time_dim
        self.embedding_dim=embedding_dim
        self.use_rnn=use_rnn
        self.use_GAT=use_GAT
        self.use_GCN=use_GCN
        self.use_DGCN=use_DGCN
        self.adj = adj
        self.use_neighbor_state = use_neighbor_state
        self.use_dropout=use_dropout
        self.merge_method = merge_method
        self.use_auxi = use_auxi
        self.global_emb = global_emb
        self.state_emb_choose = state_emb_choose
        self.state_remove = state_remove
        if activate_fun =='tanh':
            self.activate = torch.tanh
        elif activate_fun=='relu':
            self.activate = F.relu
        gain = nn.init.calculate_gain(activate_fun)

        if order_emb_choose==1:
            self.order_layer = order_embedding(grid_dim,time_dim,embedding_dim, order_contin_dim, self.activate, gain ,init)
        elif order_emb_choose==2:
            self.order_layer = order_embedding2(grid_dim,time_dim,embedding_dim, order_contin_dim, self.activate, gain ,init)
        if state_emb_choose==1:
            self.state_layer = state_representation1(grid_dim,time_dim,embedding_dim , state_contin_dim ,  init, use_rnn, use_GAT, use_GCN, use_DGCN, adj , use_neighbor_state , merge_method  , use_auxi  , use_dropout, activate_fun, global_emb )
        elif state_emb_choose==2:
            self.state_layer = state_representation2(grid_dim,time_dim,embedding_dim ,state_contin_dim, use_DGCN, adj)

    def forward(self, state, order, mask , adj=None ,hidden_state=None ,scale=True, return_logit=False,
                return_state_emb=False):
        # key embedding
        if mask.dtype is not torch.bool:
            mask=mask.bool()
        state = self.state_wrapper(state)
        state_emb = self.state_layer(state)
        order_emb = self.order_layer(order) # [batch size, order length, emb size]
        compatibility = torch.squeeze(torch.matmul(state_emb[:,None,:], order_emb.transpose(-2, -1)),dim=1)
        if scale:
            compatibility/=math.sqrt(state_emb.size(-1))
        compatibility -= compatibility.max(-1)[0][:,None]
        compatibility[~mask]=-math.inf
        if self.global_emb:
            probs=F.softmax(compatibility, dim=-1)  # [batch size, order length]
            global_emb = torch.sum(order_emb*(probs[:,:,None]), dim=1)  # [batch size, emb size]
            compatibility = torch.squeeze(torch.matmul(global_emb[:,None,:], order_emb.transpose(-2, -1)),dim=1) # [batch size, order length]
            if scale:
                compatibility/=math.sqrt(state_emb.size(-1))
            compatibility[~mask]=-math.inf
        output = compatibility if return_logit else F.softmax(compatibility, dim=-1)
        if return_state_emb:
            return output, hidden_state, state_emb
        return output, hidden_state

    def get_state_emb(self, state):
        state_emb = self.state_layer(state)
        return state_emb

    def auxiliary_emb(self, state):
        state_emb = self.state_layer(state)
        auxi_emb = self.activate( self.auxiliary_layer(state_emb) )
        return auxi_emb

    def multi_mask_forward(self, state, order, mask , adj=None,hidden_state=None, scale=True,
                           *, detach_logit_shift=False):
        # key embedding
        if mask.dtype is not torch.bool:
            mask=mask.bool()
        state = self.state_wrapper(state)
        state_emb = self.state_layer(state)   # [batch/grid num, grid_num, emb size]
        order_emb = self.order_layer(order) # [batch/grid num, grid_num, order ength , emb size]
        #compatibility = torch.matmul(state_emb[:,None,:], order_emb.transpose(-2, -1))
        order_emb = order_emb.transpose(-2, -1) # [batch/grid num, grid_num,  emb size, order ength ]
        compatibility = torch.matmul(state_emb[...,None,:], order_emb)  # [batch/grid num, grid_num, 1, order length]
        if scale:
            compatibility/=math.sqrt(state_emb.size(-1))
        #compatibility= compatibility.repeat(1,mask.shape[1],1)
        shift = torch.max(compatibility, dim=-1, keepdim=True)[0]
        compatibility -= shift.detach() if detach_logit_shift else shift
        if self.global_emb:
            compatibility[~mask[...,0:1,:]]=-math.inf
            probs=F.softmax(compatibility, dim=-1)  # [batch size, 1, order length]
            alpha = probs+0.00
            alpha[~mask[...,0:1,:]] = 0
            global_emb = order_emb*alpha
            global_emb = torch.sum(global_emb,dim=-1)
            # = torch.sum(order_emb*probs, dim=-1)  # [batch size, emb size]
            compatibility = torch.matmul(global_emb[...,None,:], order_emb) # [batch size, grid num , 1, order length]
            if scale:
                compatibility/=math.sqrt(state_emb.size(-1))
        repeat_shape = [1 for _ in compatibility.shape]
        repeat_shape[-2]= mask.shape[-2]
        compatibility= compatibility.repeat(tuple(repeat_shape))    # [batch , grid num , orderr length, order length]
        compatibility[~mask]=-math.inf
        probs=F.softmax(compatibility, dim=-1)
        return probs, hidden_state

    def _distribution(self, state, order, mask):
        probs = self.forward(state, order, mask)
        return Categorical(probs=probs)

    def state_wrapper(self,state):
        if 'A' in self.state_remove:
            if '0' in self.state_remove:
                state[...,0] = 0    # delete time
            if '1' in self.state_remove:
                state[...,1] = 0    # delete grid id
            if '2' in self.state_remove:
                state[...,2:] = 0
            if '3' in self.state_remove:
                state[...,2:4] = 0
        return state


class QuotaAllocator(nn.Module):
    def __init__(self, embedding_dim, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, state_emb):
        return self.fc2(F.relu(self.fc1(state_emb)))


class QuotaRiskBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 16)
        self.fc2 = nn.Linear(16, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, risk_features):
        return self.fc2(F.relu(self.fc1(risk_features)))


class QuotaODBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(9, 16)
        self.fc2 = nn.Linear(16, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, od_input):
        return self.fc2(F.relu(self.fc1(od_input)))


class Critic0(nn.Module):
    def __init__(self,grid_dim,time_dim,embedding_dim , state_contin_dim , order_contin_dim, init=True, use_rnn=False, use_GAT=False,  use_GCN=False ,  use_DGCN=False, adj=None ,use_neighbor_state=False , merge_method = 'cat' , use_auxi = False, activate_fun='relu', state_emb_choose=1,  state_remove ='', use_dropout=False, global_emb=False):
        super(Critic0, self).__init__()
        # order : [origin grid id, des grid id, pickup time ,duration, price ]
        self.grid_dim=grid_dim
        self.time_dim=time_dim
        self.embedding_dim=embedding_dim
        self.use_rnn = use_rnn
        self.use_GAT = use_GAT
        self.use_GCN = use_GCN
        self.use_DGCN= use_DGCN
        self.adj = adj
        self.use_neighbor_state = use_neighbor_state
        self.merge_method = merge_method
        self.use_auxi = use_auxi
        self.state_emb_choose = state_emb_choose
        self.state_remove = state_remove
        if activate_fun =='tanh':
            self.activate = torch.tanh
        elif activate_fun=='relu':
            self.activate = F.relu
        gain = nn.init.calculate_gain(activate_fun)

        if state_emb_choose==1:
            self.state_layer = state_representation1(grid_dim,time_dim,embedding_dim , state_contin_dim ,  init, use_rnn, use_GAT, use_GCN, use_DGCN, adj , use_neighbor_state , merge_method  , use_auxi  , use_dropout, activate_fun, global_emb )
        elif state_emb_choose==2:
            self.state_layer = state_representation2(grid_dim,time_dim,embedding_dim ,state_contin_dim, use_DGCN, adj)

        self.value_layer = layer_init( nn.Linear(self.embedding_dim,1), std=1, bias_const=0, init=init)
        if self.use_auxi:
            self.auxiliary_layer = layer_init( nn.Linear(self.embedding_dim,embedding_dim), std=gain, bias_const=0, init=init)

    def forward(self, state, adj=None , hidden_state=None):
        state_emb = self.state_layer(state)
        value = self.value_layer(self.activate(state_emb))
        return value, 0,hidden_state

    def get_state_emb(self, state):
        state_emb = self.state_layer(state)
        return state_emb

    def auxiliary_emb(self, state):
        state_emb = self.state_layer(state)
        auxi_emb = self.activate( self.auxiliary_layer(state_emb) )
        return auxi_emb


class Critic(nn.Module):
    def __init__(self,grid_dim,time_dim,embedding_dim , state_contin_dim , order_contin_dim, init=True, use_rnn=False, use_GAT=False,  use_GCN=False ,  use_DGCN=False, adj=None ,use_neighbor_state=False , merge_method = 'cat' , use_auxi = False, activate_fun='relu', state_emb_choose=1, meta_scope = 3 , meta_choose = 0, state_remove='', coop_reward_mode='released_scope', use_dropout=False, global_emb=False):
        super(Critic, self).__init__()
        # order : [origin grid id, des grid id, pickup time ,duration, price ]
        self.grid_dim=grid_dim
        self.time_dim=time_dim
        self.embedding_dim=embedding_dim
        self.use_rnn = use_rnn
        self.use_GAT = use_GAT
        self.use_GCN = use_GCN
        self.use_DGCN= use_DGCN
        self.adj = adj
        self.use_neighbor_state = use_neighbor_state
        self.merge_method = merge_method
        self.use_auxi = use_auxi
        self.state_emb_choose = state_emb_choose
        self.state_remove = state_remove
        if activate_fun =='tanh':
            self.activate = torch.tanh
        elif activate_fun=='relu':
            self.activate = F.relu
        gain = nn.init.calculate_gain(activate_fun)
        self.meta_scope = meta_scope
        self.meta_choose = meta_choose
        self.coop_reward_mode = coop_reward_mode
        if self.coop_reward_mode not in ('released_scope', 'paper_pairwise'):
            raise ValueError('coop_reward_mode must be released_scope or paper_pairwise')
        self.local_value_dim = 1 if self.coop_reward_mode == 'paper_pairwise' else self.meta_scope + 1
        self.phi_output_dim = self.grid_dim if self.coop_reward_mode == 'paper_pairwise' else self.meta_scope + 1

        if state_emb_choose==1:
            self.state_layer = state_representation1(grid_dim,time_dim,embedding_dim , state_contin_dim ,  init, use_rnn, use_GAT, use_GCN, use_DGCN, adj , use_neighbor_state , merge_method  , use_auxi  , use_dropout, activate_fun, global_emb )
        elif state_emb_choose==2:
            self.state_layer = state_representation2(grid_dim,time_dim,embedding_dim ,state_contin_dim, use_DGCN, adj)

        self.local_value_layer = layer_init( nn.Linear(self.embedding_dim,self.local_value_dim), std=1, bias_const=0, init=init)
        if self.meta_choose>0:
            self.Phi_layer = layer_init( nn.Linear(self.embedding_dim,self.phi_output_dim), std=1, bias_const=0, init=init)
            global_emb_dim = embedding_dim if self.use_DGCN else embedding_dim//2*(self.grid_dim+1)
            self.global_fc_layer = layer_init( nn.Linear(global_emb_dim,self.embedding_dim), std=gain, bias_const=0, init=init)
            self.global_value_layer = layer_init( nn.Linear(self.embedding_dim,1), std=1, bias_const=0, init=init)

    def forward(self, state, adj=None , hidden_state=None):
        state = self.state_wrapper(state)
        state_emb = self.state_layer(state)
        local_value = self.local_value_layer(self.activate(state_emb))
        return local_value, hidden_state

    def get_local_value(self, state, adj=None , hidden_state=None):
        state = self.state_wrapper(state)
        state_emb = self.state_layer(state)
        local_value = self.local_value_layer(self.activate(state_emb))
        return local_value, hidden_state

    def get_global_value(self,state,adj=None , hidden_state=None):
        if self.meta_choose==0:
            return torch.zeros((1,1)).float(), hidden_state
        if len(state.shape)==2:
            state = state[None,:,:]
        state = self.state_wrapper(state)
        time_emb, contin_emb = self.state_layer.global_emb(state)
        if self.use_DGCN:
            state_emb = torch.cat([time_emb[:,0],contin_emb.mean(1)],dim=-1)
        else:
            state_emb = torch.cat([time_emb[:,0],contin_emb.reshape(contin_emb.shape[0],-1)],dim=-1)
        state_emb = self.activate( self.global_fc_layer(state_emb) )
        global_value = self.global_value_layer( state_emb )
        return global_value, hidden_state

    def get_state_emb(self, state):
        state_emb = self.state_layer(state)
        return state_emb

    def get_phi(self, state):
        if not 1 <= self.meta_choose <= 7:
            raise ValueError('get_phi requires meta_choose in the range 1..7')
        state = self.state_wrapper(state)
        state_emb = self.activate( self.state_layer(state) )
        if getattr(self, 'coop_reward_mode', 'released_scope') == 'paper_pairwise':
            Phi = F.softmax(self.Phi_layer(state_emb), dim=-1)
        elif self.meta_choose<4:  # 圆环
            Phi = torch.sigmoid( self.Phi_layer( state_emb ) )
        elif self.meta_choose==4:
            Phi = F.softmax( self.Phi_layer( state_emb ),dim=-1 )
        elif self.meta_choose==5:
            Phi_emb = self.Phi_layer( state_emb )
            Phi_emb[...,0] = -math.inf
            Phi = F.softmax( Phi_emb ,dim=-1 )
        elif self.meta_choose==6:
            Phi_emb = self.Phi_layer( state_emb )
            Phi_emb[...,0] = -math.inf
            Phi = F.softmax( Phi_emb ,dim=-1 )
        else:
            Phi_emb = self.Phi_layer( state_emb )
            Phi_emb[...,:2] = -math.inf
            Phi = F.softmax( Phi_emb ,dim=-1 )
        return Phi

    def state_wrapper(self,state):
        if 'C' in self.state_remove:
            if '0' in self.state_remove:
                state[...,0] = 0    # delete time
            if '1' in self.state_remove:
                state[...,1] = 0    # delete grid id
            if '2' in self.state_remove:
                state[...,2:] = 0
            if '3' in self.state_remove:
                state[...,2:4] = 0
        return state

class MdpAgent(object):
    def __init__(self, time_len, node_num, gamma=0.99):
        self.gamma = gamma  # discount for future value
        self.time_len=time_len
        self.node_num=node_num
        self.value_state = np.zeros([time_len + 1, node_num ])
        self.n_state = np.zeros([time_len + 1, node_num ])
        self.cur_time=0
        self.value_iter=[]

    def get_value(self,order):
        # [begin node, end node, price, duration ,service type]
        value= order[2] + pow(self.gamma,order[3])*self.value_state[min(self.cur_time+order[3],self.time_len), order[1]]  -self.value_state[self.cur_time, order[0]]
        #value= pow(self.gamma,order[3])*self.value_state[min(self.cur_time+order[3],self.time_len), order[1]]  -self.value_state[self.cur_time, order[0]]
        return value

    def update_value(self,order,selected_ids,env):
        value_record=[]
        for _node_id in env.get_node_ids():
            num= min(env.nodes[_node_id].idle_driver_num, len(selected_ids[_node_id]))
            for k in range(num):
                id= selected_ids[_node_id][k]
                o=order[_node_id][id]
                #self.n_state[self.cur_time, o[0]] += 1
                value=self.get_value(o)
                td= value
                #self.value_state[self.cur_time,o[0]]+= 1/self.n_state[self.cur_time, o[0]]*td
                self.value_state[self.cur_time,o[0]] = 199/200* self.value_state[self.cur_time, o[0]]+ 1/200*td
                value_record.append(value)
        self.value_iter.append(np.mean(value_record))

    def save_param(self,dir):
        save_dict={
            'value':self.value_state,
            'num':self.n_state
        }
        with open(dir+'/'+'MDP.pkl','wb') as f:
            pickle.dump(save_dict,f)

    def load_param(self,dir):
        with open(dir,'rb') as f:
            MDP_param=pickle.load(f)
        self.value_state= MDP_param['value']
        self.n_state = MDP_param['num']
                

class DeepMdpAgent(nn.Module):
    def __init__(self,grid_dim,time_dim,embedding_dim , driver_num,init=True,  activate_fun='relu'):
        super(DeepMdpAgent, self).__init__()
        self.grid_dim=grid_dim
        self.time_dim=time_dim
        self.embedding_dim=embedding_dim
        if activate_fun =='tanh':
            self.activate = torch.tanh
        elif activate_fun=='relu':
            self.activate = F.relu
        gain = nn.init.calculate_gain(activate_fun)
        self.grid_embedding = layer_init( nn.Embedding(grid_dim,embedding_dim//2), std=1, bias_const=0, init=init)
        self.time_embedding = layer_init( nn.Embedding(time_dim,embedding_dim//2), std=1, bias_const=0, init=init )
        self.state_layer1 = layer_init( nn.Linear(embedding_dim,embedding_dim), std=gain, bias_const=0, init=init)
        self.state_layer2 = layer_init( nn.Linear(embedding_dim,embedding_dim), std=gain, bias_const=0, init=init)
        self.value_layer = layer_init( nn.Linear(embedding_dim,1), std=1, bias_const=0, init=init)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3, eps=1e-5)
        self.state_pool = torch.zeros((time_dim,driver_num,2)).long()
        self.targetV_pool = torch.zeros((time_dim,driver_num,1)).float()
        self.mask_pool = torch.zeros((time_dim,driver_num)).bool()
        self.ptr=0
        self.step=0
        
    def get_value(self, state):
        state = state.long()    # [time, grid]
        time_emb= self.time_embedding(state[...,0])
        grid_emb= self.grid_embedding(state[...,1])
        state_emb=torch.cat([time_emb,grid_emb],dim=-1)
        state_emb = self.activate(self.state_layer1(state_emb))
        state_emb = self.activate(self.state_layer2(state_emb))
        value = self.value_layer(state_emb)
        return value

    def memory_info(self, state, target):
        self.state_info = state.clone()
        self.target_info = target.clone()

    def push(self, orders, select):
        mask = torch.zeros(self.target_info.shape[0]).bool()
        order_num=0
        for i,o in enumerate(orders):
            for s in select[i]:
                mask[s+order_num]=1
            order_num+=len(o)
        select_num = torch.sum(mask)
        self.state_pool[self.ptr,:select_num] = self.state_info[mask]
        self.targetV_pool[self.ptr,:select_num] = self.target_info[mask][:,None]
        self.mask_pool[self.ptr,:select_num] = 1
        self.ptr+=1
        self.ptr = self.ptr%self.time_dim

    def update(self, device, batch_size=5000, iters=5):
        state = self.state_pool[self.mask_pool].to(device)
        targetV = self.targetV_pool[self.mask_pool].to(device)
        record_loss=[]
        for iter in range(iters):
            for index in BatchSampler(SubsetRandomSampler(range(state.shape[0])), batch_size, True):
                batch_s = state[index]
                batch_tarV = targetV[index]
                batch_curV = self.get_value(batch_s)
                loss = mse_loss(batch_curV-batch_tarV).mean()
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 10)
                self.optimizer.step()
                record_loss.append(loss.item())
        return np.mean(record_loss)

    def save_param(self,dir):
        save_dict={
            'net':self.state_dict(),
            'optimizer':self.optimizer.state_dict()
        }
        torch.save(save_dict,dir+'/'+'MDP.pkl')

    def load_param(self,dir):
        with open(dir,'rb') as f:
            MDP_param=pickle.load(f)
        self.value_state= MDP_param['value']
        self.n_state = MDP_param['num']


class PPO:
    """ build value network
    """
    def __init__(self,
                 env,
                 args,
                 device, *, build_buffer=True):
        self.set_seed(args.train_seed)
        self.args = args
        # param for env
        self.agent_num=args.grid_num
        self.TIME_LEN=args.TIME_LEN
        self.use_mdp=args.use_mdp
        self.use_order_time = args.use_order_time
        self.order_grid=args.order_grid
        self.new_order_entropy=args.new_order_entropy
        self.remove_fake_order=args.remove_fake_order
        self.use_state_diff = args.use_state_diff

        self.state_dim=env.get_state_space_node()+1
        self.order_dim=6

        if self.use_state_diff:
            self.state_diff_dim = self.state_dim-2  # 去除时间、id
            self.state_dim += self.state_diff_dim
        if self.use_mdp>0:
            self.order_dim+=1
        if self.new_order_entropy:
            self.order_dim+=2
        if self.use_order_time:
            self.order_dim+=1

        if args.grid_num==100:
            self.max_order_num=60
        elif args.grid_num==121:
            self.max_order_num=100
        elif args.grid_num == 143:
            self.max_order_num = 100
        if getattr(args, 'max_order_num', None) is not None:
            self.max_order_num = args.max_order_num
        if self.max_order_num > 100 and (getattr(args, 'meta_choose', 0) != 0
                or getattr(args, 'use_i2_v3_od_quota', False)
                or getattr(args, 'i2_v2_gate_invalid_risk_residual', False)):
            raise ValueError('Large candidate capacity currently supports MAPPO/I1/ordinary I2-V2 only')
        self.driver_num = args.driver_num
        self.action_dim=self.max_order_num

        self.hidden_dim=128

        # param for hyperparameter
        self.total_steps=args.MAX_ITER
        self.memory_size=args.memory_size
        self.batch_size=args.batch_size
        self.actor_lr=args.actor_lr
        self.critic_lr=args.critic_lr
        self.meta_lr = args.meta_lr
        self.meta_gradient_mode = getattr(args, 'meta_gradient_mode', 'released')
        if self.meta_gradient_mode not in ('released', 'paper_chain'):
            raise ValueError('meta_gradient_mode must be released or paper_chain')
        self.coop_reward_mode = getattr(args, 'coop_reward_mode', 'released_scope')
        if self.coop_reward_mode not in ('released_scope', 'paper_pairwise'):
            raise ValueError('coop_reward_mode must be released_scope or paper_pairwise')
        self.train_actor_iters = args.train_actor_iters
        self.train_critic_iters = args.train_critic_iters
        self.train_phi_iters = args.train_phi_iters
        self.batch_size= int(args.batch_size)
        self.gamma= args.gamma
        self.lam= args.lam
        self.max_grad_norm = args.max_grad_norm
        self.clip_ratio = args.clip_ratio
        self.ent_factor=args.ent_factor
        self.adv_normal = args.adv_normal
        self.clip = args.clip
        self.grad_multi=args.grad_multi   # sum or mean
        self.minibatch_num=args.minibatch_num
        self.parallel_episode= args.parallel_episode
        self.parallel_way = args.parallel_way
        self.parallel_queue=args.parallel_queue

        self.use_orthogonal=args.use_orthogonal
        self.use_value_clip=args.use_value_clip
        self.use_valuenorm=args.use_valuenorm
        self.use_huberloss=args.use_huberloss
        self.huber_delta=10
        self.use_lr_anneal = args.use_lr_anneal
        self.use_GAEreturn = args.use_GAEreturn
        self.use_rnn = args.use_rnn
        self.use_GAT = args.use_GAT
        self.use_GCN = args.use_GCN
        self.use_DGCN = args.use_DGCN
        self.use_dropout=args.use_dropout
        self.use_neighbor_state = args.use_neighbor_state
        self.adj_rank = args.adj_rank
        self.merge_method = args.merge_method
        self.use_auxi = args.use_auxi
        self.auxi_loss = args.auxi_loss
        self.auxi_effi = args.auxi_effi
        self.use_regularize = args.use_regularize
        self.regularize_alpha = args.regularize_alpha
        self.use_fake_auxi = args.use_fake_auxi
        self.activate_fun = args.activate_fun
        self.feature_normal = args.feature_normal
        self.feature_scope_path = args.feature_scope_path
        self.od_edge_threshold = args.od_edge_threshold
        self.rm_state = args.rm_state
        self.global_emb = args.global_emb
        self.use_relocation_quota_projection = getattr(args, 'use_relocation_quota_projection', False)
        self.use_stochastic_quota_allocator = getattr(
            args, 'use_stochastic_quota_allocator', False)
        self.use_learned_quota_allocator = getattr(args, 'use_learned_quota_allocator', False)
        self.use_risk_aware_quota_allocator = getattr(args, 'use_risk_aware_quota_allocator', False)
        self.use_i2_v3_od_quota = getattr(args, 'use_i2_v3_od_quota', False)
        self.i2_v3_no_od_residual = getattr(args, 'i2_v3_no_od_residual', False)
        self.i2_v2_gate_invalid_risk_residual = getattr(
            args, 'i2_v2_gate_invalid_risk_residual', False)
        self.train_quota_allocator = (self.use_learned_quota_allocator
                                      or self.use_risk_aware_quota_allocator)
        self.report_i2_risk_allocation_diagnostics = getattr(
            args, 'report_i2_risk_allocation_diagnostics', False)
        self.report_i2_v2_probability_diagnostics = getattr(
            args, 'report_i2_v2_probability_diagnostics', False)
        self.report_i2_v2_component_diagnostics = getattr(
            args, 'report_i2_v2_component_diagnostics', False)
        self.relocation_quota_ratio = getattr(args, 'relocation_quota_ratio', 0.31)
        if (self.use_stochastic_quota_allocator
                and self.use_learned_quota_allocator):
            raise ValueError('Stochastic and learned quota allocators are mutually exclusive.')
        if ((self.use_stochastic_quota_allocator or self.use_learned_quota_allocator)
                and not self.use_relocation_quota_projection):
            raise ValueError('Stochastic/learned quota allocator requires relocation quota projection.')
        if self.use_risk_aware_quota_allocator and (
                not self.use_relocation_quota_projection
                or self.use_stochastic_quota_allocator or self.use_learned_quota_allocator):
            raise ValueError('Risk-aware quota allocator requires projection and excludes other allocator modes.')
        if self.i2_v2_gate_invalid_risk_residual and not self.use_risk_aware_quota_allocator:
            raise ValueError('Gated V2 requires risk-aware quota allocation.')
        if self.use_i2_v3_od_quota and not (self.use_risk_aware_quota_allocator
                and self.i2_v2_gate_invalid_risk_residual):
            raise ValueError('V3 requires the Gated V2 allocator backbone.')
        if self.i2_v3_no_od_residual and not self.use_i2_v3_od_quota:
            raise ValueError('OD ablation requires V3 mode.')
        if self.use_relocation_quota_projection:
            if not 0 <= self.relocation_quota_ratio <= 1:
                raise ValueError('relocation_quota_ratio must be in [0, 1]')
            if (args.FM_mode != 'RLmerge' or args.meta_choose != 0
                    or self.global_emb or self.remove_fake_order):
                raise ValueError('I2 requires RLmerge, meta_choose=0, global_emb=False and stay-local enabled')
            if self.grad_multi != 'mean' or not self.clip:
                raise ValueError('I2 requires the official per-draw clipped PPO mean objective')
        self.use_tail_service_constraint = getattr(args, 'use_tail_service_constraint', False)
        self.tail_service_budget = getattr(args, 'tail_service_budget', 0.10)
        self.tail_use_cost_critic = getattr(args, 'tail_use_cost_critic', True)
        self.tail_use_dual = getattr(args, 'tail_use_dual', True)
        self.tail_fixed_penalty_beta = getattr(args, 'tail_fixed_penalty_beta', 0.1)
        self.tail_service_dual_lr = getattr(args, 'tail_service_dual_lr', 0.01)
        self.tail_service_lambda_max = getattr(args, 'tail_service_lambda_max', 10.0)
        self.lambda_dual = float(getattr(args, 'tail_service_lambda_init', 0.0))
        if self.use_order_time:
            order_emb_choose=2
            order_contin_dim = self.order_dim-3
        else:
            order_emb_choose=1
            order_contin_dim = self.order_dim-2
        self.state_emb_choose = args.state_emb_choose
        self.state_remove = args.state_remove

        self.actor_decen = not args.actor_centralize
        self.critic_decen = not args.critic_centralize

        if self.use_GAT:
            self.adj_rank=1
        if self.use_GCN:
            self.adj_rank=args.adj_rank

        self.device=device
        self.env = env
        self.adj=self.compute_neighbor_tensor()
        if self.use_GCN:
            self.adj = self.normalize_adj(self.compute_edge_tensor())
        if self.use_DGCN:
            self.adj = self.compute_edge_tensor()

        self.meta_scope = args.meta_scope
        self.meta_choose = args.meta_choose
        if self.meta_choose==0:
            self.meta_scope=0
        self.local_value_dim = 1 if self.coop_reward_mode == 'paper_pairwise' else self.meta_scope+1
        self.phi_output_dim = self.agent_num if self.coop_reward_mode == 'paper_pairwise' else self.meta_scope+1


        # optimizers
        if self.use_mdp==0:
            self.MDP = None
        elif self.use_mdp==1:
            self.MDP = MdpAgent()
        elif self.use_mdp==2:
            self.MDP = DeepMdpAgent(self.agent_num, self.TIME_LEN, embedding_dim=128, driver_num=self.driver_num ,init=self.use_orthogonal, activate_fun=self.activate_fun)

        self.actor = Actor(self.agent_num, self.TIME_LEN, 128, self.state_dim-2, 
                            order_contin_dim ,
                            self.use_orthogonal, 
                            self.use_rnn, 
                            self.use_GAT and (not self.actor_decen), 
                            self.use_GCN and (not self.actor_decen), 
                            self.use_DGCN and (not self.actor_decen), 
                            self.adj,
                            self.use_neighbor_state and (not self.actor_decen), 
                            self.merge_method , 
                            self.use_auxi or self.use_fake_auxi>0 ,
                            activate_fun = self.activate_fun,
                            global_emb= self.global_emb,
                            order_emb_choose=order_emb_choose,
                            state_emb_choose=self.state_emb_choose,
                            state_remove = self.state_remove) 
        if self.meta_choose >0:
            self.actor_old = Actor(self.agent_num, self.TIME_LEN, 128, self.state_dim-2, 
                            order_contin_dim ,
                            self.use_orthogonal, 
                            self.use_rnn, 
                            self.use_GAT and (not self.actor_decen), 
                            self.use_GCN and (not self.actor_decen), 
                            self.use_DGCN and (not self.actor_decen), 
                            self.adj,
                            self.use_neighbor_state and (not self.actor_decen), 
                            self.merge_method , 
                            self.use_auxi or self.use_fake_auxi>0 ,
                            activate_fun = self.activate_fun,
                            global_emb= self.global_emb,
                            order_emb_choose=order_emb_choose,
                            state_emb_choose=self.state_emb_choose,
                            state_remove = self.state_remove) 
            self.actor_new = Actor(self.agent_num, self.TIME_LEN, 128, self.state_dim-2, 
                            order_contin_dim ,
                            self.use_orthogonal, 
                            self.use_rnn, 
                            self.use_GAT and (not self.actor_decen), 
                            self.use_GCN and (not self.actor_decen), 
                            self.use_DGCN and (not self.actor_decen), 
                            self.adj,
                            self.use_neighbor_state and (not self.actor_decen), 
                            self.merge_method , 
                            self.use_auxi or self.use_fake_auxi>0 ,
                            activate_fun = self.activate_fun,
                            global_emb= self.global_emb,
                            order_emb_choose=order_emb_choose,
                            state_emb_choose=self.state_emb_choose,
                            state_remove = self.state_remove) 
        self.critic = Critic(self.agent_num, self.TIME_LEN, 128, self.state_dim-2, order_contin_dim,self.use_orthogonal, 
                            self.use_rnn, 
                            self.use_GAT and (not self.critic_decen), 
                            self.use_GCN and (not self.critic_decen), 
                            self.use_DGCN and (not self.critic_decen), 
                            self.adj,
                            self.use_neighbor_state and (not self.critic_decen), 
                            self.merge_method , 
                            self.use_auxi or self.use_fake_auxi>0,
                            activate_fun = self.activate_fun,
                            state_emb_choose=self.state_emb_choose,
                            meta_scope=self.meta_scope,
                            meta_choose=self.meta_choose,
                            state_remove = self.state_remove,
                            coop_reward_mode=self.coop_reward_mode)

        if self.use_tail_service_constraint:
            self.cost_critic = Critic(
                self.agent_num, self.TIME_LEN, 128, self.state_dim - 2, order_contin_dim,
                self.use_orthogonal,
                self.use_rnn,
                self.use_GAT and (not self.critic_decen),
                self.use_GCN and (not self.critic_decen),
                self.use_DGCN and (not self.critic_decen),
                self.adj,
                self.use_neighbor_state and (not self.critic_decen),
                self.merge_method,
                False,
                activate_fun=self.activate_fun,
                state_emb_choose=self.state_emb_choose,
                meta_scope=0,
                meta_choose=0,
                state_remove=self.state_remove,
                coop_reward_mode='released_scope')
        else:
            self.cost_critic = None

        # Set up optimizers for policy and value function
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr, eps=1e-5)

        self.critic_local_param = list(self.critic.state_layer.parameters())+ list(self.critic.local_value_layer.parameters())
        self.critic_optimizer = torch.optim.Adam(self.critic_local_param, lr=self.critic_lr, eps=1e-5)

        if self.use_tail_service_constraint:
            self.cost_critic_optimizer = torch.optim.Adam(self.cost_critic.parameters(), lr=self.critic_lr, eps=1e-5)
        else:
            self.cost_critic_optimizer = None

        if self.meta_choose>0:
            self.meta_param = list(self.critic.Phi_layer.parameters())
            self.critic_global_param = list(self.critic.global_value_layer.parameters())+ list(self.critic.global_fc_layer.parameters())
            self.meta_optimizer = torch.optim.Adam(self.meta_param, lr=self.meta_lr)
            self.critic_global_optimizer = torch.optim.Adam(self.critic_global_param, lr=self.critic_lr, eps=1e-5)
            self.update_policy(self.actor_old,self.actor)
            self.update_policy(self.actor_new,self.actor)
        else:
            self.meta_optimizer = None
            self.critic_global_optimizer = None

        if self.train_quota_allocator:
            self.quota_allocator = QuotaAllocator(self.hidden_dim)
            if self.use_risk_aware_quota_allocator:
                # Isolate new initialization from the existing policy's sampling RNG.
                with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                    self.quota_risk_branch = QuotaRiskBranch()
                quota_parameters = list(self.quota_allocator.parameters()) + list(self.quota_risk_branch.parameters())
                if self.use_i2_v3_od_quota:
                    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                        self.quota_od_branch = QuotaODBranch()
                    quota_parameters += list(self.quota_od_branch.parameters())
            else:
                quota_parameters = self.quota_allocator.parameters()
            self.quota_allocator_optimizer = torch.optim.Adam(
                quota_parameters, lr=self.actor_lr, eps=1e-5)
        else:
            self.quota_allocator = None
            self.quota_allocator_optimizer = None


        if self.use_valuenorm:
            self.value_local_normalizer = ValueNorm(self.local_value_dim).to(self.device)
            self.value_global_normalizer = ValueNorm(1).to(self.device)
            self.cost_value_normalizer = ValueNorm(1).to(self.device) if self.use_tail_service_constraint else None
        else:
            self.value_local_normalizer = None
            self.value_global_normalizer = None
            self.cost_value_normalizer = None
        
        self.buffer = Replay_buffer(args.memory_size, self.state_dim, self.order_dim ,self.action_dim, self.hidden_dim,
                            self.max_order_num, self.agent_num, self.gamma, self.lam,
                            adv_normal = self.adv_normal, 
                            parallel_queue=self.parallel_queue, 
                            value_local_normalizer=self.value_local_normalizer, 
                            value_global_normalizer=self.value_global_normalizer, 
                            cost_value_normalizer=self.cost_value_normalizer,
                            use_GAEreturn=self.use_GAEreturn ,
                            actor_decen=self.actor_decen, 
                            critic_decen=self.critic_decen, 
                            local_value_dim=self.local_value_dim,
                            adj = self.env.neighbor_dis,
                            args = args) if build_buffer else None

        self.neighbor_num=None
    
        if self.feature_normal==3:
            self.feature_scope = self.load_feature_scope(self.feature_scope_path)

        self.step = 0

        if build_buffer:
            print('PPO init')

    def set_seed(self,seed=0):
        return set_global_seed(seed)

    def move_device(self,device):
        self.actor=self.actor.to(device)
        self.critic=self.critic.to(device)
        if self.train_quota_allocator:
            self.quota_allocator = self.quota_allocator.to(device)
            if self.use_risk_aware_quota_allocator:
                self.quota_risk_branch = self.quota_risk_branch.to(device)
                if self.use_i2_v3_od_quota:
                    self.quota_od_branch = self.quota_od_branch.to(device)
        if self.use_tail_service_constraint:
            self.cost_critic = self.cost_critic.to(device)
        if self.use_mdp==2:
            self.MDP = self.MDP.to(device)
        if self.meta_choose>0:
            self.actor_old = self.actor_old.to(device)
            self.actor_new = self.actor_new.to(device)

    def save_param(self, save_dir,save_name='param', *, checkpoint_method=None):
        state = {
            'step': self.step,
            'actor net':self.actor.state_dict(),
            'critic net':self.critic.state_dict() ,
            'actor optimizer':self.actor_optimizer.state_dict(),
            'critic optimizer': self.critic_optimizer.state_dict()
            }
        if checkpoint_method is not None:
            state['method'] = checkpoint_method
        if self.use_tail_service_constraint:
            state.update({
                'cost critic net': self.cost_critic.state_dict(),
                'cost critic optimizer': self.cost_critic_optimizer.state_dict(),
                'cost value normalizer': self.cost_value_normalizer.state_dict() if self.cost_value_normalizer is not None else None,
                'lambda dual': self.lambda_dual,
                'tail update step': self.step,
            })
        if self.train_quota_allocator:
            state.update({
                'quota_allocator': self.quota_allocator.state_dict(),
                'quota_allocator_optimizer': self.quota_allocator_optimizer.state_dict(),
            })
        if self.use_risk_aware_quota_allocator:
            state['quota_allocator_mode'] = (
                ('risk_aware_v3_no_od' if self.i2_v3_no_od_residual else 'risk_aware_v3_od')
                if self.use_i2_v3_od_quota else
                'risk_aware_v2_gated' if self.i2_v2_gate_invalid_risk_residual
                else 'risk_aware_v2')
            state['quota_risk_branch'] = self.quota_risk_branch.state_dict()
            if self.use_i2_v3_od_quota:
                state['quota_od_branch'] = self.quota_od_branch.state_dict()
        if self.use_stochastic_quota_allocator:
            state['quota_allocator_mode'] = 'stochastic_proportional'
        checkpoint_path = os.path.join(save_dir, save_name + '.pkl')
        temporary_path = checkpoint_path + '.tmp'
        torch.save(state, temporary_path)
        os.replace(temporary_path, checkpoint_path)

    def load_param(self,load_dir,resume=False, *, checkpoint_method=None):
        state=torch.load(load_dir)
        if checkpoint_method is not None and state.get('method') != checkpoint_method:
            raise ValueError('Checkpoint method must be {}'.format(checkpoint_method))
        expected_v2_mode = (
            ('risk_aware_v3_no_od' if self.i2_v3_no_od_residual else 'risk_aware_v3_od')
            if self.use_i2_v3_od_quota else
            'risk_aware_v2_gated' if self.i2_v2_gate_invalid_risk_residual else 'risk_aware_v2')
        if self.use_risk_aware_quota_allocator:
            if (state.get('quota_allocator_mode') != expected_v2_mode
                    or 'quota_allocator' not in state or 'quota_risk_branch' not in state
                    or (self.use_i2_v3_od_quota and 'quota_od_branch' not in state)):
                raise RuntimeError('Risk-aware quota checkpoint mode or network state does not match the requested mode.')
        elif state.get('quota_allocator_mode') in (
                'risk_aware_v2', 'risk_aware_v2_gated', 'risk_aware_v3_od', 'risk_aware_v3_no_od'):
            raise RuntimeError('Risk-aware quota checkpoint requires its matching allocator mode.')
        if (self.use_stochastic_quota_allocator
                and state.get('quota_allocator_mode') != 'stochastic_proportional'):
            raise RuntimeError(
                'Stochastic-I2 checkpoint marker is missing; refusing a checkpoint from another allocator mode.')
        self.actor.load_state_dict(state['actor net'])
        self.critic.load_state_dict(state['critic net'])
        if self.train_quota_allocator:
            if 'quota_allocator' not in state:
                raise RuntimeError('Learned quota allocator state is missing from checkpoint.')
            self.quota_allocator.load_state_dict(state['quota_allocator'])
            if self.use_risk_aware_quota_allocator:
                self.quota_risk_branch.load_state_dict(state['quota_risk_branch'])
                if self.use_i2_v3_od_quota:
                    self.quota_od_branch.load_state_dict(state['quota_od_branch'])
        if self.use_tail_service_constraint:
            required = ('cost critic net', 'lambda dual')
            missing = [key for key in required if key not in state]
            if missing:
                raise ValueError('Tail-service checkpoint is missing: {}'.format(', '.join(missing)))
            self.cost_critic.load_state_dict(state['cost critic net'])
            self.lambda_dual = float(state['lambda dual'])
            if self.cost_value_normalizer is not None and state.get('cost value normalizer') is not None:
                self.cost_value_normalizer.load_state_dict(state['cost value normalizer'])
        if resume:
            self.step = int(state.get('tail update step', state.get('step', 0)))
            self.actor_optimizer.load_state_dict(state['actor optimizer'])
            self.critic_optimizer.load_state_dict(state['critic optimizer'])
            if self.use_tail_service_constraint:
                self.cost_critic_optimizer.load_state_dict(state['cost critic optimizer'])
            if self.train_quota_allocator:
                if 'quota_allocator_optimizer' not in state:
                    raise RuntimeError('Learned quota allocator optimizer state is missing from checkpoint.')
                self.quota_allocator_optimizer.load_state_dict(state['quota_allocator_optimizer'])

    def update_policy(self,net_old,net_new):
        net_old.load_state_dict(net_new.state_dict())

    def load_feature_scope(self, feature_scope_path=None, dir='../save'):
        if feature_scope_path is None:
            feature_scope_path = os.path.join(dir, 'feature_{}.pkl'.format(self.agent_num))
        elif not os.path.isfile(feature_scope_path):
            raise FileNotFoundError(
                'Explicit --feature_scope_path does not exist: {}'.format(feature_scope_path)
            )
        with open(feature_scope_path, 'rb') as f:
            feature = pickle.load(f)
        state = torch.max(torch.abs(feature['state']),dim=0)[0]
        state[state==0]=5
        order = torch.max(torch.abs(feature['order']),dim=0)[0]
        order[order==0]=5
        feature_scope = {
            'state':state,
            'order':order
        }
        return feature_scope

    def check_grad(self,net):
        for name, parms in net.named_parameters(): 
            print('-->name:', name, '-->grad_requirs:',parms.requires_grad, \
                ' -->grad_value:',parms.grad)

    def normalize_adj(self, adj):
        """Symmetrically normalize adjacency matrix."""
        rowsum = adj.sum(dim=-1, keepdim=True) # D
        d_inv_sqrt = torch.pow(rowsum, -0.5) # D^-0.5
        d_inv_sqrt[rowsum==0] = 0.
        normalize_adj = d_inv_sqrt*adj*(d_inv_sqrt.T)
        return normalize_adj
            
    def compute_edge_tensor(self):
        if self.env.order_param is not None:
            adj = torch.from_numpy( self.env.order_param.sum(-1) ).float()
            adj[adj < self.od_edge_threshold] = 0
        else:
            neighbors = [node.layers_neighbors_id for node in self.env.nodes]
            adj= torch.zeros((self.agent_num,self.agent_num),dtype=torch.float32)
            for i in range(self.agent_num):
                #adj[i,i]=1
                for k in range(self.env.l_max):
                    index= adj[i]>0
                    adj[i][index] = adj[i][index]+self.env.order_time_dist[k]
                    adj[i,neighbors[i][k]]=self.env.order_time_dist[k]
            adj = adj/torch.sum(adj,dim=-1,keepdim=True)
            order_num = torch.zeros(self.agent_num, dtype=torch.float32)
            for order_dist in self.env.order_num_dist:
                for i in range(self.agent_num):
                    order_num[i]+=order_dist[i][0]
            order_num/=len(self.env.order_num_dist)
            adj = adj*order_num[:,None]
            adj[adj<0.05]=0
        return adj.to(self.device)


    def compute_neighbor_tensor(self):
        neighbors = [node.layers_neighbors_id for node in self.env.nodes]
        adj= torch.zeros((self.agent_num,self.agent_num),dtype=torch.float32)
        for i in range(self.agent_num):
            adj[i,i]=1
            for k in range(self.adj_rank):
                adj[i,neighbors[i][k]]=1
        '''
        if self.phi_method==0:
            neighbor_tensor=torch.zeros((self.coop_scope+1,self.agent_num,self.agent_num),dtype=torch.float)
            for i in range(self.agent_num):
                neighbor_tensor[0,i,i]=1
                for rank in range(self.coop_scope):
                    neighbor_tensor[rank+1,i,neighbors[i][rank]]=1
            neighbor_tensor=neighbor_tensor.to(self.device)
            neighbor_tensor/= torch.sum(neighbor_tensor,dim=2,keepdim=True)
            neighbor_tensor=neighbor_tensor[:,:,:,None].transpose(0,3).squeeze(0)[:,:,None,:]
        elif self.phi_method==1:
            neighbor_tensor=torch.zeros((self.agent_num,self.agent_num),dtype=torch.float)
            for i in range(self.agent_num):
                neighbor_tensor[i,i]=1
                for rank in range(self.coop_scope):
                    neighbor_tensor[i,neighbors[i][rank]]=1
            neighbor_tensor=neighbor_tensor.to(self.device)
            neighbor_tensor/=torch.sum(neighbor_tensor,dim=1,keepdim=True)
        '''
        return adj.to(self.device)

    def normalize_feature(self,feature):
        feature_min= torch.min(feature,dim=0, keepdims=True)[0]
        feature-=feature_min
        feature_max = torch.max(feature,dim=0, keepdims=True)[0]
        feature_max[feature_max==0]=1
        feature/= feature_max
        feature = (feature-0.5)*2
        return feature


    def process_state(self,s, t):
        s=np.stack(s,axis=0)
        if self.args.log_feature:
            self.logs.record_state_minmax(s)
        if self.feature_normal==1:
            feature_max= np.max(s[:,1:],axis=0, keepdims=True)
            feature_max[feature_max==0]=1
            s[:,1:]/=feature_max
        elif self.feature_normal==2:
            norm_s = torch.from_numpy(s[:,1:])
            norm_s = torch.clamp(norm_s,-20,20)
            norm_s = self.normalize_feature(norm_s)
            s[:,1:] = norm_s.numpy()
        elif self.feature_normal==3:
            state_scope = self.feature_scope['state'].numpy()
            s[:,1:] /= state_scope[None,1:]
        if self.use_state_diff:
            if t==0:
                self.record_last_state=np.zeros((s.shape[0], self.state_diff_dim))
            else:
                self.record_last_state = s[:,1:1+self.state_diff_dim]-self.record_last_state
            s = np.concatenate([s,self.record_last_state], axis=-1)
            self.record_last_state = s[:,1:1+self.state_diff_dim]

        if 'fea' in self.rm_state:
            s[:,1:] = 0
        if 'time' in self.rm_state:
            t=0
        if 'id' in self.rm_state:
            s[:,0] = 0
        '''
        onehot_grid_id = np.eye(self.agent_num)
        if self.state_time==0:
            state= np.concatenate([onehot_grid_id,s[:,1:]],axis=1)
        elif self.state_time==1:
            time = np.zeros((s.shape[0],1),dtype=float)
            time[:,0]= t/self.TIME_LEN
            state= np.concatenate([onehot_grid_id, time ,s[:,1:]],axis=1)
        elif self.state_time==2:
            time= np.zeros((s.shape[0],self.TIME_LEN))
            time[:, int(t)]=1
            state= np.concatenate([onehot_grid_id, time ,s[:,1:]],axis=1)
        '''
        time = np.zeros((s.shape[0],1),dtype=float)
        time[:,0]=t
        state=np.concatenate([ time ,s],axis=1)
        return torch.Tensor(state)

    def add_order_value(self,order_state):
        if self.use_mdp==0:
            return order_state
        for i in range(len(order_state)):
            for j,o in enumerate(order_state[i]):
                o+= [self.MDP.get_value(o)]
        return order_state

    def remove_order_grid(self,order):
        if self.order_grid:
            return order
        else:
            order[:,:,:2]=0
            return order

    def mask_fake(self,order,mask):
        if self.remove_fake_order==False:
            return mask
        else:
            return mask & (order[:,:,4]<0)

    def add_new_entropy(self,env,order):
        driver_num= torch.Tensor([node.idle_driver_num for node in env.nodes])+1e-5
        order_num= torch.Tensor([node.real_order_num for node in env.nodes])+1e-5
        driver_order=torch.stack([driver_num,order_num],dim=1)
        ORR_entropy= torch.min(driver_order,dim=1)[0]/torch.max(driver_order,dim=1)[0]
        node=order[:,:,:2].long()
        entropy_feature= ORR_entropy[node[:,:,1]]-ORR_entropy[node[:,:,0]]
        driver_num_feature = driver_num[node[:,:,1]]-driver_num[node[:,:,0]]
        order_num_feature = order_num[node[:,:,1]]-order_num[node[:,:,0]]
        order[:,:,5]=entropy_feature
        order= torch.cat([order,driver_num_feature[:,:,None],order_num_feature[:,:,None]],-1)
        return order

    def add_mdp(self, order_state,  t):
        t = t%self.TIME_LEN
        if self.use_mdp==0:
            return order_state
        # order_state.shape = (order num, 7)    7 is 特征维度 begin node, end node, price, duration ,service type, entropy]
        mdp_state = torch.zeros((order_state.shape[0],4), dtype=torch.long)  # [t0,s0,t1,s1]
        mdp_state[:,0] = t
        mdp_state[:,2] = t+order_state[:,3]
        mdp_state[:,1] = order_state[:,0]
        mdp_state[:,3] = order_state[:,1]
        mdp_state[:,2] = torch.clamp(mdp_state[:,2],0,self.TIME_LEN-1)
        if self.use_mdp==2:
            with torch.no_grad():
                cur_value = self.MDP.get_value(mdp_state[:,0:2].to(self.device)).cpu().squeeze(1)
                next_value = self.MDP.get_value(mdp_state[:,2:4].to(self.device)).cpu().squeeze(1)
            target_value = next_value*torch.pow(self.gamma,mdp_state[:,2]-mdp_state[:,0])
            target_value = target_value+order_state[:,2]
            adv = target_value-cur_value
            self.MDP.memory_info(mdp_state[:,:2], target_value)
            order_state[:,-1] = adv
            return order_state
        
    def process_order(self,order_state, t):
        #[begin node, end node, price, duration ,service type, entropy]
        order_num = [len(order_state[i]) for i in range(len(order_state))]
        assert np.max(order_num) <= self.max_order_num , 'overflow, grid {} order num {}'.format(np.argmax(order_num), np.max(order_num))
        #order_dim_origin= self.order_dim-2 if self.new_order_entropy else self.order_dim
        if self.use_mdp:
            order_dim_origin = 7
        else:
            order_dim_origin = 6
        order=torch.zeros((self.agent_num,self.max_order_num,order_dim_origin),dtype=float32)
        mask=torch.zeros((self.agent_num,self.max_order_num),dtype=torch.bool)
        #if self.use_mdp:
        #    order_dim_state = order_dim_origin-1
        #else:
        #    order_dim_state = order_dim_origin
        for i in range(len(order_state)):
            order[i,:order_num[i], :7]= torch.Tensor(order_state[i])
            mask[i,:order_num[i]]=1
        if self.use_mdp>0:
            order[mask] = self.add_mdp(order[mask], t)
        if self.new_order_entropy:
            order=self.add_new_entropy(self.env,order)
        if self.use_order_time:
            time_fea = torch.ones((order.shape[0],order.shape[1],1))*t
            order = torch.cat([time_fea,order],dim=-1)
        contin_dim = 2 if not self.use_order_time else 3 
        if self.args.log_feature:
            self.logs.record_order_minmax(order[mask])
        if self.feature_normal==1:
            order[:,:,contin_dim:]=torch.clamp(order[:,:,contin_dim:],-10,10)
            feature_scale= torch.max(torch.abs(order[:,:,contin_dim:]))
            feature_scale[feature_scale==0]=1
            order[:,:,contin_dim:]/=feature_scale
        elif self.feature_normal==2:
            norm_order=torch.clamp(order[:,:,contin_dim:],-20,20)
            norm_order = self.normalize_feature(norm_order.view(-1,norm_order.shape[-1]))
            order[:,:,contin_dim:] = norm_order.view(order.shape[0],order.shape[1], norm_order.shape[-1])
        elif self.feature_normal==3:
            order_scope = self.feature_scope['order']
            order[:,:,contin_dim:]/= order_scope[None,None,contin_dim:]
        return order,mask

    def action_process(self,action):
        low = self.action_space_low
        high = self.action_space_high
        action = low + (action + 1.0) * 0.5 * (high - low)
        action = np.clip(action, low, high)
        return action

    def allocate_relocation_quota(self, eligible):
        total = sum(eligible)
        city_quota = math.floor(self.relocation_quota_ratio * total)
        regional = [0] * len(eligible)
        if total:
            # Common denominator: integer remainders give exact, deterministic ties.
            numerators = [city_quota * count for count in eligible]
            regional = [value // total for value in numerators]
            ranked = sorted(range(len(eligible)), key=lambda i: (
                -(numerators[i] % total), self.env.nodes[i].get_node_index()))
            for i in ranked[:city_quota - sum(regional)]:
                regional[i] += 1
        if sum(regional) != city_quota or any(
                quota < 0 or quota > count for quota, count in zip(regional, eligible)):
            raise RuntimeError('I2 regional quota allocation invariant failed')
        return city_quota, regional

    @staticmethod
    def allocator_sequence_logprob(delta, eligible, token_region, token_count):
        if delta.ndim == 2:
            delta = delta.unsqueeze(0)
        if eligible.ndim == 1:
            eligible = eligible.unsqueeze(0)
        if token_region.ndim == 1:
            token_region = token_region.unsqueeze(0)
        token_count = token_count.reshape(-1).long()
        batch_size, region_num = eligible.shape
        if delta.shape != (batch_size, region_num, 1):
            raise RuntimeError('Allocator score shape does not match eligible counts')
        if token_region.shape[0] != batch_size or token_count.shape[0] != batch_size:
            raise RuntimeError('Allocator token sequence batch shape mismatch')
        max_tokens = int(token_count.max().item()) if token_count.numel() else 0
        if max_tokens == 0:
            zero = delta.sum(dim=(1, 2), keepdim=False).unsqueeze(-1) * 0
            return zero, zero
        if max_tokens > token_region.shape[1]:
            raise RuntimeError('Allocator token count exceeds stored sequence length')

        sequence = token_region[:, :max_tokens].long()
        valid = torch.arange(max_tokens, device=delta.device)[None, :] < token_count[:, None]
        if ((sequence < 0) | (sequence >= region_num))[valid].any():
            raise RuntimeError('Allocator token sequence contains an invalid region index')
        one_hot = F.one_hot(sequence.clamp(0, region_num - 1), num_classes=region_num)
        one_hot = one_hot.to(delta.dtype) * valid.unsqueeze(-1)
        selected_before = one_hot.cumsum(dim=1) - one_hot
        remaining = eligible.to(delta.dtype).unsqueeze(1) - selected_before
        selected_remaining = torch.gather(remaining, -1, sequence.unsqueeze(-1)).squeeze(-1)
        if (selected_remaining[valid] <= 0).any():
            raise RuntimeError('Allocator token sequence exceeds regional capacity')

        token_logits = delta.squeeze(-1).unsqueeze(1) + torch.log(remaining.clamp_min(1))
        token_logits = token_logits.masked_fill(
            valid.unsqueeze(-1) & (remaining <= 0), -math.inf)
        token_logits = torch.where(
            valid.unsqueeze(-1), token_logits, torch.zeros_like(token_logits))
        token_logprob = F.log_softmax(token_logits, dim=-1)
        selected_logprob = torch.gather(
            token_logprob, -1, sequence.unsqueeze(-1)).squeeze(-1)
        joint_logprob = (selected_logprob * valid).sum(dim=1, keepdim=True)
        if not torch.isfinite(joint_logprob).all():
            raise RuntimeError('Allocator joint log probability is not finite')

        probability = token_logprob.exp()
        entropy_term = torch.where(
            torch.isfinite(token_logprob), probability * token_logprob,
            torch.zeros_like(token_logprob))
        token_entropy = -entropy_term.sum(dim=-1)
        entropy_mean = (
            (token_entropy * valid).sum(dim=1, keepdim=True)
            / token_count.clamp_min(1).to(delta.dtype).unsqueeze(-1))
        return joint_logprob, entropy_mean

    def quota_risk_residual(self, risk_features):
        residual = self.quota_risk_branch(risk_features)
        if self.i2_v2_gate_invalid_risk_residual:
            residual = residual * risk_features[..., 1:2]
        return residual

    @staticmethod
    def quota_od_input(prob, edge_features, edge_mask):
        weights = prob * edge_mask.to(prob.dtype)
        weighted = (weights.unsqueeze(-1) * edge_features).sum(dim=-2)
        return torch.cat((weighted, weights.sum(dim=-1, keepdim=True)), dim=-1)

    def pre_decision_quota_od(self, logits, order, mask, order_idx, risk_features):
        if risk_features is None:
            raise RuntimeError('V3 requires decision-time risk features')
        edge_mask = torch.zeros_like(mask, dtype=torch.bool, device=logits.device)
        for i, node in enumerate(self.env.nodes):
            prefix = node.fleet_order_num
            if prefix >= self.max_order_num or prefix >= len(order_idx[i]):
                raise RuntimeError('Fleet prefix leaves no stay-local candidate')
            for k in range(prefix):
                origin, index = order_idx[i][k]
                candidate = node.orders[index]
                if (origin != i or candidate.get_service_type() <= 0
                        or candidate.get_end_position_id() != int(order[i, k, 1].item())):
                    raise RuntimeError('V3 Fleet prefix or destination differs from current orders')
            edge_mask[i, :prefix] = mask[i, :prefix].to(logits.device)
        if not torch.isfinite(logits[mask.to(logits.device)]).all():
            raise RuntimeError('V3 Actor logits are not finite on feasible candidates')
        prob = F.softmax(logits.masked_fill(~mask.to(logits.device), -math.inf), dim=-1)
        prob = prob.masked_fill(~edge_mask, 0).detach()
        destination = order[..., 1].long().to(logits.device)
        if ((destination[edge_mask] < 0) | (destination[edge_mask] >= self.agent_num)).any():
            raise RuntimeError('Fleet destination index is invalid')
        counts = torch.tensor([[node.real_order_num, node.fleet_driver_num]
                               for node in self.env.nodes], dtype=logits.dtype, device=logits.device)
        counts = (torch.log1p(counts.clamp_min(0)) / math.log1p(2000)).clamp(0, 1)
        risk = torch.as_tensor(risk_features, dtype=logits.dtype, device=logits.device).detach()
        region = torch.cat((counts, risk), dim=-1)
        origin = region[:, None, :].expand(-1, self.max_order_num, -1)
        destination_features = region[destination.clamp(0, self.agent_num - 1)]
        edge_features = torch.cat((origin, destination_features), dim=-1)
        edge_features = edge_features.masked_fill(~edge_mask.unsqueeze(-1), 0).detach()
        return prob, edge_features, edge_mask.detach()

    def sample_stochastic_relocation_quota(self, eligible, state_emb=None, risk_features=None,
                                           od_data=None):
        if self.train_quota_allocator:
            if state_emb is None:
                raise RuntimeError('Learned quota allocation requires Actor state embeddings')
            allocation_device = state_emb.device
        else:
            allocation_device = self.device
        eligible_tensor = torch.as_tensor(
            eligible, dtype=torch.long, device=allocation_device)
        total = int(eligible_tensor.sum().item())
        city_quota = math.floor(self.relocation_quota_ratio * total)
        with torch.no_grad():
            if self.train_quota_allocator:
                detached_emb = state_emb.detach()
                delta = self.quota_allocator(detached_emb)
                if (self.report_i2_v2_probability_diagnostics
                        or self.report_i2_v2_component_diagnostics):
                    base_score = delta.clone()
                if self.use_risk_aware_quota_allocator:
                    if risk_features is None:
                        raise RuntimeError('Risk-aware V2 requires a pre-decision risk snapshot')
                    risk_features = torch.as_tensor(
                        risk_features, device=delta.device, dtype=delta.dtype)
                    if (risk_features.shape != (self.agent_num, 2)
                            or not torch.isfinite(risk_features).all()):
                        raise RuntimeError('Risk features must be finite with shape [num_regions, 2]')
                    risk_score = self.quota_risk_residual(risk_features)
                    delta = delta + risk_score
                    if self.use_i2_v3_od_quota:
                        if od_data is None:
                            raise RuntimeError('V3 requires pre-decision Fleet OD inputs')
                        od_prob, od_features, od_mask = (
                            value.to(delta.device) for value in od_data)
                        od_input = self.quota_od_input(od_prob, od_features, od_mask)
                        od_score = self.quota_od_branch(od_input) * (od_input[:, -1:] > 0)
                        if self.i2_v3_no_od_residual:
                            od_score = od_score * 0
                        delta = delta - od_score
            else:
                detached_emb = None
                delta = torch.zeros(
                    (self.agent_num, 1), dtype=torch.float32,
                    device=allocation_device)
            if delta.shape != (self.agent_num, 1) or not torch.isfinite(delta).all():
                raise RuntimeError('Allocator scores must be finite with shape [num_regions, 1]')
            if city_quota:
                slot_region = torch.repeat_interleave(
                    torch.arange(self.agent_num, device=delta.device), eligible_tensor)
                uniform = torch.rand(slot_region.shape, device=delta.device, dtype=delta.dtype)
                gumbel = -torch.log(-torch.log(
                    uniform.clamp_min(torch.finfo(delta.dtype).tiny)))
                slot_score = delta.squeeze(-1)[slot_region] + gumbel
                ordered_slot = torch.topk(slot_score, city_quota, sorted=True).indices
                token_region = slot_region[ordered_slot]
            else:
                token_region = torch.empty(0, dtype=torch.long, device=delta.device)
            token_count = torch.tensor([city_quota], dtype=torch.long, device=delta.device)
            old_logprob, entropy_mean = self.allocator_sequence_logprob(
                delta, eligible_tensor, token_region, token_count)

        regional_tensor = torch.bincount(token_region, minlength=self.agent_num)
        if (int(regional_tensor.sum().item()) != city_quota
                or (regional_tensor > eligible_tensor).any()
                or (eligible_tensor - regional_tensor < 0).any()):
            raise RuntimeError('Stochastic quota allocation invariant failed')
        if city_quota:
            deviation = 0.5 * torch.abs(
                regional_tensor.to(delta.dtype) / city_quota
                - eligible_tensor.to(delta.dtype) / total).sum().item()
        else:
            deviation = 0.0
        if self.train_quota_allocator:
            self.last_allocator_transition = dict(
                eligible=eligible_tensor.cpu().clone(),
                token_region=token_region.cpu().clone(),
                token_count=city_quota,
                old_logprob=float(old_logprob.item()),
                state_emb=detached_emb.cpu().clone(),
                valid=city_quota > 0,
            )
            if self.use_risk_aware_quota_allocator:
                self.last_allocator_transition['risk_features'] = risk_features.cpu().clone()
                if self.use_i2_v3_od_quota:
                    self.last_allocator_transition.update(
                        od_prob=od_prob.cpu().clone(),
                        od_features=od_features.cpu().clone(),
                        od_mask=od_mask.cpu().clone())
        self.last_i2_allocator_metrics = dict(
            allocator_score_std=float(delta.squeeze(-1).std(unbiased=False).item()),
            allocator_token_entropy=float(entropy_mean.item()),
            allocation_deviation_l1=float(deviation),
        )
        if self.use_risk_aware_quota_allocator:
            self.last_i2_allocator_metrics.update(
                quota_risk_branch_score_mean=float(risk_score.mean().item()),
                quota_risk_branch_score_std=float(risk_score.std(unbiased=False).item()),
                quota_risk_valid_ratio=float(risk_features[:, 1].mean().item()))
            if self.use_i2_v3_od_quota:
                self.last_i2_allocator_metrics.update(
                    quota_od_score_std=float(od_score.std(unbiased=False).item()),
                    quota_od_mass_mean=float(od_input[:, -1].mean().item()))
        if (self.report_i2_v2_probability_diagnostics
                or self.report_i2_v2_component_diagnostics):
            self.last_i2_v2_probability_state = dict(
                eligible=eligible_tensor.cpu().numpy().copy(),
                token_region=token_region.cpu().numpy().copy(),
                base_score=base_score.squeeze(-1).cpu().numpy().copy(),
                risk_score=risk_score.squeeze(-1).cpu().numpy().copy(),
                total_score=delta.squeeze(-1).cpu().numpy().copy())
        if (self.report_i2_risk_allocation_diagnostics
                and self.train_quota_allocator):
            self.last_i2_allocator_delta = delta.squeeze(-1).cpu().tolist()
        return city_quota, regional_tensor.cpu().tolist()

    @staticmethod
    def check_projected_probability(prob, mask):
        if (not torch.isfinite(prob).all() or (prob < 0).any()
                or (prob[~mask] != 0).any()
                or not torch.allclose(prob.sum(-1), torch.ones_like(prob.sum(-1)),
                                      rtol=1e-5, atol=1e-6)):
            raise RuntimeError('I2 projected probability must be finite, normalized and zero outside its mask')

    def action(self, state,order, state_rnn_actor, state_rnn_critic ,mask,order_idx ,device='cpu', random_action=False ,sample=True, MDP=None,need_full_prob=False, FM_mode='local', risk_features=None, *, preserve_candidate_indices=False):
        """ Compute current action for all grids give states
        :param s: grid_num x stat_dim,
        :return:
        """

        if self.use_relocation_quota_projection and (FM_mode != 'RLmerge' or need_full_prob):
            raise ValueError('I2 supports RLmerge per-draw probabilities only')
        if self.report_i2_risk_allocation_diagnostics:
            self.last_i2_allocator_delta = None
        mask=mask.bool()
        state=state.to(device)
        allocator_state_emb = None
        with torch.no_grad():
            if random_action:
                logits = torch.zeros(mask.shape, dtype=torch.float32, device=device)
                logits[~mask.to(device)] = -math.inf
                allocator_state_emb = (
                    self.actor.get_state_emb(self.actor.state_wrapper(state))
                    if self.train_quota_allocator else None)
            elif self.train_quota_allocator:
                logits, state_rnn_actor, allocator_state_emb = self.actor(
                    state, order.to(device), mask.to(device), self.adj,
                    state_rnn_actor.to(device), return_logit=True, return_state_emb=True)
            else:
                logits, state_rnn_actor = self.actor(state, order.to(device), mask.to(device), self.adj ,state_rnn_actor.to(device), return_logit = True)
            value_local, state_rnn_critic = self.critic(state, self.adj , state_rnn_critic.to(device))
            value_global, state_rnn_critic = self.critic.get_global_value(state, self.adj , state_rnn_critic.to(device))
        logits=logits.cpu()
        if self.use_i2_v3_od_quota:
            od_data = self.pre_decision_quota_od(logits, order, mask, order_idx, risk_features)
        #logits=torch.exp(logits)
        value_local=value_local.cpu()
        value_global = value_global.cpu()
        action=torch.zeros((self.agent_num,self.max_order_num),dtype=torch.float32)
        mask_order= torch.zeros((mask.shape[0],mask.shape[1],mask.shape[1]),dtype=torch.bool)
        mask_action = torch.zeros((self.agent_num,self.max_order_num),dtype=torch.bool)
        mask_entropy = torch.zeros((self.agent_num,self.max_order_num),dtype=torch.bool)
        driver_record=torch.zeros((self.agent_num,),dtype=torch.long)
        oldp = torch.zeros((self.agent_num,self.max_order_num),dtype=torch.float32)
        mask_agent=torch.ones((self.agent_num,),dtype=torch.bool)
        action_ids=[]
        selected_idx=[]
        # sample orders
        if FM_mode=='local':
            for i in range(state.shape[0]):
                max_driver_num= self.max_order_num
                driver_num = self.env.nodes[i].idle_driver_num
                driver_num = min(driver_num,max_driver_num)
                driver_record[i]=driver_num
                #fake_num= self.env.nodes[i].fleet_order_num+1       # the last  fake order is stay local
                #real_num= self.env.nodes[i].real_order_num

                if driver_num==0 or len(order_idx[i])==1:
                    choose=[0]
                    mask_agent[i]=0
                else:
                    choose=[]
                    logit=logits[i][mask[i]].clone()
                    prob = F.softmax(logit, dim=-1)
                    mask_d= mask[i].clone()
                    mask_entropy[i,0]=1
                    for d in range(driver_num):
                        mask_order[i,d]=mask_d
                        if sample:
                            choose.append(torch.multinomial(prob,1 , replacement=True))
                        else:
                            choose.append(torch.argmax(prob))
    
                        mask_action[i,d]=1
                        oldp[i,d]=prob[choose[-1]]
                        #if order[i,choose[-1],5]<0:
                        if choose[-1]>0:
                            mask_d[choose[-1]]=0
                            logit[choose[-1]]= -math.inf
                            prob = F.softmax(logit, dim=-1)
                        if prob[0]==1 :
                            break
                action[i,:len(choose)] = torch.Tensor(choose)
                action_ids.append([ order_idx[i][idx]  for idx in choose])
                select=[]   # 给MDP学
                if driver_num==0:
                    select=[]
                elif len(order_idx[i])==1:
                    select=[0]*driver_num
                else:
                    select = choose+ ([0]*(driver_num-len(choose)))
                selected_idx.append(select)
        elif FM_mode=='RLmerge':
            if self.use_relocation_quota_projection:
                eligible = [min(node.idle_driver_num, self.max_order_num) for node in self.env.nodes]
                if (self.use_stochastic_quota_allocator
                        or self.train_quota_allocator):
                    city_quota, regional_quota = self.sample_stochastic_relocation_quota(
                        eligible, allocator_state_emb, risk_features,
                        od_data=od_data if self.use_i2_v3_od_quota else None)
                else:
                    city_quota, regional_quota = self.allocate_relocation_quota(eligible)
                selected_relocation = [0] * self.agent_num
                projection_activated_draws = 0
            for i in range(state.shape[0]):
                max_driver_num= self.max_order_num
                driver_num = self.env.nodes[i].idle_driver_num
                driver_num = min(driver_num,max_driver_num)
                driver_record[i]=driver_num
                fake_num= self.env.nodes[i].fleet_order_num+1       # the last  fake order is stay local
                real_num= self.env.nodes[i].real_order_num

                if preserve_candidate_indices:
                    action[i].fill_(fake_num - 1)  # Stay support for unused replay draws.
                if driver_num==0 :
                    choose=[] if preserve_candidate_indices else [0]
                    mask_agent[i]=0
                else:
                    choose=[]
                    if self.use_relocation_quota_projection:
                        if not (0 <= fake_num - 1 < len(order_idx[i])) or not mask[i, fake_num - 1]:
                            raise RuntimeError('I2 requires the original stay-local candidate to be feasible')
                        if not torch.isfinite(logits[i, mask[i]]).all():
                            raise RuntimeError('I2 actor logits are not finite on the original feasible set')
                        logit = logits[i].clone()
                        remaining_quota = regional_quota[i]
                    else:
                        logit = (logits[i] if preserve_candidate_indices else logits[i][mask[i]]).clone()
                        prob = F.softmax(logit, dim=-1)
                    mask_d= mask[i].clone()
                    mask_entropy[i,0]=1
                    for d in range(driver_num):
                        if self.use_relocation_quota_projection:
                            final_mask = mask_d.clone()
                            if remaining_quota == 0:
                                projection_activated_draws += int(mask_d[:fake_num - 1].any())
                                final_mask[:fake_num - 1] = False
                            if not final_mask[fake_num - 1]:
                                raise RuntimeError('I2 lost the stay-local candidate')
                            # softmax(z masked by M) = p*M / sum(p*M), without underflowing the denominator.
                            prob = F.softmax(logit.masked_fill(~final_mask, -math.inf), dim=-1)
                            self.check_projected_probability(prob, final_mask)
                            mask_order[i,d] = final_mask
                        else:
                            mask_order[i,d]=mask_d
                        if sample:
                            choose.append(torch.multinomial(prob,1 , replacement=True))
                        else:
                            choose.append(torch.argmax(prob))
    
                        mask_action[i,d]=1
                        oldp[i,d]=prob[choose[-1]]
                        if self.use_relocation_quota_projection and choose[-1] < fake_num - 1:
                            remaining_quota -= 1
                            selected_relocation[i] += 1
                            if remaining_quota < 0 or selected_relocation[i] > regional_quota[i]:
                                raise RuntimeError('I2 regional relocation quota exceeded')
                        #if order[i,choose[-1],5]<0:
                        if choose[-1]>= fake_num:
                            mask_d[choose[-1]]=0
                            logit[choose[-1]]= -math.inf
                            if not self.use_relocation_quota_projection:
                                prob = F.softmax(logit, dim=-1)
                action[i,:len(choose)] = torch.Tensor(choose)
                action_ids.append([ order_idx[i][idx]  for idx in choose])
                select=[]   # 给MDP学
                if driver_num==0:
                    select=[]
                else:
                    select = choose
                selected_idx.append(select)
            if self.use_relocation_quota_projection:
                if mask_action.sum(-1).tolist() != eligible:
                    raise RuntimeError('I2 eligible counts differ from actual valid sequential draws')
                selected_count = sum(selected_relocation)
                violation = selected_count > city_quota or any(
                    selected > quota for selected, quota in zip(selected_relocation, regional_quota))
                self.last_i2_quota_metrics = dict(
                    city_quota=city_quota, selected_relocation=selected_count,
                    quota_utilization=selected_count / city_quota if city_quota else 0.0,
                    quota_violation=int(violation), eligible_draws=sum(eligible),
                    projection_activated_draws=projection_activated_draws)
                if self.report_i2_risk_allocation_diagnostics:
                    allocator_delta = self.last_i2_allocator_delta
                    if allocator_delta is None:
                        allocator_delta = [math.nan] * self.agent_num
                    self.last_i2_region_diagnostics = dict(
                        eligible=list(eligible),
                        regional_quota=list(regional_quota),
                        selected_relocation=list(selected_relocation),
                        city_quota=city_quota,
                        quota_violation=int(violation),
                        allocator_delta=allocator_delta,
                    )
                if violation:
                    raise RuntimeError('I2 city/regional relocation quota exceeded')
        elif FM_mode=='RLsplit':
            for i in range(state.shape[0]):
                max_driver_num=self.max_order_num
                driver_num = self.env.nodes[i].idle_driver_num
                driver_num = min(driver_num,max_driver_num)
                driver_record[i]=driver_num
                fake_num= self.env.nodes[i].fleet_order_num+1       # the last  fake order is stay local
                real_num= self.env.nodes[i].real_order_num
                choose=[]
                if driver_num==0:
                    choose=[0]
                    mask_agent[i]=0
                choose=[]
                logit=logits[i][mask[i]].clone()
                mask_d=mask[i].clone()
                if real_num>0:
                    logit[:fake_num]=-math.inf
                    mask_d[:fake_num]=0
                else:
                    logit[fake_num:]=-math.inf
                    mask_d[fake_num:]=0
                prob = F.softmax(logit, dim=-1)
                for d in range(driver_num):
                    if d<real_num:
                        if d==0:
                            mask_entropy[i,d]=1
                        mask_order[i,d]=mask_d
                        choose.append(torch.multinomial(prob,1 , replacement=True))
                        mask_action[i,d]=1
                        oldp[i,d]=prob[choose[-1]]
                        mask_d[choose[-1]]=0
                        logit[choose[-1]]=-math.inf
                        prob = F.softmax(logit, dim=-1)
                    else:
                        mask_action[i,:d]=0     # driver num > real num
                        if d==real_num:
                            logit=logits[i][mask[i]].clone()
                            logit[fake_num:]=-math.inf  # for real_order
                            mask_d=mask[i].clone()
                            mask_d[fake_num:]=0
                            prob = F.softmax(logit, dim=-1)
                            mask_entropy[i,:d]=1
                        mask_order[i,d]=mask_d
                        choose.append(torch.multinomial(prob,1 , replacement=True))
                        mask_action[i,d]=1
                        oldp[i,d]=prob[choose[-1]]
                action[i,:len(choose)] = torch.Tensor(choose)
                action_ids.append([ order_idx[i][idx]  for idx in choose])
                select=[]   # 给MDP学
                if driver_num==0:
                    select=[]
                else:
                    select = choose+ ([0]*(driver_num-len(choose)))
                selected_idx.append(select)
        if need_full_prob:
            probs = F.softmax(logits, dim=-1)
            return action, value_local, oldp, mask_agent, mask_order, mask_action, action_ids, probs, driver_record
        return action, value_local, value_global ,oldp, mask_agent, mask_order, mask_action, mask_entropy , state_rnn_actor.cpu(), state_rnn_critic.cpu() ,action_ids,selected_idx

    def get_cost_value(self, state, state_rnn_critic, device='cpu'):
        if not self.use_tail_service_constraint:
            return None
        if not self.tail_use_cost_critic:
            return torch.zeros((self.agent_num, 1))
        with torch.no_grad():
            value, _ = self.cost_critic(
                state.to(device), self.adj, state_rnn_critic.to(device))
        return value.detach().cpu()

    def soft_update_params(self,net, target_net, tau):
        for param, target_param in zip(net.parameters(), target_net.parameters()):
            target_param.data.copy_(tau * param.data +
                                (1 - tau) * target_param.data)

    def compute_regularize(self,model):
        loss = 0   
        for name, param in model.named_parameters():
            flag = False
            if 'weight' in name:
                if 'state' in self.use_regularize:
                    if 'state' in name:
                        flag = True
                else:
                    flag = True
            if flag:
                if 'L1' in self.use_regularize:
                    loss += torch.abs(param).sum()
                elif 'L2' in self.use_regularize:
                    loss += (param**2).sum()/2
        return loss


    def add_L1_loss(self, model, l1_alpha):
        l1_loss = []
        for name, param in model.named_parameters():
            if 'weight' in name:
                l1_loss.append(torch.abs(param).sum())
        return l1_alpha*sum(l1_loss)

    def add_L2_loss(self, model, l1_alpha):
        l1_loss = []
        for name, param in model.named_parameters():
            if 'weight' in name:
                l1_loss.append((param**2).sum()/2)
        return l1_alpha*sum(l1_loss)
            
    def split_batch(self,index,data,device='cpu'):
        batch={}
        for key,value in data.items():
            if len(value.shape)==0:
                batch[key] = value
            else:
                batch[key]=value[index]
                if self.max_order_num > 100 and key in ('order', 'mask_order'):
                    batch[key] = batch[key].to(data['state'].device)
                    if key == 'mask_order':
                        shifts = torch.arange(8, dtype=torch.uint8, device=batch[key].device)
                        batch[key] = ((batch[key].unsqueeze(-1) >> shifts) & 1).flatten(-2)[
                            ..., :self.max_order_num].bool()
        return batch

    def meta_prepare(self,data):
        phi = torch.zeros((*data['value_local'].shape[:-1], self.phi_output_dim), device=data['value_local'].device, dtype=torch.float32)
        # released: (..., agent num, meta scope+1); paper_pairwise: (..., agent_i, agent_j)
        length = data['state_critic'].shape[0]
        batch_size = int(self.batch_size/self.agent_num)
        batch_num =  int(np.ceil(length/batch_size))
        with torch.no_grad():
            for i in range(batch_num):
                state = data['state_critic'][batch_size*i: min(batch_size*(i+1), length)]
                phi[batch_size*i: min(batch_size*(i+1), length)] = self.critic.get_phi(state)
        if self.args.log_phi:
            self.logs.push_full_phi(phi.cpu().numpy())
        if self.coop_reward_mode == 'paper_pairwise':
            advantage = compute_pairwise_gae_advantage(
                phi,
                data['reward'],
                data['value_local_td'],
                data['next_value_local_td'],
                self.gamma,
                self.lam,
                data['gae_continuation'],
            )
            data['adv_local'] = advantage
            data['ret_local'] = advantage + data['value_local_td']
            adv_coop = advantage.squeeze(-1)
            data['adv_coop_mean'] = adv_coop.mean().detach()
            data['adv_coop_std'] = adv_coop.std().detach()
            data['adv_coop'] = normalize(advantage, self.adv_normal)
            data['adv_global'] = normalize(data['adv_global'], self.adv_normal)
            data['phi'] = phi
            return data
        if self.neighbor_num is None:       # shape=(agent num, meta_scope+1)
            self.neighbor_num = torch.zeros((self.agent_num,self.meta_scope+1)).float()
            for i in range(self.agent_num):
                for k in range(self.meta_scope+1):
                    index = self.env.neighbor_dis[i]==k
                    self.neighbor_num[i,k] = np.sum(index)
            self.neighbor_num = self.neighbor_num.to(data['adv_local'].device).unsqueeze(0) #  shape=(1,agent num, meta_scope+1)
        if self.meta_choose==1:
            adv_coop = (data['adv_local']*phi*self.neighbor_num).sum(-1)
            adv_coop = adv_coop/ (phi*self.neighbor_num).sum(-1) # 归一化
        elif self.meta_choose==2:
            adv_coop = (data['adv_local']*phi*self.neighbor_num).sum(-1)
            adv_coop = adv_coop/ (self.neighbor_num).sum(-1) # 归一化
        elif self.meta_choose==3:
            adv_coop = (data['adv_local']*phi*self.neighbor_num).sum(-1)
            adv_coop = adv_coop/ 20 # 归一化
        elif self.meta_choose==4:
            adv_coop = (data['adv_local']*phi).sum(-1)
        elif self.meta_choose==5:
            adv_coop = (data['adv_local']*phi)[...,1:].sum(-1)
        elif self.meta_choose==6:
            adv_coop = (data['adv_local']*phi)[...,1:].sum(-1)
        elif self.meta_choose==7:
            adv_coop = (data['adv_local']*phi)[...,2:].sum(-1)
        else:
            raise ValueError('meta_choose must be in the range 1..7')
        data['adv_coop_mean'] = adv_coop.mean().detach()
        data['adv_coop_std'] = adv_coop.std().detach()
        data['adv_coop'] = normalize(adv_coop.unsqueeze(2), self.adv_normal)
        data['adv_global'] = normalize(data['adv_global'], self.adv_normal)
        data['phi'] = phi
        return data

    def build_allocator_advantage(self, data):
        reward_city = data['adv_local'].mean(dim=1)
        valid = data['allocator_valid'].reshape(-1, 1)
        reward_city = normalize_masked(reward_city, valid, self.adv_normal)
        advantage = reward_city
        if self.use_tail_service_constraint:
            cost_city = data['cost_advantage'].mean(dim=1)
            cost_city = normalize_masked(cost_city, valid, self.adv_normal)
            advantage = advantage - self.tail_fixed_penalty_beta * cost_city
        return advantage.detach()

    def compute_loss_quota_allocator(self, data):
        if self.use_i2_v3_od_quota:
            # Match rollout's unbatched city scoring and token reduction after nonzero PPO updates.
            joint = []
            for i in range(data['state_emb'].shape[0]):
                delta = self.quota_allocator(data['state_emb'][i].detach())
                delta = delta + self.quota_risk_residual(data['risk_features'][i].detach())
                od_input = self.quota_od_input(
                    data['od_prob'][i].detach(), data['od_features'][i].detach(),
                    data['od_mask'][i].detach())
                od_score = self.quota_od_branch(od_input) * (od_input[..., -1:] > 0)
                if self.i2_v3_no_od_residual:
                    od_score = od_score * 0
                delta = delta - od_score
                token_count = data['token_count'][i].reshape(1)
                logprob, _ = self.allocator_sequence_logprob(
                    delta, data['eligible'][i],
                    data['token_region'][i, :int(token_count.item())], token_count)
                joint.append(logprob)
            new_logprob = torch.cat(joint, dim=0)
        else:
            delta = self.quota_allocator(data['state_emb'].detach())
            if self.use_risk_aware_quota_allocator:
                risk_features = data['risk_features'].detach()
                risk_score = self.quota_risk_residual(risk_features)
                delta = delta + risk_score
            new_logprob, _ = self.allocator_sequence_logprob(
                delta, data['eligible'], data['token_region'], data['token_count'])
        valid = data['valid'].reshape(-1)
        if not valid.any():
            zero = new_logprob.sum() if self.use_i2_v3_od_quota else delta.sum()
            return zero * 0, dict(logratio=torch.empty(0), clip_fraction=0.0)
        old_logprob = data['old_logprob'][valid]
        if not torch.isfinite(old_logprob).all():
            raise RuntimeError('Stored allocator joint log probability is not finite')
        logratio = new_logprob[valid] - old_logprob
        if not torch.isfinite(logratio).all():
            raise RuntimeError('Allocator PPO log ratio is not finite')
        ratio = torch.exp(logratio)
        if not torch.isfinite(ratio).all():
            raise RuntimeError('Allocator PPO ratio is not finite')
        advantage = data['advantage'][valid]
        clipped_ratio = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio)
        loss = -torch.min(ratio * advantage, clipped_ratio * advantage).mean()
        clip_fraction = ((ratio < 1 - self.clip_ratio) | (ratio > 1 + self.clip_ratio)).float().mean()
        return loss, dict(
            logratio=logratio.detach().cpu(),
            clip_fraction=float(clip_fraction.detach().item()))

    @torch.no_grad()
    def check_v3_single_allocator_replay(self, row):
        delta = self.quota_allocator(row['state_emb'].detach())
        delta = delta + self.quota_risk_residual(row['risk_features'].detach())
        od_input = self.quota_od_input(
            row['od_prob'].detach(), row['od_features'].detach(),
            row['od_mask'].detach())
        od_score = self.quota_od_branch(od_input) * (od_input[..., -1:] > 0)
        if self.i2_v3_no_od_residual:
            od_score = od_score * 0
        delta = delta - od_score
        new, _ = self.allocator_sequence_logprob(
            delta, row['eligible'], row['token_region'], row['token_count'].reshape(1))
        old = row['old_logprob'].reshape_as(new)
        tolerance = 4 * torch.finfo(old.dtype).eps * old.abs().clamp_min(1)
        if ((new - old).abs() > tolerance).any():
            raise RuntimeError(
                'V3 allocator PPO replay exceeds FP32 joint-logprob tolerance '
                '(single-state old={:.9f} new={:.9f} abs_diff={:.9g} tolerance={:.9g})'.format(
                    old.item(), new.item(), (new - old).abs().item(), tolerance.item()))
        return new

    def update_quota_allocator(self, data, advantage):
        allocator_data = {
            'state_emb': data['allocator_state_emb'],
            'eligible': data['allocator_eligible'],
            'token_region': data['allocator_token_region'],
            'token_count': data['allocator_token_count'],
            'old_logprob': data['allocator_old_logprob'],
            'valid': data['allocator_valid'],
            'advantage': advantage,
        }
        if self.use_risk_aware_quota_allocator:
            allocator_data['risk_features'] = data['allocator_risk_features']
            if self.use_i2_v3_od_quota:
                allocator_data.update(
                    od_prob=data['allocator_od_prob'],
                    od_features=data['allocator_od_features'],
                    od_mask=data['allocator_od_mask'])
        data_size = allocator_data['state_emb'].shape[0]
        if self.parallel_way == 'mean':
            data_size = int(data_size / self.parallel_episode)
        batch_size = int(self.batch_size / self.agent_num)
        losses = []
        logratios = []
        clip_fractions = []
        initial_logratio_abs_max = 0.0
        od_grad_norm = 0.0
        if self.use_i2_v3_od_quota:
            with torch.no_grad():
                for start in range(0, allocator_data['state_emb'].shape[0], batch_size):
                    replay_batch = self.split_batch(slice(start, start + batch_size), allocator_data)
                    _, info = self.compute_loss_quota_allocator(replay_batch)
                    if info['logratio'].numel():
                        initial_logratio_abs_max = max(
                            initial_logratio_abs_max, float(info['logratio'].abs().max().item()))
                        old = replay_batch['old_logprob'][replay_batch['valid'].reshape(-1)].detach().cpu()
                        tolerance = 4 * torch.finfo(old.dtype).eps * old.abs().clamp_min(1)
                        valid_rows = torch.nonzero(replay_batch['valid'].reshape(-1)).reshape(-1)
                        # Rollout sums each city's tokens without batch padding.
                        for row_index in valid_rows[(info['logratio'].abs() > tolerance).reshape(-1)]:
                            self.check_v3_single_allocator_replay({
                                key: value[row_index] for key, value in replay_batch.items()
                                if key != 'advantage'})
        for _ in range(self.train_actor_iters):
            self.quota_allocator_optimizer.zero_grad()
            batch_num = max(1, int(np.round(data_size / batch_size / self.minibatch_num)))
            cnt = 0
            thread = 1 if self.parallel_way == 'mix' else self.parallel_episode
            for index in BatchSampler(SubsetRandomSampler(range(data_size)), batch_size, True):
                for _ in range(thread):
                    loss, info = self.compute_loss_quota_allocator(
                        self.split_batch(index, allocator_data))
                    (loss / (batch_num * thread)).backward()
                    losses.append(float(loss.detach().item()))
                    if info['logratio'].numel():
                        logratios.append(info['logratio'])
                        clip_fractions.append(info['clip_fraction'])
                if (cnt + 1) % batch_num == 0:
                    parameters = list(self.quota_allocator.parameters())
                    if self.use_risk_aware_quota_allocator:
                        parameters += list(self.quota_risk_branch.parameters())
                        if self.use_i2_v3_od_quota:
                            parameters += list(self.quota_od_branch.parameters())
                            od_grad_norm = math.sqrt(sum(
                                float(p.grad.detach().square().sum().item())
                                for p in self.quota_od_branch.parameters() if p.grad is not None))
                            if not math.isfinite(od_grad_norm):
                                raise RuntimeError('V3 OD gradient is nonfinite')
                    nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)
                    self.quota_allocator_optimizer.step()
                    self.quota_allocator_optimizer.zero_grad()
                cnt += 1
        if logratios:
            logratio = torch.cat(logratios).reshape(-1)
            logratio_mean = float(logratio.mean().item())
            logratio_std = float(logratio.std(unbiased=False).item())
            logratio_abs_max = float(logratio.abs().max().item())
        else:
            logratio_mean = logratio_std = logratio_abs_max = 0.0
        return dict(
            allocator_loss=float(np.mean(losses)) if losses else 0.0,
            allocator_clip_fraction=float(np.mean(clip_fractions)) if clip_fractions else 0.0,
            allocator_logratio_mean=logratio_mean,
            allocator_logratio_std=logratio_std,
            allocator_logratio_abs_max=logratio_abs_max,
            **({'allocator_initial_logratio_abs_max': initial_logratio_abs_max,
                'quota_od_grad_norm': od_grad_norm} if self.use_i2_v3_od_quota else {}),
        )
        
    def update(self, device='cpu',writer=None):
        if self.use_lr_anneal:
            update_linear_schedule(self.actor_optimizer, self.step, self.total_steps, self.actor_lr)
            update_linear_schedule(self.critic_optimizer, self.step, self.total_steps, self.critic_lr)
            if self.train_quota_allocator:
                update_linear_schedule(
                    self.quota_allocator_optimizer, self.step, self.total_steps, self.actor_lr)
            if self.use_tail_service_constraint and self.tail_use_cost_critic:
                update_linear_schedule(self.cost_critic_optimizer, self.step, self.total_steps, self.critic_lr)

        if self.use_i2_v3_od_quota:
            allocator_start = getattr(self, '_v3_allocator_next_start', 0)
            allocator_end = self.buffer.ptr
            if allocator_end <= allocator_start:
                raise RuntimeError('V3 Allocator has no new rollout rows')
        data=self.buffer.get(device)
        record_entropy=[]
        record_return_local=[]
        record_return_global=[]
        record_actor_loss_origin=[]
        record_critic_local_loss_origin=[]
        record_critic_global_loss_origin=[]
        record_phi_loss_origin=[]
        record_actor_auxi_loss=[]
        record_critic_auxi_loss=[]
        record_actor_loss=[]
        record_ratio_max=[]
        record_ratio_mean=[]
        record_KL=[]

        if self.train_quota_allocator:
            if self.use_i2_v3_od_quota:
                # The shared queue retains earlier-policy rows until its write pointer wraps.
                allocator_data = {key: value[allocator_start:allocator_end] for key, value in
                                  data.items() if key.startswith('allocator_')
                                  or key in ('adv_local', 'cost_advantage')}
            else:
                allocator_data = data
            allocator_advantage = self.build_allocator_advantage(allocator_data)
            allocator_info = self.update_quota_allocator(allocator_data, allocator_advantage)
            if self.use_i2_v3_od_quota:
                self._v3_allocator_next_start = (
                    0 if allocator_end == self.buffer.capacity else allocator_end)
        else:
            allocator_info = dict(
                allocator_loss=0.0, allocator_clip_fraction=0.0,
                allocator_logratio_mean=0.0, allocator_logratio_std=0.0,
                allocator_logratio_abs_max=0.0)

        if self.meta_choose>0:
            data = self.meta_prepare(data)
            # 保存policy，用于计算meta gradient梯度
            self.update_policy(self.actor_old,self.actor)
        else:
            data['adv_coop'] = data['adv_local']
            data['adv_coop_mean'] = data['adv_coop'].mean().detach()
            data['adv_coop_std'] = data['adv_coop'].std().detach()
            data['adv_coop'] = normalize(data['adv_coop'], self.adv_normal)
            #if self.actor_decen:
            #    data['adv_coop'] = data['adv_coop'].reshape((-1,1))


        if self.use_tail_service_constraint:
            cost_advantage = normalize_masked(
                data['cost_advantage'], data['mask_agent'], self.adv_normal)
            penalty = self.lambda_dual if self.tail_use_dual else self.tail_fixed_penalty_beta
            data['adv_coop'] = data['adv_coop'] - penalty * cost_advantage

        # Train policy with multiple steps of gradient descent
        data_actor={
            'state':data['state_actor'],
            'next_state':data['next_state_actor'],
            'order':data['order'],
            'action':data['action'],
            'advantage':data['adv_coop'],
            'oldp':data['oldp'],
            'mask_order':data['mask_order'],
            'mask_action':data['mask_action'],
            'mask_agent':data['mask_agent'],
            'mask_entropy':data['mask_entropy'],
            'state_rnn':data['state_rnn_actor']
        }
        data_size = data_actor['state'].shape[0]
        if self.parallel_way=='mean':
            data_size= int(data_size/self.parallel_episode)
        if not self.actor_decen:
            batch_size = int(self.batch_size/self.agent_num)
        else:
            batch_size = self.batch_size
        for iter in range(self.train_actor_iters):
            record_actor_loss=[]
            record_ratio_max=[]
            record_ratio_mean=[]
            record_KL=[]
            self.actor_optimizer.zero_grad()
            batch_num= int(np.round(data_size/batch_size/self.minibatch_num))
            cnt=0
            thread=1 if self.parallel_way=='mix' else self.parallel_episode
            for index in BatchSampler(SubsetRandomSampler(range(data_size)), batch_size, True):
                record_KL=[]
                for _ in range(thread):
                    #self.actor_optimizer.zero_grad()
                    loss_actor, actor_info = self.compute_loss_actor(self.split_batch(index,data_actor))
                    kl = actor_info['kl']
                    loss_actor/=(batch_num*thread)
                    loss_actor.backward()
                    if iter==0:
                        record_entropy.append(actor_info['entropy'])
                        record_actor_loss_origin.append(loss_actor.item())
                    record_KL.append(actor_info['kl'])
                    record_actor_loss.append(loss_actor.item())
                    record_ratio_max.append(actor_info['ratio_max'])
                    record_ratio_mean.append(actor_info['ratio_mean'])
                    record_actor_auxi_loss.append( actor_info['auxi_loss'] )
                    #loss_iter+=loss_actor
                if (cnt+1)%batch_num==0:
                    if np.mean(record_KL)<-0.01:
                        self.actor_optimizer.zero_grad()   
                        #continue
                    else:
                        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                        self.actor_optimizer.step()
                        self.actor_optimizer.zero_grad()              
                cnt+=1
            #if np.mean(record_KL)<-0.01:
                #break


        # Value function learning
        data_critic_local={
            'state':data['state_critic'],
            'next_state':data['next_state_critic'],
            'ret':data['ret_local'],
            'value':data['value_local'],
            'state_rnn':data['state_rnn_critic']
        }
        data_size = data_critic_local['state'].shape[0]
        if self.parallel_way=='mean':
            data_size= int(data_size/self.parallel_episode)
        if not self.critic_decen:
            batch_size = int(self.batch_size/self.agent_num)
        else:
            batch_size = self.batch_size
        for iter in range(self.train_critic_iters):
            record_critic_local_loss=[]
            self.critic_optimizer.zero_grad()
            batch_num= int(np.round(data_size/batch_size/self.minibatch_num))
            cnt=0
            thread=1 if self.parallel_way=='mix' else self.parallel_episode
            for index in BatchSampler(SubsetRandomSampler(range(data_size)), batch_size, True):
                for _ in range(thread):
                    loss_critic, critic_info = self.compute_loss_critic(self.split_batch(index,data_critic_local), self.critic.get_local_value , self.value_local_normalizer)
                    loss_critic/=(batch_num*thread)
                    loss_critic.backward()
                    if iter==0:
                        record_critic_local_loss_origin.append(loss_critic.item())
                        record_return_local.append(critic_info['ret'])
                    record_critic_local_loss.append(loss_critic.item())
                    record_critic_auxi_loss.append( critic_info['auxi_loss'] )
                #mpi_avg_grads(ac.v)    # average grads across MPI processes
                if (cnt+1)%batch_num==0:
                    #nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm, norm_type=2)
                    nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    self.critic_optimizer.step()
                    self.critic_optimizer.zero_grad()
                cnt+=1

        if self.meta_choose>0:
            record_critic_global_loss_origin, record_return_global = self.update_global_critic(data)
            record_phi_loss_origin, record_phi_loss = self.update_phi(data)
            self.logs.save_log_phi(self.step, data['phi'].reshape(-1,self.phi_output_dim).mean(0))
        else:
            record_critic_global_loss_origin, record_return_global = 0,0
            record_phi_loss_origin, record_phi_loss = 0,0

        if self.use_tail_service_constraint:
            cost_critic_loss = (
                self.update_cost_critic(data) if self.tail_use_cost_critic else None)
            risk_cost_mean = data['risk_cost'].mean().detach().item()
            if self.tail_use_dual:
                self.lambda_dual = float(np.clip(
                    self.lambda_dual
                    + self.tail_service_dual_lr * (risk_cost_mean - self.tail_service_budget),
                    0.0,
                    self.tail_service_lambda_max))
        else:
            cost_critic_loss = 0.0
            risk_cost_mean = 0.0


        writer.add_scalar('train actor loss', np.mean(record_actor_loss_origin), global_step=self.step)
        writer.add_scalar('train critic local loss', np.mean(record_critic_local_loss_origin), global_step=self.step)
        writer.add_scalar('train critic global loss', np.mean(record_critic_global_loss_origin), global_step=self.step)
        writer.add_scalar('train phi loss', np.mean(record_phi_loss_origin), global_step=self.step)
        writer.add_scalar('train entropy', np.mean(record_entropy), global_step=self.step)
        writer.add_scalar('train kl', np.mean(record_KL), global_step=self.step)
        #writer.add_scalar('train delta actor loss', np.mean(record_actor_loss)-np.mean(record_actor_loss_origin), global_step=self.step)
        #writer.add_scalar('train delta critic loss', np.mean(record_critic_loss)-np.mean(record_critic_loss_origin), global_step=self.step)
        writer.add_scalar('train ratio max', np.mean(record_ratio_max) , global_step=self.step)
        writer.add_scalar('train ratio mean', np.mean(record_ratio_mean) , global_step=self.step)
        writer.add_scalar('train adv mean', data['adv_coop_mean'].mean() , global_step=self.step)
        writer.add_scalar('train adv std', data['adv_coop_std'].item() , global_step=self.step)
        writer.add_scalar('train return local', np.mean(record_return_local) , global_step=self.step)
        writer.add_scalar('train return global', np.mean(record_return_global) , global_step=self.step)
        writer.add_scalar('train actor auxi loss', np.mean(record_actor_auxi_loss) , global_step=self.step)
        writer.add_scalar('train critic auxi loss', np.mean(record_critic_auxi_loss) , global_step=self.step)
        if self.use_tail_service_constraint and self.tail_use_cost_critic:
            writer.add_scalar('train cost critic loss', cost_critic_loss, global_step=self.step)
        if self.use_tail_service_constraint:
            writer.add_scalar('train tail lambda', self.lambda_dual, global_step=self.step)
            writer.add_scalar('train tail risk batch mean', risk_cost_mean, global_step=self.step)
        if self.train_quota_allocator:
            writer.add_scalar('train allocator loss', allocator_info['allocator_loss'], global_step=self.step)
            writer.add_scalar('train allocator clip fraction', allocator_info['allocator_clip_fraction'], global_step=self.step)
            writer.add_scalar('train allocator logratio mean', allocator_info['allocator_logratio_mean'], global_step=self.step)
            writer.add_scalar('train allocator logratio std', allocator_info['allocator_logratio_std'], global_step=self.step)
            writer.add_scalar('train allocator logratio abs max', allocator_info['allocator_logratio_abs_max'], global_step=self.step)
        self.step += 1
        update_info = {
            'cost_critic_loss': cost_critic_loss,
            'tail_risk_batch_mean': risk_cost_mean,
            'tail_lambda': self.lambda_dual,
        }
        update_info.update(allocator_info)
        return update_info

    def update_cost_critic(self, data):
        data_cost_critic = {
            'state': data['state_critic'],
            'ret': data['cost_return'],
            'value': data['cost_value'],
            'state_rnn': data['state_rnn_critic'],
        }
        data_size = data_cost_critic['state'].shape[0]
        if self.parallel_way == 'mean':
            data_size = int(data_size / self.parallel_episode)
        batch_size = int(self.batch_size / self.agent_num) if not self.critic_decen else self.batch_size
        losses = []
        for _ in range(self.train_critic_iters):
            self.cost_critic_optimizer.zero_grad()
            batch_num = int(np.round(data_size / batch_size / self.minibatch_num))
            cnt = 0
            thread = 1 if self.parallel_way == 'mix' else self.parallel_episode
            for index in BatchSampler(SubsetRandomSampler(range(data_size)), batch_size, True):
                for _ in range(thread):
                    loss = self.compute_loss_cost_critic(self.split_batch(index, data_cost_critic))
                    losses.append(loss.item())
                    (loss / (batch_num * thread)).backward()
                if (cnt + 1) % batch_num == 0:
                    nn.utils.clip_grad_norm_(self.cost_critic.parameters(), self.max_grad_norm)
                    self.cost_critic_optimizer.step()
                    self.cost_critic_optimizer.zero_grad()
                cnt += 1
        return float(np.mean(losses)) if losses else 0.0

    def update_global_critic(self,data):
        # Global Value function learning
        record_critic_global_loss_origin=[]
        record_return_global = []
        data_critic_global={
            'state':data['state_critic'],       # [batch num, agent num, state dim]
            'next_state':data['next_state_critic'],
            'ret':data['ret_global'],           # [batch num, 1]
            'value':data['value_global'],       # [batch num, 1]
            'state_rnn':data['state_rnn_critic']    # [batch num, agent num, hidden dim]
        }
        data_size = data_critic_global['state'].shape[0]
        batch_size = int(self.batch_size/self.agent_num)
        for iter in range(self.train_critic_iters):
            record_critic_global_loss=[]
            self.critic_global_optimizer.zero_grad()
            batch_num= int(np.round(data_size/batch_size/self.minibatch_num))
            cnt=0
            thread=1 if self.parallel_way=='mix' else self.parallel_episode
            for index in BatchSampler(SubsetRandomSampler(range(data_size)), batch_size, True):
                for _ in range(thread):
                    loss_critic, critic_info = self.compute_loss_critic(self.split_batch(index,data_critic_global),self.critic.get_global_value , self.value_global_normalizer)
                    loss_critic/=(batch_num*thread)
                    loss_critic.backward()
                    if iter==0:
                        record_critic_global_loss_origin.append(loss_critic.item())
                        record_return_global.append(critic_info['ret'])
                    record_critic_global_loss.append(loss_critic.item())
                    #record_critic_auxi_loss.append( critic_info['auxi_loss'] )
                #mpi_avg_grads(ac.v)    # average grads across MPI processes
                if (cnt+1)%batch_num==0:
                    #nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm, norm_type=2)
                    nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    self.critic_global_optimizer.step()
                    self.critic_global_optimizer.zero_grad()
                cnt+=1
        return record_critic_global_loss_origin, record_return_global

    def update_phi(self,data):
        record_phi_loss_origin=[]
        # phi function learning
        data_phi={
            'state_actor':data['state_actor'],
            'state_critic':data['state_critic'],
            'order':data['order'],
            'action':data['action'],
            'adv_global':data['adv_global'],
            'adv_local':data['adv_local'],
            'reward':data['reward'],
            'value_local_td':data['value_local_td'],
            'next_value_local_td':data['next_value_local_td'],
            'gae_continuation':data['gae_continuation'],
            'adv_coop_mean':data['adv_coop_mean'],
            'adv_coop_std':data['adv_coop_std'],
            'oldp':data['oldp'],
            'mask_order':data['mask_order'],
            'mask_action':data['mask_action'],
            'mask_agent':data['mask_agent']
        }   
        self.update_policy(self.actor_new,self.actor)
        data_size = data_phi['state_critic'].shape[0]
        batch_size = int(self.batch_size/self.agent_num)
        if self.coop_reward_mode == 'paper_pairwise':
            return self.update_phi_pairwise_gae(data_phi, data_size, batch_size)
        record_phi_loss=[]
        for iter in range(self.train_phi_iters):
            record_phi_loss=[]
            self.meta_optimizer.zero_grad()
            batch_num= int(np.round(data_size/batch_size))
            cnt=0
            thread=1 if self.parallel_way=='mix' else self.parallel_episode
            for index in BatchSampler(SubsetRandomSampler(range(data_size)), batch_size, True):
                for _ in range(thread):
                    loss_phi = self.compute_loss_phi(self.split_batch(index,data_phi))
                    loss_phi/=(batch_num*thread)
                    #loss_phi.backward(retain_graph=True)
                    loss_phi.backward()
                    if iter==0:
                        record_phi_loss_origin.append(loss_phi.item())
                    record_phi_loss.append(loss_phi.item())
                #mpi_avg_grads(ac.v)    # average grads across MPI processes
                if (cnt+1)%batch_num==0:
                    #nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm, norm_type=2)
                    self.meta_optimizer.step()
                    self.meta_optimizer.zero_grad()
                cnt+=1
        return record_phi_loss_origin, record_phi_loss

    def update_phi_pairwise_gae(self, data_phi, data_size, batch_size):
        """Backpropagate full-trajectory GAE through shuffled PPO samples."""
        record_phi_loss_origin=[]
        record_phi_loss=[]
        batch_num= int(np.round(data_size/batch_size))
        thread=1 if self.parallel_way=='mix' else self.parallel_episode
        for iter in range(self.train_phi_iters):
            phi_parts=[]
            for start in range(0, data_size, batch_size):
                phi_parts.append(
                    self.critic.get_phi(data_phi['state_critic'][start:start+batch_size])
                )
            phi = torch.cat(phi_parts, dim=0)
            advantage = compute_pairwise_gae_advantage(
                phi,
                data_phi['reward'],
                data_phi['value_local_td'],
                data_phi['next_value_local_td'],
                self.gamma,
                self.lam,
                data_phi['gae_continuation'],
            ).squeeze(-1)
            if self.adv_normal:
                advantage = (
                    advantage - data_phi['adv_coop_mean']
                ) / data_phi['adv_coop_std']

            advantage_gradient = torch.zeros_like(advantage)
            self.meta_optimizer.zero_grad()
            for index in BatchSampler(
                    SubsetRandomSampler(range(data_size)), batch_size, True):
                for _ in range(thread):
                    advantage_batch = advantage[index].detach().requires_grad_(True)
                    batch = self.split_batch(index, data_phi)
                    batch['adv_pairwise_gae'] = advantage_batch
                    loss_phi = self.compute_loss_phi(batch)/(batch_num*thread)
                    gradient = torch.autograd.grad(loss_phi, advantage_batch)[0]
                    advantage_gradient[index] += gradient.detach()
                    if iter==0:
                        record_phi_loss_origin.append(loss_phi.item())
                    record_phi_loss.append(loss_phi.item())
            torch.autograd.backward(advantage, advantage_gradient)
            self.meta_optimizer.step()
            self.meta_optimizer.zero_grad()
        return record_phi_loss_origin, record_phi_loss

    def compute_loss_phi(self,data):
        state_actor, state_critic, order, action, adv_global, adv_local, adv_coop_mean, adv_coop_std,  oldp, mask_order, mask_action, mask_agent = data['state_actor'],data['state_critic'], data['order'], data['action'], data['adv_global'], data['adv_local'], data['adv_coop_mean'], data['adv_coop_std'] , data['oldp'],data['mask_order'], data['mask_action'] ,data['mask_agent']
        # term1
        probs,_ = self.actor_new.multi_mask_forward(state_actor, order, mask_order) 
        # probs shape(batch, agent num, order num, order num)
        # action shape(batch, agent num, order num)
        # newp shape(batch, agent num, order num)
        newp = torch.gather(probs, -1, action[...,None]).squeeze(-1)
        ratio = newp/oldp
        ratio[~mask_action]=0
        if self.clip:
            # adv_global [batch,1] -> [batch,1,1] 
            # ratio [batch, agent num, order num]
            clip_adv = torch.clamp(ratio, 1-self.clip_ratio, 1+self.clip_ratio) * adv_global[:,:,None]
            #clip_adv=ratio*advantage
            loss_term1= -(torch.min(ratio * adv_global[:,:,None], clip_adv))
            loss_term1[~mask_action]=0
            loss_term1 = (torch.sum(loss_term1,dim=-1)/torch.sum(mask_action,dim=-1))[mask_agent].mean()
        else:
            ratio=torch.sum(ratio,dim=1,keepdim=True)/torch.sum(mask_action,dim=1,keepdim=True)
            loss_term1 = -(ratio * adv_global)[mask_agent].mean()
        # compute phi and adv_coop
        # adv_local [batch, agent num, value dim]
        # neighbor_num [1,agent num, value dim]
        if getattr(self, 'coop_reward_mode', 'released_scope') == 'paper_pairwise':
            if 'adv_pairwise_gae' not in data:
                raise ValueError(
                    'paper_pairwise meta loss requires full-trajectory GAE '
                    'prepared before random minibatching'
                )
            adv_coop = data['adv_pairwise_gae']
        else:
            phi = self.critic.get_phi(state_critic)     # phi [batch, agent num, value dim]
            if self.meta_choose==1:
                adv_coop = (data['adv_local']*phi*self.neighbor_num).sum(-1)
                adv_coop = adv_coop/ (phi*self.neighbor_num).sum(-1) # 归一化
            elif self.meta_choose==2:
                adv_coop = (data['adv_local']*phi*self.neighbor_num).sum(-1)
                adv_coop = adv_coop/ (self.neighbor_num).sum(-1) # 归一化
            elif self.meta_choose==3:
                adv_coop = (data['adv_local']*phi*self.neighbor_num).sum(-1)
                adv_coop = adv_coop/ 20 # 归一化
            elif self.meta_choose==4:
                adv_coop = (data['adv_local']*phi).sum(-1)
            elif self.meta_choose==5:
                adv_coop = (data['adv_local']*phi)[...,1:].sum(-1)
            elif self.meta_choose==6:
                adv_coop = (data['adv_local']*phi)[...,1:].sum(-1)
            elif self.meta_choose==7:
                adv_coop = (data['adv_local']*phi)[...,2:].sum(-1)
            else:
                raise ValueError('meta_choose must be in the range 1..7')
        if self.adv_normal and getattr(self, 'coop_reward_mode', 'released_scope') != 'paper_pairwise':
            adv_coop = (adv_coop-adv_coop_mean)/adv_coop_std

        if self.meta_gradient_mode == 'released':
            # Preserve the released factorized estimator exactly for reproduction.
            probs, _ = self.actor_old.multi_mask_forward(state_actor, order, mask_order)
            newp = torch.gather(probs, -1, action[...,None]).squeeze(-1)
            ratio = newp/oldp
            ratio[~mask_action]=0
            loss_term2 = (torch.sum(ratio,dim=-1)/torch.sum(mask_action,dim=-1))[mask_agent].mean()
            self.actor_new.zero_grad()
            grad_term1 = torch.autograd.grad(loss_term1, self.actor_new.parameters())
            self.actor_old.zero_grad()
            grad_term2 = torch.autograd.grad(loss_term2, self.actor_old.parameters())
            grad_total = 0
            for grad1, grad2 in zip(grad_term1, grad_term2):
                grad_total += (grad1 * grad2).sum()
            loss_phi = grad_total.detach() * adv_coop[mask_agent].mean()
            return loss_phi

        # Eq.12-15 manual chain rule.  Only the Phi-dependent PPO component is
        # needed: entropy and auxiliary terms have zero mixed derivative in Phi.
        probs, _ = self.actor_old.multi_mask_forward(state_actor, order, mask_order)
        newp = torch.gather(probs, -1, action[...,None]).squeeze(-1)
        ratio = newp/oldp
        ratio[~mask_action]=0
        advantage = adv_coop.unsqueeze(2)
        if self.grad_multi == 'sum':
            ratio = torch.sum(ratio,dim=1,keepdim=True)
            if self.clip:
                clip_adv = torch.clamp(ratio, 1-self.clip_ratio, 1+self.clip_ratio) * advantage
                clip_adv = ratio * advantage
                loss_inner = -(torch.min(ratio * advantage, clip_adv)).mean()
            else:
                loss_inner = -(ratio * advantage)[mask_agent].mean()
        elif self.grad_multi == 'mean':
            if self.clip:
                clip_adv = torch.clamp(ratio, 1-self.clip_ratio, 1+self.clip_ratio) * advantage
                loss_inner = -(torch.min(ratio * advantage, clip_adv))
                loss_inner[~mask_action]=0
                loss_inner = (torch.sum(loss_inner,dim=-1)/torch.sum(mask_action,dim=-1))[mask_agent].mean()
            else:
                ratio = torch.sum(ratio,dim=1,keepdim=True)/torch.sum(mask_action,dim=1,keepdim=True)
                loss_inner = -(ratio * advantage)[mask_agent].mean()
        else:
            raise ValueError("grad_multi must be 'sum' or 'mean'")

        self.actor_new.zero_grad()
        grad_global = torch.autograd.grad(loss_term1, self.actor_new.parameters())
        self.actor_old.zero_grad()
        grad_inner = torch.autograd.grad(
            loss_inner, self.actor_old.parameters(), create_graph=True
        )
        contraction = 0
        for global_gradient, inner_gradient in zip(grad_global, grad_inner):
            contraction += (global_gradient.detach() * inner_gradient).sum()
        # theta' = theta - alpha * grad(L_inner): the loss-minimization chain
        # contributes the negative actor step size.
        loss_phi = -self.actor_lr * contraction
        return loss_phi

    def compute_loss_actor(self,data, *, strict_action_mask=False):
        state, next_state, order, action, advantage, oldp, mask_order, mask_action, mask_agent, mask_entropy , hidden_rnn_actor = data['state'], data['next_state'] ,data['order'], data['action'], data['advantage'], data['oldp'],data['mask_order'], data['mask_action'] ,data['mask_agent'], data['mask_entropy'] ,data['state_rnn']
        # Policy loss
        safe_replay = self.use_relocation_quota_projection or strict_action_mask
        if safe_replay:
            if mask_order.shape[:-1] != mask_action.shape or oldp.shape != mask_action.shape:
                raise RuntimeError('Replay mask/probability shapes do not match valid draws')
            if not mask_order[mask_action].any(-1).all():
                raise RuntimeError('Replay contains an empty feasible set for a valid draw')
            # Only unused padding rows get a numerical support; no action is sampled from them.
            if strict_action_mask:
                candidate = torch.arange(mask_order.shape[-1], device=action.device)
                update_mask = mask_order | (~mask_action.unsqueeze(-1) & (candidate == action.unsqueeze(-1)))
                # The common softmax shift must not backpropagate into a masked candidate.
                probs, _ = self.actor.multi_mask_forward(
                    state, order, update_mask, self.adj, hidden_rnn_actor.unsqueeze(0),
                    detach_logit_shift=True)
            else:
                update_mask = mask_order | ~mask_action.unsqueeze(-1)
                probs,_ = self.actor.multi_mask_forward(state, order, update_mask, self.adj,hidden_rnn_actor.unsqueeze(0))
            self.check_projected_probability(probs, update_mask)
            if not mask_action.any():
                return probs.sum() * 0, dict(kl=0.0, auxi_loss=0.0, entropy=0.0,
                                            ratio_max=0.0, ratio_mean=0.0)
            if (not torch.isfinite(oldp[mask_action]).all() or (oldp[mask_action] <= 0).any()
                    or not torch.gather(mask_order, -1, action[...,None]).squeeze(-1)[mask_action].all()):
                raise RuntimeError('Replay action/probability is inconsistent with its feasible mask')
        else:
            probs,_ = self.actor.multi_mask_forward(state, order, mask_order, self.adj,hidden_rnn_actor.unsqueeze(0))
        # probs shape(batch, agent num, order num, order num)
        # action shape(batch, agent num, order num)
        newp = torch.gather(probs, -1, action[...,None]).squeeze(-1)  # newp shape(batch, agent num, order num)
        if safe_replay:
            ratio = newp / oldp.masked_fill(~mask_action, 1)
            if not torch.isfinite(ratio[mask_action]).all():
                raise RuntimeError('Per-draw PPO ratio is not finite')
        else:
            ratio = newp/oldp
        ratio[~mask_action]=0   # mask_action shape(batch, agent num, order num)
        if self.grad_multi=='sum':
            ratio_max = torch.max(torch.abs(ratio-1)[mask_action]).item()
            ratio_mean = torch.mean(torch.abs(ratio-1)[mask_action]).item()
            ratio=torch.sum(ratio,dim=1,keepdim=True)
            if self.clip:
                clip_adv = torch.clamp(ratio, 1-self.clip_ratio, 1+self.clip_ratio) * advantage
                clip_adv=ratio*advantage
                loss_pi = -(torch.min(ratio * advantage, clip_adv)).mean()
            else:
                loss_pi = -(ratio * advantage)[mask_agent].mean()
        elif self.grad_multi=='mean':
            ratio_max = torch.max(torch.abs(ratio-1)[mask_action]).item()
            ratio_mean = torch.mean(torch.abs(ratio-1)[mask_action]).item()
            #ratio=torch.sum(ratio,dim=1,keepdim=True)/torch.sum(mask_action,dim=1,keepdim=True)
            if self.clip:
                # advantage shape[batch, agent num, 1]
                clip_adv = torch.clamp(ratio, 1-self.clip_ratio, 1+self.clip_ratio) * advantage
                #clip_adv=ratio*advantage
                loss_pi= -(torch.min(ratio * advantage, clip_adv))
                loss_pi[~mask_action]=0
                if safe_replay:
                    draw_count = mask_action.sum(-1).clamp_min(1)
                    loss_pi = (loss_pi.sum(-1) / draw_count)[mask_agent].mean()
                    ratio = ratio.sum(-1, keepdim=True) / draw_count.unsqueeze(-1)
                else:
                    loss_pi = (torch.sum(loss_pi,dim=-1)/torch.sum(mask_action,dim=-1))[mask_agent].mean()
                    ratio=torch.sum(ratio,dim=-1,keepdim=True)/torch.sum(mask_action,dim=-1,keepdim=True)
            else:
                ratio=torch.sum(ratio,dim=1,keepdim=True)/torch.sum(mask_action,dim=1,keepdim=True)
                loss_pi = -(ratio * advantage)[mask_agent].mean()
        else:
            raise ValueError("grad_multi must be 'sum' or 'mean'")
        #ent= -torch.sum((probs[:,0]+1e-12)*torch.log(probs[:,0]+1e-12),dim=1)
        ent= -torch.sum((probs[mask_entropy]+1e-12)*torch.log(probs[mask_entropy]+1e-12),dim=-1)
        #ent[~mask_action[:,0]]=0
        ent= ent.mean()
        #ent=  -torch.sum((probs[:,:,0]+1e-12)*torch.log(probs[:,:,0]+1e-12),dim=1)[mask_agent].mean()
        loss_pi-= self.ent_factor*ent
        if self.use_auxi:
            auxi_loss = self.compute_loss_auxi(self.actor, state, next_state)
            loss_pi += self.auxi_effi*auxi_loss
        else:
            auxi_loss = np.array([0])
        if self.use_regularize != 'None':
            loss_pi+=  self.regularize_alpha * self.compute_regularize(self.actor)
        if self.use_fake_auxi>0:
            loss_pi += self.auxi_effi*self.compute_fake_loss(self.actor, state, next_state)
              
        # Useful extra info
        approx_kl = torch.log(ratio[mask_agent]).mean().item()
        #approx_kl=0
        entropy=  ent.item()
        #ratio_max= torch.max(torch.abs(ratio.detach())).item()
        #entropy = pi.entropy().mean().item()
        #clipped = ratio.gt(1+clip_ratio) | ratio.lt(1-clip_ratio)
        #clipfrac = torch.as_tensor(clipped, dtype=torch.float32).mean().item()
        pi_info = dict(kl=approx_kl, auxi_loss=auxi_loss.item() ,entropy=entropy, ratio_max=ratio_max, ratio_mean=ratio_mean)
        return loss_pi, pi_info

    def compute_loss_auxi(self, net ,state, next_state):
        with torch.no_grad():
            next_state_label = net.get_state_emb(next_state).detach()
        next_state_pred = net.auxiliary_emb(state)
        if self.auxi_loss =='huber':
            error_pred = next_state_pred - next_state_label
            auxi_loss = torch.sum( huber_loss(error_pred,self.huber_delta), dim=-1 ).mean()
        elif self.auxi_loss =='mse':
            error_pred = next_state_pred - next_state_label
            auxi_loss = torch.sum(mse_loss(error_pred),dim=-1).mean()
        elif self.auxi_loss =='cos':
            auxi_loss = cos_loss(next_state_pred, next_state_label).mean()
        else:
            raise ValueError("auxi_loss must be 'huber', 'mse', or 'cos'")
        return auxi_loss

    def compute_fake_loss(self, net, state, next_state):
        next_state_label = net.get_state_emb(next_state)
        next_state_pred = net.auxiliary_emb(state)
        e=next_state_pred 
        d=next_state_label
        if self.use_fake_auxi == 1:
            fake_loss = e**2/2 + d*(torch.abs(e)-d/2)
        elif self.use_fake_auxi == 2:
            e=e.detach()
            fake_loss = e**2/2 + d*(torch.abs(e)-d/2)
        elif self.use_fake_auxi == 3:
            d=d.detach()
            fake_loss = e**2/2 + d*(torch.abs(e)-d/2)
        elif self.use_fake_auxi == 4:
            a = (torch.abs(e) <= d).float()
            b = (torch.abs(e) > d).float()
            fake_loss = a*e**2/2 + b*d*(torch.abs(e)-d/2)
        elif self.use_fake_auxi == 5:
            e=e.detach()
            a = (torch.abs(e) <= d).float()
            b = (torch.abs(e) > d).float()
            fake_loss = a*e**2/2 + b*d*(torch.abs(e)-d/2)
        elif self.use_fake_auxi == 6:
            d=d.detach()
            a = (torch.abs(e) <= d).float()
            b = (torch.abs(e) > d).float()
            fake_loss = a*e**2/2 + b*d*(torch.abs(e)-d/2)
        elif self.use_fake_auxi == 7:
            fake_loss = -d**2/2
        elif self.use_fake_auxi == 8:
            fake_loss = -torch.abs(d)
        else:
            raise ValueError('use_fake_auxi must be in the range 1..8')
        return fake_loss.mean()
        
    
    def compute_loss_critic(self,data, critic_fun,value_normalizer):
        state, next_state, ret, old_value, hidden_rnn_critic = data['state'], data['next_state'] ,data['ret'], data['value'], data['state_rnn']
        critic_info = dict(ret=ret.mean().item())
        new_value,_ =critic_fun(state, self.adj ,hidden_rnn_critic.unsqueeze(0))
        if self.use_valuenorm:
            value_normalizer.update(ret)
            ret = value_normalizer.normalize(ret)
        if self.use_value_clip:
            value_pred_clipped = old_value + (new_value - old_value).clamp(-self.clip_ratio, self.clip_ratio)
            error_clipped = ret - value_pred_clipped
            error_original = ret - new_value
            if self.use_huberloss:
                value_loss_clipped = huber_loss(error_clipped,self.huber_delta)
                value_loss_original = huber_loss(error_original,self.huber_delta)
            else:
                value_loss_clipped = mse_loss(error_clipped)
                value_loss_original = mse_loss(error_original)
            value_loss = torch.max(value_loss_original, value_loss_clipped).mean()
        else:
            error_original = ret - new_value
            if self.use_huberloss:
                value_loss = huber_loss(error_original,self.huber_delta).mean()
            else:
                value_loss = mse_loss(error_original).mean()
        if self.use_auxi:
            auxi_loss = self.compute_loss_auxi(self.critic, state, next_state)
            value_loss += self.auxi_effi*auxi_loss
        else:
            auxi_loss = np.array([0])
        if self.use_fake_auxi>0:
            value_loss += self.auxi_effi*self.compute_fake_loss(self.critic, state, next_state)
        if self.use_regularize != 'None':
            value_loss+=  self.regularize_alpha * self.compute_regularize(self.critic)
        critic_info['auxi_loss'] = auxi_loss.item()
        return value_loss,critic_info

    def compute_loss_cost_critic(self, data):
        state, ret, old_value, hidden_rnn_critic = (
            data['state'], data['ret'], data['value'], data['state_rnn'])
        new_value, _ = self.cost_critic.get_local_value(
            state, self.adj, hidden_rnn_critic.unsqueeze(0))
        if self.cost_value_normalizer is not None:
            self.cost_value_normalizer.update(ret)
            ret = self.cost_value_normalizer.normalize(ret)
        if self.use_value_clip:
            value_pred_clipped = old_value + (new_value - old_value).clamp(
                -self.clip_ratio, self.clip_ratio)
            error_clipped = ret - value_pred_clipped
            error_original = ret - new_value
            if self.use_huberloss:
                value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
                value_loss_original = huber_loss(error_original, self.huber_delta)
            else:
                value_loss_clipped = mse_loss(error_clipped)
                value_loss_original = mse_loss(error_original)
            return torch.max(value_loss_original, value_loss_clipped).mean()
        error_original = ret - new_value
        if self.use_huberloss:
            return huber_loss(error_original, self.huber_delta).mean()
        return mse_loss(error_original).mean()


class Replay_buffer():
    def __init__(self, capacity,state_dim, order_dim,action_dim, hidden_dim,max_order_num,agent_num , gamma=0.99, lam=0.95 , adv_normal=True, parallel_queue=False, value_local_normalizer=None, value_global_normalizer=None, cost_value_normalizer=None, use_GAEreturn=False ,actor_decen=True, critic_decen=True, local_value_dim=1, adj=None, args=None ):
        self.capacity = capacity
        self.agent_num=agent_num
        self.order_dim=order_dim
        self.max_order_num=max_order_num
        self.state_dim=state_dim
        self.action_dim=action_dim
        self.hidden_dim=hidden_dim
        self.local_value_dim = local_value_dim
        self.coop_reward_mode = getattr(args, 'coop_reward_mode', 'released_scope')
        assert self.action_dim==self.max_order_num , 'action dim error'

        self.state_pool = torch.zeros((self.agent_num,self.capacity, state_dim)).float()
        self.next_state_pool = torch.zeros((self.agent_num,self.capacity, state_dim)).float()
        self.order_pool = torch.zeros((self.agent_num,self.capacity, max_order_num ,order_dim)).float()
        self.state_rnn_actor_pool = torch.zeros((self.agent_num,self.capacity, hidden_dim)).float()
        self.state_rnn_critic_pool = torch.zeros((self.agent_num,self.capacity, hidden_dim)).float()
        self.action_pool = torch.zeros((self.agent_num,self.capacity, max_order_num)).long()
        self.reward_pool = torch.zeros((self.agent_num,self.capacity, 1)).float()
        self.advantage_local_pool =  torch.zeros((self.agent_num,self.capacity, local_value_dim)).float()
        self.advantage_global_pool =  torch.zeros((self.capacity, 1)).float()
        self.return_local_pool = torch.zeros((self.agent_num,self.capacity, local_value_dim)).float()
        self.return_global_pool = torch.zeros((self.capacity, 1)).float()
        self.value_local_pool = torch.zeros((self.agent_num,self.capacity, local_value_dim)).float()
        self.value_local_td_pool = torch.zeros((self.agent_num,self.capacity, local_value_dim)).float()
        self.next_value_local_td_pool = torch.zeros((self.agent_num,self.capacity, local_value_dim)).float()
        self.gae_continuation_pool = torch.zeros((self.capacity, 1)).float()
        self.value_global_pool = torch.zeros((self.capacity, 1)).float()
        self.use_tail_service_constraint = bool(
            args is not None and getattr(args, 'use_tail_service_constraint', False))
        self.use_learned_quota_allocator = bool(
            args is not None and getattr(args, 'use_learned_quota_allocator', False))
        self.use_risk_aware_quota_allocator = bool(
            args is not None and getattr(args, 'use_risk_aware_quota_allocator', False))
        self.use_i2_v3_od_quota = bool(
            args is not None and getattr(args, 'use_i2_v3_od_quota', False))
        self.train_quota_allocator = (self.use_learned_quota_allocator
                                      or self.use_risk_aware_quota_allocator)
        self.tail_use_cost_critic = bool(
            args is None or getattr(args, 'tail_use_cost_critic', True))
        if self.use_tail_service_constraint:
            self.risk_cost_pool = torch.zeros((self.capacity, 1)).float()
            self.cost_value_pool = torch.zeros((self.agent_num, self.capacity, 1)).float()
            self.cost_advantage_pool = torch.zeros((self.agent_num, self.capacity, 1)).float()
            self.cost_return_pool = torch.zeros((self.agent_num, self.capacity, 1)).float()
        if self.train_quota_allocator:
            self.max_allocator_tokens = min(args.driver_num, self.agent_num * self.max_order_num)
            self.allocator_eligible_pool = torch.zeros(
                (self.capacity, self.agent_num), dtype=torch.int16)
            self.allocator_token_region_pool = torch.zeros(
                (self.capacity, self.max_allocator_tokens), dtype=torch.int16)
            self.allocator_token_count_pool = torch.zeros(self.capacity, dtype=torch.int32)
            self.allocator_old_logprob_pool = torch.zeros((self.capacity, 1)).float()
            self.allocator_state_emb_pool = torch.zeros(
                (self.capacity, self.agent_num, self.hidden_dim)).float()
            self.allocator_valid_pool = torch.zeros(self.capacity, dtype=torch.bool)
            if self.use_risk_aware_quota_allocator:
                self.allocator_risk_features_pool = torch.zeros(
                    (self.capacity, self.agent_num, 2), dtype=torch.float32)
                if self.use_i2_v3_od_quota:
                    shape = (self.capacity, self.agent_num, self.max_order_num)
                    self.allocator_od_prob_pool = torch.zeros(shape, dtype=torch.float32)
                    self.allocator_od_features_pool = torch.zeros(
                        (*shape, 8), dtype=torch.float32)
                    self.allocator_od_mask_pool = torch.zeros(shape, dtype=torch.bool)
        self.oldp_pool =  torch.zeros((self.agent_num,self.capacity, max_order_num)).float()
        self.packed_order_masks = max_order_num > 100
        self.mask_storage_width = (max_order_num + 7) // 8 if self.packed_order_masks else max_order_num
        self.mask_order_pool = torch.zeros(
            (self.agent_num, self.capacity, max_order_num, self.mask_storage_width),
            dtype=torch.uint8 if self.packed_order_masks else torch.bool)
        self.mask_action_pool =  torch.zeros((self.agent_num,self.capacity, max_order_num),dtype=torch.bool)
        self.mask_agent_pool =  torch.zeros((self.agent_num,self.capacity),dtype=torch.bool)
        self.mask_entropy_pool = torch.zeros((self.agent_num,self.capacity, max_order_num),dtype=torch.bool)
        self.gamma=gamma
        self.lam=lam
        self.ptr=0
        self.path_start_idx=0
        self.cost_path_start_idx=0
        self.record_start_idx = 0
        self.adv_normal = adv_normal
        self.parallel_queue=parallel_queue
        self.value_local_normalizer=value_local_normalizer
        self.value_global_normalizer=value_global_normalizer
        self.cost_value_normalizer=cost_value_normalizer
        self.use_GAEreturn=use_GAEreturn
        self.actor_decen = actor_decen
        self.critic_decen = critic_decen
        self.global_share = bool(args is not None and args.meta_choose == 0 and getattr(args, 'global_share', False))
        if adj is not None and self.coop_reward_mode == 'released_scope':
            self.neighbor = torch.zeros((local_value_dim,agent_num,agent_num),  dtype=torch.float32)
            adj = torch.from_numpy(adj)     # (agent_num,agent_num)
            if args.meta_choose>0 and args.meta_choose <=3:
                for i in range(local_value_dim):
                    index =  adj==i
                    for j in range(agent_num):
                        self.neighbor[i,j][index[j]] = 1/torch.sum(index[j],dim=-1)
            elif args.meta_choose==0:
                assert local_value_dim==1
                for i in range(args.team_rank+1):
                    index = adj==i
                    for j in range(agent_num):
                        self.neighbor[0,j][index[j]] = 1
                self.neighbor/= torch.sum(self.neighbor, dim=-1, keepdim=True)
            elif args.meta_choose==4 or args.meta_choose==5:
                for i in range(local_value_dim):
                    index =  adj<=i
                    for j in range(agent_num):
                        self.neighbor[i,j][index[j]] = 1/torch.sum(index[j],dim=-1)
            elif args.meta_choose==6:
                for i in range(local_value_dim):
                    if i<=1:
                        index =  adj<=i
                    else:
                        index = adj==i
                    for j in range(agent_num):
                        self.neighbor[i,j][index[j]] = 1/torch.sum(index[j],dim=-1)
            elif args.meta_choose==7:
                for i in range(local_value_dim):
                    if i<=2:
                        index =  adj<=i
                    else:
                        index = adj==i
                    for j in range(agent_num):
                        self.neighbor[i,j][index[j]] = 1/torch.sum(index[j],dim=-1)

    def condition_reshape(self,tensor, shape, condition):
        if condition:
            return torch.reshape(tensor,shape)
        else:
            return tensor.transpose(0,1)

    def push(self, state, next_state ,order ,action, reward, value_local, value_global, p , mask_order , mask_action, mask_agent, mask_entropy , state_rnn_actor, state_rnn_critic, risk_cost=None, cost_value=None, allocator_transition=None):
        assert self.ptr < self.capacity
        self.state_pool[:,self.ptr]=state
        self.next_state_pool[:, self.ptr] = next_state
        self.order_pool[:,self.ptr]=order
        self.action_pool[:,self.ptr]=action
        self.reward_pool[:,self.ptr]=reward
        self.value_local_pool[:,self.ptr]=value_local   # (grid num, value dim)
        self.value_global_pool[self.ptr]=value_global # (1,1)
        self.oldp_pool[:,self.ptr]=p
        if self.packed_order_masks:
            packed_mask = np.packbits(mask_order.detach().cpu().numpy(), axis=-1, bitorder='little')
            self.mask_order_pool[:, self.ptr] = torch.from_numpy(packed_mask)
        else:
            self.mask_order_pool[:,self.ptr]=mask_order
        self.mask_agent_pool[:,self.ptr]=mask_agent
        self.mask_action_pool[:,self.ptr]=mask_action
        self.mask_entropy_pool[:,self.ptr]=mask_entropy
        self.state_rnn_actor_pool[:, self.ptr]=state_rnn_actor
        self.state_rnn_critic_pool[:,self.ptr]=state_rnn_critic
        if self.use_tail_service_constraint:
            if risk_cost is None or cost_value is None:
                raise ValueError('Tail-service transitions require risk_cost and cost_value')
            self.risk_cost_pool[self.ptr] = torch.as_tensor(risk_cost).reshape(1)
            self.cost_value_pool[:, self.ptr] = cost_value
        if self.train_quota_allocator:
            if allocator_transition is None:
                raise ValueError('Learned quota allocator transitions require rollout data')
            token_count = int(allocator_transition['token_count'])
            if token_count > self.max_allocator_tokens:
                raise RuntimeError('Allocator token count exceeds replay capacity')
            self.allocator_eligible_pool[self.ptr] = allocator_transition['eligible']
            if token_count:
                self.allocator_token_region_pool[self.ptr, :token_count] = (
                    allocator_transition['token_region'])
            self.allocator_token_count_pool[self.ptr] = token_count
            self.allocator_old_logprob_pool[self.ptr] = allocator_transition['old_logprob']
            self.allocator_state_emb_pool[self.ptr] = allocator_transition['state_emb']
            self.allocator_valid_pool[self.ptr] = allocator_transition['valid']
            if self.use_risk_aware_quota_allocator:
                self.allocator_risk_features_pool[self.ptr] = allocator_transition['risk_features']
                if self.use_i2_v3_od_quota:
                    self.allocator_od_prob_pool[self.ptr] = allocator_transition['od_prob']
                    self.allocator_od_features_pool[self.ptr] = allocator_transition['od_features']
                    self.allocator_od_mask_pool[self.ptr] = allocator_transition['od_mask']
        self.ptr+=1

    def finish_path_cost(self, last_cost_val):
        if not self.use_tail_service_constraint:
            return
        path_slice = slice(self.cost_path_start_idx, self.ptr)
        if self.tail_use_cost_critic:
            value_cost = torch.cat([
                self.cost_value_pool[:, path_slice], last_cost_val[:, None, :]], dim=1)
            if self.cost_value_normalizer is not None:
                value_cost = self.cost_value_normalizer.denormalize(value_cost)
        else:
            path_length = self.ptr - self.cost_path_start_idx
            value_cost = torch.zeros((self.agent_num, path_length + 1, 1))
        risk_cost = self.risk_cost_pool[path_slice].unsqueeze(0)
        risk_cost = risk_cost.expand(self.agent_num, -1, -1)
        deltas = risk_cost + self.gamma * value_cost[:, 1:] - value_cost[:, :-1]
        advantage = torch.zeros_like(deltas)
        advantage[:, -1] = deltas[:, -1]
        for i in range(deltas.shape[1] - 2, -1, -1):
            advantage[:, i] = deltas[:, i] + self.gamma * self.lam * advantage[:, i + 1]
        self.cost_advantage_pool[:, path_slice] = advantage
        self.cost_return_pool[:, path_slice] = advantage + value_cost[:, :-1]
        self.cost_path_start_idx = self.ptr

    def _aggregate_local_reward(self, reward_self):
        if self.global_share:
            # MAPPO ablation in CoopRide uses the global return:
            # r_G(t) = sum_i r_i(t), broadcast to every grid agent.
            return reward_self.sum(dim=0, keepdim=True).expand(self.agent_num, -1, -1)
        return (reward_self.permute(2,1,0)[...,None,:]*self.neighbor.permute(1,0,2)[:,None,...]).sum(-1)

    def finish_path_local(self, last_local_val=0, terminal=False):
        #path_slice = slice(self.path_start_idx, self.ptr)
        #reward_self = torch.cat([self.reward_pool[:,self.path_start_idx:self.ptr], last_local_val[:,None,:]],dim=1)
        value_local = torch.cat([self.value_local_pool[:,self.path_start_idx:self.ptr], last_local_val[:,None,:]],dim=1)
        if self.value_local_normalizer is not None:
            value_local= self.value_local_normalizer.denormalize(value_local)   # shape(grid num, 144+1, value dim)
        self.value_local_td_pool[:,self.path_start_idx:self.ptr] = value_local[:,:-1]
        self.next_value_local_td_pool[:,self.path_start_idx:self.ptr] = value_local[:,1:]
        if self.coop_reward_mode == 'paper_pairwise' and terminal:
            self.next_value_local_td_pool[:,self.ptr-1] = 0
        if self.coop_reward_mode == 'paper_pairwise':
            # Eq.5 needs the timestep-specific differentiable Phi.  It is
            # constructed in meta_prepare before random minibatch sampling.
            self.gae_continuation_pool[self.path_start_idx:self.ptr] = 1
            self.gae_continuation_pool[self.ptr-1] = 0
            self.advantage_local_pool[:,self.path_start_idx:self.ptr] = 0
            self.return_local_pool[:,self.path_start_idx:self.ptr] = 0
            self.record_start_idx = self.path_start_idx
            self.path_start_idx=self.ptr
            return
        # the next two lines implement GAE-Lambda advantage calculation
        '''
        reward_self : (grid num, 144, 1)
        neighbor : (value_dim, grid num, grid num)
        '''
        reward_self = self.reward_pool[:,self.path_start_idx:self.ptr]  # shape(grid num, 144, 1)
        # (1,144,1,grid num) * (grid_num, 1, value_dim , grid num) -> (grid num, 144, value_dim)
        reward_local = self._aggregate_local_reward(reward_self)
        reward_local = torch.cat([reward_local,last_local_val[:,None,:]],dim=1)
        #reward_local = torch.matmul(self.neighbor, reward_self.permute(2,0,1))  # shape(value dim, grid num, 144)
        #reward_local = torch.cat([reward_local.permute(1,2,0),last_local_val[:,None,:]], dim=1)
        deltas_local = reward_local[:,:-1] + self.gamma * value_local[:,1:] - value_local[:,:-1]
        advantage_local= torch.zeros(deltas_local.shape,dtype=torch.float32)
        advantage_local[:, -1]=deltas_local[:,-1]
        ret_local = torch.zeros(deltas_local.shape,dtype=torch.float32)
        ret_local[:,-1] = reward_local[:,-2]
        for i in range(deltas_local.shape[1]-2, -1,-1):
            advantage_local[:,i] = deltas_local[:,i]+ advantage_local[:,i+1]*(self.gamma*self.lam)
            ret_local[:,i] = self.gamma*ret_local[:,i+1] + reward_local[:,i]
        #self.adv_buf[:,self.path_start_idx:self.prt] = scipy.signal.lfilter(deltas, self.gamma * self.lam)
        self.advantage_local_pool[:,self.path_start_idx:self.ptr] = advantage_local
        if self.use_GAEreturn:
            self.return_local_pool[:,self.path_start_idx:self.ptr] = advantage_local+value_local[:,:-1]
        else:
            self.return_local_pool[:,self.path_start_idx:self.ptr] = ret_local
        self.record_start_idx = self.path_start_idx
        self.path_start_idx=self.ptr

    def finish_path_global(self, last_global_val=0):
        #path_slice = slice(self.path_start_idx, self.ptr)
        reward_global = torch.cat([self.reward_pool[:,self.path_start_idx:self.ptr].mean(0), last_global_val],dim=0)    # shape(144+1,1)
        value_global = torch.cat([self.value_global_pool[self.path_start_idx:self.ptr], last_global_val],dim=0) # shape(144+1,1)
        if self.value_global_normalizer is not None:
            value_global= self.value_global_normalizer.denormalize(value_global)
        # the next two lines implement GAE-Lambda advantage calculation
        deltas_global = reward_global[:-1] + self.gamma * value_global[1:] - value_global[:-1]  # shape(144,1)
        advantage_global= torch.zeros(deltas_global.shape,dtype=torch.float32)
        advantage_global[-1]=deltas_global[-1]          # [seq num, 1]
        ret_global = torch.zeros(deltas_global.shape,dtype=torch.float32)   # [seq num, 1]
        ret_global[-1] = reward_global[-2]
        for i in range(deltas_global.shape[0]-2, -1,-1):
            advantage_global[i] = deltas_global[i]+ advantage_global[i+1]*(self.gamma*self.lam)
            ret_global[i] = self.gamma*ret_global[i+1] + reward_global[i]
        #self.adv_buf[:,self.path_start_idx:self.prt] = scipy.signal.lfilter(deltas, self.gamma * self.lam)
        self.advantage_global_pool[self.path_start_idx:self.ptr] = advantage_global
        if self.use_GAEreturn:
            self.return_global_pool[self.path_start_idx:self.ptr] = advantage_global+value_global[:-1]
        else:
            self.return_global_pool[self.path_start_idx:self.ptr] = ret_global
        self.path_start_idx=self.ptr

    def sample(self, batch_size):
        index = np.random.choice(range(min(self.capacity,self.num_transition)), batch_size, replace=False)
        bn_s, bn_a, bn_r, bn_s_, bn_seq_ , bn_d , bn_d_seq= self.state_pool[index], self.action_pool[index], self.reward_pool[index],\
                                        self.next_state_pool[index], self.next_seq_pool[index]   ,self.done_pool[index] , self.done_seq_pool[index]

        return bn_s, bn_a, bn_r, bn_s_, bn_seq_ ,bn_d , bn_d_seq

    def normalize(self,input, flag):
        if flag==False:
            return input
        else:
            mean=torch.mean(input)
            std=torch.sqrt(torch.mean((input-mean)**2))
            if std==0:
                std=1
            return (input-mean)/std

    def get(self,device='cpu',writer=None):
        """
        Call this at the end of an epoch to get all of the data from
        the buffer, with advantages appropriately normalized (shifted to have
        mean zero and std one). Also, resets some pointers in the buffer.
        """
        assert self.ptr<= self.capacity

        record_ptr=self.ptr
        if self.parallel_queue:
            self.ptr=self.capacity

        '''
        if self.adv_normal:
            adv_mean=torch.mean(self.advantage_pool[:,:self.ptr])
            adv_std= torch.sqrt(torch.mean((self.advantage_pool[:,:self.ptr]-adv_mean)**2))
            if adv_std==0:
                adv_std=1
            self.advantage_pool = (self.advantage_pool-adv_mean)/adv_std
            #self.advantage_pool = self.advantage_pool/adv_std
        '''
        '''
        data = dict(
            state= torch.reshape(self.state_pool[:,:self.ptr],(-1,self.state_dim)).to(device), 
            order= torch.reshape(self.order_pool[:,:self.ptr],(-1,self.max_order_num,self.order_dim)).to(device),
            action= torch.reshape(self.action_pool[:,:self.ptr],(-1,self.max_order_num)).to(device),
            ret= torch.reshape(self.return_pool[:,:self.ptr],(-1,1)).to(device),
            value= torch.reshape(self.value_pool[:,:self.ptr],(-1,1)).to(device),
            #advantage= torch.reshape(self.advantage_pool[:,:self.ptr],(-1,1)).to(device),
            advantage= torch.reshape(self.normalize(self.advantage_pool[:,:self.ptr],self.adv_normal),(-1,1)).to(device),
            oldp= torch.reshape(self.oldp_pool[:,:self.ptr],(-1,self.max_order_num)).to(device),
            mask_order= torch.reshape(self.mask_order_pool[:,:self.ptr],(-1,self.max_order_num, self.max_order_num)).to(device),
            mask_agent= torch.reshape(self.mask_agent_pool[:,:self.ptr],(-1,)).to(device),
            mask_action= torch.reshape(self.mask_action_pool[:,:self.ptr],(-1,self.max_order_num)).to(device),
            state_rnn_actor = torch.reshape(self.state_rnn_actor_pool[:,:self.ptr],(-1,self.hidden_dim)).to(device),
            state_rnn_critic = torch.reshape(self.state_rnn_critic_pool[:,:self.ptr],(-1,self.hidden_dim)).to(device)
            )
        '''
        data = dict(
            state_actor= self.condition_reshape(self.state_pool[:,:self.ptr],(-1,self.state_dim), self.actor_decen).to(device), 
            next_state_actor= self.condition_reshape(self.next_state_pool[:,:self.ptr],(-1,self.state_dim), self.actor_decen).to(device), 
            state_critic = self.condition_reshape(self.state_pool[:,:self.ptr],(-1,self.state_dim), self.critic_decen).to(device), 
            next_state_critic = self.condition_reshape(self.next_state_pool[:,:self.ptr],(-1,self.state_dim), self.critic_decen).to(device), 
            order= self.condition_reshape(self.order_pool[:,:self.ptr],(-1,self.max_order_num,self.order_dim), self.actor_decen).to('cpu' if self.packed_order_masks else device),
            action= self.condition_reshape(self.action_pool[:,:self.ptr],(-1,self.max_order_num), self.actor_decen).to(device),
            ret_local= self.condition_reshape(self.return_local_pool[:,:self.ptr],(-1,self.local_value_dim), self.critic_decen).to(device),
            value_local= self.condition_reshape(self.value_local_pool[:,:self.ptr],(-1,self.local_value_dim), self.critic_decen).to(device),
            adv_local = self.condition_reshape(self.advantage_local_pool[:,:self.ptr],(-1,self.local_value_dim), self.actor_decen).to(device),
            reward = self.condition_reshape(self.reward_pool[:,:self.ptr],(-1,1), self.actor_decen).to(device),
            value_local_td = self.condition_reshape(self.value_local_td_pool[:,:self.ptr],(-1,self.local_value_dim), self.critic_decen).to(device),
            next_value_local_td = self.condition_reshape(self.next_value_local_td_pool[:,:self.ptr],(-1,self.local_value_dim), self.critic_decen).to(device),
            gae_continuation = self.gae_continuation_pool[:self.ptr].to(device),
            ret_global = self.return_global_pool[:self.ptr].to(device),
            value_global = self.value_global_pool[:self.ptr].to(device),
            adv_global = self.advantage_global_pool[:self.ptr].to(device),
            #advantage= self.condition_reshape(self.normalize(self.advantage_pool[:,:self.ptr],self.adv_normal),(-1,1), self.actor_decen).to(device),
            oldp= self.condition_reshape(self.oldp_pool[:,:self.ptr],(-1,self.max_order_num), self.actor_decen).to(device),
            mask_order= self.condition_reshape(self.mask_order_pool[:,:self.ptr],(-1,self.max_order_num, self.mask_storage_width), self.actor_decen).to('cpu' if self.packed_order_masks else device),
            mask_agent= self.condition_reshape(self.mask_agent_pool[:,:self.ptr],(-1,), self.actor_decen).to(device),
            mask_action= self.condition_reshape(self.mask_action_pool[:,:self.ptr],(-1,self.max_order_num), self.actor_decen).to(device),
            mask_entropy= self.condition_reshape(self.mask_entropy_pool[:,:self.ptr],(-1,self.max_order_num), self.actor_decen).to(device),
            state_rnn_actor = self.condition_reshape(self.state_rnn_actor_pool[:,:self.ptr],(-1,self.hidden_dim), self.actor_decen).to(device),
            state_rnn_critic = self.condition_reshape(self.state_rnn_critic_pool[:,:self.ptr],(-1,self.hidden_dim), self.critic_decen).to(device)
            )
        if self.use_tail_service_constraint:
            data.update(
                risk_cost=self.risk_cost_pool[:self.ptr].to(device),
                cost_value=self.condition_reshape(
                    self.cost_value_pool[:, :self.ptr], (-1, 1), self.critic_decen).to(device),
                cost_return=self.condition_reshape(
                    self.cost_return_pool[:, :self.ptr], (-1, 1), self.critic_decen).to(device),
                cost_advantage=self.condition_reshape(
                    self.cost_advantage_pool[:, :self.ptr], (-1, 1), self.actor_decen).to(device),
            )
        if self.train_quota_allocator:
            data.update(
                allocator_eligible=self.allocator_eligible_pool[:self.ptr].long().to(device),
                allocator_token_region=self.allocator_token_region_pool[:self.ptr].long().to(device),
                allocator_token_count=self.allocator_token_count_pool[:self.ptr].long().to(device),
                allocator_old_logprob=self.allocator_old_logprob_pool[:self.ptr].to(device),
                allocator_state_emb=self.allocator_state_emb_pool[:self.ptr].to(device),
                allocator_valid=self.allocator_valid_pool[:self.ptr].to(device),
            )
            if self.use_risk_aware_quota_allocator:
                data['allocator_risk_features'] = self.allocator_risk_features_pool[:self.ptr].to(device)
                if self.use_i2_v3_od_quota:
                    data['allocator_od_prob'] = self.allocator_od_prob_pool[:self.ptr].to(device)
                    data['allocator_od_features'] = self.allocator_od_features_pool[:self.ptr].to(device)
                    data['allocator_od_mask'] = self.allocator_od_mask_pool[:self.ptr].to(device)
        #size=self.ptr*self.agent_num
        if self.parallel_queue:
            self.ptr=record_ptr
            if self.ptr==self.capacity:
                self.ptr=0
                self.path_start_idx=0
                self.cost_path_start_idx=0
        else:
            self.ptr=0
            self.path_start_idx=0
            self.cost_path_start_idx=0
        return data



if __name__ == "__main__":
    prob=torch.Tensor([1,2,3])/0
    prob[0]=1
    prob=torch.softmax(prob,0)
    a=torch.multinomial(prob,1 , replacement=True)
    print(a)
    '''

    原始数据是origin_dataset
    有效数据对应的idx存在数组 valid_idx

    np.random.shuffle : 将valid_idx 打乱
    打乱之后按照batch大小取就好了
    假设每次取出的是 index
    然后 valid_idx[index]就得到了 origin_dataset中要取的哪些行
    origin_dataset[valid_idx[index]] 就是只有有效数据的
111
    '''
