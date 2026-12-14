# Adapted from tsinghua-fib-lab/CoopRide, algo/MAPPO.py and algo/utils/layers.py.
# Upstream commit: 794186ad2f980a165f4397926eed9eacc2959eed (authors: CoopRide team).
# No LICENSE file or copyright notice was supplied in these upstream files.
# Released scope-based cooperation and meta-gradient approximation are preserved.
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
from algo.utils.layers import GraphAttentionLayer, GraphConvolutionLayer, calculate_scaled_laplacian
from copy import deepcopy
from collections import namedtuple
import math
import scipy.signal


import scipy.sparse as sp
from pathlib import Path


def diagnostic_grad_norm(parameters):
    norms = [p.grad.detach().norm(2) for p in parameters if p.grad is not None]
    return torch.stack(norms).norm(2).item() if norms else 0.0

def calculate_random_walk_matrix(adj_mx):
    if adj_mx.device != torch.Tensor([0]).device:
        adj_mx = adj_mx.cpu()
    adj_mx = sp.coo_matrix(adj_mx)
    d = np.array(adj_mx.sum(1))
    d_inv = np.power(d, -1).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    d_mat_inv = sp.diags(d_inv)
    random_walk_mx = d_mat_inv.dot(adj_mx).tocoo()
    d = adj_mx
    return random_walk_mx



class DCGRUCell(torch.nn.Module):
    def __init__(self, input_dim, output_dim , adj_mx, max_diffusion_step, num_nodes, nonlinearity='relu',
                 filter_type="dual_random_walk", device = torch.device('cuda')):
        """

        :param num_units:
        :param adj_mx:
        :param max_diffusion_step:   2
        :param num_nodes: 1
        :param nonlinearity:
        :param filter_type: "laplacian", "random_walk", "dual_random_walk".
        :param use_gc_for_ru: whether to use Graph convolution to calculate the reset and update gates.
        """

        super().__init__()
        self._activation = torch.tanh if nonlinearity == 'tanh' else torch.relu
        self._num_nodes = num_nodes
        self._max_diffusion_step = max_diffusion_step
        self._support_names = []
        self.input_dim = input_dim
        self.output_dim = output_dim
        supports = []
        if filter_type == "laplacian":
            supports.append(calculate_scaled_laplacian(adj_mx, lambda_max=None))
        elif filter_type == "random_walk":
            supports.append(calculate_random_walk_matrix(adj_mx).T)
        elif filter_type == "dual_random_walk":
            supports.append(calculate_random_walk_matrix(adj_mx).T)
            supports.append(calculate_random_walk_matrix(adj_mx.T).T)
        else:
            supports.append(calculate_scaled_laplacian(adj_mx))
        for support in supports:
            name = 'support_' + str(len(self._support_names))
            self.register_buffer(name, self._build_sparse_matrix(support))
            self._support_names.append(name)
        num_matrices = len(self._support_names) * self._max_diffusion_step + 1
        self.gconv = nn.Linear(self.input_dim*num_matrices, output_dim)
        torch.nn.init.xavier_normal_(self.gconv.weight)
        if 'bias' in dir(self.gconv):
            torch.nn.init.constant_(self.gconv.bias, 0.0)

    @staticmethod
    def _build_sparse_matrix(L):
        L = L.tocoo()
        indices = np.column_stack((L.row, L.col))
        order = np.lexsort((indices[:, 0], indices[:, 1]))
        indices = indices[order]
        # COO coordinates and edge weights must retain their triplet pairing.
        L = torch.sparse_coo_tensor(torch.as_tensor(indices.T, dtype=torch.long),
                                    torch.as_tensor(L.data[order]), L.shape)
        return L

    @staticmethod
    def _concat(x, x_):
        x_ = x_.unsqueeze(0)
        return torch.cat([x, x_], dim=0)

    def forward(self, inputs ):
        if len(inputs.shape)==2:
            batch_size=1
        else:
            batch_size = inputs.shape[0]
        inputs = torch.reshape(inputs, (batch_size, self._num_nodes, -1))
        input_size = inputs.size(2)

        x = inputs
        x0 = x.permute(1, 2, 0)  # (num_nodes, input_size, batch_size)
        x0 = torch.reshape(x0, shape=[self._num_nodes, input_size * batch_size])
        x = torch.unsqueeze(x0, 0)

        if self._max_diffusion_step == 0:
            pass
        else:
            for name in self._support_names:
                support = getattr(self, name)
                x1 = torch.sparse.mm(support, x0)
                x = self._concat(x, x1)

                for k in range(2, self._max_diffusion_step + 1):
                    x2 = 2 * torch.sparse.mm(support, x1) - x0
                    x = self._concat(x, x2)
                    x1, x0 = x2, x1

        num_matrices = len(self._support_names) * self._max_diffusion_step + 1  # Adds for x itself.
        x = torch.reshape(x, shape=[num_matrices, self._num_nodes, input_size, batch_size])
        x = x.permute(3, 1, 2, 0)  # (batch_size, num_nodes, input_size, num_matrices)
        x = torch.reshape(x, shape=[batch_size * self._num_nodes, input_size * num_matrices])

        x = self._activation(self.gconv(x))  # (batch_size * self._num_nodes, output_size)
        return torch.reshape(x, [batch_size, self._num_nodes , self.output_dim])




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
        std = input.std().detach()
        if std==0:
            std=1
        return (input-mean)/std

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
        grid= order[...,:2].long()
        contin=order[...,2:].float()
        grid_emb= self.activate(self.grid_embedding(grid))
        contin_emb = self.activate(self.contin_embedding(contin))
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
        grid= order[...,1:3].long()
        time = order[...,0].long()
        contin=order[...,3:].float()
        grid_emb= self.activate(self.grid_embedding(grid))
        time_emb = self.activate(self.time_embedding(time))
        contin_emb = self.activate(self.contin_embedding(contin))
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
        if self.init:
            for name, param in self.rnn.named_parameters():
                if 'bias' in name:
                    nn.init.constant_(param, 0)
                elif 'weight' in name:
                    nn.init.orthogonal_(param)

    def forward(self, input,hidden):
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

    def forward(self, state, order, mask , adj=None ,hidden_state=None ,scale=True, return_logit=False):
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
        if return_logit:
            return compatibility, hidden_state
        else:
            probs=F.softmax(compatibility, dim=-1)  # [batch size, order length]
            return probs, hidden_state

    def get_state_emb(self, state):
        state_emb = self.state_layer(state)
        return state_emb

    def auxiliary_emb(self, state):
        state_emb = self.state_layer(state)
        auxi_emb = self.activate( self.auxiliary_layer(state_emb) )
        return auxi_emb

    def multi_mask_forward(self, state, order, mask , adj=None,hidden_state=None, scale=True):
        if mask.dtype is not torch.bool:
            mask=mask.bool()
        mask = mask | ~mask.any(dim=-1, keepdim=True)  # Numerical support for unused padding only.
        state = self.state_wrapper(state)
        state_emb = self.state_layer(state)   # [batch/grid num, grid_num, emb size]
        order_emb = self.order_layer(order) # [batch/grid num, grid_num, order ength , emb size]
        order_emb = order_emb.transpose(-2, -1) # [batch/grid num, grid_num,  emb size, order ength ]
        compatibility = torch.matmul(state_emb[...,None,:], order_emb)  # [batch/grid num, grid_num, 1, order length]
        if scale:
            compatibility/=math.sqrt(state_emb.size(-1))
        compatibility -= torch.max(compatibility, dim=-1, keepdim=True)[0]
        if self.global_emb:
            compatibility[~mask[...,0:1,:]]=-math.inf
            probs=F.softmax(compatibility, dim=-1)  # [batch size, 1, order length]
            alpha = probs+0.00
            alpha[~mask[...,0:1,:]] = 0
            global_emb = order_emb*alpha
            global_emb = torch.sum(global_emb,dim=-1)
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


class Critic0(nn.Module):
    def __init__(self,grid_dim,time_dim,embedding_dim , state_contin_dim , order_contin_dim, init=True, use_rnn=False, use_GAT=False,  use_GCN=False ,  use_DGCN=False, adj=None ,use_neighbor_state=False , merge_method = 'cat' , use_auxi = False, activate_fun='relu', state_emb_choose=1,  state_remove =''):
        super(Critic0, self).__init__()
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
            self.state_layer = state_representation1(grid_dim,time_dim,embedding_dim , state_contin_dim ,  init, use_rnn, use_GAT, use_GCN, use_DGCN, adj , use_neighbor_state , merge_method  , use_auxi,
                                                    use_dropout=False, activate_fun=activate_fun, global_emb=False)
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
    def __init__(self,grid_dim,time_dim,embedding_dim , state_contin_dim , order_contin_dim, init=True, use_rnn=False, use_GAT=False,  use_GCN=False ,  use_DGCN=False, adj=None ,use_neighbor_state=False , merge_method = 'cat' , use_auxi = False, activate_fun='relu', state_emb_choose=1, meta_scope = 3 , meta_choose = 0, state_remove=''):
        super(Critic, self).__init__()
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

        if state_emb_choose==1:
            self.state_layer = state_representation1(grid_dim,time_dim,embedding_dim , state_contin_dim ,  init, use_rnn, use_GAT, use_GCN, use_DGCN, adj , use_neighbor_state , merge_method  , use_auxi,
                                                    use_dropout=False, activate_fun=activate_fun, global_emb=False)
        elif state_emb_choose==2:
            self.state_layer = state_representation2(grid_dim,time_dim,embedding_dim ,state_contin_dim, use_DGCN, adj)

        self.local_value_layer = layer_init( nn.Linear(self.embedding_dim,self.meta_scope+1), std=1, bias_const=0, init=init)
        if self.meta_choose>0:
            self.Phi_layer = layer_init( nn.Linear(self.embedding_dim,self.meta_scope+1), std=1, bias_const=0, init=init)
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
        state = self.state_wrapper(state)
        state_emb = self.activate( self.state_layer(state) )
        if self.meta_choose<4:  # 圆环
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
        elif self.meta_choose==7:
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

class PPO:
    """ build value network
    """
    def __init__(self,
                 env,
                 args,
                 device):
        self.set_seed(args.train_seed)
        self.args = args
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
        self.driver_num = args.driver_num
        self.action_dim=self.max_order_num

        self.hidden_dim=128

        self.total_steps=args.MAX_ITER
        self.memory_size=args.memory_size
        self.batch_size=args.batch_size
        self.actor_lr=args.actor_lr
        self.critic_lr=args.critic_lr
        self.meta_lr = args.meta_lr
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
        self.rm_state = args.rm_state
        self.global_emb = args.global_emb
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


        if self.use_mdp==0:
            self.MDP = None
        else:
            raise ValueError("CoopRide baseline fixes use_mdp=0")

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
                            state_remove = self.state_remove)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr, eps=1e-5)

        self.critic_local_param = list(self.critic.state_layer.parameters())+ list(self.critic.local_value_layer.parameters())
        self.critic_optimizer = torch.optim.Adam(self.critic_local_param, lr=self.critic_lr, eps=1e-5)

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


        if self.use_valuenorm:
            self.value_local_normalizer = ValueNorm(self.meta_scope+1).to(self.device)
            self.value_global_normalizer = ValueNorm(1).to(self.device)
        else:
            self.value_local_normalizer = None
            self.value_global_normalizer = None
        
        self.buffer= Replay_buffer(args.memory_size, self.state_dim, self.order_dim ,self.action_dim, self.hidden_dim,
                            self.max_order_num, self.agent_num, self.gamma, self.lam,
                            adv_normal = self.adv_normal, 
                            parallel_queue=self.parallel_queue, 
                            value_local_normalizer=self.value_local_normalizer, 
                            value_global_normalizer=self.value_global_normalizer, 
                            use_GAEreturn=self.use_GAEreturn ,
                            actor_decen=self.actor_decen, 
                            critic_decen=self.critic_decen, 
                            local_value_dim=self.meta_scope+1,
                            adj = self.env.neighbor_dis,
                            args = args)

        self.neighbor_num=None
    
        if self.feature_normal==3:
            self.feature_scope = self.load_feature_scope()

        self.step = 0

        print('PPO init')

    def set_seed(self,seed=0):
        seed = int(seed) & ((1 << 32) - 1)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def move_device(self,device):
        self.actor=self.actor.to(device)
        self.critic=self.critic.to(device)
        if self.use_mdp==2:
            self.MDP = self.MDP.to(device)
        if self.meta_choose>0:
            self.actor_old = self.actor_old.to(device)
            self.actor_new = self.actor_new.to(device)

    def save_param(self, save_dir, save_name='param'):
        path = Path(save_dir) / (save_name + '.pkl')
        state = {
            'format': 'coopride_released_scope_v1', 'step': self.step,
            'terminal_bootstrap_mode': self.args.terminal_bootstrap_mode,
            'config': vars(self.args).copy(),
            'actor net': self.actor.state_dict(), 'critic net': self.critic.state_dict(),
            'actor optimizer': self.actor_optimizer.state_dict(),
            'critic optimizer': self.critic_optimizer.state_dict(),
            'meta optimizer': self.meta_optimizer.state_dict(),
            'global optimizer': self.critic_global_optimizer.state_dict(),
            'local valuenorm': self.value_local_normalizer.state_dict(),
            'global valuenorm': self.value_global_normalizer.state_dict(),
        }
        temporary = path.with_suffix('.pkl.tmp')
        torch.save(state, temporary)
        os.replace(temporary, path)

    def load_param(self, load_dir, resume=False):
        if resume:
            raise ValueError('CoopRide training resume is not implemented')
        state = torch.load(load_dir, map_location=self.device, weights_only=False)
        if state.get('format') != 'coopride_released_scope_v1':
            raise ValueError('Expected an isolated CoopRide checkpoint')
        if state.get('terminal_bootstrap_mode', 'released') != self.args.terminal_bootstrap_mode:
            raise ValueError('Checkpoint terminal bootstrap mode mismatch; '
                             'match --fix_terminal_bootstrap to the training protocol')
        saved_city = state['config'].get('city', 'nyc')
        if saved_city != self.args.city:
            raise ValueError('Checkpoint city mismatch')
        if self.args.city != 'nyc':
            for key in ('city_metadata_sha256', 'city_training_data_sha256', 'city_preprocessing'):
                if state['config'].get(key) != getattr(self.args, key):
                    raise ValueError('Checkpoint city data protocol mismatch: ' + key)
        # Evaluation environment mode is selected by the CLI, independently of training.
        for key in ('train_seed', 'feature_normal', 'od_edge_threshold', 'env_seed',
                    'meta_choose', 'meta_scope', 'grid_num', 'driver_num'):
            if state['config'][key] != getattr(self.args, key):
                raise ValueError('Checkpoint configuration mismatch: ' + key)
        self.actor.load_state_dict(state['actor net'], strict=True)
        self.critic.load_state_dict(state['critic net'], strict=True)
        self.value_local_normalizer.load_state_dict(state['local valuenorm'], strict=True)
        self.value_global_normalizer.load_state_dict(state['global valuenorm'], strict=True)
        self.update_policy(self.actor_old, self.actor)
        self.update_policy(self.actor_new, self.actor)
        self.step = state['step']

    def update_policy(self,net_old,net_new):
        net_old.load_state_dict(net_new.state_dict())

    def load_feature_scope(self,dir='../save'):
        dir = dir+'/feature_{}.pkl'.format(self.agent_num)
        with open(dir, 'rb') as f:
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
            adj[adj<self.args.od_edge_threshold]=0
        else:
            neighbors = [node.layers_neighbors_id for node in self.env.nodes]
            adj= torch.zeros((self.agent_num,self.agent_num),dtype=torch.float32)
            for i in range(self.agent_num):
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
        time = np.zeros((s.shape[0],1),dtype=np.float64)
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
        order_num = [len(order_state[i]) for i in range(len(order_state))]
        assert np.max(order_num) <= self.max_order_num , 'overflow, grid {} order num {}'.format(np.argmax(order_num), np.max(order_num))
        if self.use_mdp:
            order_dim_origin = 7
        else:
            order_dim_origin = 6
        order=torch.zeros((self.agent_num,self.max_order_num,order_dim_origin),dtype=float32)
        mask=torch.zeros((self.agent_num,self.max_order_num),dtype=torch.bool)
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

    def action(self, state,order, state_rnn_actor, state_rnn_critic ,mask,order_idx ,device='cpu', random_action=False ,sample=True, MDP=None,need_full_prob=False, FM_mode='local'):
        """ Compute current action for all grids give states
        :param s: grid_num x stat_dim,
        :return:
        """

        if need_full_prob:
            raise ValueError('CoopRide does not implement need_full_prob=True; use the standard action return')
        mask=mask.bool()
        if random_action:
            action=torch.randn(state.shape[0],self.action_dim).uniform_(-1,1)
        else:
            state=state.to(device)
            with torch.no_grad():
                logits, state_rnn_actor = self.actor(state, order.to(device), mask.to(device), self.adj ,state_rnn_actor.to(device), return_logit = True)
                value_local, state_rnn_critic = self.critic(state, self.adj , state_rnn_critic.to(device))
                value_global, state_rnn_critic = self.critic.get_global_value(state, self.adj , state_rnn_critic.to(device))
        logits=logits.cpu()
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
        if FM_mode=='local':
            for i in range(state.shape[0]):
                max_driver_num= self.max_order_num
                driver_num = self.env.nodes[i].idle_driver_num
                driver_num = min(driver_num,max_driver_num)
                driver_record[i]=driver_num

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
            for i in range(state.shape[0]):
                max_driver_num= self.max_order_num
                driver_num = self.env.nodes[i].idle_driver_num
                driver_num = min(driver_num,max_driver_num)
                driver_record[i]=driver_num
                fake_num= self.env.nodes[i].fleet_order_num+1       # the last  fake order is stay local
                real_num= self.env.nodes[i].real_order_num

                if driver_num==0 :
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
                        if choose[-1]>= fake_num:
                            mask_d[choose[-1]]=0
                            logit[choose[-1]]= -math.inf
                            prob = F.softmax(logit, dim=-1)
                action[i,:len(choose)] = torch.Tensor(choose)
                action_ids.append([ order_idx[i][idx]  for idx in choose])
                select=[]   # 给MDP学
                if driver_num==0:
                    select=[]
                else:
                    select = choose
                selected_idx.append(select)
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
                for d in range(driver_num):
                    if d<real_num:
                        if d==0:
                            logit=logits[i][mask[i]].clone()
                            logit[:fake_num]=-math.inf  # for real_order
                            prob = F.softmax(logit, dim=-1)
                            mask_d= mask[i].clone()
                            mask_d[:fake_num]=0     # for real_order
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
        return action, value_local, value_global ,oldp, mask_agent, mask_order, mask_action, mask_entropy , state_rnn_actor.cpu(), state_rnn_critic.cpu() ,action_ids,selected_idx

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
        return batch

    def meta_prepare(self,data):
        phi = torch.zeros(data['value_local'].shape, device=data['value_local'].device, dtype=torch.float32)
        length = data['state_critic'].shape[0]
        batch_size = int(self.batch_size/self.agent_num)
        batch_num =  int(np.ceil(length/batch_size))
        with torch.no_grad():
            for i in range(batch_num):
                state = data['state_critic'][batch_size*i: min(batch_size*(i+1), length)]
                phi[batch_size*i: min(batch_size*(i+1), length)] = self.critic.get_phi(state)
        if self.args.log_phi:
            self.logs.push_full_phi(phi.cpu().numpy())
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
        data['adv_coop_mean'] = adv_coop.mean().detach()
        data['adv_coop_std'] = adv_coop.std().detach().clamp_min(1e-8)
        data['adv_coop'] = normalize(adv_coop.unsqueeze(2), self.adv_normal)
        data['adv_global'] = normalize(data['adv_global'], self.adv_normal)
        data['phi'] = phi
        return data
        
    def update(self, device='cpu',writer=None):
        diagnostics = getattr(self.args, 'coopride_diagnostics', False)
        if diagnostics:
            self.diagnostics = dict(diag_actor_steps=0, diag_actor_skips=0)
            self._diag_actor_age = torch.zeros((2, 3), device=device)
            self._diag_value_scale = {key: torch.zeros(3, device=device)
                                      for key in ('local', 'global')}
            self._diag_meta_dot = torch.zeros(4, device=device)
        if self.use_lr_anneal:
            update_linear_schedule(self.actor_optimizer, self.step, self.total_steps, self.actor_lr)
            update_linear_schedule(self.critic_optimizer, self.step, self.total_steps, self.critic_lr)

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

        if self.meta_choose>0:
            data = self.meta_prepare(data)
            self.update_policy(self.actor_old,self.actor)
        else:
            data['adv_coop'] = data['adv_local']
            data['adv_coop_mean'] = data['adv_coop'].mean().detach()
            data['adv_coop_std'] = data['adv_coop'].std().detach()
            data['adv_coop'] = normalize(data['adv_coop'], self.adv_normal)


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
        if diagnostics:
            data_actor['diag_age'] = data['diag_age']
            with torch.no_grad():
                phi = data['phi'].detach()
                self.diagnostics['diag_phi_entropy'] = -(phi * phi.clamp_min(1e-12).log()).sum(-1).mean().item()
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
                    loss_actor, actor_info = self.compute_loss_actor(self.split_batch(index,data_actor))
                    kl = actor_info['kl']
                    loss_actor/=(batch_num*thread)
                    if not torch.isfinite(loss_actor):
                        raise FloatingPointError("Nonfinite CoopRide loss_actor")
                    loss_actor.backward()
                    if iter==0:
                        record_entropy.append(actor_info['entropy'])
                        record_actor_loss_origin.append(loss_actor.item())
                    record_KL.append(actor_info['kl'])
                    record_actor_loss.append(loss_actor.item())
                    record_ratio_max.append(actor_info['ratio_max'])
                    record_ratio_mean.append(actor_info['ratio_mean'])
                    record_actor_auxi_loss.append( actor_info['auxi_loss'] )
                if (cnt+1)%batch_num==0:
                    if np.mean(record_KL)<-0.01:
                        if diagnostics:
                            self.diagnostics['diag_actor_skips'] += 1
                        self.actor_optimizer.zero_grad()   
                    else:
                        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                        self.actor_optimizer.step()
                        if diagnostics:
                            self.diagnostics['diag_actor_steps'] += 1
                        self.actor_optimizer.zero_grad()              
                cnt+=1


        data_critic_local={
            'state':data['state_critic'],
            'next_state':data['next_state_critic'],
            'ret':data['ret_local'],
            'value':data['value_local'],
            'state_rnn':data['state_rnn_critic']
        }
        if diagnostics:
            data_critic_local['diag_raw_value'] = data['diag_raw_value_local']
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
                    if not torch.isfinite(loss_critic):
                        raise FloatingPointError("Nonfinite CoopRide loss_critic")
                    loss_critic.backward()
                    if iter==0:
                        record_critic_local_loss_origin.append(loss_critic.item())
                        record_return_local.append(critic_info['ret'])
                    record_critic_local_loss.append(loss_critic.item())
                    record_critic_auxi_loss.append( critic_info['auxi_loss'] )
                if (cnt+1)%batch_num==0:
                    nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    self.critic_optimizer.step()
                    self.critic_optimizer.zero_grad()
                cnt+=1

        if self.meta_choose>0:
            record_critic_global_loss_origin, record_return_global = self.update_global_critic(data)
            record_phi_loss_origin, record_phi_loss = self.update_phi(data)
            self.logs.save_log_phi(self.step, data['phi'].reshape(-1,self.meta_scope+1).mean(0))
        else:
            record_critic_global_loss_origin, record_return_global = 0,0
            record_phi_loss_origin, record_phi_loss = 0,0


        if diagnostics:
            for group, totals in zip(('new', 'old'), self._diag_actor_age.cpu().tolist()):
                count, deviation, clipped = totals
                self.diagnostics['diag_{}_actions'.format(group)] = count
                self.diagnostics['diag_{}_ratio_abs'.format(group)] = deviation / max(count, 1)
                self.diagnostics['diag_{}_ratio_clip_frac'.format(group)] = clipped / max(count, 1)
            for key, totals in self._diag_value_scale.items():
                count, shift, over_clip = totals.cpu().tolist()
                self.diagnostics['diag_{}_value_scale_shift'.format(key)] = shift / max(count, 1)
                self.diagnostics['diag_{}_value_scale_over_clip_frac'.format(key)] = over_clip / max(count, 1)
            count, dot, dot_abs, negative = self._diag_meta_dot.cpu().tolist()
            self.diagnostics.update(diag_meta_dot_mean=dot / max(count, 1),
                                    diag_meta_dot_abs_mean=dot_abs / max(count, 1),
                                    diag_meta_dot_negative_frac=negative / max(count, 1))
        writer.add_scalar('train actor loss', np.mean(record_actor_loss_origin), global_step=self.step)
        writer.add_scalar('train critic local loss', np.mean(record_critic_local_loss_origin), global_step=self.step)
        writer.add_scalar('train critic global loss', np.mean(record_critic_global_loss_origin), global_step=self.step)
        writer.add_scalar('train phi loss', np.mean(record_phi_loss_origin), global_step=self.step)
        writer.add_scalar('train entropy', np.mean(record_entropy), global_step=self.step)
        writer.add_scalar('train kl', np.mean(record_KL), global_step=self.step)
        writer.add_scalar('train ratio max', np.mean(record_ratio_max) , global_step=self.step)
        writer.add_scalar('train ratio mean', np.mean(record_ratio_mean) , global_step=self.step)
        writer.add_scalar('train adv mean', data['adv_coop_mean'].mean() , global_step=self.step)
        writer.add_scalar('train adv std', data['adv_coop_std'] , global_step=self.step)
        writer.add_scalar('train return local', np.mean(record_return_local) , global_step=self.step)
        writer.add_scalar('train return global', np.mean(record_return_global) , global_step=self.step)
        writer.add_scalar('train actor auxi loss', np.mean(record_actor_auxi_loss) , global_step=self.step)
        writer.add_scalar('train critic auxi loss', np.mean(record_critic_auxi_loss) , global_step=self.step)
        self.step += 1

    def update_global_critic(self,data):
        diagnostics = getattr(self.args, 'coopride_diagnostics', False)
        if diagnostics:
            head_norms, shared_norms, clip_coefficients = [], [], []
        record_critic_global_loss_origin=[]
        record_return_global = []
        data_critic_global={
            'state':data['state_critic'],       # [batch num, agent num, state dim]
            'next_state':data['next_state_critic'],
            'ret':data['ret_global'],           # [batch num, 1]
            'value':data['value_global'],       # [batch num, 1]
            'state_rnn':data['state_rnn_critic']    # [batch num, agent num, hidden dim]
        }
        if diagnostics:
            data_critic_global['diag_raw_value'] = data['diag_raw_value_global']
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
                    if not torch.isfinite(loss_critic):
                        raise FloatingPointError("Nonfinite CoopRide loss_critic")
                    loss_critic.backward()
                    if iter==0:
                        record_critic_global_loss_origin.append(loss_critic.item())
                        record_return_global.append(critic_info['ret'])
                    record_critic_global_loss.append(loss_critic.item())
                if (cnt+1)%batch_num==0:
                    if diagnostics:
                        head_norms.append(diagnostic_grad_norm(self.critic_global_param))
                        shared_norms.append(diagnostic_grad_norm(self.critic.state_layer.parameters()))
                    total_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    if diagnostics:
                        clip_coefficients.append(min(1.0, self.max_grad_norm / (total_norm.item() + 1e-6)))
                    self.critic_global_optimizer.step()
                    self.critic_global_optimizer.zero_grad()
                cnt+=1
        if diagnostics:
            self.diagnostics.update(
                diag_global_steps=len(head_norms),
                diag_global_head_grad_mean=float(np.mean(head_norms)) if head_norms else 0.0,
                diag_global_shared_grad_mean=float(np.mean(shared_norms)) if shared_norms else 0.0,
                diag_global_clip_coef_min=min(clip_coefficients) if clip_coefficients else 1.0,
            )
        return record_critic_global_loss_origin, record_return_global

    def update_phi(self,data):
        diagnostics = getattr(self.args, 'coopride_diagnostics', False)
        if diagnostics:
            phi_before = [p.detach().clone() for p in self.meta_param]
            phi_grad_norms = []
        record_phi_loss_origin=[]
        data_phi={
            'state_actor':data['state_actor'],
            'state_critic':data['state_critic'],
            'order':data['order'],
            'action':data['action'],
            'adv_global':data['adv_global'],
            'adv_local':data['adv_local'],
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
                    if not torch.isfinite(loss_phi):
                        raise FloatingPointError("Nonfinite CoopRide loss_phi")
                    loss_phi.backward()
                    if iter==0:
                        record_phi_loss_origin.append(loss_phi.item())
                    record_phi_loss.append(loss_phi.item())
                if (cnt+1)%batch_num==0:
                    if diagnostics:
                        phi_grad_norms.append(diagnostic_grad_norm(self.meta_param))
                    self.meta_optimizer.step()
                    self.meta_optimizer.zero_grad()
                cnt+=1
        if diagnostics:
            delta_sq = sum((p.detach() - old).square().sum()
                           for p, old in zip(self.meta_param, phi_before))
            self.diagnostics.update(
                diag_phi_steps=len(phi_grad_norms),
                diag_phi_grad_max=max(phi_grad_norms) if phi_grad_norms else 0.0,
                diag_phi_delta_l2=delta_sq.sqrt().item(),
            )
        return record_phi_loss_origin, record_phi_loss

    def compute_loss_phi(self,data):
        state_actor, state_critic, order, action, adv_global, adv_local, adv_coop_mean, adv_coop_std,  oldp, mask_order, mask_action, mask_agent = data['state_actor'],data['state_critic'], data['order'], data['action'], data['adv_global'], data['adv_local'], data['adv_coop_mean'], data['adv_coop_std'] , data['oldp'],data['mask_order'], data['mask_action'] ,data['mask_agent']
        probs,_ = self.actor_new.multi_mask_forward(state_actor, order, mask_order) 
        newp = torch.gather(probs, -1, action[...,None]).squeeze(-1)
        ratio = newp / oldp.masked_fill(~mask_action, 1)
        ratio[~mask_action]=0
        if self.clip:
            clip_adv = torch.clamp(ratio, 1-self.clip_ratio, 1+self.clip_ratio) * adv_global[:,:,None]
            loss_term1= -(torch.min(ratio * adv_global[:,:,None], clip_adv))
            loss_term1[~mask_action]=0
            loss_term1 = (torch.sum(loss_term1,dim=-1)/torch.sum(mask_action,dim=-1).clamp_min(1))[mask_agent].mean()
        else:
            ratio=torch.sum(ratio,dim=1,keepdim=True)/torch.sum(mask_action,dim=1,keepdim=True)
            loss_term1 = -(ratio * adv_global)[mask_agent].mean()
        probs, _ = self.actor_old.multi_mask_forward(state_actor, order, mask_order)
        newp = torch.gather(probs, -1, action[...,None]).squeeze(-1)
        ratio = newp / oldp.masked_fill(~mask_action, 1)
        ratio[~mask_action]=0
        loss_term2 = (torch.sum(ratio,dim=-1)/torch.sum(mask_action,dim=-1).clamp_min(1))[mask_agent].mean()
        self.actor_new.zero_grad()
        grad_term1 = torch.autograd.grad(loss_term1, self.actor_new.parameters())
        self.actor_old.zero_grad()
        grad_term2 = torch.autograd.grad(loss_term2, self.actor_old.parameters())
        grad_total = 0
        for grad1, grad2 in zip(grad_term1, grad_term2):
            grad_total += (grad1 * grad2).sum()
        if getattr(self.args, 'coopride_diagnostics', False):
            with torch.no_grad():
                dot = grad_total.detach()
                self._diag_meta_dot.add_(torch.stack((torch.ones_like(dot), dot, dot.abs(), (dot < 0).to(dot.dtype))))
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
        if self.adv_normal:
            adv_coop = (adv_coop-adv_coop_mean)/adv_coop_std
        loss_phi = grad_total.detach() * adv_coop[mask_agent].mean()
        return loss_phi

    def compute_loss_actor(self,data):
        state, next_state, order, action, advantage, oldp, mask_order, mask_action, mask_agent, mask_entropy , hidden_rnn_actor = data['state'], data['next_state'] ,data['order'], data['action'], data['advantage'], data['oldp'],data['mask_order'], data['mask_action'] ,data['mask_agent'], data['mask_entropy'] ,data['state_rnn']
        probs,_ = self.actor.multi_mask_forward(state, order, mask_order, self.adj,hidden_rnn_actor.unsqueeze(0))
        newp = torch.gather(probs, -1, action[...,None]).squeeze(-1)  # newp shape(batch, agent num, order num)
        ratio = newp / oldp.masked_fill(~mask_action, 1)
        ratio[~mask_action]=0   # mask_action shape(batch, agent num, order num)
        if getattr(self.args, 'coopride_diagnostics', False):
            with torch.no_grad():
                deviation = (ratio.detach() - 1).abs()
                for group, age_mask in enumerate((data['diag_age'] == 0, data['diag_age'] > 0)):
                    valid = mask_action & age_mask.unsqueeze(-1)
                    self._diag_actor_age[group].add_(torch.stack((valid.sum().to(ratio.dtype),
                        deviation.masked_select(valid).sum(),
                        ((deviation > self.clip_ratio) & valid).sum().to(ratio.dtype))))
        if self.grad_multi=='sum':
            ratio_max = torch.max(torch.abs(ratio-1)[mask_action]).item()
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
            if self.clip:
                clip_adv = torch.clamp(ratio, 1-self.clip_ratio, 1+self.clip_ratio) * advantage
                loss_pi= -(torch.min(ratio * advantage, clip_adv))
                loss_pi[~mask_action]=0
                loss_pi = (torch.sum(loss_pi,dim=-1)/torch.sum(mask_action,dim=-1).clamp_min(1))[mask_agent].mean()
                ratio=torch.sum(ratio,dim=-1,keepdim=True)/torch.sum(mask_action,dim=-1,keepdim=True).clamp_min(1)
            else:
                ratio=torch.sum(ratio,dim=1,keepdim=True)/torch.sum(mask_action,dim=1,keepdim=True)
                loss_pi = -(ratio * advantage)[mask_agent].mean()
        ent= -torch.sum((probs[mask_entropy]+1e-12)*torch.log(probs[mask_entropy]+1e-12),dim=-1)
        ent= ent.mean()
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
              
        approx_kl = torch.log(ratio[mask_agent]).mean().item()
        entropy=  ent.item()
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
        return fake_loss.mean()
        
    
    def compute_loss_critic(self,data, critic_fun,value_normalizer):
        state, next_state, ret, old_value, hidden_rnn_critic = data['state'], data['next_state'] ,data['ret'], data['value'], data['state_rnn']
        critic_info = dict(ret=ret.mean().item())
        new_value,_ =critic_fun(state, self.adj ,hidden_rnn_critic.unsqueeze(0))
        if self.use_valuenorm:
            value_normalizer.update(ret)
            ret = value_normalizer.normalize(ret)
            if getattr(self.args, 'coopride_diagnostics', False):
                with torch.no_grad():
                    shift = (value_normalizer.normalize(data['diag_raw_value']) - old_value.detach()).abs()
                    key = 'local' if value_normalizer is self.value_local_normalizer else 'global'
                    self._diag_value_scale[key].add_(torch.stack((shift.new_tensor(shift.numel()),
                        shift.sum(), (shift > self.clip_ratio).sum().to(shift.dtype))))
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


class Replay_buffer():
    def __init__(self, capacity,state_dim, order_dim,action_dim, hidden_dim,max_order_num,agent_num , gamma=0.99, lam=0.95 , adv_normal=True, parallel_queue=False, value_local_normalizer=None, value_global_normalizer=None ,use_GAEreturn=False ,actor_decen=True, critic_decen=True, local_value_dim=1, adj=None, args=None ):
        self.capacity = capacity
        self.agent_num=agent_num
        self.order_dim=order_dim
        self.max_order_num=max_order_num
        self.state_dim=state_dim
        self.action_dim=action_dim
        self.hidden_dim=hidden_dim
        self.local_value_dim = local_value_dim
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
        self.value_global_pool = torch.zeros((self.capacity, 1)).float()
        self.oldp_pool =  torch.zeros((self.agent_num,self.capacity, max_order_num)).float()
        self.mask_order_pool =  torch.zeros((self.agent_num,self.capacity, max_order_num,max_order_num),dtype=torch.bool)
        self.mask_action_pool =  torch.zeros((self.agent_num,self.capacity, max_order_num),dtype=torch.bool)
        self.mask_agent_pool =  torch.zeros((self.agent_num,self.capacity),dtype=torch.bool)
        self.mask_entropy_pool = torch.zeros((self.agent_num,self.capacity, max_order_num),dtype=torch.bool)
        self.gamma=gamma
        self.lam=lam
        self.ptr=0
        self.path_start_idx=0
        self.record_start_idx = 0
        self.adv_normal = adv_normal
        self.parallel_queue=parallel_queue
        self.value_local_normalizer=value_local_normalizer
        self.value_global_normalizer=value_global_normalizer
        self.use_GAEreturn=use_GAEreturn
        self.fix_terminal_bootstrap = bool(getattr(args, 'fix_terminal_bootstrap', False))
        self.diagnostics = bool(getattr(args, 'coopride_diagnostics', False))
        if self.diagnostics:
            self.terminal_diagnostics = {}
            self._diag_episode = 0
            self._diag_episode_pool = torch.full((capacity,), -1, dtype=torch.long)
            self._diag_raw_value_local = torch.zeros_like(self.value_local_pool)
            self._diag_raw_value_global = torch.zeros_like(self.value_global_pool)
        self.actor_decen = actor_decen
        self.critic_decen = critic_decen
        if adj is not None:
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

    def push(self, state, next_state ,order ,action, reward, value_local, value_global, p , mask_order , mask_action, mask_agent, mask_entropy , state_rnn_actor, state_rnn_critic):
        assert self.ptr < self.capacity
        self.state_pool[:,self.ptr]=state
        self.next_state_pool[:, self.ptr] = next_state
        self.order_pool[:,self.ptr]=order
        self.action_pool[:,self.ptr]=action
        self.reward_pool[:,self.ptr]=reward
        self.value_local_pool[:,self.ptr]=value_local   # (grid num, value dim)
        self.value_global_pool[self.ptr]=value_global # (1,1)
        self.oldp_pool[:,self.ptr]=p
        self.mask_order_pool[:,self.ptr]=mask_order
        self.mask_agent_pool[:,self.ptr]=mask_agent
        self.mask_action_pool[:,self.ptr]=mask_action
        self.mask_entropy_pool[:,self.ptr]=mask_entropy
        self.state_rnn_actor_pool[:, self.ptr]=state_rnn_actor
        self.state_rnn_critic_pool[:,self.ptr]=state_rnn_critic
        if self.diagnostics:
            self._diag_episode_pool[self.ptr] = self._diag_episode
        self.ptr+=1

    def finish_path_local(self, last_local_val=0, terminal=False):
        value_local = torch.cat([self.value_local_pool[:,self.path_start_idx:self.ptr], last_local_val[:,None,:]],dim=1)
        if self.value_local_normalizer is not None:
            value_local= self.value_local_normalizer.denormalize(value_local)   # shape(grid num, 144+1, value dim)
        if terminal and self.diagnostics:
            self.terminal_diagnostics['diag_terminal_local_before'] = value_local[:, -1].detach().abs().max().item()
        if terminal and self.fix_terminal_bootstrap:
            value_local[:, -1] = 0  # A true terminal has zero value in the original scale.
        if terminal and self.diagnostics:
            self.terminal_diagnostics['diag_terminal_local_after'] = value_local[:, -1].detach().abs().max().item()
        if self.diagnostics:
            self._diag_raw_value_local[:, self.path_start_idx:self.ptr] = value_local[:, :-1].detach()
        reward_self = self.reward_pool[:,self.path_start_idx:self.ptr]  # shape(grid num, 144, 1)
        reward_local = (reward_self.permute(2,1,0)[...,None,:]*self.neighbor.permute(1,0,2)[:,None,...]).sum(-1)
        reward_local = torch.cat([reward_local,last_local_val[:,None,:]],dim=1)
        deltas_local = reward_local[:,:-1] + self.gamma * value_local[:,1:] - value_local[:,:-1]
        advantage_local= torch.zeros(deltas_local.shape,dtype=torch.float32)
        advantage_local[:, -1]=deltas_local[:,-1]
        ret_local = torch.zeros(deltas_local.shape,dtype=torch.float32)
        ret_local[:,-1] = reward_local[:,-2]
        for i in range(deltas_local.shape[1]-2, -1,-1):
            advantage_local[:,i] = deltas_local[:,i]+ advantage_local[:,i+1]*(self.gamma*self.lam)
            ret_local[:,i] = self.gamma*ret_local[:,i+1] + reward_local[:,i]
        self.advantage_local_pool[:,self.path_start_idx:self.ptr] = advantage_local
        if self.use_GAEreturn:
            self.return_local_pool[:,self.path_start_idx:self.ptr] = advantage_local+value_local[:,:-1]
        else:
            self.return_local_pool[:,self.path_start_idx:self.ptr] = ret_local
        self.record_start_idx = self.path_start_idx
        self.path_start_idx=self.ptr

    def finish_path_global(self, last_global_val=0, terminal=False):
        reward_global = torch.cat([self.reward_pool[:,self.path_start_idx:self.ptr].mean(0), last_global_val],dim=0)    # shape(144+1,1)
        value_global = torch.cat([self.value_global_pool[self.path_start_idx:self.ptr], last_global_val],dim=0) # shape(144+1,1)
        if self.value_global_normalizer is not None:
            value_global= self.value_global_normalizer.denormalize(value_global)
        if terminal and self.diagnostics:
            self.terminal_diagnostics['diag_terminal_global_before'] = value_global[-1].detach().abs().max().item()
        if terminal and self.fix_terminal_bootstrap:
            value_global[-1] = 0
        if terminal and self.diagnostics:
            self.terminal_diagnostics['diag_terminal_global_after'] = value_global[-1].detach().abs().max().item()
        if self.diagnostics:
            self._diag_raw_value_global[self.path_start_idx:self.ptr] = value_global[:-1].detach()
            if terminal:
                self._diag_episode += 1
        deltas_global = reward_global[:-1] + self.gamma * value_global[1:] - value_global[:-1]  # shape(144,1)
        advantage_global= torch.zeros(deltas_global.shape,dtype=torch.float32)
        advantage_global[-1]=deltas_global[-1]          # [seq num, 1]
        ret_global = torch.zeros(deltas_global.shape,dtype=torch.float32)   # [seq num, 1]
        ret_global[-1] = reward_global[-2]
        for i in range(deltas_global.shape[0]-2, -1,-1):
            advantage_global[i] = deltas_global[i]+ advantage_global[i+1]*(self.gamma*self.lam)
            ret_global[i] = self.gamma*ret_global[i+1] + reward_global[i]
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

        data = dict(
            state_actor= self.condition_reshape(self.state_pool[:,:self.ptr],(-1,self.state_dim), self.actor_decen).to(device), 
            next_state_actor= self.condition_reshape(self.next_state_pool[:,:self.ptr],(-1,self.state_dim), self.actor_decen).to(device), 
            state_critic = self.condition_reshape(self.state_pool[:,:self.ptr],(-1,self.state_dim), self.critic_decen).to(device), 
            next_state_critic = self.condition_reshape(self.next_state_pool[:,:self.ptr],(-1,self.state_dim), self.critic_decen).to(device), 
            order= self.condition_reshape(self.order_pool[:,:self.ptr],(-1,self.max_order_num,self.order_dim), self.actor_decen).to(device),
            action= self.condition_reshape(self.action_pool[:,:self.ptr],(-1,self.max_order_num), self.actor_decen).to(device),
            ret_local= self.condition_reshape(self.return_local_pool[:,:self.ptr],(-1,self.local_value_dim), self.critic_decen).to(device),
            value_local= self.condition_reshape(self.value_local_pool[:,:self.ptr],(-1,self.local_value_dim), self.critic_decen).to(device),
            adv_local = self.condition_reshape(self.advantage_local_pool[:,:self.ptr],(-1,self.local_value_dim), self.actor_decen).to(device),
            ret_global = self.return_global_pool[:self.ptr].to(device),
            value_global = self.value_global_pool[:self.ptr].to(device),
            adv_global = self.advantage_global_pool[:self.ptr].to(device),
            oldp= self.condition_reshape(self.oldp_pool[:,:self.ptr],(-1,self.max_order_num), self.actor_decen).to(device),
            mask_order= self.condition_reshape(self.mask_order_pool[:,:self.ptr],(-1,self.max_order_num, self.max_order_num), self.actor_decen).to(device),
            mask_agent= self.condition_reshape(self.mask_agent_pool[:,:self.ptr],(-1,), self.actor_decen).to(device),
            mask_action= self.condition_reshape(self.mask_action_pool[:,:self.ptr],(-1,self.max_order_num), self.actor_decen).to(device),
            mask_entropy= self.condition_reshape(self.mask_entropy_pool[:,:self.ptr],(-1,self.max_order_num), self.actor_decen).to(device),
            state_rnn_actor = self.condition_reshape(self.state_rnn_actor_pool[:,:self.ptr],(-1,self.hidden_dim), self.actor_decen).to(device),
            state_rnn_critic = self.condition_reshape(self.state_rnn_critic_pool[:,:self.ptr],(-1,self.hidden_dim), self.critic_decen).to(device)
            )
        if self.diagnostics:
            age = self._diag_episode - 1 - self._diag_episode_pool[:self.ptr]
            age = age[None, :, None].expand(self.agent_num, -1, -1)
            data['diag_age'] = self.condition_reshape(age, (-1, 1), self.actor_decen).squeeze(-1).to(device)
            data['diag_raw_value_local'] = self.condition_reshape(
                self._diag_raw_value_local[:, :self.ptr], (-1, self.local_value_dim), self.critic_decen).to(device)
            data['diag_raw_value_global'] = self._diag_raw_value_global[:self.ptr].to(device)
        if self.parallel_queue:
            self.ptr=record_ptr
            if self.ptr==self.capacity:
                self.ptr=0
                self.path_start_idx=0
        else:
            self.ptr=0
            self.path_start_idx=0
        return data
    ''''''



