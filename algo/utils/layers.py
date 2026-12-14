import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import scipy.sparse as sp


def _to_numpy(adj_mx):
    if torch.is_tensor(adj_mx):
        return adj_mx.detach().cpu().numpy()
    return np.asarray(adj_mx)


def calculate_scaled_laplacian(adj_mx, lambda_max=None, undirected=True):
    """Return the scaled normalized graph Laplacian used by DCRNN."""
    adj_mx = _to_numpy(adj_mx)
    if undirected:
        adj_mx = np.maximum(adj_mx, adj_mx.T)
    adj_mx = sp.coo_matrix(adj_mx)
    degree = np.asarray(adj_mx.sum(axis=1)).reshape(-1)
    with np.errstate(divide='ignore'):
        degree_inv_sqrt = np.power(degree, -0.5)
    degree_inv_sqrt[~np.isfinite(degree_inv_sqrt)] = 0.0
    laplacian = sp.eye(adj_mx.shape[0]) - sp.diags(degree_inv_sqrt).dot(adj_mx).dot(sp.diags(degree_inv_sqrt))
    if lambda_max is None:
        if adj_mx.shape[0] <= 1:
            lambda_max = 2.0
        else:
            eigenvalues = sp.linalg.eigsh(laplacian, 1, which='LM', return_eigenvectors=False)
            lambda_max = 2.0 if eigenvalues is None else float(np.asarray(eigenvalues)[0])
    if abs(lambda_max) < np.finfo(float).eps:
        lambda_max = 2.0
    scaled_laplacian = (2.0 / lambda_max) * laplacian - sp.eye(adj_mx.shape[0])
    return scaled_laplacian.astype(np.float32).tocoo()

def calculate_random_walk_matrix(adj_mx):
    adj_mx = sp.coo_matrix(_to_numpy(adj_mx))
    d = np.array(adj_mx.sum(1))
    d_inv = np.power(d, -1).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    d_mat_inv = sp.diags(d_inv)
    random_walk_mx = d_mat_inv.dot(adj_mx).tocoo()
    d = adj_mx
    return random_walk_mx

device=torch.device('cuda')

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
        # support other nonlinearities up here?
        self._num_nodes = num_nodes
        self._max_diffusion_step = max_diffusion_step
        self._supports = []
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
            self._supports.append(self._build_sparse_matrix(support))
        num_matrices = len(self._supports) * self._max_diffusion_step + 1
        self.gconv = nn.Linear(self.input_dim*num_matrices, output_dim)
        torch.nn.init.xavier_normal_(self.gconv.weight)
        if 'bias' in dir(self.gconv):
            torch.nn.init.constant_(self.gconv.bias, 0.0)

    @staticmethod
    def _build_sparse_matrix(L):
        L = L.tocoo()
        indices = np.column_stack((L.row, L.col))
        # this is to ensure row-major ordering to equal torch.sparse.sparse_reorder(L)
        indices = indices[np.lexsort((indices[:, 0], indices[:, 1]))]
        indices_tensor = torch.as_tensor(indices.T, dtype=torch.long, device=device)
        values_tensor = torch.as_tensor(L.data, device=device)
        L = torch.sparse_coo_tensor(indices_tensor, values_tensor, L.shape, device=device)
        return L

    @staticmethod
    def _concat(x, x_):
        x_ = x_.unsqueeze(0)
        return torch.cat([x, x_], dim=0)

    def forward(self, inputs ):
        # Reshape input and state to (batch_size, num_nodes, input_dim)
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
            for support in self._supports:
                x1 = torch.sparse.mm(support, x0)
                x = self._concat(x, x1)

                for k in range(2, self._max_diffusion_step + 1):
                    x2 = 2 * torch.sparse.mm(support, x1) - x0
                    x = self._concat(x, x2)
                    x1, x0 = x2, x1

        num_matrices = len(self._supports) * self._max_diffusion_step + 1  # Adds for x itself.
        x = torch.reshape(x, shape=[num_matrices, self._num_nodes, input_size, batch_size])
        x = x.permute(3, 1, 2, 0)  # (batch_size, num_nodes, input_size, num_matrices)
        x = torch.reshape(x, shape=[batch_size * self._num_nodes, input_size * num_matrices])

        x = self._activation(self.gconv(x))  # (batch_size * self._num_nodes, output_size)
        # Reshape res back to 2D: (batch_size, num_node, state_dim) -> (batch_size, num_node * state_dim)
        return torch.reshape(x, [batch_size, self._num_nodes , self.output_dim])



class GraphConvolutionLayer(nn.Module):


    def __init__(self, input_dim, output_dim,
                 dropout=0.,
                 use_dropout=False,
                 bias=False,
                 activation = F.relu,
                 featureless=False):
        super(GraphConvolutionLayer, self).__init__()

        self.dropout = dropout
        self.bias = bias
        self.activation = activation
        self.featureless = featureless
        self.use_dropout = use_dropout

        '''
        self.weight = nn.Parameter(torch.randn(input_dim, output_dim))
        self.bias = None
        if bias:
            self.bias = nn.Parameter(torch.zeros(output_dim))
        '''
        self.weight = nn.Parameter(torch.empty(size=(input_dim, output_dim)))
        nn.init.xavier_uniform_(self.weight.data, gain=1.414)


    def forward(self, x, support):
        # print('inputs:', inputs)
        if self.training and self.use_dropout:
            x = F.dropout(x, self.dropout)

        # convolve
        if not self.featureless: # if it has features x
            xw = torch.matmul(x, self.weight)
        else:
            xw = self.weight

        out = torch.matmul(support, xw)

        '''
        if self.bias is not None:
            out += self.bias
        '''
            
        return self.activation(out)


class GraphAttentionLayer(nn.Module):
    """
    Simple GAT layer, similar to https://arxiv.org/abs/1710.10903
    """
    def __init__(self, in_features, out_features, dropout, alpha, concat=True, use_dropout=False):
        super(GraphAttentionLayer, self).__init__()
        self.dropout = dropout
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat
        self.use_dropout= use_dropout

        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        Wh = torch.matmul(h, self.W) # h.shape: (N, in_features), Wh.shape: (N, out_features)
        e = self._prepare_attentional_mechanism_input(Wh)

        zero_vec = -9e15*torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        if self.use_dropout:
            attention = F.dropout(attention, self.dropout, training=self.training)
        h_prime = torch.matmul(attention, Wh)

        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime

    def _prepare_attentional_mechanism_input(self, Wh):
        # Wh.shape (N, out_feature)
        # self.a.shape (2 * out_feature, 1)
        # Wh1&2.shape (N, 1)
        # e.shape (N, N)
        Wh1 = torch.matmul(Wh, self.a[:self.out_features, :])
        Wh2 = torch.matmul(Wh, self.a[self.out_features:, :])
        # broadcast add
        e = Wh1 + Wh2.transpose(-1,-2)
        return self.leakyrelu(e)

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'


class SpecialSpmmFunction(torch.autograd.Function):
    """Special function for only sparse region backpropataion layer."""
    @staticmethod
    def forward(ctx, indices, values, shape, b):
        assert indices.requires_grad == False
        a = torch.sparse_coo_tensor(indices, values, shape)
        ctx.save_for_backward(a, b)
        ctx.N = shape[0]
        return torch.matmul(a, b)

    @staticmethod
    def backward(ctx, grad_output):
        a, b = ctx.saved_tensors
        grad_values = grad_b = None
        if ctx.needs_input_grad[1]:
            grad_a_dense = grad_output.matmul(b.t())
            edge_idx = a._indices()[0, :] * ctx.N + a._indices()[1, :]
            grad_values = grad_a_dense.view(-1)[edge_idx]
        if ctx.needs_input_grad[3]:
            grad_b = a.t().matmul(grad_output)
        return None, grad_values, None, grad_b


class SpecialSpmm(nn.Module):
    def forward(self, indices, values, shape, b):
        return SpecialSpmmFunction.apply(indices, values, shape, b)

    
class SpGraphAttentionLayer(nn.Module):
    """
    Sparse version GAT layer, similar to https://arxiv.org/abs/1710.10903
    """

    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super(SpGraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat

        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        nn.init.xavier_normal_(self.W.data, gain=1.414)
                
        self.a = nn.Parameter(torch.zeros(size=(1, 2*out_features)))
        nn.init.xavier_normal_(self.a.data, gain=1.414)

        self.dropout = nn.Dropout(dropout)
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        self.special_spmm = SpecialSpmm()

    def forward(self, input, adj):
        dv = 'cuda' if input.is_cuda else 'cpu'

        N = input.size()[0]
        edge = adj.nonzero().t()

        h = torch.mm(input, self.W)
        # h: N x out
        assert not torch.isnan(h).any()

        # Self-attention on the nodes - Shared attention mechanism
        edge_h = torch.cat((h[edge[0, :], :], h[edge[1, :], :]), dim=1).t()
        # edge: 2*D x E

        edge_e = torch.exp(-self.leakyrelu(self.a.mm(edge_h).squeeze()))
        assert not torch.isnan(edge_e).any()
        # edge_e: E

        e_rowsum = self.special_spmm(edge, edge_e, torch.Size([N, N]), torch.ones(size=(N,1), device=dv))
        # e_rowsum: N x 1

        edge_e = self.dropout(edge_e)
        # edge_e: E

        h_prime = self.special_spmm(edge, edge_e, torch.Size([N, N]), h)
        assert not torch.isnan(h_prime).any()
        # h_prime: N x out
        
        h_prime = h_prime.div(e_rowsum)
        # h_prime: N x out
        assert not torch.isnan(h_prime).any()

        if self.concat:
            # if this layer is not last layer,
            return F.elu(h_prime)
        else:
            # if this layer is last layer,
            return h_prime

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'
