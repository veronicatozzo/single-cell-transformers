import torch 
import torch.nn as nn

import torch.nn.functional as F

def mask_matrix(matrix, lengths):
    """
    lengths is [batch, 1]

    """
    if lengths is None:
        return matrix
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    assert lengths.shape == (matrix.shape[0], 1), f"{lengths.shape} vs. {(matrix.shape[0], 1)}"
    batch, n_samples, n_feats = matrix.shape
    length_mask = torch.arange(n_samples).expand(batch, n_samples).to(device) < lengths
    return matrix * length_mask.unsqueeze(-1)


def reshape_x_and_lengths(x, lengths, device):
    x = x.to(device)
    if len(x.shape) == 3:
        x = x.unsqueeze(1)
    if type(lengths) == type(None):
        lengths = x.shape[2] * torch.ones((x.shape[0], x.shape[1])).to(device)
    assert lengths.shape == x.shape[:2], f"lengths should be shaped [batch, n_dist]: {lengths.shape} vs. {x.shape[:2]}"
    return x, lengths

def aggregation(x, lengths, input_shape, device, type='mean'):
    """
    x: [batch, sample_size, hidden_units]
    (due to the concatenation of the individual encoder outputs)
    lengths: [batch, 1]

    """
    batch, n_samples, _ = input_shape
    x = x.reshape(batch, n_samples, -1)
    # [batch, n_samples]    
    length_mask = torch.arange(n_samples).expand(lengths.shape[0],n_samples).to(device) < lengths.unsqueeze(-1)
    length_mask = length_mask.squeeze()
    if type == 'sum':
        out = (x * length_mask.unsqueeze(-1)).sum(dim=-2)
    elif type == 'mean':
        # numerator is [batch, n_dists, hidden_units]
        # denominator is [batch, n_dists, 1]
        out = (x * length_mask.unsqueeze(-1)).sum(dim=-2) / length_mask.sum(dim=-1).unsqueeze(-1)
    elif type == 'max':
        length_mask = (1-length_mask.type(torch.FloatTensor).to(device))#*
        length_mask[length_mask!=0] = -float("Inf")
        out = (x+length_mask.unsqueeze(-1)).max(dim=-2)[0]
    else:
        raise ValueError(f"Unsupported type aggregation: {type}")
    
    out = out.reshape(batch, -1)
    assert len(out.shape) == 2

    if torch.all(torch.eq(lengths, n_samples)):
        if type == 'mean':
            assert torch.allclose(out, x.mean(dim=1).reshape(batch, -1), rtol=1e-05, atol=1e-05), f"aggregation is off: {out} vs. {x.mean(dim=2).reshape(batch, -1)}"
        elif type == 'sum':
            assert torch.allclose(out, x.sum(dim=1).reshape(batch, -1), rtol=1e-05, atol=1e-05), f"aggregation is off: {out} vs. {x.sum(dim=-2).reshape(batch, -1)}"
        elif type == 'max':
            assert torch.allclose(out, x.max(dim=1)[0].reshape(batch, -1), rtol=1e-05, atol=1e-05), f"aggregation is off: {out} vs. {x.max(dim=1).reshape(batch, -1)}"
    return out


class MySequential(nn.Sequential):
    def forward(self, *inputs):
        print(inputs)
        print(inputs[0].shape)
        print(inputs[1].shape)
        print(type(inputs))
        for module in self._modules.values():
            if type(inputs) == tuple:
                print('sono qui')
                inputs = module(*inputs)
            else:
                inputs = module(inputs)
        return inputs
    
class MyLinear(nn.Linear):
    def forward(self, x, lengths):
        return super().forward(x), lengths


class MySigmoid(nn.Sigmoid):
    def forward(self, x, lengths):
        return super().forward(x), lengths


def get_mlp_decoder(decoder_size, dec_input_size, dim_hidden, n_outputs):
    decoder = []
    for i in range(decoder_size):
        if i == 0:
            decoder.append(nn.Linear(dec_input_size, dim_hidden))
        else:
            decoder.append(nn.Linear(dim_hidden, dim_hidden))
        decoder.append(nn.ReLU())
    decoder.append(nn.Linear(dim_hidden, n_outputs))
    return nn.Sequential(*decoder)


def random_selector(x, parameters_tensor):
    """size(x) = (batch_size, n_dist, n_samples, 2),
     size(parameters_tensor)=(batch_size, max_ellispoids, 6)"""
    for i in range(x.shape[0]):
        x_ = x[i]
    
        params = parameters_tensor[i]
        params = params[np.where(params[:, -1]!=0)[0], :]
        for j in range(x.shape[1]):
            x_t = x_[j]
            params_t = params[np.where(params[:, -1]==j+1)[0],:]
            original_sample_size = x_t.shape[0]
            
            ixs = np.zeros(x_t.shape[0]).astype(bool)
            for k in range(params_t.shape[0]):
                means = params_t[k, 0:2]
                std1 = params_t[k, 2]
                std2 = params_t[k, 3]
                c = params[k, 4]
                cov = np.array([[std1, c], [c, std2]])
                dist = mahalanobis(x_t, means, cov)
            
                dist = (dist<1).astype(int)
                ixs = ixs.astype(bool) | dist.astype(bool) 
            x_t = x_t[ixs, :]
            x_t = F.pad(x_t, (0,0,0, original_sample_size - x_t.shape[0]))
            x_[j] = x_t
        x[i]= x_
    return x


def subset_inputs(x, ixs):
    """ Given a batch of inputs x and a batch of indices ixs, subset x by ixs.

    Return subsetted x, where all non-masked inputs are at the front,
    as well as lengths of the nonpadded subsetted x.

    x: [batch, n_dist, n_samples, n_feats]
    ixs: [batch, n_dist, n_samples]

    Returns:
    subsetted_x: [batch, n_dist, n_samples, n_feats]
    subset_lengths: [batch, n_dist]

    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    new_x = torch.zeros_like(x).to(device)  # , requires_grad=True
    subsetted_x = x * ixs.unsqueeze(-1).repeat(1, 1, 1, 2)  # [batch, n_dist, n_samples, n_feats]
    # for each batch and n_dist dim, reorder along n_samples axis so that non-masked inputs are at the front
    for i in range(subsetted_x.shape[0]):
        for j in range(subsetted_x.shape[1]):
            nonzero_idx = torch.nonzero(ixs[i, j]).squeeze(1)  # [nonzero]
            new_x[i, j, :len(nonzero_idx), :] = subsetted_x[i, j, nonzero_idx, :]
    subset_lengths = torch.sum(ixs, dim=-1)  # [batch, n_dist]
    return subsetted_x, subset_lengths

