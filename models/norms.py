import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureNorm(nn.BatchNorm1d):
    def forward(self, x, lengths=None):
        orig_dim = x.dim()
        orig_shape = x.shape
        assert orig_dim == 2 or orig_dim == 3, f"Initial input should be 2D or 3D, got {orig_dim}D"
        if orig_dim == 2:
            x = x.unsqueeze(-1)
        x = torch.transpose(x, 1, 2)  # [batch, features, samples]
        out = super().forward(x)
        if orig_dim == 2:
            out = out.squeeze(1)
        else:
            out = torch.transpose(out, 1, 2)  # [batch, samples, features]
        assert out.shape == orig_shape, f"Input should be {orig_shape}, got {out.shape}"
        return out, lengths

class SetNorm(nn.LayerNorm):
    #TODO implement normalization with lengths

    def __init__(self, *args, feature_dim=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = nn.Parameter(torch.empty(feature_dim))
        self.biases = nn.Parameter(torch.empty(feature_dim))
        torch.nn.init.constant_(self.weights, 1.)
        torch.nn.init.constant_(self.biases, 0.)

    def forward(self, x, lengths=None):
        # standardization
        out = super().forward(x)
        # transform params
        out = F.linear(out, torch.diag_embed(self.weights), self.biases)
        return out, lengths


class LayerNormL(nn.LayerNorm):
    def forward(self, x, lengths=None):
        return super().forward(x), lengths


class InstanceNormL(nn.LayerNorm):
    def forward(self, x, lengths=None):
        return super().forward(x), lengths

def get_norm(block_norm, sample_size, dim_V):
    if block_norm == "layer_norm":
        return LayerNormL(dim_V, elementwise_affine=False)
    elif block_norm == "feature_norm":
        return FeatureNorm(dim_V)
    elif block_norm == "instance_norm":
        return InstanceNormL([sample_size, dim_V])
    elif block_norm == "set_norm":
        return SetNorm([sample_size, dim_V], elementwise_affine=False, feature_dim=dim_V)
    return None
