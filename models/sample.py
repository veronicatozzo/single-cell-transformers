import torch
import torch.nn as nn
import numpy as np
from torch.distributions.categorical import Categorical

    
""" Helper Functions from RELAX https://github.com/duvenaud/relax """
def safe_log_prob(x, eps=1e-8):
    return torch.log(torch.clip(x, eps, 1.0))
  

def safe_clip(x, eps=1e-8):
    return torch.clip(x, eps, 1.0)


def gs(x):
    return x.get_shape().as_list()


def softplus(x):
    '''
    Let m = max(0, x), then,
    sofplus(x) = log(1 + e(x)) = log(e(0) + e(x)) = log(e(m)(e(-m) + e(x-m)))
                         = m + log(e(-m) + e(x - m))
    The term inside of the log is guaranteed to be between 1 and 2.
    '''
    m = torch.maximum(torch.zeros_like(x), x)
    return m + torch.log(torch.exp(-m) + torch.exp(x - m))


def logistic_loglikelihood(z, loc, scale=1):
    return torch.log(torch.exp(-(z-loc)/scale)/scale*torch.square((1+torch.exp(-(z-loc)/scale))))


def bernoulli_loglikelihood(b, log_alpha):
    return b * (-softplus(-log_alpha)) + (1 - b) * (-log_alpha - softplus(-log_alpha))


def bernoulli_loglikelihood_derivitive(b, log_alpha):
    assert gs(b) == gs(log_alpha)
    sna = torch.sigmoid(-log_alpha)
    return b * sna - (1-b) * (1 - sna)


def v_from_u(u, log_alpha, force_same=True, b=None, v_prime=None):
    u_prime = torch.sigmoid(-log_alpha)
    if not force_same:
        v = b*(u_prime+v_prime*(1-u_prime)) + (1-b)*v_prime*u_prime
    else:
        v_1 = (u - u_prime) / safe_clip(1 - u_prime)
        v_1 = torch.clip(v_1, 0, 1)
        v_1 = (v_1).detach()
        v_1 = v_1 * (1 - u_prime) + u_prime
        v_0 = u / safe_clip(u_prime)
        v_0 = torch.clip(v_0, 0, 1)
        v_0 = (v_0).detach()
        v_0 = v_0 * u_prime
    
        v = torch.where(u > u_prime, v_1, v_0)
        assert not torch.isnan(v).any(), "v is not numerically stable"
        if force_same:
            v = v + (-v + u).detach()  # v and u are the same up to numerical errors
    return v


def reparameterize(log_alpha, noise):
    return log_alpha + safe_log_prob(noise) - safe_log_prob(1 - noise)


def concrete_relaxation(z, temp):
    return torch.sigmoid(z / temp)



""" Sampler Classes """
class REBAR_Bernoulli_Sampler(nn.Module):
    '''
    nn.Module to Sample z, s, z~
    '''
    def __init__(self, tau0=.1, **kwargs):
        super(REBAR_Bernoulli_Sampler, self).__init__(**kwargs)
        
        self.tau0 = tau0

        
    def forward(self, logits):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        batch_size = logits.shape[0]
        d = logits.shape[1]
        
        u = torch.rand(batch_size, d).to(device)
        v_p = torch.rand(batch_size, d).to(device)
        
        z = reparameterize(logits, u)
        s = (z > 0).to(float).detach()
        v = v_from_u(u, logits, False, s, v_p)
        z_tilde = reparameterize(logits, v)
        
        sig_z = concrete_relaxation(z, self.tau0)
        sig_z_tilde = concrete_relaxation(z_tilde, self.tau0)
        
        return [sig_z, s, sig_z_tilde]


class Random_Bernoulli_Sampler(nn.Module):
    '''
    nn.Module to Sample r
    '''
    def __init__(self, **kwargs):
        super(Random_Bernoulli_Sampler, self).__init__(**kwargs)
        
    def forward(self,  logits):
        batch_size = logits.shape[0]
        d = logits.shape[1]
        
        u = torch.rand(batch_size, d)

        r = (u > 0.5).to(float).detach()
        
        return r


class ShapleySampler(nn.Module):
    '''
    For sampling player subsets from the Shapley distribution.
    
    From https://github.com/iancovert/fastshap/blob/main/fastshap/utils.py.
    Added additional comments, removed paired sampling, and converted to nn.Module for consistency
    with above REBAR sampler.

    Args:
      num_players: number of players.
    '''

    def __init__(self, num_players):
        super(ShapleySampler, self).__init__()
        arange = torch.arange(1, num_players)
        w = 1 / (arange * (num_players - arange))
        w = w / torch.sum(w)
        self.categorical = Categorical(probs=w)
        self.num_players = num_players
        self.tril = torch.tril(
            torch.ones(num_players - 1, num_players, dtype=torch.float32),
            diagonal=0)

    def forward(self, batch_size):
        '''
        Generate sample.s
        Returns a subset mask, a binary tensor of shape [batch_size, num_players].

        Args:
          batch_size: number of samples.
          paired_sampling: whether to use paired sampling.
        '''
        # sample number of included players k proportional to 1 / (k (d - k))
        num_included = 1 + self.categorical.sample([batch_size])
        # create a binary mask of shape [batch_size, num_players]
        # each row has num_included - 1 ones at the front
        S = self.tril[num_included - 1]
        # TODO ideally avoid for loops
        for i in range(batch_size):
            S[i] = S[i, torch.randperm(self.num_players)]
        return S