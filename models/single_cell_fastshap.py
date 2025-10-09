import torch
import torch.nn as nn
from models.set_transformer2 import ISAB, PMA, SAB
from models.norms import get_norm
from models.utils import reshape_x_and_lengths, MySequential, MyLinear, MySigmoid
from models.sample import ShapleySampler
from models.utils import subset_inputs


def fastshap_predict(x, lengths, encoders):
    encoded = []
    for j in range(x.shape[1]):
        out = x[:, j, :, :].squeeze(1)
        input_shape = out.shape
        out,_ = encoders[j](out, lengths[:,j].reshape(input_shape[0], 1))  # [batch, n_samples, 1]
        out = out.squeeze(-1)  # [batch, n_samples]
        encoded.append(out)
    out = torch.cat(encoded, -1)
    return out
    

class SingleCellFastSHAP(nn.Module):
    def __init__(self,  n_inputs=2, n_outputs=1, n_dist=4, n_enc_layers=2,
                 dim_hidden=128, norm="none", sample_size=1000, explainer=None,
                 threshold=0.5, **kwargs):
        super(SingleCellFastSHAP, self).__init__()
        num_heads = 4 
        num_inds = 32
        self.threshold = threshold
        self.encoders = []
        for d in range(n_dist):
            layers = [MyLinear(n_inputs, dim_hidden)]
            for i in range(n_enc_layers):  
                layers.append(ISAB(dim_hidden, dim_hidden, num_heads, num_inds, norm=norm, sample_size=sample_size))
            if norm != "none":
                layers.append(get_norm(norm, sample_size=sample_size, dim_V=dim_hidden))
            layers.append(MyLinear(dim_hidden, 1))
            self.encoders.append(MySequential(*layers))
        self.encoders = nn.ModuleList(self.encoders)
        self.explainer = explainer
        for child in self.explainer.children():
            for param in child.parameters():
                param.requires_grad = False
        self.sampler = REBAR_Bernoulli_Sampler(tau0=.1)
        self.sigmoid = nn.Sigmoid()
        self.sampler = ShapleySampler(num_players=4000)
        self.confidence_penalty = kwargs["confidence_penalty"]
        self.baseline_prediction = kwargs["baseline_prediction"]

    def forward(self, x, lengths, aux=None, shap_values_only=False):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        x, lengths = reshape_x_and_lengths(x, lengths, device)
        self.shap_values = fastshap_predict(x, lengths, self.encoders)  # [batch, 4000]
        if not shap_values_only:
            self.explainer_full_preds = self.explainer(x, lengths, aux=aux)
            self.explainer_empty_preds = self.explainer(torch.zeros_like(x).to(device), torch.zeros_like(lengths).to(device), aux=aux)
            self.subset_mask = self.sampler(batch_size=x.shape[0]).to(device)  # [batch, 4000]
            subsetted_x_s, subset_lengths_s = subset_inputs(x, self.subset_mask.reshape((x.shape[0], x.shape[1], x.shape[2])))
            subsetted_x_s = subsetted_x_s.type(torch.FloatTensor)
            self.explainer_subset_preds = self.explainer(subsetted_x_s, subset_lengths_s, aux=aux)
            self.preds = torch.sum(self.subset_mask * self.shap_values, axis=1)
            if self.confidence_penalty in ["fastshap_paired", "fastshap_ce_paired"]:
                self.complement_subset_mask = 1 - self.subset_mask
                subsetted_x_s, subset_lengths_s = subset_inputs(x, self.complement_subset_mask.reshape((x.shape[0], x.shape[1], x.shape[2])))
                subsetted_x_s = subsetted_x_s.type(torch.FloatTensor)
                self.explainer_complement_subset_preds = self.explainer(subsetted_x_s, subset_lengths_s, aux=aux)
                complement_preds = torch.sum(self.complement_subset_mask * self.shap_values, axis=1)
                self.preds = torch.cat([self.preds, complement_preds], 0)
            return self.preds  # [batch] or [batch * 2]