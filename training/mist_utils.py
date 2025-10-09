import torch

import numpy as np

from torch.utils.data import DataLoader
       

def mist_epoch(model, inputs, criterion, 
               n_outputs, classification, dtype, 
               device, with_covariates):
    
    if len(with_covariates)!=0:
        x, y, lengths, aux = inputs
        aux = aux.to(device)
    else:
        x, y, lengths = inputs
        aux =  None
    
    x, y, lengths = x.type(dtype).to(device), y.type(dtype).to(device), lengths.to(device)
    preds = model(x, lengths, aux)

    preds = preds.reshape(x.shape[0], n_outputs)

    if classification:
        y = y.type(torch.cuda.LongTensor).squeeze() if torch.cuda.is_available() else y.type(torch.LongTensor).squeeze()
        num_correct = (torch.sum(preds.argmax(axis=1) == y).detach().cpu().numpy())/x.shape[0]
    else:
        num_correct = 0
        assert preds.shape == y.shape, "{} {}".format(preds.shape, y.shape)
    
    loss_elements = criterion(preds, y)
    alternative_loss_elements = loss_elements
    return preds, y, num_correct,  loss_elements, alternative_loss_elements     
   
