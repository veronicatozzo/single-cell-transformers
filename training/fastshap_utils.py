import torch
import os 

import numpy as np



##*************************LOSSES DEFINITION****************************##

def CE_loss(model, preds, criterion, n_cells, n_dist):
    subset_value = model.explainer_subset_preds
    zero_value = model.explainer_empty_preds
    full_value = model.explainer_full_preds
    efficiency_term = model.subset_mask.sum(axis=1) * (full_value - zero_value - model.shap_values.sum(axis=1)) / (n_cells*n_dist)
    loss_elements = criterion(preds.squeeze(1) + efficiency_term, subset_value - zero_value)
    alternative_loss_elements = (model.subset_mask.sum(axis=1), subset_value - zero_value)
    return loss_elements, alternative_loss_elements

def CE_paired_loss(model, preds, criterion, n_cells, n_dist):
    subset_value = model.explainer_subset_preds
    zero_value = model.explainer_empty_preds
    complement_subset_value = model.explainer_complement_subset_preds
    aux_tensor = torch.cat((subset_value - zero_value, complement_subset_value - zero_value))
    full_value = model.explainer_full_preds
    efficiency_term = (torch.cat([model.subset_mask.sum(axis=1), model.complement_subset_mask.sum(axis=1)]) * 
                       ((full_value - zero_value - model.shap_values.sum(axis=1)) / (n_cells*n_dist)).repeat(2))
    loss_elements = criterion(preds.squeeze(1) + efficiency_term, aux_tensor)
    alternative_loss_elements = (torch.cat((model.subset_mask.sum(axis=1), model.complement_subset_mask.sum(axis=1))), aux_tensor)
    return loss_elements, alternative_loss_elements

def KL_loss(model, preds, criterion, n_cells, n_dist):
    subset_value = - 1/2 * criterion(model.explainer_subset_preds, model.explainer_full_preds)
    zero_value = -1/2 * criterion(model.explainer_empty_preds, model.explainer_full_preds)
    full_value = torch.zeros_like(model.explainer_full_preds)
    efficiency_term = model.subset_mask.sum(axis=1) * (full_value - zero_value - model.shap_values.sum(axis=1)) / (n_cells*n_dist)
    loss_elements = criterion(preds.squeeze(1) + efficiency_term, subset_value - zero_value)
    alternative_loss_elements = (model.subset_mask.sum(axis=1), subset_value - zero_value)
    return loss_elements, alternative_loss_elements

def KL_paired_loss(model, preds, criterion, n_cells, n_dist):
    subset_value = - 1/2 * criterion(model.explainer_subset_preds, model.explainer_full_preds)
    zero_value = -1/2 * criterion(model.explainer_empty_preds, model.explainer_full_preds)
    complement_subset_value = - 1/2 * criterion(model.explainer_complement_subset_preds, model.explainer_full_preds)
    aux_tensor = torch.cat((subset_value - zero_value, complement_subset_value - zero_value))
    full_value = torch.zeros_like(model.explainer_full_preds)
    efficiency_term = (torch.cat((model.subset_mask.sum(axis=1), model.complement_subset_mask.sum(axis=1))) * 
                       ((full_value - zero_value - model.shap_values.sum(axis=1)) / (n_cells*n_dist)).repeat(2))
    loss_elements = criterion(preds.squeeze(1) + efficiency_term, aux_tensor)
    alternative_loss_elements = (torch.cat((model.subset_mask.sum(axis=1), model.complement_subset_mask.sum(axis=1))), aux_tensor)
    return loss_elements, alternative_loss_elements

value_function_loss ={
    'CE': CE_loss, 
    'CE_paired': CE_paired_loss,
    'KL':KL_loss,
    'KL_paired': KL_paired_loss
}

    
    
##*************************EPOCH****************************#
def fastshap_epoch(model, inputs, criterion,
                   n_outputs, classification, 
                   dtype, device, 
                   with_covariates, 
                   **kwargs):
    value_function = kwargs.get('value_function')
    loss = value_function_loss[value_function]
    
    n_cells = kwargs.get('n_cells')
    n_dist = kwargs.get('n_dist')
#     hard_sampling = kwargs.get('hard_sampling')
#     sampling_threshold = kwargs.get('sampling_threshold')
    
    if len(with_covariates)!=0:
        x, y, lengths, aux = inputs
        aux = aux.to(device)
    else:
        x, y, lengths = inputs
        aux =  None
    
    x, y, lengths = x.type(dtype).to(device), y.type(dtype).to(device), lengths.to(device)
    preds = model(x, lengths, aux)
        
        
    if 'paired' in value_function:
        preds = preds.reshape(x.shape[0] * 2, n_outputs)
    else:
        preds = preds.reshape(x.shape[0], n_outputs)
        
    if classification:
        y = y.type(torch.cuda.LongTensor) if torch.cuda.is_available() else y.type(torch.LongTensor)
        y = y.squeeze()
        num_correct = (torch.sum(preds.argmax(axis=1) == y).detach().cpu().numpy())/x.shape[0]
    else:
        num_correct = 0
        if 'paired' in value_function:
            assert preds.shape[0] == y.shape[0] * 2, "{} {}".format(preds.shape, y.shape)
        else:
            assert preds.shape == y.shape, "{} {}".format(preds.shape, y.shape)
            
#     if hard_sampling:
#         return fast_shap_hard_sampling(x, aux, y,  model, inputs, criterion, with_aux, confidence_penalty, 
#                n_outputs, classification, dtype, device, sampling_threshold)
#     else:
    loss_elements, alternative_loss_elements =  loss(model, preds, criterion, n_cells, n_dist)
    return preds, y, num_correct, loss_elements, alternative_loss_elements
    
       

# def fast_shap_hard_sampling(x, aux, y,  model, inputs, criterion, with_aux, confidence_penalty, 
#                n_outputs, classification, dtype, device, threshold):
#     shap_values = model.shap_values 
#     sorted_shap, indices = torch.sort(torch.abs(shap_values), descending=True, dim=-1)
#     num_elements_to_mask = int(shap_values.shape[1]*threshold)
#     subset_mask = torch.zeros_like(shap_values)
#     subset_mask.scatter_(-1, indices[:, :num_elements_to_mask], 1)
#     subsetted_x_s, subset_lengths_s = subset_inputs(x, subset_mask.reshape((x.shape[0], 
#                                                                              x.shape[1], 
#                                                                              x.shape[2])))
#     subsetted_x_s = subsetted_x_s.type(torch.FloatTensor)
#     preds = model.explainer(subsetted_x_s, subset_lengths_s, aux=aux)
#     loss_elements = criterion(preds.reshape(x.shape[0], n_outputs), y)
#     alternative_loss_elements = loss_elements
#     return preds, y, 0, loss_elements, alternative_loss_elements


##*************************Get single cell SHAP values****************************#
def generate_single_cell_SHAP(model, train, val, test,
                              g, data_attributes, seed_worker, output_path):
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    dtype = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor
    
    with_covariates = len(data_attributes['covariates'])
    
    for split, generator in zip(['train', 'val', 'test'], [train, val, test]):
        path_to_save=os.path.join(output_path, split)
        os.makedirs(path_to_save, exist_ok=True)
  
        for i, inputs in enumerate(generator):
            if with_covariates!=0:
                x, y, lengths, aux = inputs
                aux = aux.to(device)
            else:
                x, y, lengths = inputs
                aux =  None
            x, y, lengths = x.type(dtype).to(device), y.type(dtype).to(device), lengths.to(device)
            _ = model(x, lengths, aux, shap_values_only=True)    
            
            np.savez(os.path.join(path_to_save, f"{i}.npz"), 
                    X=x.cpu().numpy(), 
                    y=y.cpu().numpy(),
                    shap_values=model.shap_values.detach().cpu().numpy())
