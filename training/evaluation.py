import torch
import pandas as pd 
import numpy as np

from training.logging import *
from training.mist_utils import mist_epoch
from training.utils import get_data_loader


def evaluate(model, generator, dtype, device, 
             classification, criterion, n_outputs, 
             epoch, with_covariates,**kwargs):
    
    loss_sum, acc, num_correct, total= 0, None, 0, 0
    alternative_loss_sum = 0
    alternative_loss = None
    
    softmax = torch.nn.Softmax(dim=1)
    all_preds = []
    for inputs in generator:
        preds, y, num_c, loss_elements, alternative_loss_elements = epoch(model, inputs, criterion,
                                                                       n_outputs, classification,
                                                                       dtype, device,with_covariates,
                                                                         **kwargs)
        total += len(y)
        num_correct += num_c
        loss = loss_elements.sum()
        loss_sum += loss.detach().cpu().numpy()
        #alternative_loss_sum += alternative_loss_elements.sum().detach().cpu().numpy()
        if classification:
            all_preds.append(softmax(preds).detach().cpu().numpy())
        else:
            all_preds.append(preds.detach().cpu().numpy())
       
    loss = loss_sum/total
    #alternative_loss = alternative_loss_sum/total
    if classification:
        acc = num_correct/len(generator) # does len(generator) return the total number of samples?
    return loss, acc, alternative_loss, all_preds


def evaluate_MIST(model, train, val, test, data_attributes, log, 
                  splits_to_evaluate,
                  save_predictions, 
                  output_file,
                  generator, seed_worker, 
                ):
    
    dtype = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    model = model.to(device)
    
    criterion = torch.nn.CrossEntropyLoss(reduction="none") if data_attributes['classification'] else torch.nn.MSELoss(reduction="none") 

    softmax = torch.nn.Softmax(dim=1)
    
    
    results = {}
    for data, name in zip([train, val, test], ['train', 'val', 'test']):
        if not splits_to_evaluate[name]:
            continue
        loss, acc, alternative_loss, all_preds = evaluate(model, data, dtype, device, 
                                                         data_attributes['classification'],
                                                         criterion, data_attributes['n_outputs'], 
                                                         mist_epoch, 
                                                         with_covariates=data_attributes['covariates'])
                
        results[name] = [loss, acc]
        log_evaluation_results(log, name, loss, acc)
        if name=='test' and save_predictions:
            if data_attributes['classification']:
                proba_preds = np.concatenate([p.detach().cpu().numpy()
                                              for p in all_preds], axis=0)
                preds = np.concatenate([softmax(p).detach().cpu().numpy()
                                              for p in all_preds], axis=0)
                df = pd.DataFrame([proba_preds, preds], columns=['proba_preds', 'preds'])
            else:
                preds = np.concatenate([softmax(p).detach().cpu().numpy()
                                              for p in all_preds], axis=0)
                df = pd.DataFrame([preds], columns=['preds'])
            df.to_csv(f'{output_file}/predictions.csv')
    results = pd.DataFrame(results, index=['loss', 'acc'])
    print(results)
    results.to_csv(f'{output_file}/results.csv')
     


# def evaluate_fastshap():
#           # We calculate the per_cell constant shap value as Nv = P, where N is number of cells and P is the predicted value for the subset
#         # train_losses is a list of tuples, each tuple contains the number of cells and the fastshap value to predict for that patient/subset element
#         numerator = np.sum([num_cells * subset_value for num_cells, subset_value in train_losses])
#         denominator = np.sum([num_cells ** 2 for num_cells, _ in train_losses])
#         per_cell_shap = numerator / denominator
#         predicted_tr = [per_cell_shap * num_cells for num_cells, _ in train_losses]
#         predicted_te = [per_cell_shap * num_cells for num_cells, _ in test_losses]
#         wandb.run.summary["best_alt_test_loss"] = mean_squared_error(predicted_te, [subset_value for _, subset_value in test_losses])
#         if get_train_val_preds:
#             wandb.run.summary["best_alt_tr_loss"] = mean_squared_error(predicted_tr, [subset_value for _, subset_value in train_losses])
#         # explicitly do least squares
#         from sklearn.linear_model import LinearRegression
#         lr = LinearRegression()
#         lr.fit(
#             np.array([num_cells for num_cells, _ in train_losses]).reshape(-1, 1), 
#             np.array([subset_value for _, subset_value in train_losses]).reshape(-1, 1))
        
#         predicted_tr = [lr.coef_[0] * num_cells + lr.intercept_ for num_cells, _ in train_losses]
#         predicted_te = [lr.coef_[0] * num_cells + lr.intercept_ for num_cells, _ in test_losses]
#         wandb.run.summary["best_alt_test_loss1"] = mean_squared_error(predicted_te, [subset_value for _, subset_value in test_losses])
#         if get_train_val_preds:
#             wandb.run.summary["best_alt_tr_loss1"] = mean_squared_error(predicted_tr, [subset_value for _, subset_value in train_losses])

