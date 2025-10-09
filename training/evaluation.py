import torch
import pandas as pd 
import numpy as np

from training.logging import *
from training.mist_utils import mist_epoch
from training.utils import get_data_loader


def evaluate(model, generator, dtype, device, 
             classification, criterion, n_outputs, 
             epoch, with_covariates):
    
    loss_sum, acc, num_correct, total= 0, None, 0, 0
    alternative_loss_sum = 0
    
    softmax = torch.nn.Softmax(dim=1)
    all_preds = []
    for inputs in generator:
        preds, y, num_c, loss_elements, alternative_loss_elements = epoch(model, inputs, criterion,
                                                       n_outputs, classification,
                                                       dtype, device,with_covariates)
        total += len(y)
        num_correct += num_c
        loss = loss_elements.sum()
        loss_sum += loss.detach().cpu().numpy()
        alternative_loss_sum += alternative_loss_elements.sum().detach().cpu().numpy()
        if classification:
            all_preds.append(softmax(preds).detach().cpu().numpy())
        else:
            all_preds.append(preds.detach().cpu().numpy())
       
    loss = loss_sum/total
    alternative_loss = alternative_loss_sum/total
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
    print(criterion)
    softmax = torch.nn.Softmax(dim=1)
    
    
    results = {}
    for data, name in zip([train, val, test], ['train', 'val', 'test']):
        if not splits_to_evaluate[name]:
            continue
            
        data_generator = get_data_loader(data, seed_worker,
                                   generator=generator, shuffle=False) # without shuffling it matches order of input index file
        loss, acc, alternative_loss, all_preds = evaluate(model, data_generator, dtype, device, 
                                                         data_attributes['classification'],
                                                         criterion, data_attributes['n_outputs'], 
                                                         mist_epoch, 
                                                         with_covariates=data_attributes['covariates'])
                
        results[name] = [loss, acc]
        log_evaluation_results(log, name, loss, acc)
        print(loss, acc)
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


# def save_selections(model, model_file, id_file, _train, _val, 
#                     _test, generator, n_outputs, with_cbc,
#                     get_train_val_preds,
#                     additional_markers,classification,
#                     batch_size, seed_worker,
#                     turnoff_wandb, model_name):
#     if not turnoff_wandb:
#         import wandb
#     if get_train_val_preds:
#         train_generator_unshuffled = DataLoader(_train,batch_size=batch_size,
#                                 shuffle=False,num_workers=8,
#                                 pin_memory=True, drop_last=False,
#                                 worker_init_fn=seed_worker, generator=generator)
#         val_generator_unshuffled = DataLoader(_val, batch_size=batch_size,
#                                 shuffle=False, num_workers=8,
#                                 pin_memory=True,drop_last=False,
#                                 worker_init_fn=seed_worker, generator=generator)
#     test_generator = DataLoader(_test,batch_size=batch_size,
#                             shuffle=False,num_workers=8,
#                             pin_memory=True, drop_last=False)
    
    
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#     model = model.to(device)
#     dtype = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor
    
#     softmax = torch.nn.Softmax(dim=1)
#     criterion = torch.nn.CrossEntropyLoss(reduction="none") if classification else torch.nn.MSELoss(reduction="none") 
    
#     if get_train_val_preds:
#         splits = ["train", "val", "test"]
#         generators = [train_generator_unshuffled, val_generator_unshuffled, test_generator]
#     else:
#         splits = ["test"]
#         generators = [test_generator]
    
#     run_id = os.path.basename(model_file).split(".pt")[0]
#     os.makedirs("/misc/vlgscratch5/RanganathGroup/veronica/deep_single_cell/deep_permutation_invariant/selections/", exist_ok=True)
#     for split, generator in zip(splits, generators):
#         print('sto salvando le selezioni in test')
#         os.makedirs(f"/misc/vlgscratch5/RanganathGroup/veronica/deep_single_cell/deep_permutation_invariant/selections/{split}", exist_ok=True)
#         os.makedirs(f"/misc/vlgscratch5/RanganathGroup/veronica/deep_single_cell/deep_permutation_invariant/selections/{split}/{run_id}", exist_ok=True)
#         for i, inputs in enumerate(generator):
#             with_aux = with_cbc or len(additional_markers) != 0
#             if with_aux:
#                 x, y, lengths, aux = inputs
#                 x, y, lengths, aux = x.type(dtype).to(device), y.type(dtype).to(device), lengths.to(device), aux.to(device)
#                 if "selector" in model_name:
#                     preds = model(x, lengths, aux) 
#                 else:
#                     preds = model.explainer(x, lengths, aux)
#                     model(x, lengths, aux, shap_values_only=True)
#             else:
#                 x, y, lengths = inputs
#                 x, y, lengths = x.type(dtype).to(device), y.type(dtype).to(device), lengths.to(device)
#                 if "selector" in model_name:
#                     preds = model(x, lengths)
#                 else:
#                     preds = model.explainer(x, lengths)
#                     model(x, lengths, shap_values_only=True)
            
#             print(preds)
#             if "selector" in model_name:
#                 np.savez(os.path.join(f"/misc/vlgscratch5/RanganathGroup/veronica/deep_single_cell/deep_permutation_invariant/selections/{split}", run_id, f"{i}.npz"), 
#                     X=x.cpu().numpy(), 
#                     y=y.cpu().numpy(), 
#                     preds=preds.detach().cpu().numpy(), 
#                     selections=model.s.detach().cpu().numpy(), 
#                     selection_probas=model.p_sel.detach().cpu().numpy())
#             elif "fastshap" in model_name: np.savez(os.path.join(f"/misc/vlgscratch5/RanganathGroup/veronica/deep_single_cell/deep_permutation_invariant/selections/{split}", run_id, f"{i}.npz"), 
#                     X=x.cpu().numpy(), 
#                     y=y.cpu().numpy(),
#                     preds=preds.detach().cpu().numpy(), 
#                     shap_values=model.shap_values.detach().cpu().numpy())