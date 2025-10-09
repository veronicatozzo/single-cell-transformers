import os
import torch
import torch.nn as nn
import numpy as np


from training.mist_utils import mist_epoch
from training.fastshap_utils import fastshap_epoch
from training.evaluation import evaluate
from training.logging import * 

def train_model(model, train_generator, val_generator,
                data_attributes, model_type='MIST', 
                log=False, n_epochs=30,learning_rate=.0001, 
                output_path=None):
    print(output_path)
    # initializations 
    optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor
    criterion = torch.nn.CrossEntropyLoss(reduction="none") if data_attributes['classification'] else torch.nn.MSELoss(reduction="none") 
    epoch = mist_epoch if model_type=='MIST' else fastshap_epoch
    
    
    step,best_val_loss, num_correct,total,train_loss_sum, = 0, None, 0, 0, 0
    alternative_loss_sum = 0
    old_filename = ''
    
    model = model.to(device)
    optimizer.zero_grad()
    
    for epoch_n in range(n_epochs):
        for inputs in train_generator:
            (preds, y, num_c, 
             loss_elements, alternative_loss_elements) = epoch(model, inputs, criterion, 
                                                               data_attributes['n_outputs'],
                                                               data_attributes['classification'], 
                                                               dtype, device,
                                                               data_attributes['covariates'])
            
            loss = loss_elements.mean()
            
            if np.isnan(loss.detach().cpu().numpy()):
                raise ValueError("Train loss is nan: ", loss)
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            step += 1
            total += len(y)
            num_correct += num_c
            train_loss_sum += loss_elements.sum().detach().cpu().numpy()
            alternative_loss_sum += alternative_loss_elements.sum().detach().cpu().numpy()
            
            
            if step % (200) == 0:
                train_acc = np.nan
                if data_attributes['classification']:
                    train_acc = num_correct/(save_period)
                    num_correct = 0
                train_loss = train_loss_sum/total
                alternative_train_loss = alternative_loss_sum/total
                train_loss_sum = 0
                alternative_loss_sum = 0
                total = 0
                
                val_loss, val_acc, val_alternative_loss, _ = evaluate(model, val_generator, dtype, 
                                             device, data_attributes['classification'], criterion, 
                                             data_attributes['n_outputs'], epoch,
                                             data_attributes['covariates'])

                log_training_results(log, 'train', train_loss, train_acc, step)
                log_training_results(log, 'val', val_loss, val_acc, step)
                
                if not best_val_loss or val_loss < best_val_loss:
                    best_val_loss = val_loss
                    
                    log_training_results(log, 'val', val_loss, val_acc, step, best=True)     
                   
                    # Save best version of the model based on val performance
                    filename = os.path.join(output_path, f"{step}.pt")
                    torch.save(model.state_dict(), filename)
                    if os.path.exists(old_filename):
                        os.remove(old_filename)
                    old_filename = os.path.join(output_path, f"{step}.pt") # for future removal


                print(f"Epoch: {epoch}, step: {step}, train loss: {train_loss},  "+
                            f"train accuracy: {train_acc}, "+
                            f"val loss: {val_loss},  val acc: {val_acc}")
            
    if use_wandb:
        filename =  f"results/clinical/{str(wandb.run.id)}.pt"
         # load the best model
        fnames = glob.glob(f"results/clinical/checkpoints/{str(wandb.run.id)}_*.pt")
        checkpoints = [int(fname.rsplit("_", 1)[1].split(".pt")[0]) for fname in fnames]
        best_checkpoint = max(checkpoints)
        fname = f"results/clinical/checkpoints/{str(wandb.run.id)}_{best_checkpoint}.pt"
        model.load_state_dict(torch.load(fname))
    else:
        filename = f"results/clinical/test_model.pt"
    torch.save(model.state_dict(), filename)

   
    return model 





