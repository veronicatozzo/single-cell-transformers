import os
import torch
import torch.nn as nn
import numpy as np


from training.mist_utils import mist_epoch
from training.fastshap_utils import fastshap_epoch
from training.evaluation import evaluate
from training.logging import * 


epoch_type = {
    'MIST': mist_epoch, 
    'FASTSHAP': fastshap_epoch
}

SAVE_PERIOD=200

def train_model(model, train_generator, val_generator,
                data_attributes, model_type='MIST', 
                log=False, n_epochs=30,learning_rate=.0001, 
                output_path=None, **kwargs):
    # initializations 
    optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor
    criterion = (torch.nn.CrossEntropyLoss(reduction="none") if data_attributes['classification']=='classification'
                                         else torch.nn.MSELoss(reduction="none"))
    epoch = epoch_type[model_type]
    
    print(kwargs.get('value_function'))
    
    # --- Gradient accumulation steps ---
    actual_batch_size = train_generator.batch_size
    accumulation_steps = max(1, 64 // actual_batch_size)
    print(f"Actual batch size: {actual_batch_size}, accumulation steps: {accumulation_steps}")

    step,best_val_loss, num_correct,total,train_loss_sum, = 0, None, 0, 0, 0
    alternative_loss_sum = 0
    best_performing_model = ''
    accum_counter = 0
    
    model = model.to(device)
    optimizer.zero_grad()
    
    for epoch_n in range(n_epochs):
        for inputs in train_generator:
            (preds, y, num_c, 
             loss_elements, alternative_loss_elements) = epoch(model, inputs, criterion, 
                                                               data_attributes['n_outputs'],
                                                               data_attributes['classification']=='classification', 
                                                               dtype, device,
                                                               data_attributes['covariates'],
                                                               **kwargs)
            
            loss = loss_elements.mean() / accumulation_steps
            
            if np.isnan(loss.detach().cpu().numpy()):
                raise ValueError("Train loss is nan: ", loss)
            
            loss.backward()
            accum_counter += 1

            if accum_counter % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                
                step += 1
                total += len(y)
                num_correct += num_c
                train_loss_sum += loss_elements.sum().detach().cpu().numpy()
                
                
                if step % (SAVE_PERIOD) == 0:
                    model.eval()
                    
                    train_acc = np.nan
                    if data_attributes['classification']=='classification':
                        train_acc = num_correct/SAVE_PERIOD
                        num_correct = 0
                    train_loss = train_loss_sum/total
                    alternative_train_loss = alternative_loss_sum/total
                    train_loss_sum = 0
                    alternative_loss_sum = 0
                    total = 0
                    
                    
                    with torch.no_grad():
                        val_loss, val_acc, val_alternative_loss, _ = evaluate(model, val_generator, dtype, 
                                                        device, data_attributes['classification']=='classification', criterion, 
                                                        data_attributes['n_outputs'], epoch,
                                                        data_attributes['covariates'],
                                                        **kwargs)

                    log_training_results(log, 'train', train_loss, train_acc, step)
                    log_training_results(log, 'val', val_loss, val_acc, step)
                    
                    if not best_val_loss or val_loss < best_val_loss:
                        best_val_loss = val_loss
                        
                        log_training_results(log, 'val', val_loss, val_acc, step, best=True)     
                        log_training_results(log, 'train', train_loss, train_acc, step, best=True)     
                        
                        # Save best version of the model based on val performance
                        filename = os.path.join(output_path, f"{step}.pt")
                        torch.save(model.state_dict(), filename)
                        if os.path.exists(best_performing_model):
                            os.remove(best_performing_model)
                        best_performing_model = filename # for future removal or final upload
                    

                    print(f"Epoch: {epoch_n}, step: {step}, train loss: {train_loss},  "+
                                f"train accuracy: {train_acc}, "+
                                f"val loss: {val_loss},  val acc: {val_acc}")
                    model.train()
            
    # Load best performing model
    model.load_state_dict(torch.load(best_performing_model))

    return model 





