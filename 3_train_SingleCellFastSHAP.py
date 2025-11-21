import torch 
import os
import sys
import argparse
import warnings


from datasets.utils import load_h5_dataset
from models.singlecell_fastshap import SingleCell_FastSHAP
from models.mist import MIST
from training.utils import (seed_worker,
                            get_data_loader,
                           get_splits_to_evaluate)
from training.logging import *
from training.train import train_model

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="MIST training")

    parser.add_argument("--h5_file", default="", type=str)
    
    parser.add_argument("--log", default="", type=str, 
                       help="specify which logger to use, if empty it does not log")  
    
    parser.add_argument("--evaluate_only", default="", type=str, 
                       help=("skips training, it requires --model_file to be passed."
                            " It needs to specify on which splits, e.g., 'train,test' will evaluate"
                            " train and test, while 'test' will evaluate only test. "
                            " 'train,val,test' or 'all' behave similarly."))
     
    parser.add_argument("--explainer_file", default="", type=str, 
                       help="path to a .pt file containing the explainer model weights")
     
    parser.add_argument("--value_function", default="", type=str, 
                       help="value function to use to train shap. Implemented options: KL, CE"
                        "If you want to use the paired sampling, specify KL_paired, CE_paired"
                       "If KL is used for regression or CE is used for classification "
                       "it will raise a warning." )
    
    parser.add_argument("--results_filepath", default='', type=str, 
                       help="if evaluate_and_save_predictions is not true, it will save results at this path")  
    
    
    args = parser.parse_args()
                        
    assert args.results_filepath is not None,  (
                            "You need to specify a directory where to "
                            "save results with --results_filepath."
                    )   
    assert args.h5_file is not None,  (
                            "You need to specify an input dataset "
                            " with --h5_file."
                    )                    
                        
    g = torch.Generator()
    g.manual_seed(0)
    initialize_logs(args)
    log_id = get_log_id(args)
    
    assert args.value_function in ['KL', 'KL_paired', 'CE', 'CE_paired'], 'Unknown value function'
    
    
    # Load dataset....
    # ---------------------------------------------------------
    # default batch size is 64 
    train, val, test, data_attributes = load_h5_dataset(args.h5_file)
    
    if not data_attributes['classification'] and args.value_function in ['KL', 'KL_paired']:
        warnings.warn("KL and KL_paired value functions are not recommended in regression tasks", UserWarning)
    
    
    # Declare model....
    # ---------------------------------------------------------
    # Both explainer and FastSHAP assume default 2 encoding layers,
    # 128 hidden units and setnorm. Explainer has 3 decoding layers
         
    explainer = MIST(n_inputs=data_attributes['n_dim'], 
                 n_outputs=data_attributes['n_outputs'],
                 n_dist=data_attributes['n_dist'],
                 n_cells=data_attributes['n_cells'],
                 additional_covariates=len(data_attributes['covariates']))
    explainer.load_state_dict(torch.load(args.explainer_file))
            
        
    sc_fastshap = SingleCell_FastSHAP(args.value_function, 
                                      n_inputs=data_attributes['n_dim'], 
                                      n_outputs=data_attributes['n_outputs'],
                                      n_dist=data_attributes['n_dist'],
                                      n_cells=data_attributes['n_cells'],
                                      explainer=explainer)
    
    results_name = (f"{data_attributes['output'][0]}_"
                    f"{'$'.join(data_attributes['inputs'])}_"
                    f"{'$'.join(data_attributes['covariates'])}_"
                    f"{log_id}_SHAP")
    
        
    print(args.results_filepath)
    os.makedirs(os.path.dirname(args.results_filepath), 
               exist_ok=True)
    output_path = os.path.join(args.results_filepath, results_name)
    print(output_path)
    os.makedirs(output_path, exist_ok=True)
        
                    
    
    # Train model and optionally load pretrained.......
    # ---------------------------------------------------------
    if not args.evaluate_only:
        checkpoints_folder = os.path.join(output_path, 'checkpoints')
        os.makedirs(checkpoints_folder, exist_ok=True)
        
        train_loader = get_data_loader(train, seed_worker,
                                   batch_size=64, #could be passed as argument 
                                   generator=g, shuffle=True)
        val_loader = get_data_loader(val, seed_worker,
                                     batch_size=64, #could be passed as argument 
                                     generator=g, shuffle=True)
        test_loader = get_data_loader(test, seed_worker,
                                      batch_size=64, #could be passed as argument 
                                      generator=g, shuffle=True)
        
        
#         # checks weather to load model weights from pretrained model
#         if args.transfer_learning:
#             assert args.model_file is not None, (
#                             "For --transfer_learning option the "
#                             "--model_file parameter needs to be specified."
#                     )
#             model.load_state_dict(torch.load(args.model_file))
        
        model = train_model(sc_fastshap,
                          train_loader, val_loader, 
                          data_attributes, 
                          model_type='FASTSHAP', #to allow different losses, e.g. fastshap
                          log=args.log,
                          n_epochs=30,  # could be passed as argument
                          learning_rate = 0.0001, # could be passed as argument
                          output_path=checkpoints_folder, 
                          value_function=args.value_function,
                          n_cells=data_attributes['n_cells'],
                          n_dist=data_attributes['n_dist'])
        
        torch.save(model.state_dict(), os.path.join(output_path, 'model_weights.pt'))

#     # if the option is evaluate only, a model needs to be loaded for evaluation
#     if args.evaluate_only:
#         assert args.model_file is not None, (
#                         "For --evaluate_only option the "
#                         "--model_file parameters needs to be specified"
#                 )
#         model.load_state_dict(torch.load(args.model_file))
#     model.eval()
#     splits_to_evaluate = get_splits_to_evaluate(args.evaluate, args.evaluate_only)
#     evaluate_MIST(model, train, val, test, 
#                   data_attributes,
#                   args.log, 
#                   splits_to_evaluate,
#                   args.save_predictions, output_path, g, seed_worker)
 