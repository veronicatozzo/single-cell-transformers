import torch 
import os
import sys
import argparse


from datasets.utils import load_h5_dataset
from models.mist import MIST
from training.utils import (seed_worker,
                            get_data_loader,
                           get_splits_to_evaluate)
from training.logging import *
from training.evaluation import evaluate_MIST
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
    
    parser.add_argument("--transfer_learning", default=0, type=int, 
                       help="it starts from a pretrained model, it requires --model_file to be passed")
    
    parser.add_argument("--batch_size", default=64, type=int, 
                       help="batch_size to use for training, it defaults to 64 by using accumulation steps")
    
    parser.add_argument("--model_file", default="", type=str, 
                       help="path to a .pt file containing model weights")
    
    parser.add_argument("--evaluate", default="train,test", type=str, 
                       help=("whether to evaluate the model."
                            " It needs to specify on which splits, e.g., 'train,test' will evaluate"
                            " train and test, while 'test' will evaluate only test. "
                            " 'train,val,test' or 'all' behave similarly."))  
    
    parser.add_argument("--save_predictions", default=0, type=int, 
                       help=("whether to save model predictions for test split,"
                            " it will be ignore if --evalute and --evalute_only are both false"))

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
                        
    SEED=0
    g = torch.Generator()
    g.manual_seed(SEED)
    initialize_logs(args)
    log_id = get_log_id(args)
    
    # Load dataset....
    # ---------------------------------------------------------
    # default batch size is 64 
    train, val, test, data_attributes = load_h5_dataset(args.h5_file)
    train_loader = get_data_loader(train, seed_worker,
                               batch_size=args.batch_size,
                               generator=g, shuffle=True)
    val_loader = get_data_loader(val, seed_worker,
                             batch_size=args.batch_size,
                             generator=g, shuffle=False)
    test_loader = get_data_loader(test, seed_worker,
                              batch_size=args.batch_size,
                              generator=g, shuffle=False)
    # Declare model....
    # ---------------------------------------------------------
    # default 2 encoding layers, 3 decoding layers, 
    #            128 hidden units and setnorm 
    torch.manual_seed(SEED)
    print(data_attributes['n_outputs'])
    model = MIST(n_inputs=data_attributes['n_dim'], 
                 n_outputs=data_attributes['n_outputs'],
                 n_dist=data_attributes['n_dist'],
                 n_cells=data_attributes['n_cells'],
                 additional_covariates=len(data_attributes['covariates']))
    results_name = args.h5_file.split('/')[-1].split('.')[0]
    
    # an augmented dataset was passed in input, this is an explainer model
    if data_attributes['augmented']>0:
        results_name+='/MISTexplainer/' +f"{log_id}"
    else:
        results_name+='/MIST/'+f"{log_id}"
        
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
        
        # checks weather to load model weights from pretrained model
        if args.transfer_learning:
            assert args.model_file is not None, (
                            "For --transfer_learning option the "
                            "--model_file parameter needs to be specified."
                    )
            model.load_state_dict(torch.load(args.model_file))
        
        model = train_model(model,
                          train_loader, val_loader, 
                          data_attributes, 
                          model_type='MIST', #to allow different losses, e.g. fastshap
                          log=args.log,
                          n_epochs=30,  # could be passed as argument
                          learning_rate = 0.0001, # could be passed as argument
                          output_path=checkpoints_folder)
        
        torch.save(model.state_dict(), os.path.join(output_path, 'model_weights.pt'))

    # if the option is evaluate only, a model needs to be loaded for evaluation
    if args.evaluate_only:
        assert args.model_file is not None, (
                        "For --evaluate_only option the "
                        "--model_file parameters needs to be specified"
                )
        model.load_state_dict(torch.load(args.model_file))
    
    model.eval()
    splits_to_evaluate = get_splits_to_evaluate(args.evaluate, args.evaluate_only)
    evaluate_MIST(model, train_loader, val_loader, test_loader, 
                  data_attributes,
                  args.log, 
                  splits_to_evaluate,
                  args.save_predictions, output_path, g, seed_worker)
 