import torch 
import os
import sys
import argparse
import warnings


from datasets.utils import load_h5_dataset
from models.singlecell_fastshap import SingleCell_FastSHAP
from training.utils import (seed_worker,
                            get_data_loader,
                           get_splits_to_evaluate)
from training.fastshap_utils import generate_single_cell_SHAP

if __name__ == "__main__":

    print(torch.__version__)    
    parser = argparse.ArgumentParser(description="MIST training")

    parser.add_argument("--h5_file", default="", type=str)
    
    parser.add_argument("--model_file", default="", type=str, 
                       help="path to a .pt file containing the explainer model weights")
     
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
    assert args.model_file is not None,  (
                            "You need to specify a Single-cell FastSHAP model"
                    )
                      
                        
    SEED=0
    g = torch.Generator()
    g.manual_seed(SEED)
    
    
    # Load dataset....
    # ---------------------------------------------------------
    # TODO: We might want to change the logic for this step and avoid having train, val and test. 
    train, val, test, data_attributes = load_h5_dataset(args.h5_file)
    train_loader = get_data_loader(train, seed_worker,
                               batch_size=64, #could be passed as argument 
                               generator=g, shuffle=False)
    val_loader = get_data_loader(val, seed_worker,
                             batch_size=64, #could be passed as argument 
                             generator=g, shuffle=False)
    test_loader = get_data_loader(test, seed_worker,
                              batch_size=64, #could be passed as argument 
                              generator=g, shuffle=False)
    
    # Declare model....
    # ---------------------------------------------------------
    # Both explainer and FastSHAP assume default 2 encoding layers,
    # 128 hidden units and setnorm. Explainer has 3 decoding layers
    torch.manual_seed(SEED)     
        
    model = SingleCell_FastSHAP(n_inputs=data_attributes['n_dim'], 
                                 n_outputs=data_attributes['n_outputs'],
                                 n_dist=data_attributes['n_dist'],
                                 n_cells=data_attributes['n_cells'])
    
    weights = torch.load(args.model_file, map_location="cpu")
    filtered = {k: v for k, v in weights.items() if not k.startswith("explainer.")}
    model.load_state_dict(filtered, strict=True)
    model.eval()
        
    results_name = args.h5_file.split('/')[-1].split('.')[0]+'/SHAP/single_cell_SHAP_values'
        
    print(args.results_filepath)
    os.makedirs(os.path.dirname(args.results_filepath), 
               exist_ok=True)
    output_path = os.path.join(args.results_filepath, results_name)
    print(output_path)
    os.makedirs(output_path, exist_ok=True)
        
                    
    generate_single_cell_SHAP(model, train_loader, val_loader, test_loader,
                              g, data_attributes, seed_worker, output_path)
 
