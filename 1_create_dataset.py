import argparse
import os 

import numpy as np
import pandas as pd 

from datasets import create_h5_dataset


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Dataset creation")

    parser.add_argument("--id_file", default="", type=str, 
                        help="path to id file, it should be an absolute path")

    parser.add_argument("--inputs", default="rbc,plt,basos,perox", type=str, 
                        help="str inputs separated by commas (e.g. rbc,retics,plt,basos,perox)")

    parser.add_argument("--outputs", default="HCT", type=str, 
                        help="str outputs separated by commas")

    parser.add_argument("--cells_size", default=1000, type=int)
    
    parser.add_argument("--task", default='regression', type=str,
                        help="prediction type, could be regression or classification")
    
    parser.add_argument("--covariates", default="", type=str,
                        help="age,sex")
    
    parser.add_argument("--augment", default=0, type=int, 
                        help="if to augment the data with random selection. Increased numbers mean more augmentation")
    
    parser.add_argument("--h5_data_dir", default="", type=str)
    
    parser.add_argument("--overwrite", default=0, type=int, 
                       help="whether to overwrite the h5 file if it already exists")  
    
    
    args = parser.parse_args()
    
    
    data_path = os.path.join(args.h5_data_dir, 
                             os.path.basename(args.id_file).split(".")[0].split('/')[-1] + ".h5")
    
    data_path = data_path[:-3] + f"_{args.inputs}_{args.outputs}.h5"
    
    # If not a basic datasets specify the addition
    if args.cells_size != 1000:
        data_path = data_path[:-3] + f"_{args.cells_size}.h5"
    if args.covariates:
        data_path = data_path[:-3] + f"_{args.covariates}.h5"
    if args.augment:
        data_path = data_path[:-3] + f"_augment_{args.augment}.h5"
    print("data_path", data_path)
    
    inputs = args.inputs.split(",")
    outputs = args.outputs.split(",")
    covariates = args.covariates.split(",") if args.covariates != "" else []
    
    assert len(outputs) == 1, "Only single output prediction supported"
    
    if os.path.exists(args.id_file):
        df = pd.read_csv(args.id_file)
        
        assert np.all([c in df.columns for c in covariates+outputs]), "Not all covariates or output exist in the file."
        assert np.all([pd.api.types.is_numeric_dtype(df[c]) for c in covariates+outputs]),"Some covariate or output are not numeric." 
    else:
        raise ValueError(f"Passed index file {id_file} does not exist.")
       
    
    create_h5_dataset(data_path, df,args.id_file, inputs, outputs, 
                      args.cells_size, task=args.task, covariates=covariates,
                      augment_random_selection=args.augment, overwrite=args.overwrite)

