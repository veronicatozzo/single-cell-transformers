# single-cell-transformers
Transformer-based single-cell analysis and interpretability: MIST and Single cell FastSHAP



## Pipeline 

### 1. Create single-cell dataset from raw data 
 
```
    python3 1_create_dataset.py \
        --id_file  <path/to/csv/file> \
        --inputs rbc,plt \
        --outputs HCT \
        --cells_size 1000 \
        --covariates age,sex,PLTCount \
        --h5_data_dir <path/to/dataset/directory>
```
**NOTE:** This step might require some coding to change the logic in `DatasetCreator` in `dataset_creation.py` and related utility funtions. This is tailored to a specific filesystem structure and single-cell hematological data. Alternatively replace this step entirely with a new step that creates an h5 file with this structure.  

TODO: structure of h5 

 
### 2. Train MIST 

```
    python3 2_train_MIST.py \
     --h5_file  <path/to/h5/file/generated/in/step/1> \
     --results_filepath <path/to/results/folder> \
     --log wandb # if you want to use a logger for your training 
```

**NOTE:**  This script assumes that the default model is used. The default model has 2 encoding layers, 3 decoding layers, 128 hidden units and set norm. In case of different specifics the script needs to be updated to take these parameters in input or the parameters need to be hard-coded in the file. If you want to use a pre-trained model, use --transfer_learning and --model_file to pass the weights. Currently it re-trains the whole model, no logic on freezing layer is available. 

By default, once the model it's trained, it evaluates on train and test, if you also want to evaluate in validation specify the paramter --evaluate train,val,test or any combination of these splits. 

The parameters --save_predictions also saved each predicted outcomes for the test split. 

If you have already trained a model and just want to evaluate, use the parameter --evaluate_only, when this parameter is specified the --model_file parameter needs to be set with a path to model weights. 

##### Evaluate only
/misc/vlgscratch5/RanganathGroup/lily/miniconda3/envs/blood_matlab/sct_env/bin/python3 2_train_MIST.py --h5_file  /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/datasets/data/h5_files/dataset_prediction_aggregated_marker_split_0_rbc,plt,basos,perox_RBCCount_full.h5          --evaluate_only train,val,test         --model_file /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/results/RBCCOunt_test/model_weights.pt   --results_filepath /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/


### 3. Create single-cell augmented dataset

```
    python3 1_create_dataset.py \
        --id_file   <path/to/csv/file> \
        --inputs rbc,plt \
        --outputs HCT \
        --cells_size 1000 \
        --covariates age,sex,PLTCount \
        --h5_data_dir  <path/to/dataset/directory>
        --augment 2 #note that 2 means that two random samples in addition to input distribution will be generated
```

### 4. Train explainer model 

Use the same commands as for training MIST but passing the augmented dataset used at step 3. 


### 5. Run Single-cell FastSHAP 
```
/misc/vlgscratch5/RanganathGroup/lily/miniconda3/envs/blood_matlab/sct_env/bin/python3 3_train_SingleCellFastSHAP.py
--h5_file  /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/datasets/data/h5_files/dataset_prediction_aggregated_marker_split_0_rbc,plt,basos,perox_HCT_full.h5          --evaluate_only          --model_file /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/model_weights/MISTexplainer_HCT_split0_2fiuwtbo.pt           --results_filepath /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/ --value_function CE
```
### 6. Visualize interpretability maps 

