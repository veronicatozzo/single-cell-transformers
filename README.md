# Single-cell-transformers
Transformer-based single-cell analysis and interpretability: MIST and Single cell FastSHAP.

If you use this code, please cite the paper: Transformer-based artificial intelligence on single-cell clinical data for homeostatic mechanism inference and rational biomarker discovery. Veronica Tozzo, Lily H. Zhang, Rajesh Ranganath, John M. Higgins. medRxiv 2025.03.24.25324556; doi: https://doi.org/10.1101/2025.03.24.25324556



# Pipeline 

## 1. Create single-cell dataset from raw data 
 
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

Toy example: 
    ```
        python3 1_create_dataset.py \
            --id_file  HCT_index_file.csv \
            --inputs rbc,plt,perox,basos \
            --outputs HCT \
            --cells_size 5000 \
            --covariates age,sex,PLTCount \
            --h5_data_dir /home/h5_files
    ```
This will create a file `/home/h5_files/HCT_index_file_rbc,plt,perox,basos_5000_age,sex,PLTCount.h5`, the structure of the file is:

```
├── train_data            # float32, (N_train, N_dist, N_cells, N_dim) → in toy example (N_train, 4, 5000, 2)
├── train_label           # float32|int, (N_train,)
├── train_covariates      # float32, (N_train, N_cov)  → in toy example (N_samples, 3)
│
├── val_data              # float32, (N_train, N_dist, N_cells, N_dim) → in toy example (N_val, 4, 5000, 2)
├── val_label             # float32|int, (N_val,)
├── val_covariates        # float32, (N_val, N_cov)     → in toy example (N_val, 3)
│
├── test_data             # float32, (N_test, N_dist, N_cells, N_dim) → in toy example (N_test, 4, 5000, 2)
├── test_label            # float32|int, (N_test,)
├── test_covariates       # float32, (N_test, N_cov)     → in toy example (N_test, 3)

```

| Attribute            | Type               | Description                                                                                                                      |
| -------------------- | ------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| **`output`**         | `list[str]`        | Target marker(s) being predicted.                                                                                                |
| **`inputs`**         | `list[str]`        | Input feature groups used to construct each sample’s data vector. <br>In this dataset: `['rbc', 'plt', 'basos', 'perox']`.       |
| **`covariates`**     | `list[str]`        | Ordered list of sample-level covariates used as auxiliary predictors: <br>`['age', 'sex', 'PLTCount']`. |
| **`index_file`**     | `str`              | Path to the CSV file that defines train/val/test sample splits.                                                                  |
| **`augmented`**      | `int` (`0` or `1`) | Whether data augmentation was applied (`0` = no augmentation).                                                                   |
| **`classification`** | `bool`             | Whether the prediction task is classification (`True`) or regression (`False`).                                                  |


## 2. Train MIST 

```
    python3 2_train_MIST.py \
     --h5_file  <path/to/h5/file/generated/in/step/1> \
     --results_filepath <path/to/results/folder> \
     --log wandb # if you want to use a logger for your training 
```

**NOTE:**  This script assumes that the default model is used. The default model has 2 encoding layers, 3 decoding layers, 128 hidden units and set norm. In case of different specifics the script needs to be updated to take these parameters in input or the parameters need to be hard-coded in the file. If you want to use a pre-trained model, use --transfer_learning and --model_file to pass the weights. Currently it re-trains the whole model, no logic on freezing layer is available. 

By default, once the model it's trained, it evaluates on train and test, if you also want to evaluate in validation specify the paramter --evaluate train,val,test or any combination of these splits. 

The parameters --save_predictions also saved each predicted outcomes for the test split. 


##### Evaluate only
If you have already trained a model and just want to evaluate, use the parameter --evaluate_only, when this parameter is specified the --model_file parameter needs to be set with a path to model weights. You can flag --save_predictions to save predicted outcomes. 

```
    python3 2_train_MIST.py \
     --h5_file  <path/to/h5/file/generated/in/step/1> \
     --results_filepath <path/to/results/folder> \
     --evaluate_only train,val,test \
     --model_file <path/to/model/weights> \
     --log wandb # if you want to use a logger for your training 
```
/misc/vlgscratch5/RanganathGroup/lily/miniconda3/envs/blood_matlab/sct_env/bin/python3 2_train_MIST.py --h5_file  /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/datasets/data/h5_files/dataset_prediction_aggregated_marker_split_0_rbc,plt,basos,perox_RBCCount_full.h5          --evaluate_only train,val,test         --model_file /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/results/RBCCOunt_test/model_weights.pt   --results_filepath /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/


## 3. Train Single-cell FastSHAP
To train Single-cell FastSHAP we need to train an additional MIST model that is trained to take in input subsets of cells and produce an output. 

#### Create single-cell augmented dataset
First step is to create an augemented dataset with random selections of the distribution of cells 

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


#### Train explainer model 

Use the same commands as for training MIST but passing the augmented dataset used at step 3. 


#### Run Single-cell FastSHAP 
```
    python3 3_train_SingleCellFastSHAP.py \
    --h5_file  <path/to/original/h5/file> \
    --explainer_file <path/to/explainer/file>
    --results_filepath <path/to/results/folder> \
    --value_function CE
```
/misc/vlgscratch5/RanganathGroup/lily/miniconda3/envs/blood_matlab/sct_env/bin/python3 3_train_SingleCellFastSHAP.py --h5_file  /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/datasets/data/h5_files/dataset_prediction_aggregated_marker_split_0_rbc,plt,basos,perox_HCT_full.h5                --explainer_file /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/models/model_weights/MIST_HCT_split0_2fiuwtbo.pt  --results_filepath /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/ --value_function CE

## 4. Apply Single-cell FastSHAP
```
    python3 4_get_single_cell_SHAP.py \
    --h5_file  <path/to/h5/file> \  #It is recommended to run this as a subselection as this will be a very storage honerous step
    --model_file <path/to/single-cell FastSHAP/file>
    --results_filepath <path/to/results/folder> 
```
/misc/vlgscratch5/RanganathGroup/lily/miniconda3/envs/blood_matlab/sct_env/bin/python3 4_get_single_cell_SHAP.py --h5_file  /misc/vlgscratch5/RanganathGroup/veronica/deep_single_cell/deep_permutation_invariant/datasets/data/dataset_prediction_aggregated_marker_split_0_rbc,plt,basos,perox_HCT_full_low_medium_high_age,year,machine0,machine1,machine2_low_medium_high.h5                --model_file /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/models/model_weights/SCFastSHAP_HCT_split0_qniyn5sz.pt  --results_filepath /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/results
## 5. Generate interpretability maps

