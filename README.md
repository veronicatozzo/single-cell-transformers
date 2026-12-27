# Single-cell-transformers
Transformer-based single-cell analysis and interpretability: MIST and Single cell FastSHAP.

If you use this code, please cite the paper: Transformer-based artificial intelligence on single-cell clinical data for homeostatic mechanism inference and rational biomarker discovery. Veronica Tozzo, Lily H. Zhang, Rajesh Ranganath, John M. Higgins. medRxiv 2025.03.24.25324556; doi: https://doi.org/10.1101/2025.03.24.25324556


## Hardware and software environment

This software was developed and tested on a HPC cluster using the following specifications: GPU 24GB VRAM; System RAM: 100GB; OS-Red Hat Enterprise Linux 9.7; KernelLinux x86_64; CUDA Version13.0;Python Version3.10+; see requirements.txt for dependencies. 

## Reproducing the manuscript results
The h5 datasets and trained weights are available at https://huggingface.co/datasets/veronicatozzo/MIST-single-cell-CBC-data and https://huggingface.co/veronicatozzo/MIST-single-cell-CBC-models. Skip step 1 and start at step 2 with the provided h5 files. To evaluate the trained models without retraining, use --evaluate_only with --model_file. The default architecture is the one used in the manuscript, so no code changes are needed.



# Pipeline 

## 1. (Optional) Create single-cell dataset from raw data 
This step is not needed to reproduce the manuscript results. To reproduce them, go directly to step 2. Follow this step only if you want to build a dataset with the same structure from your own single-cell data.
 
```
    python3 1_create_dataset.py \
        --id_file  <path/to/csv/file> \
        --inputs rbc,plt \
        --outputs HCT \
        --cells_size 1000 \
        --covariates age,sex,PLTCount \
        --h5_data_dir <path/to/dataset/directory>
```
**NOTE:** This code is a template written for our filesystem structure and single-cell hematological data. To use it with your own data, you will need to adapt the logic in `DatasetCreator` (in `dataset_creation.py`) and the related utility functions. Alternatively, you can create the h5 file with your own code, as long as it follows the structure below.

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

**NOTE: No code changes are needed to reproduce the manuscript results.** The script uses the model configuration from the manuscript by default: 2 encoding layers, 3 decoding layers, 128 hidden units, and set norm.

- *Using the provided weights:* To reproduce the results without retraining, see Evaluate only.
- *Optional: using a different architecture.* Layer counts, hidden units, and normalization are not currently command-line arguments. To change them, edit the values in 2_train_MIST.py.
- *Optional: fine-tuning on your own data.* To start training from existing weights, use --transfer_learning and --model_file <path/to/model/weights>. This updates all model weights; freezing layers is not currently supported.

By default, once the model is trained, it is evaluated on the train and test splits. To also evaluate on validation, specify --evaluate train,val,test, or any combination of these splits.

Use --save_predictions to save the predicted outcomes for the test split.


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

## 4. Apply Single-cell FastSHAP
```
    python3 4_get_single_cell_SHAP.py \
    --h5_file  <path/to/h5/file> \  #It is recommended to run this as a subselection as this will be a very storage honerous step
    --model_file <path/to/single-cell FastSHAP/file>
    --results_filepath <path/to/results/folder> 
```

## 5. Generate interpretability maps

See `5_plot_interpretability_maps.ipynb`
