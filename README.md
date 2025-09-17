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

```/misc/vlgscratch5/RanganathGroup/lily/miniconda3/envs/blood_matlab/sct_env/bin/python3 2_train_MIST.py \
            --h5_file  /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/datasets/data/h5_files/dataset_prediction_aggregated_marker_split_0_rbc,plt,basos,perox_HCT_full.h5 \
         --evaluate_only \
         --model_file /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/model_weights/MIST_HCT_split0_2fiuwtbo.pt  \
         --results_filepath /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/
```

**NOTE:**  This script assumes that the default model is used. The default for data is 2 input dimensions on 1000 cells and for model 2 encoding layers, 3 decoding layers, 128 hidden units and setnorm. In case of different specifics the script needs to be updated to take these parameters in input or the parameters need to be hard-coded in the file. 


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

### 5. Run Single-cell FastSHAP 

### 6. Visualize interpretability maps 

