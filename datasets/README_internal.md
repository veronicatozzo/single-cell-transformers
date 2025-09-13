###  Data structure and generation

The data is structured as follows, there is the index file 
</misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/datasets/data/index_file.csv> 
that contains all the available ~3M CBC measurements together with the id of the individuals they belong to and their location on the cluster. 
   
    
The raw CBC data is in a tree nested structure, at the path <misc/vlgscratch5/RanganathGroup/lily/blood_dist/data_large/data>, it is structures as 
 -- <year>.<month>
    -- <month>.<day>.<year>.<numer>
       -- BASOS  
          filenames <id>_<dateofmasurement>_BASOS_WBC.npy
       -- PEROX
          filenames <id>_<dateofmasurement>_PEROX_WBC.npy
       -- PLT
          filenames <id>_<dateofmasurement>_PLT.npy
       -- RBC
          filenames <id>_<dateofmasurement>_RBC.npy
       -- RETIC
          filenames <id>_<dateofmasurement>_RETICS.npy
    
In the folder </misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/datasets/data/> there are two subfolders in addition to the index file: 

1)  <index_file_subsets> should contain subsets of the <index_file.csv> specific of a certain prediction task. Currently it contains  <dataset_prediction_aggregated_marker_split_[1|2|3].csv> which are the files used to train the models for the MIST paper. <span style="color:red">
    
Notes: The train/test splits should be created at this level and saved in a column called 'split' in the index file. The internal logic does not handle them directly. </span>. All covariates need to exist in the index_file and they need to be numerical (e.g., you might need to transform the sex column). 
    
2) <h5_files> should contain the formatted h5 files ready to be fed into the models for prediction. This file can be constructed using a specific file within <index_file_subsets> and the script <1_create_dataset.py>
    
    
Code example to create a dataset 
``` /misc/vlgscratch5/RanganathGroup/lily/miniconda3/envs/blood_matlab/sct_env/bin/python3 1_create_dataset.py \
        --id_file  /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/datasets/data/index_file_subsets/test.csv \
        --inputs rbc,plt \
        --outputs HCT \
        --cells_size 1000 \
        --covariates age,sex,PLTCount \
        --h5_data_dir /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/datasets/data/h5_files
```
     
    
Code example to create an augmented dataset 
``` /misc/vlgscratch5/RanganathGroup/lily/miniconda3/envs/blood_matlab/sct_env/bin/python3 1_create_dataset.py \
        --id_file  /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/datasets/data/index_file_subsets/test.csv \
        --inputs rbc,plt \
        --outputs HCT \
        --cells_size 1000 \
        --covariates age,sex,PLTCount \
        --h5_data_dir /misc/vlgscratch5/RanganathGroup/veronica/single-cell-transformers/datasets/data/h5_files
        --augment 2 #note that 2 means that two random samples in addition to input distribution will be generated
```

    