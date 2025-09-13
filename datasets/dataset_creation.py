import os
import numpy as np
from torch.utils.data import Dataset
import torch
import h5py

from datasets.utils import (get_cbc_single_cell_data, save_h5_file,
                               augment_with_random_selection,
                           mahalanobis)
from datasets.set_standard_scaler import fit_standard_scaler


class DatasetCreator(Dataset):
    def __init__(self, index_file, inputs, outputs,
                 sample_size, input_scalers, covariates, augment=0):
        index_file.reset_index(inplace=True, drop=True)
        self.id_file = index_file
        self.inputs = inputs
        self.outputs = outputs
        self.sample_size = sample_size
        self.input_scalers = input_scalers
        self.covariates = covariates
        self.augment = augment
        
    def __getitem__(self, index):
        xs = []
        lengths = []
        
        augmented = index%(1+self.augment)
        index = int(index/(1+self.augment))
        
        for i, input_type in enumerate(self.inputs):
            patient_file_id = self.id_file["file_id"][index]
            filename = get_cbc_single_cell_data(self.id_file, 
                                                patient_file_id, 
                                                input_type.lower())
            x = np.load(filename)
            x = self.input_scalers[input_type].transform([x])[0]
            xs.append(x)
        if augmented:
            xs = augment_with_random_selection(xs, self.inputs)
        
        for i, input_type in enumerate(self.inputs):
            x = xs[i]
            if len(x)>=self.sample_size:
                perm = np.random.choice(range(len(x)), self.sample_size, replace=False)
                lengths.append(self.sample_size)
                new_x = x[perm]
            else:
                if len(x) !=0:
                    perm = np.random.choice(range(len(x)), len(x), replace=False)
                    new_x = np.pad(x[perm], [(0, self.sample_size - len(x)), (0,0)])
                else:
                    new_x = np.pad(x, [(0, self.sample_size - len(x)), (0,0)])
                lengths.append(len(x))
            
            if np.isnan(new_x).any():
                raise ValueError(f"Nan in {filename} file.")
            xs[i]= new_x
        
        ys = self.id_file[self.id_file["file_id"]==patient_file_id][self.outputs].values.flatten()
        aux = []
        if self.covariates:
            try:
                aux = self.id_file[self.id_file["file_id"]==patient_file_id][self.covariates].values.flatten().tolist()
                  
            except:
                raise ValueError("Cannot load these covariates {self.covariates} from file. Please double check"+
                                 " the columns exist in the index file")

        assert len(xs)==len(lengths), f"Xs and lengths don't match: {len(xs)} vs. {len(lengths)}"
        
        if self.covariates:
            return np.array(xs), np.array(ys), np.array(lengths), np.array(aux)
        else:
            return np.array(xs), np.array(ys), np.array(lengths)

    def __len__(self):
        return len(self.id_file)+len(self.id_file)*self.augment #each sample will be augmented a number of time plus the original


def create_h5_dataset(h5_data_path, index_file, inputs, outputs, 
                      cells_size, covariates=[],
                      augment_random_selection=0, overwrite=False):
    """ 
    Arguments:
    - h5_data_path: string, the filepath where to save the .h5 file 
    - index_file: pandas DataFrame containing the dataset to load 
    - inputs: list of strings, e.g. ['RBC', 'BASOS']
    - outputs: list of strings, the output to predict. It should be contained as a column in the index_file
    - covariates: list of strings, e.g. ['age', 'sex'], covariates to use in the prediction. 
                  They should be columns in index_file
    - cells_size: the number of cells to select at random from the raw data 
    - augment_random_selection: int, if 0 it does not augment, it augement in every other case
                                with random ellipsoids. Typically uses when training the explainer model 
    """
    
    ## if h5 dataset does not exist it creates it based on the index file 
    if not os.path.exists(h5_data_path) or overwrite:
        input_scalers = fit_standard_scaler(index_file[index_file["split"]=="train"], inputs) 
        
        #TODO: add saving input_scalers in case this needs to be tested out of sample
        train_data = DatasetCreator(index_file[index_file["split"]=="train"], 
                                            inputs, outputs, cells_size, 
                                            input_scalers, covariates=covariates,
                                            augment=augment_random_selection)
        val_data = DatasetCreator(index_file[index_file["split"]=="val"], 
                                          inputs, outputs, cells_size, 
                                            input_scalers, covariates=covariates,
                                            augment=augment_random_selection)
        test_data = DatasetCreator(index_file[index_file["split"]=="test"], 
                                           inputs, outputs, cells_size, 
                                            input_scalers, covariates=covariates,
                                           augment=augment_random_selection)
        save_h5_file(h5_data_path, train_data, val_data, test_data, covariates)
    else:
        print(f'File {h5_data_path} already exists. If you want to overwrite please specify'+
              ' overwrite=True')
    return

    
def augment(x, input_type, n_ellipsoids):
    ixs = np.zeros(x.shape[0]).astype(bool)
    for j in range(n_ellipsoids):
        if input_type == 'perox':
            means = np.array([np.random.uniform(np.quantile(x[:, 0], 0.025), np.quantile(x[:, 0], 0.975)),
                          np.random.uniform(np.quantile(x[:, 1], 0.025), np.quantile(x[:, 1], 0.975))])
            std1 = np.random.uniform(0.5, 0.8)
            std2 = np.random.uniform(0.5, 0.8)
            c = np.random.uniform(0, 0.5)
        else:
            means = np.array([np.random.uniform(np.quantile(x[:, 0], 0.025), np.quantile(x[:, 0], 0.975)),
                      np.random.uniform(np.quantile(x[:, 1], 0.025), np.quantile(x[:, 1], 0.975))])
            std1 = np.random.uniform(1, 2)
            std2 = np.random.uniform(1, 2)
            c = np.random.uniform(0, 1)
        cov = np.array([[std1, c], [c, std2]])

        dist = mahalanobis(x, means, cov)
        dist = (dist<1).astype(int)
        ixs = ixs.astype(bool) | dist.astype(bool) 
    x = x[ixs, :]
    return x
    
def augment_with_random_selection(xs, input_types):
    def random_list_sum_to_n(m, n):
        arr = [0] * m;
        for i in range(n) :
            arr[np.random.randint(n) % m] += 1;
        return arr
    
    n_ellipsoids = random_list_sum_to_n(len(input_types), 5)
    new_xs = []
    for x, i, n_e in  zip(xs, input_types, n_ellipsoids):
        new_xs.append(augment(x, i, n_e))
#     processes_pool = multiprocessing.Pool(1)
#     xs = processes_pool.starmap(augment, zip(xs, input_types, n_ellipsoids))
    return new_xs   
    


