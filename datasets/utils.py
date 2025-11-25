import os

import numpy as np
import scipy as sp
import h5py 

from torch.utils.data import DataLoader
from datasets.single_cell_dataset import SingleCellDataset

def get_cbc_single_cell_data(index_file, person_id, input_type):
    try:
        if input_type == 'retics':
            file = index_file[index_file['file_id']==person_id]['folder'].iloc[0]+'RETIC/'+person_id+'_RETICS.npy'
        elif input_type == 'basos':
            file = index_file[index_file['file_id']==person_id]['folder'].iloc[0]+'BASOS/'+person_id+'_BASOS_WBC.npy'
        elif input_type == 'perox':
            file = index_file[index_file['file_id']==person_id]['folder'].iloc[0]+'PEROX/'+person_id+'_PEROX_WBC.npy'
        else:
            file = index_file[index_file['file_id']==person_id]['folder'].iloc[0]+input_type.upper()+'/'+person_id+'_'+input_type.upper()+'.npy'
        return file
    except:
        print(f"Could not load this person {person_id} data in this folder"+ 
                         f"{index_file[index_file['file_id']==person_id]['folder'].iloc[0]}")
        
        
def save_h5_file(data_path, index_file_name, train_data, val_data, test_data, 
                 outputs, inputs, with_covariates, input_scalers, task, augment):
    train_generator = DataLoader(train_data, batch_size=64, shuffle=False,
                                num_workers=8, pin_memory=True, drop_last=False)
    val_generator = DataLoader(val_data,batch_size=64,shuffle=False,
                                num_workers=8, pin_memory=True,drop_last=False)
    test_generator = DataLoader(test_data,batch_size=64,shuffle=False,
                                num_workers=8,pin_memory=True,drop_last=False)
    with h5py.File(data_path, 'a') as hf:
        hf.attrs['output'] = outputs
        hf.attrs['inputs'] = inputs
        hf.attrs['covariates'] = with_covariates
        hf.attrs['index_file'] = index_file_name
        hf.attrs['classification'] = task
        hf.attrs['augmented'] = augment
        for i in inputs:
            hf.attrs[f'{i}_train_mean'] = input_scalers[i][1]
            hf.attrs[f'{i}_train_scale'] = input_scalers[i][2]
        for split, generator in zip(["train", "val", "test"], [train_generator, val_generator, test_generator]):
            initialized = False
            for inputs in generator:
                if with_covariates:
                    x, y, lengths, aux = inputs
                else:
                    x, y, lengths = inputs
                if not initialized:
                    hf.create_dataset(f'{split}_data', data=x, compression="gzip", chunks=True, maxshape=(None,None,None,None,))
                    hf.create_dataset(f'{split}_labels', data=y, compression="gzip", chunks=True, maxshape=(None,None))
                    hf.create_dataset(f'{split}_lengths', data=lengths, compression="gzip", chunks=True, maxshape=(None,None))
                    if with_covariates:
                        hf.create_dataset(f'{split}_covariates', data=aux, compression="gzip", chunks=True, maxshape=(None,None))
                    initialized = True
                else:
                    hf[f"{split}_data"].resize((hf[f"{split}_data"].shape[0] + x.shape[0]), axis=0)
                    hf[f"{split}_data"][-x.shape[0]:] = x
                    hf[f"{split}_labels"].resize((hf[f"{split}_labels"].shape[0] + y.shape[0]), axis=0)
                    hf[f"{split}_labels"][-y.shape[0]:] = y
                    hf[f"{split}_lengths"].resize((hf[f"{split}_lengths"].shape[0] + lengths.shape[0]), axis=0)
                    hf[f"{split}_lengths"][-lengths.shape[0]:] = lengths
                    if with_covariates:
                        hf[f'{split}_covariates'].resize((hf[f"{split}_covariates"].shape[0] + aux.shape[0]), axis=0)
                        hf[f'{split}_covariates'][-aux.shape[0]:] = aux
    return

def load_h5_dataset(h5_data_path):
    """
      Its loads the h5 file datasets to be used for further analysis 
      
    """
    if os.path.exists(h5_data_path):
        train_data = SingleCellDataset(h5_data_path, split="train")
        val_data = SingleCellDataset(h5_data_path, split="val")
        test_data = SingleCellDataset(h5_data_path, split="test")
        with h5py.File(h5_data_path,'r') as f:
            attributes = dict(f.attrs.items())
            _, n_dist, n_cells, n_dim = np.array(f['train_data']).shape
            attributes['n_outputs'] = len(np.unique(f['train_labels'])) if attributes['classification'] else 1
            attributes['n_dist'] = n_dist
            attributes['n_cells'] = n_cells
            attributes['n_dim'] = n_dim
        return train_data, val_data, test_data, attributes
    else:
        raise ValueError(f"The file {h5_data_path} does not exists."+
                         "Please specify a different file or run "+
                         "create_h5_dataset function")


def mahalanobis(x=None, means=None, cov=None):
    """Compute the Mahalanobis Distance between each row of x and the data  
    x    : vector or matrix of data with, say, p columns.
    data : ndarray of the distribution from which Mahalanobis distance of each observation of x is to be computed.
    cov  : covariance matrix (p x p) of the distribution. If None, will be computed from data.
    """
    x_minus_mu = x - means
    inv_covmat = sp.linalg.inv(cov)
    left_term = np.dot(x_minus_mu, inv_covmat)
    diagonal = np.sum(left_term * x_minus_mu, axis=1)
    return diagonal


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
    return new_xs  



TASK_TYPE_DICT = {
    "HCT": "regression",
    "WBC": "regression",
    "Gestational_age": "regression",
    "Date_to_delivery": "regression",
    "Anemia": "classification",
    "Pregnancy": "classification",
    "Preterm": "classification",
    "First_vs_third_trimester": "classification",
    "Trimester": "classification",
    "Thalassemia": "classification",
    "Diagnosed_gestational_diabetes": "classification",
    "Time_to_delivery": "regression",
    "Pregnant": "classification",
    "Cancer":"classification",
    "Cancer_6months":"classification",
    "Preeclampsia":"classification",
    "Anemia": "classification",
    "Hypothyroidism": "classification",
    "Diarrhea": "classification",
    "Atrial_fibrillation": "classification",
    "Cardiac_dysrhythmia": "classification",
    "Benign_neoplasm_colon": "classification",
    "Infection": "classification",
    "More_than_one": "classification",
    "RBCCount": "regression",
    "HGB": "regression",
    "PLTCount": "regression",
    "UTI": "classification",
    "BMI": "regression",
    "TSH": "regression",
    "BMIc": "classification",
    "TSHc": "classification",
    "UTIc": "classification",
    "HCTfs": "regression",
    "WBCfs": "regression",
    "RBCCountfs": "regression",
    "HGBfs": "regression",
    "PLTCountfs": "regression",
}

def register_task(outputs):
    task_type = [TASK_TYPE_DICT[output] for output in outputs]
    if len(np.unique(task_type)) > 1:
        return NotImplementedError("Currently do not support multi-task with mixed classification/regression.")
    return task_type[0] == "classification"
    