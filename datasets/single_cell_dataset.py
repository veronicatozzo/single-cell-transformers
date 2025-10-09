import numpy as np
from torch.utils.data import Dataset
import torch
import h5py

# class SingleCellDataset(Dataset):
#     def __init__(self, fname, split, random_state=0):
#         self.fname = fname
#         self.rand= np.random.RandomState(random_state)
#         with h5py.File(self.fname,'r') as f:
#             self._data = np.array(f[f'{split}_data'])
#             self._labels = np.array(f[f'{split}_labels'])
#             try:
#                 self._lengths = np.array(f[f'{split}_lengths'])
#             except KeyError:
#                 self._lengths = None
#             try:
#                 self._cov = np.array(f[f'{split}_covariates'])
#             except:
#                 self._cov = None
#             self.cells_size = self._data.shape[2]
#             self.len = self._data.shape[0]
#         self.perm = self.rand.permutation(self.cells_size)

#     def __getitem__(self, index):
#         perm = self.perm
#         x = self._data[index,:]
#         y = self._labels[index]
        
#         if self._lengths is None:
#             n_dists = 4
#             lengths = np.array([self.cells_size]*n_dists)
#         else:
#             lengths = self._lengths[index]
        
#         if not self._cov is None:
#             aux = self._cov[index]
#             return np.array(xs), np.array(ys), np.array(lengths), np.array(aux)
#             return_tuple= (x[:, perm, :], y, lengths, aux)
#         else:
# #             print(x[:5, :5, :5])
# #             print(y)
# #             print(lengths)
#             return_tuple =(x[:, perm, :], y, lengths)
        
#     def __len__(self):
#         return self.len


class SingleCellDataset(Dataset):
    def __init__(self, fname, split, random_state=0):
        self.fname = fname
        self.rand= np.random.RandomState(random_state)
        with h5py.File(self.fname,'r') as f:
            self._data = np.array(f[f'{split}_data'])
            self._labels = np.array(f[f'{split}_labels'])
            try:
                self._lengths = np.array(f[f'{split}_lengths'])
            except KeyError:
                self._lengths = None
            try:
                self._cov = np.array(f[f'{split}_covariates'])
            except KeyError:
                self._cov = None
                
            self.cells_size = self._data.shape[2]
            self.len = self._data.shape[0]
        self.perm = self.rand.permutation(self.cells_size)


    def __getitem__(self, index):
        perm = self.perm
        x = self._data[index,:]
        y = self._labels[index]
        if self._lengths is None:
            n_dists = 4
            lengths = np.array([self.cells_size]*n_dists)
        else:
            lengths = self._lengths[index]            
            
        if self._cov is not None:
            aux = self._cov[index]
            return_tuple= (x[:, perm, :], y, lengths, aux)
        else:
            return_tuple =(x[:, perm, :], y, lengths)
        
        return return_tuple
        
    def __len__(self):
        return self.len