import numpy as np
from torch.utils.data import Dataset
import torch
import h5py



import numpy as np
from torch.utils.data import Dataset
import torch
import h5py

class SingleCellDataset(Dataset):
    def __init__(self, fname, split, random_state=0):
        self.fname = fname
        self.split = split
        self.rand = np.random.RandomState(random_state)
        self._file = None  # opened per worker, not here

        with h5py.File(self.fname, 'r') as f:
            self.len = f[f'{split}_data'].shape[0]
            self.cells_size = f[f'{split}_data'].shape[2]
            self.has_lengths = f'{split}_lengths' in f
            self.has_cov = f'{split}_covariates' in f

        self.perm = self.rand.permutation(self.cells_size)

    def _get_file(self):
        # Open file handle once per worker process
        if self._file is None:
            self._file = h5py.File(self.fname, 'r', swmr=True)  # swmr = single writer multiple readers
        return self._file

    def __getitem__(self, index):
        f = self._get_file()
        x       = f[f'{self.split}_data'][index]
        y       = f[f'{self.split}_labels'][index]
        lengths = f[f'{self.split}_lengths'][index] if self.has_lengths else \
                  np.array([self.cells_size] * 4)
        aux     = f[f'{self.split}_covariates'][index] if self.has_cov else None

        perm = self.perm
        if aux is not None:
            return x[:, perm, :], y, lengths, aux
        return x[:, perm, :], y, lengths

    def __len__(self):
        return self.len

    def __del__(self):
        if self._file is not None:
            self._file.close()
