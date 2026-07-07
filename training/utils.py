import torch
import random 

import numpy as np

from torch.utils.data import DataLoader


def get_data_loader(data, seed_worker,
                   generator, batch_size=64, shuffle=False,
                   num_workers=8, pin_memory=True,
                   drop_last=False):
     return DataLoader(data,batch_size=batch_size,
                        shuffle=shuffle,num_workers=num_workers,
                        pin_memory=pin_memory,drop_last=drop_last,
                        worker_init_fn=seed_worker,generator=generator)
        
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    
    # Reset h5 file handle so each worker opens its own
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None:
        dataset = worker_info.dataset
        if hasattr(dataset, '_file'):
            dataset._file = None
    
    
def get_splits_to_evaluate(evaluate, evaluate_only):
    to_check = evaluate_only if evaluate_only else evaluate
    splits = to_check.split(',')
    
    if 'all' in splits:
        evaluation = {'train':True, 
                      'test':True,
                      'val': True}  
    else:
        evaluation = {'train':False, 
                      'test':False,
                      'val': False}
        
    for s in splits:
        evaluation[s] = True 
        
    if not np.any(list(evaluation.values())):
        raise ValueError("--evaluate or --evaluate_only incorrectly"
                         "specified data splits to evaluate on.")
    return evaluation         