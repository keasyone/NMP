import numpy as np
import torch
from torch.utils.data import Dataset
import os
import time
from typing import Tuple, Any

from utils.common import to_torch, check_nan

def normalize_data(data, axis, device, use_tbn):
    mean, std = data.mean(axis=axis), data.std(axis=axis)
    
    if use_tbn:
        for i in range(std.size):
            if std[i] < 1e-8:
                std[i] = 1.
    else:
        mean = np.zeros_like(mean)
        std = np.ones_like(std)
    
    normalized_data = (data - mean) / std
    return to_torch(normalized_data, device), mean, std

class NMPTrainDataset(Dataset):
    def __init__(self, dataset_id, config, flag, device):
        self.dataset_id = dataset_id
        self.device = device
        
        data_path = os.path.join(config.path.data_path, f'{flag.model.dataset}-{self.dataset_id}-dataset.npz')
        save_path = config.path.save_path

        try:
            data = np.load(data_path)
        except FileNotFoundError:
            print(f"데이터 파일을 찾을 수 없습니다: {data_path}")
        
        input_data = data['input']
        output_data = data['output']
        self.data_size = input_data.shape[0]
        
        input_nan = check_nan(input_data)
        output_nan = check_nan(output_data)
        
        if input_nan is not None:
            print(f'입력 데이터에 NaN 발견: {input_nan}')
        if output_nan is not None:
            print(f'출력 데이터에 NaN 발견: {output_nan}')

        self.input_data, x_mean, x_std = normalize_data(input_data, 0, device, flag.model.use_tbn)
        self.output_data, y_mean, y_std = normalize_data(output_data, 0, device, flag.model.use_tbn)
        
        self.x_mean = to_torch(x_mean, device)
        self.x_std = to_torch(x_std, device)
        self.y_mean = to_torch(y_mean, device)
        self.y_std = to_torch(y_std, device)
        
        norm_save_path = os.path.join(save_path, f'{dataset_id}-normalization.npz')
        np.savez(norm_save_path, Xmean=x_mean, Xstd=x_std, Ymean=y_mean, Ystd=y_std)
           
        indices = torch.arange(self.data_size, dtype=torch.float32).reshape(-1, 1).to(device)
        self.input_data = torch.cat((self.input_data, indices), dim=1)
    
        self.end_indices = data['end_indices'].astype(int)
        
        if flag.model.use_rotnet_loss and 'gt_rotnet' in data:
            self.gt_rotnet = to_torch(data['gt_rotnet'], device)
        
        self.cur_frame = to_torch(data['cur_frame'], device)
        self.gt_kj_pos = to_torch(data['gt_kj_pos'], device)

        self.offsets = config.dataset.fk_positions        
        self.constraints = to_torch(data['const'], device)        
    
    def __len__(self):
        return self.data_size
    
    def __getitem__(self, idx):
        input_item = self.input_data[idx]
        output_item = self.output_data[idx]
        return input_item, output_item

    def get_normalization_stats(self):
        return {
            'x_mean': self.x_mean,
            'x_std': self.x_std,
            'y_mean': self.y_mean,
            'y_std': self.y_std
        }

class ConstraintDataset(Dataset):
    def __init__(self, dataset: Any, test: bool = False):        
        device = dataset.output_data.device 
        
        # 기존 코드와 동일한 방식으로 indices 생성
        indices = torch.arange(len(dataset.output_data), dtype=torch.float32).reshape(-1,1).to(device)
        base_data = torch.cat((dataset.output_data[1:], indices[1:]), dim=1)
        
        # 기존 코드와 동일한 셔플링 방식
        shuffle_indices = torch.randperm(len(base_data))  # CPU에서 셔플
        if test:
            self.base_data = base_data  # 셔플 안함
        else:
            self.base_data = base_data[shuffle_indices]  # 셔플함
        
        self.const_data = dataset.constraints[1:] 

    def __len__(self) -> int:
        return len(self.base_data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.base_data[idx], self.const_data[idx]
        


