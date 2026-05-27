import numpy as np
import os, random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.optim as optim
import csv

from training.MotionDataset import NMPTrainDataset
import training.Network as network

from utils.common import clear_directory_files, to_torch

def get_mogen_rotinfo_indices(config):
    mogen_input_indices = [None] * config.model.input_size
    rot_info_indices = [None] * config.model.rot_info_size
    start_idx = 0
    x_idx = 0
    r_idx = 0
    
    for i in range(config.model.time_window):
        mogen_input_indices[x_idx:x_idx+3] = list(range(start_idx, start_idx+3))
        rot_info_indices[r_idx:r_idx+2] = list(range(start_idx+3, start_idx+5))
        mogen_input_indices[x_idx+3:x_idx+6] = list(range(start_idx+5, start_idx+8))
        
        start_idx += config.model.root_channel + config.model.root_rot_channel
        x_idx += config.model.root_channel
        r_idx += config.model.root_rot_channel
    
    for i in range(config.dataset.num_keyjoint):
        for j in range(config.model.time_window):
            mogen_input_indices[x_idx:x_idx+3] = list(range(start_idx, start_idx+3))
            rot_info_indices[r_idx:r_idx+6] = list(range(start_idx+3, start_idx+9))
            mogen_input_indices[x_idx+3:x_idx+6] = list(range(start_idx+9, start_idx+12))
            
            start_idx += config.model.keytraj_channel + config.model.keytraj_rot_channel
            x_idx += config.model.keytraj_channel
            r_idx += config.model.keytraj_rot_channel
        
        mogen_input_indices[x_idx:] = list(range(start_idx, config.model.pn_input_size))

    return mogen_input_indices, rot_info_indices

class MotionGenerator(nn.Module):
    def __init__(self, config, flag, device, rng):
        super().__init__()
                 
        self.config = config
        self.flag = flag
        
        # 로깅 설정
        self.log_data = {
            'epoch': [],
            'mogen_loss': [],
            'rotnet_loss': []
        }
        self.log_file = f'{self.config.path.save_path}/training_log.csv'
        
        # Dataset 설정
        self.dataset = NMPTrainDataset('mogen-train', config, flag, device)
        self.dataloader = DataLoader(self.dataset, config.training.batch_size, shuffle=True)
        self.device = device
        self.rng = rng
    
        # 정규화 파라미터 로드
        self._load_normalization_params()
        
        # 네트워크 초기화
        self._init_networks()
        
        # 훈련 설정
        self._init_training_params()
        
    def _load_normalization_params(self):
        norms = np.load(f'{self.config.path.save_path}/mogen-train-normalization.npz')
        self.Xmean = norms['Xmean']
        self.Xstd = norms['Xstd']
        self.Ymean = norms['Ymean']
        self.Ystd = norms['Ystd']
        
    def _init_networks(self):
        # 시드 고정 옵션이 활성화된 경우 PyTorch 시드 설정
        if self.flag.fix_random_seed:
            torch.manual_seed(12347)
            torch.cuda.manual_seed(12347)
            torch.cuda.manual_seed_all(12347)
        
        # Rotation Network (Rotnet 모드에서만)
        if self.flag.model.mode == 'Rotnet':
            self._init_rotation_networks()
                    
        # Pose Network
        self._init_pose_networks()

    def _init_rotation_networks(self):
        self.rngn = network.Gating(
            self.config, self.flag, self.rng, self.device, 
            self.config.model.rngn_input_size, self.config.model.hidden_size.rngn, self.config.model.num_experts
        )
        
        self.rn = network.PBMoE(
            self.config, self.flag, self.rng, self.device,
            self.config.model.rn_input_size, self.config.model.hidden_size.rn, 
            self.config.model.rot_info_size, self.config.model.num_experts
        )
                
        self.rn_index_gating = network.get_rotnet_index_gating(self.config, self.flag.model.use_whole_speed_on_rngn_input)
        self.mogen_input_indices, self.rot_info_indices = get_mogen_rotinfo_indices(self.config)

    def _init_pose_networks(self):
        self.pngn = network.Gating(
            self.config, self.flag, self.rng, self.device,
            self.config.model.pngn_input_size, self.config.model.hidden_size.pngn, self.config.model.num_experts
        )
        
        self.pn = network.PBMoE(
            self.config, self.flag, self.rng, self.device,
            self.config.model.pn_input_size, self.config.model.hidden_size.pn, 
            self.config.model.output_size, self.config.model.num_experts
        )
    
        self.pn_index_gating = network.get_posenet_index_gating(self.config, self.flag.model.mode)
        
    def _init_training_params(self):
        self.init_epoch = 0
        self.total_batch = int(self.dataset.data_size / self.config.training.batch_size) + 1
        
        self.optimizer = optim.AdamW(
            self.parameters(), 
            lr=self.config.training.learning_rate.initial, 
            weight_decay=self.config.training.weight_decay
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, self.config.training.te, self.config.training.tmult
        )
        self.criterion = nn.MSELoss()
            
    def concat_rotation_info(self, x_data, rot_info):
        concat_data = torch.empty((x_data.shape[0], self.config.model.pn_input_size), device=self.device)
        
        concat_data[:, self.mogen_input_indices] = x_data
        concat_data[:, self.rot_info_indices] = rot_info
        
        return concat_data
        
    def forward(self, input_data, gt_rotnet=None):
        """Forward pass"""
        if self.flag.model.mode == 'Rotnet':
            return self._forward_with_rotnet(input_data, gt_rotnet)
        else:
            return self._forward_pose_only(input_data)
            
    def _forward_with_rotnet(self, input_data, gt_rotnet=None):
        rot_input = input_data[:, :self.config.model.rn_input_size]
        g_input = network.get_gating_input(self.config, input_data, self.rn_index_gating, self.device)
        bc = self.rngn(g_input)
        
        ws, bs = self.rn.blend_experts(bc, input_data.shape[0])
        rot_info = self.rn(rot_input, ws, bs)
    
        # Loss 계산
        rotnet_loss = self.criterion(rot_info, gt_rotnet) if gt_rotnet is not None else None
        
        # Pose network 
        input_data = self.concat_rotation_info(input_data, rot_info)
        return self._forward_pose_network(input_data), rotnet_loss
    
    def _forward_pose_only(self, input_data):
        return self._forward_pose_network(input_data), None
    
    def _forward_pose_network(self, input_data):
        g_input = network.get_gating_input(self.config, input_data, self.pn_index_gating, self.device)
        bc = self.pngn(g_input)
        
        ws, bs = self.pn.blend_experts(bc, input_data.shape[0])
        prediction = self.pn(input_data, ws, bs)
    
        return prediction
        
    def train_gen(self):
        print(f'Training Motion Generator with {self.config.training.epochs} epochs')
        self._prepare_training()
        
        for epoch in range(self.init_epoch, self.config.training.epochs):
            print(f'Epoch: {epoch+1} / {self.config.training.epochs}')
            epoch_losses = self._train_epoch(epoch)
        
            self.scheduler.step()
            self._log_epoch_results(epoch, epoch_losses)
            
        self._save_model()
        
    def _prepare_training(self):
        clear_directory_files(self.config.path.save_path, '.pth')
        
    def _train_epoch(self, epoch):
        losses = {
            'rotnet': 0.0,
            'mogen': 0.0
        }
        
        for x_data, y_data in self.dataloader:
            batch_losses = self._train_batch(x_data, y_data, epoch)
            
            # Loss 누적
            for key, loss in batch_losses.items():
                if loss is not None:
                    losses[key] += loss.item() / self.total_batch
                    
        return losses

    def _train_batch(self, x_data, y_data, epoch):
        input_data = x_data[:, :-1]
        batch_indices = x_data[:, -1].long().to(self.device)
        output_data = y_data

        # Forward pass
        if self.flag.model.use_rotnet_loss:
            prediction, rotnet_loss = self.forward(input_data, gt_rotnet=self.dataset.gt_rotnet[batch_indices])
        else:
            prediction, rotnet_loss = self.forward(input_data)
        
        # Loss 계산
        mogen_loss = F.mse_loss(prediction, output_data)
        
        losses = {'mogen': mogen_loss}
        if self.flag.model.use_rotnet_loss and rotnet_loss is not None:
            losses['rotnet'] = rotnet_loss
        
        # Backward pass
        self.optimizer.zero_grad()
        if self.flag.model.use_rotnet_loss and rotnet_loss is not None:
            rotnet_loss.backward(retain_graph=True)
        mogen_loss.backward()
        self.optimizer.step()
        
        return losses
    
    def _log_epoch_results(self, epoch, losses):
        # Epoch별 평균 loss 출력
        if self.flag.model.use_rotnet_loss:
            print(f'Epoch {epoch+1} - avg rotnet loss: {losses["rotnet"]:.6f}')
        print(f'Epoch {epoch+1} - avg mogen loss: {losses["mogen"]:.6f}')
        print('-' * 36)
        
        self.log_data['mogen_loss'].append(losses['mogen'])
        if self.flag.model.use_rotnet_loss:
            self.log_data['rotnet_loss'].append(losses['rotnet'])
        else:
            self.log_data['rotnet_loss'].append(None)
        
    def _save_model(self):
        torch.save(self.state_dict(), f'{self.config.path.save_path}/mogen_state.pth')
        
    def freeze(self):
        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()
            
    def load(self, wb_path=None):
        mean_std = ['Xmean', 'Xstd', 'Ymean', 'Ystd']
        norms = np.load(f'{wb_path}normalization.npz')
        for ms in mean_std:
            setattr(self, ms, to_torch(norms[ms], self.device))
            
        pretrained = torch.load(f'{wb_path}state.pth')
        mogen_state_dict = self.state_dict()
        filtered_state_dict = {k: v for k, v in pretrained.items() if k in mogen_state_dict}
        mogen_state_dict.update(filtered_state_dict)
        
        self.load_state_dict(mogen_state_dict)
        
        self.freeze()
        
        self.to(self.device)
                               
    def _save_log_to_csv(self):
        try:
            with open(self.log_file, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = ['epoch', 'mogen_loss', 'rotnet_loss']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                writer.writeheader()
                for i in range(len(self.log_data['epoch'])):
                    writer.writerow({
                        'epoch': self.log_data['epoch'][i],
                        'mogen_loss': self.log_data['mogen_loss'][i],
                        'rotnet_loss': self.log_data['rotnet_loss'][i]
                    })
        except Exception as e:
            print(f"cannot save log to csv: {e}")

def plot_training_log(log_file_path, save_plot=True):
    try:
        import matplotlib.pyplot as plt
        
        # CSV 파일 읽기
        epochs = []
        mogen_losses = []
        rotnet_losses = []
        learning_rates = []
        
        with open(log_file_path, 'r', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                epochs.append(int(row['epoch']))
                mogen_losses.append(float(row['mogen_loss']))
                rotnet_losses.append(float(row['rotnet_loss']) if row['rotnet_loss'] != 'None' else None)
                learning_rates.append(float(row['learning_rate']))
        
        # 그래프 생성
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Loss 그래프
        ax1.plot(epochs, mogen_losses, 'b-', label='Mogen Loss', linewidth=2)
        if any(loss is not None for loss in rotnet_losses):
            valid_rotnet = [(e, l) for e, l in zip(epochs, rotnet_losses) if l is not None]
            if valid_rotnet:
                rotnet_epochs, rotnet_losses_valid = zip(*valid_rotnet)
                ax1.plot(rotnet_epochs, rotnet_losses_valid, 'r-', label='Rotnet Loss', linewidth=2)
        
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Learning Rate 그래프
        ax2.plot(epochs, learning_rates, 'g-', label='Learning Rate', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Learning Rate')
        ax2.set_title('Learning Rate Schedule')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plot_path = log_file_path.replace('.csv', '_plot.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"그래프가 저장되었습니다: {plot_path}")
        
        plt.show()
        
    except ImportError:
        print("matplotlib가 설치되어 있지 않습니다. pip install matplotlib로 설치해주세요.")
    except Exception as e:
        print(f"그래프 생성 중 오류: {e}")

