import numpy as np
import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from typing import Optional, Tuple, List, Dict, Any, Union
import csv
import time

from training.Network import Gating, OBMoE, PBMoE
from training.MotionDataset import NMPTrainDataset, ConstraintDataset
from training.losses import MSE_FK
from utils.common import clear_directory

# Constants
CHANNELS_PER_CONST = 3
CHANNELS_PER_ROT = 6
CHANNELS_CHAR_POS = 3
CHANNELS_CHAR_POS_Y = 1
CHANNELS_RU_Y = 1

class Expert(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class ConstImposer(nn.Module):    
    def __init__(self, config: Any, flag: Any, device: torch.device):
        super().__init__()

        self.config = config
        self.flag = flag
        self.dataset = NMPTrainDataset('conimp-train', config, flag, device)
        self.device = device
        
        # Initialize dataloader
        indices = list(range(len(self.dataset) - 1))
        subset = Subset(self.dataset, indices)
        self.dataloader = DataLoader(subset, config.training.batch_size, shuffle=False)
        self.total_batch = int(self.dataset.data_size / config.training.batch_size) + 1
        
        self.ci_res = None
        
        # Initialize logging
        self._init_logging()
        
        # Configuration constants
        self.offsets = config.dataset.fk_positions
        
        # Calculate input and output sizes
        self._calculate_sizes()
        
        # Initialize loss function
        self.loss = MSE_FK(config, flag, self.offsets, self.dataset.y_mean, self.dataset.y_std, device).to(device)

    def _init_logging(self) -> None:
        """Initialize logging configuration."""
        self.log_data = {
            'epoch': [],
            'ee_loss': [],
            'pp_loss': [],
            'rt_loss': [],
            'ci_loss': []
        }
        self.log_file = f'{self.config.path.save_path}/conimp_training_log.csv'

    def _calculate_sizes(self) -> None:
        """Calculate input and output sizes based on configuration."""
        self.input_size = (self.config.dataset.num_bits + 
                          len(self.config.dataset.const_target) * CHANNELS_PER_CONST + 
                          self.config.dataset.num_joint * CHANNELS_PER_ROT)
        self.hidden_size = self.config.const_imposer.hidden_size
        self.output_size = self.config.dataset.num_joint * CHANNELS_PER_ROT
        
        # Adjust sizes for root update variants
        if self.flag.model.conimp_rootupdate:
            self.input_size += CHANNELS_CHAR_POS + self.config.model.ru_channel
            self.output_size += CHANNELS_CHAR_POS_Y + self.config.model.ru_channel
        
        print(self.input_size, self.output_size)

    def train_model(self) -> None:
        """Main training loop."""
        print("Starting constraint imposer training")

        clear_directory(f'{self.config.path.save_path}/ci', '.pth')

        # Set probability for constraint bits
        prob_one = (self.config.const_imposer.ewsem_prob_one 
                   if self.flag.model.conimp_model == 'EWSEM' 
                   else self.config.const_imposer.default_prob_one)

        # Create dataset and dataloader
        constraint_dataset = ConstraintDataset(self.dataset)
        self.dataloader = DataLoader(constraint_dataset, batch_size=self.config.training.batch_size, shuffle=False)

        # Training loop
        for epoch in range(self.config.training.epochs):
            losses = self._train_epoch(epoch, constraint_dataset, prob_one)
            self.scheduler.step()
            
            # Log epoch results
            self._log_epoch_results(epoch, losses)
            
        # Save trained weights
        torch.save(self.state_dict(), f'{self.config.path.save_path}/conimp_state.pth')
        self.eval()
        
        # Create test set
        test_set = self._create_test_set(constraint_dataset, prob_one)
        torch.save(test_set, f'{self.config.path.save_path}/conimp-code_test.pt')
        
        print("Training completed successfully")

    def _train_epoch(self, epoch: int, constraint_dataset: ConstraintDataset, prob_one: float) -> Dict[str, float]:
        """Train for one epoch."""
        print(f"Training epoch {epoch+1}/{self.config.training.epochs}")
        
        losses = {
            'ee': 0.0,
            'pp': 0.0,
            'rt': 0.0,
            'ci': 0.0
        }

        for base_data, const_data in self.dataloader:
            # Prepare data
            training_data = self._prepare_training_data(base_data, const_data)
            
            # Generate constraint bits
            const_bits = self._generate_constraint_bits(base_data.shape[0], prob_one)
            
            # Forward pass
            ci_res = self.forward(const_bits, const_data, training_data['base_pose'])
            
            # Backward pass
            self.optimizer.zero_grad()
            loss_ee, loss_pp, loss_rt = self.loss.sep_forward_ci(
                training_data['ci_cur_frame'], ci_res, training_data['cur_frame'], 
                training_data['base_pose'], training_data['base_rt_pos'], 
                const_data, const_bits
            )
            
            # Compute total loss and backward
            loss_ci = self._compute_total_loss(loss_ee, loss_pp, loss_rt)
            loss_ci.backward()
            self.optimizer.step()
            
            # Accumulate losses
            self._accumulate_losses(losses, loss_ee, loss_pp, loss_rt, loss_ci)
        
        return losses

    def _prepare_training_data(self, base_data: torch.Tensor, const_data: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Prepare training data for the model."""
        input_data = base_data[:, :-1]
        base_indices = base_data[:, -1].long().to(self.device)
        prev_base_indices = base_indices - 1
        cur_frame = self.dataset.cur_frame[base_indices].reshape(-1, 4, 4)
        
        # Prepare base pose
        base_pose = input_data[:, self.config.model.output_rot_mask] 
        
        if self.flag.model.conimp_rootupdate:
            base_pose = torch.cat([
                input_data[:, :3], 
                base_pose, 
                input_data[:, -self.config.model.ru_channel:]
            ], dim=-1)
        
        base_rt_pos = input_data[:, :3] * self.dataset.y_std[:3] + self.dataset.y_mean[:3]
        ci_cur_frame = self.dataset.cur_frame[prev_base_indices].reshape(-1, 4, 4)
        
        return {
            'input_data': input_data,
            'base_indices': base_indices,
            'prev_base_indices': prev_base_indices,
            'cur_frame': cur_frame,
            'base_pose': base_pose,
            'base_rt_pos': base_rt_pos,
            'ci_cur_frame': ci_cur_frame
        }

    def _generate_constraint_bits(self, batch_size: int, prob_one: float) -> torch.Tensor:
        """Generate constraint bits with specified probability."""
        torch.manual_seed(self.config.training.random_seed)
        const_bits = torch.bernoulli(torch.full((batch_size, self.config.dataset.num_bits), prob_one)).to(self.device)
        
        # Ensure no all-zero constraint bits for EWSEM
        if self.flag.model.conimp_model == 'EWSEM':
            all_zeros = torch.all(const_bits == 0, dim=1)
            if all_zeros.any():
                zero_to_one = torch.randint(0, self.config.dataset.num_bits, (all_zeros.sum(), ))
                const_bits[all_zeros, zero_to_one] = 1
        
        return const_bits

    def _accumulate_losses(self, losses: Dict[str, float], loss_ee: torch.Tensor, 
                          loss_pp: torch.Tensor, loss_rt: torch.Tensor, loss_ci: torch.Tensor) -> None:
        """Accumulate losses for epoch statistics."""
        losses['ee'] += (self.config.const_imposer.ee_loss_weight * loss_ee).item() / self.total_batch
        losses['pp'] += loss_pp.item() / self.total_batch
        losses['rt'] += (self.config.const_imposer.rt_loss_weight * loss_rt).item() / self.total_batch
        losses['ci'] += loss_ci.item() / self.total_batch

    def _compute_total_loss(self, loss_ee: torch.Tensor, loss_pp: torch.Tensor, loss_rt: torch.Tensor) -> torch.Tensor:
        """Compute total loss from individual loss components."""
        total_loss = (self.config.const_imposer.ee_loss_weight * loss_ee + 
                     self.config.const_imposer.pp_loss_weight * loss_pp)
        
        if self.flag.model.conimp_rootupdate:
            total_loss += self.config.const_imposer.rt_loss_weight * loss_rt
        
        return total_loss

    def _log_epoch_results(self, epoch: int, losses: Dict[str, float]) -> None:
        """Log epoch training results."""
        # Print epoch results
        print(f'Epoch {epoch+1} - avg error constraint: {losses["ee"]:.6f}')
        print(f'Epoch {epoch+1} - avg error pose preserve: {losses["pp"]:.6f}')
        print(f'Epoch {epoch+1} - avg error rt: {losses["rt"]:.6f}')
        print(f'Epoch {epoch+1} - avg error Conimp: {losses["ci"]:.6f}')
        print('-' * 36)
        
        # Store epoch data
        self.log_data['epoch'].append(epoch)
        self.log_data['ee_loss'].append(losses['ee'])
        self.log_data['pp_loss'].append(losses['pp'])
        self.log_data['rt_loss'].append(losses['rt'])
        self.log_data['ci_loss'].append(losses['ci'])
        
        # Save to CSV
        self._save_log_to_csv()
    
    def _save_log_to_csv(self) -> None:
        """Save training log to CSV file efficiently."""
        # Prepare data for writing
        rows = [['epoch', 'ee_loss', 'pp_loss', 'rt_loss', 'ci_loss']]
        for i in range(len(self.log_data['epoch'])):
            rows.append([
                self.log_data['epoch'][i],
                self.log_data['ee_loss'][i],
                self.log_data['pp_loss'][i],
                self.log_data['rt_loss'][i],
                self.log_data['ci_loss'][i]
            ])
        
        # Write all data at once
        with open(self.log_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerows(rows)
 
    def _create_test_set(self, constraint_dataset: ConstraintDataset, prob_one: float) -> List[Dict]:
        """Create test set for evaluation."""
        print("Creating test set...")
        
        # Select a random sample
        # base_data, const = random.choice(constraint_dataset)
        base_data, const = constraint_dataset[47]
        
        # Prepare batch data
        base_data_batch = base_data.unsqueeze(0)
        const_batch = const.unsqueeze(0)
        
        training_data = self._prepare_training_data(base_data_batch, const_batch)
        const_bits = self._generate_constraint_bits(1, prob_one)
        
        # Forward pass
        if self.flag.model.conimp_model != 'EWSEM':
            out_data, BC = self.forward(const_bits, const_batch, training_data['base_pose'], return_gating=True)
            io_set = {
                'input': (const_bits, const_batch, training_data['base_pose']),
                'output': out_data,
                'BC': BC
            }
        else:
            out_data = self.forward(const_bits, const_batch, training_data['base_pose'])
            io_set = {
                'input': (const_bits, const_batch, training_data['base_pose']),
                'output': out_data
            }
        
        return [io_set]

    def _init_optimizer_and_scheduler(self, parameters: List[torch.nn.Parameter]) -> None:
        """Initialize optimizer and scheduler with given parameters."""
        self.optimizer = torch.optim.AdamW(parameters, self.config.training.learning_rate.initial)
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, self.config.training.te, self.config.training.tmult
        )

class ConstImposer_EWSEM(ConstImposer):    
    def __init__(self, config: Any, flag: Any, device: torch.device):
        super().__init__(config, flag, device)

        # Recalculate input size based on configuration
        self.input_size = (config.dataset.num_bits + 
                            len(config.dataset.const_target) * CHANNELS_PER_CONST + 
                            config.dataset.num_joint * CHANNELS_PER_ROT)

        if flag.model.conimp_rootupdate:
            self.input_size += CHANNELS_CHAR_POS + config.model.ru_channel

        # Create expert networks
        self.experts = nn.ModuleList([
            Expert(self.input_size, self.hidden_size, self.output_size) 
            for _ in range(len(config.dataset.const_target))
        ])

        # Initialize optimizer and scheduler
        self._init_optimizer_and_scheduler(list(self.experts.parameters()))

    def forward(self, ci_bits: torch.Tensor, constraints: torch.Tensor, 
                gened_pose: torch.Tensor, return_gating: bool = False) -> torch.Tensor:
        """Forward pass for EWSEM constraint imposer."""
        experts = []       
        
        # Prepare input based on configuration
        ci_input = torch.cat((ci_bits, constraints, gened_pose), dim=-1)
             
        for i in range(self.config.dataset.num_bits):
            experts.append(self.experts[i](ci_input))
        
        expert_outputs = torch.stack(experts, dim=1)
    
        # Weighted sum of experts' outputs
        ci_res = torch.sum(ci_bits.unsqueeze(2) * expert_outputs, dim=1)
    
        return ci_res
    
class ConstImposer_MLP(ConstImposer):
    def __init__(self, config: Any, flag: Any, device: torch.device):
        super().__init__(config, flag, device)

        # Create MLP network
        self.ci_net = nn.Sequential(
            nn.Linear(self.input_size, self.hidden_size),
            nn.ReLU(),
            nn.BatchNorm1d(self.hidden_size),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.BatchNorm1d(self.hidden_size),
            nn.Linear(self.hidden_size, self.output_size),  
        ).to(device)
        
        # Initialize optimizer and scheduler
        self._init_optimizer_and_scheduler(list(self.ci_net.parameters()))

    def forward(self, ci_bits: torch.Tensor, constraints: torch.Tensor, 
                gened_pose: torch.Tensor, return_gating: bool = False) -> torch.Tensor:
        """Forward pass for MLP constraint imposer."""
        ci_input = torch.cat((ci_bits, constraints, gened_pose), dim=-1)
        ci_res = self.ci_net(ci_input)
        self.ci_res = ci_res

        return ci_res

class ConstImposer_MOE(ConstImposer):
    def __init__(self, config: Any, flag: Any, device: torch.device):
        super().__init__(config, flag, device)

        rng = np.random.RandomState(self.config.training.random_seed)

        self.num_experts = self.config.const_imposer.num_experts
        self.gn_input_size = self.input_size
        self.gn_hidden_size = self.config.const_imposer.gn_hidden_size
        
        # Create gating network
        self.gn = Gating(
            config, flag, rng, device, 
            self.gn_input_size, self.gn_hidden_size, self.num_experts
        )
        
        # Create MoE network based on configuration
        if flag.model.conimp_model == 'OBMOE':
            self.moe = OBMoE(
                config, flag, rng, device, 
                self.input_size, self.hidden_size, self.output_size, self.num_experts
            )
        else:
            flag.model.BN = False
            self.moe = PBMoE(
                config, flag, rng, device, 
                self.input_size, self.hidden_size, self.output_size, self.num_experts
            )

        self.gn.to(device)
        self.moe.to(device)

        # Initialize optimizer and scheduler
        self._init_optimizer_and_scheduler(list(self.gn.parameters()) + list(self.moe.parameters()))

    def forward(self, ci_bits: torch.Tensor, constraints: torch.Tensor, 
                gened_pose: torch.Tensor, return_gating: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:        
        """Forward pass for MoE constraint imposer."""
        # Prepare inputs
        ci_input = torch.cat((ci_bits, constraints, gened_pose), dim=-1)
        gating_input = torch.cat((ci_bits, constraints, gened_pose), dim=-1)

        # Get gating coefficients
        BC = self.gn(gating_input)
        
        # Apply MoE based on configuration
        if self.flag.model.conimp_model == 'PBMOE':
            ws, bs = self.moe.blend_experts(BC, ci_bits.shape[0])
            ci_res = self.moe(ci_input, ws, bs)
        elif self.flag.model.conimp_model == 'OBMOE':
            ci_res = self.moe(ci_input, BC)
        else:
            raise ValueError(f"Unknown ci_model: {self.flag.model.conimp_model}")
        
        self.ci_res = ci_res
        
        if return_gating:
            return ci_res, BC
        return ci_res
