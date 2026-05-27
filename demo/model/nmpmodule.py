import numpy as np
import os, random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.optim as optim
import time
import json
import csv

import demo.model.network as network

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

class NMPModule(nn.Module):
    def __init__(self, config, flag, wb_path, device):
        super().__init__()
                 
        self.config = config
        self.flag = flag
        self.device = device

        self.mogen = MotionGenerator(config, flag, wb_path, device)
        self.conimp = ConstraintImposer(config, flag, wb_path, device)

    def predict(self, char, fc):
        ### Step 1: Motion Generator
        input_data = char.build_input(fc).unsqueeze(0)
        predict = self.mogen.forward(input_data).squeeze(0)
        char.parse_output(predict, fc+1)

        ### Step 2: Constraint Imposer
        imposed = self.conimp.constraint_imposing(char, fc, predict)
        char.post_processing(imposed, fc)

        char.update_context_motion_path(fc+1)

        return char.get_joint_positions()

class MotionGenerator(nn.Module):
    def __init__(self, config, flag, wb_path, device):
        super().__init__()
                 
        self.config = config
        self.flag = flag
        self.device = device
        
        self._init_networks()
        self.load(wb_path)
        
        self.rn_index_gating = network.get_rotnet_index_gating(self.config, self.flag.model.use_whole_speed_on_rngn_input)
        self.mogen_input_indices, self.rot_info_indices = get_mogen_rotinfo_indices(self.config)
            
    def _init_networks(self):
        # Rotation Network (Rotnet 모드에서만)
        if self.flag.model.mode == 'Rotnet':
            self._init_rotation_networks()
                    
        # Pose Network
        self._init_pose_networks()
        
    def _init_rotation_networks(self):
        self.rngn = network.Gating(
            self.config, self.flag, self.device, 
            self.config.model.rngn_input_size, self.config.model.hidden_size.rngn, self.config.model.num_experts
        )
        
        self.rn = network.PBMoE(
            self.config, self.flag, self.device,
            self.config.model.rn_input_size, self.config.model.hidden_size.rn, 
            self.config.model.rot_info_size, self.config.model.num_experts
        )
                
        self.rn_index_gating = network.get_rotnet_index_gating(self.config, self.flag.model.use_whole_speed_on_rngn_input)
        self.mogen_input_indices, self.rot_info_indices = get_mogen_rotinfo_indices(self.config)

    def _init_pose_networks(self):
        self.pngn = network.Gating(
            self.config, self.flag, self.device,
            self.config.model.pngn_input_size, self.config.model.hidden_size.pngn, self.config.model.num_experts
        )
        
        self.pn = network.PBMoE(
            self.config, self.flag, self.device,
            self.config.model.pn_input_size, self.config.model.hidden_size.pn, 
            self.config.model.output_size, self.config.model.num_experts
        )
    
        self.pn_index_gating = network.get_posenet_index_gating(self.config, self.flag.model.mode)
        
    def concat_rotation_info(self, x_data, rot_info):
        concat_data = torch.empty((x_data.shape[0], self.config.model.pn_input_size), device=self.device)
        
        concat_data[:, self.mogen_input_indices] = x_data
        concat_data[:, self.rot_info_indices] = rot_info
        
        return concat_data
        
    def forward(self, input_data):
        input_data = (input_data - self.Xmean) / self.Xstd

        """Forward pass"""
        if self.flag.model.mode == 'Rotnet':
            Y = self._forward_with_rotnet(input_data)

        else:
            Y = self._forward_pose_only(input_data)

        return Y * self.Ystd + self.Ymean

    def _forward_with_rotnet(self, input_data):
        rot_input = input_data[:, :self.config.model.rn_input_size]
        g_input = network.get_gating_input(self.config, input_data, self.rn_index_gating, self.device)
        bc = self.rngn(g_input)
        
        ws, bs = self.rn.blend_experts(bc, input_data.shape[0])
        rot_info = self.rn(rot_input, ws, bs)
    
        # Pose network 泥섎━
        input_data = self.concat_rotation_info(input_data, rot_info)
        return self._forward_pose_network(input_data)
    
    def _forward_pose_only(self, input_data):
        return self._forward_pose_network(input_data), None
    
    def _forward_pose_network(self, input_data):
        g_input = network.get_gating_input(self.config, input_data, self.pn_index_gating, self.device)
        bc = self.pngn(g_input)
        
        ws, bs = self.pn.blend_experts(bc, input_data.shape[0])
        prediction = self.pn(input_data, ws, bs)
    
        return prediction

    def _freeze(self):
        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()
            
    def load(self, wb_path=None):
        mean_std = ['Xmean', 'Xstd', 'Ymean', 'Ystd']
        norms = np.load(f'{wb_path}mogen-train-normalization.npz')
        for ms in mean_std:
            setattr(self, ms, to_torch(norms[ms], self.device))
            
        pretrained = torch.load(f'{wb_path}mogen_state.pth')
        mogen_state_dict = self.state_dict()
        filtered_state_dict = {k: v for k, v in pretrained.items() if k in mogen_state_dict}
        mogen_state_dict.update(filtered_state_dict)
        
        self.load_state_dict(mogen_state_dict)
        
        self._freeze()
        
        self.to(self.device)


class ConstraintImposer(nn.Module):
    def __init__(self, config, flag, wb_path, device):
        super().__init__()

        self.flag = flag
        self.config = config

        self.id = flag.model.conimp_model
        self.device = device

        self.ik_res = None

        channels_per_const = 3
        channels_per_rot = 6

        self.offsets = config.dataset.fk_positions

        self.input_size = (config.dataset.num_bits
                            + len(config.dataset.const_target) * channels_per_const
                            + config.dataset.num_joint * channels_per_rot)

        self.hidden_size = 256 # 128
        self.output_size = config.dataset.num_joint * channels_per_rot

        actv_func = nn.ReLU

        const_size = len(config.dataset.const_target)

        # for residual setting
        self.input_size += 3
        self.output_size += 1
            
        if flag.model.conimp_rootupdate:
            self.input_size += config.model.ru_channel
            self.output_size += config.model.ru_channel
                
        if self.id == 'MLP':
            # if flag.IK_BN:
            self.mlp = nn.Sequential(
                    nn.Linear(self.input_size, self.hidden_size),
                    actv_func(),
                    nn.BatchNorm1d(self.hidden_size),
                    nn.Linear(self.hidden_size, self.hidden_size),
                    actv_func(),
                    nn.BatchNorm1d(self.hidden_size),
                    nn.Linear(
                        self.hidden_size, self.output_size),  
                ).to(device)

        elif self.id in ['PBMOE', 'OBMOE']:
            pass  
            # self.gn_input_size = self.input_size
            # gn_hidden_size = 128
            
            # num_exp = const_size
            # self.gn = NET.IKN_Gating(device, 'gn', self.gn_input_size, gn_hidden_size, num_exp, config.model.layer, False, True)

            # if self.id == 'PBMOE':
            #     self.moe = network.PBMOE(device, 'moe', self.input_size, 256, self.output_size, config.model.layer, num_exp, False, True)
            # elif self.id == 'OBMOE':
            #     self.moe = network.OBMOE(device, 'moe', self.input_size, 256, self.output_size, config.model.layer, num_exp, False, True)

        elif self.id == 'EWSEM':  
            self.input_size = (config.dataset.num_bits
                                + const_size * channels_per_const
                                + config.dataset.num_joint * channels_per_rot)
            self.input_size += 3 
            if flag.model.conimp_rootupdate:
                self.input_size += config.model.ru_channel
                
            self.experts = nn.ModuleList([network.Expert(self.input_size, self.hidden_size, self.output_size) for _ in range(const_size)])

        self.load_wbs(wb_path)

        mean_std = ['Ymean', 'Ystd']
        norms = np.load(f'{wb_path}conimp-train-normalization.npz')
        for ms in mean_std:
            norm = to_torch(norms[ms], self.device)
            if not flag.model.use_contact_label: # and norm.shape[0] == self.normalization[ms].shape[0] + 2:
                mask = [a for a in range(201)] + [203, 204, 205, 206]
                norm = norm[mask]
            setattr(self, ms, norm)

        return 

    def load_wbs(self, wb_path):
        device = self.device

        pretrained = torch.load(f'{wb_path}conimp_state.pth')

        ikn_state_dict = self.state_dict()
        filtered_state_dict = {k: v for k, v in pretrained.items() if k in ikn_state_dict}
        ikn_state_dict.update(filtered_state_dict)
        
        self.load_state_dict(ikn_state_dict)
        
        if self.id in ['PBMOE', 'OBMOE']:
            self.gn.squeeze_bs()
        
        for param in self.parameters():
            param.requires_grad = False
        
        self.to(device)
        self.eval()

        return

    def forward(self, ci_bits, constraints, gened_pose):
        flag = self.flag; config = self.config

        const = ci_bits

        iknet_input = torch.cat(
                (
                    const,            # (B, j)
                    constraints,        # (B, num_const * chan_per_const)
                    gened_pose          # (B, 6 * num_joint)
                ),
                dim=-1,
            )

        if self.id == 'MLP':
            iknet_input = iknet_input.unsqueeze(0)
            ik_res = self.mlp(iknet_input).squeeze(0)
            
        elif self.id == 'PBMOE':
            gating_input = iknet_input
            
            BC = self.gn(gating_input)
            ws, bs = self.moe.blend_experts(BC)
            ik_res = self.moe(iknet_input, ws, bs) 
            
        elif self.id == 'OBMOE':
            gating_input = iknet_input
            
            BC = self.gn(gating_input)
            if True:
                ik_res = self.moe(iknet_input, BC, ci_bits) 
            else:
                ik_res = self.moe(iknet_input, BC) 
            
        elif self.id == 'EWSEM':
            experts = []            
                
            iknet_input = torch.cat(
                    (
                        ci_bits,            # (B, j)
                        constraints,        # (B, num_const * chan_per_const)
                        gened_pose          # (B, 6 * num_joint)
                    ),
                    dim=-1,
                )
            
            for i in range(len(config.dataset.const_target)):
                experts.append(self.experts[i](iknet_input))
            
            expert_outputs = torch.stack(experts, dim=1)
            # Weighted sum of experts' outputs 
            ik_res = torch.sum(ci_bits.unsqueeze(2) * expert_outputs, dim=1)   
            
        return ik_res

    def constraint_imposing(self, char, fc, mogen_predict):
        flag = self.flag; config = self.config
        
        Y = (mogen_predict - self.Ymean) / self.Ystd

        cur_const = char.smth_const_info[:, fc]
        ci_bits = torch.tensor(cur_const, dtype=torch.float32).to(self.device)
    
        constraints = char.get_constraints(fc)
    
        iknet_mask = config.model.fk_rot_mask
        iknet_mask = [0,1,2] + iknet_mask
        if flag.model.conimp_rootupdate:
            iknet_mask = iknet_mask + [len(self.Ymean) - i for i in range(config.model.ru_channel, 0, -1)]
        
        gened_pose = Y[iknet_mask]

        ik_res = self.forward(ci_bits.unsqueeze(0), constraints.unsqueeze(0), gened_pose.unsqueeze(0))

        ik_res = ik_res.squeeze(0)
        ik_res_rot = ik_res.clone()
    
        Y[1] += ik_res[0]
        ik_res_rot = ik_res_rot[1:]
        if flag.model.conimp_rootupdate:
            ik_res_rot = ik_res_rot[:-(config.model.ru_channel)]
            Y[-1] += ik_res[-1]
            Y[-2] += ik_res[-2]
            Y[-3] += ik_res[-3]
            Y[-4] += ik_res[-4]
        Y[config.model.fk_rot_mask] += ik_res_rot
        
        res = (Y * self.Ystd + self.Ymean)
        
        # self.prev_ci_bits = ci_bits

        return res