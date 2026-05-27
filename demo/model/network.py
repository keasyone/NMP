import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# 상수 정의
VELOCITY_DIM = 3

class Network(nn.Module):
    """기본 네트워크 클래스"""
    
    def __init__(self, config, flag, device, input_size, hidden_size, output_size):
        super().__init__()
        self.config = config
        self.flag = flag
        self.device = device
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = config.model.layer
        self.activation = nn.ELU()
        
        if flag.model.use_bn:
            self.batch_norms = nn.ModuleList([
                nn.BatchNorm1d(hidden_size) for _ in range(config.model.layer - 1)
            ])
        
    def _create_layer_parameters(self, input_dim, output_dim, num_experts=None):
        if num_experts is not None:
            # MoE용 파라미터
            weight = nn.Parameter(torch.empty(num_experts, input_dim, output_dim, device=self.device), 
                requires_grad=False
            )
            bias = nn.Parameter(torch.empty(num_experts, output_dim, device=self.device), 
                requires_grad=False
            )
        else:
            # 일반 MLP용 파라미터
            weight = nn.Parameter(torch.empty(input_dim, output_dim, device=self.device), 
                requires_grad=False
            )
            bias = nn.Parameter(torch.empty(output_dim, device=self.device), 
                requires_grad=False
            )
        
        return weight, bias
      
class MLP(Network):
    def __init__(self, config, flag, device, input_size, hidden_size, output_size):
        super().__init__(config, flag, device, input_size, hidden_size, output_size)
        
        # 모든 레이어의 파라미터를 ParameterList로 통일
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        
        # 첫 번째 레이어
        w, b = self._create_layer_parameters(input_size, hidden_size)
        self.weights.append(w)
        self.biases.append(b)
        
        # 중간 레이어들
        for i in range(1, self.num_layers - 1):
            w, b = self._create_layer_parameters(hidden_size, hidden_size)
            self.weights.append(w)
            self.biases.append(b)
        
        # 마지막 레이어
        w, b = self._create_layer_parameters(hidden_size, output_size)
        self.weights.append(w)
        self.biases.append(b)

    def forward(self, x):
        # 중간 레이어들
        for i in range(self.num_layers - 1):
            x = x.matmul(self.weights[i]) + self.biases[i]
            
            if self.flag.model.use_bn:
                x = self.batch_norms[i](x)
            
            x = self.activation(x)
        
        # 마지막 레이어
        x = x.matmul(self.weights[-1]) + self.biases[-1]
        
        return x
        
class BaseMoE(Network):
    def __init__(self, config, flag, device, input_size, hidden_size, output_size, num_experts):
        super().__init__(config, flag, device, input_size, hidden_size, output_size)
        
        self.num_experts = num_experts
        
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        
        w, b = self._create_layer_parameters(input_size, hidden_size, num_experts)
        self.weights.append(w)
        self.biases.append(b)
        
        for i in range(1, self.num_layers - 1):
            w, b = self._create_layer_parameters(hidden_size, hidden_size, num_experts)
            self.weights.append(w)
            self.biases.append(b)
        
        w, b = self._create_layer_parameters(hidden_size, output_size, num_experts)
        self.weights.append(w)
        self.biases.append(b)

class PBMoE(BaseMoE):
    def __init__(self, config, flag, device, input_size, hidden_size, output_size, num_experts):
        super().__init__(config, flag, device, input_size, hidden_size, output_size, num_experts)
        
    def blend_experts(self, expert_weights, batch_size):
        blend_weights = []
        blend_biases = []
        
        for i in range(self.num_layers):
            bias = (expert_weights @ self.biases[i]).unsqueeze(1)
            blend_biases.append(bias)
            
            weight = self.weights[i].reshape(self.num_experts, -1)
            weight = (expert_weights @ weight).reshape(batch_size, -1, self.weights[i].shape[-1])
            blend_weights.append(weight)
        
        return blend_weights, blend_biases
        
    def forward(self, x, blend_weights, blend_biases):
        x = x.unsqueeze(1)
        
        for i in range(self.num_layers - 1):
            x = x.matmul(blend_weights[i]) + blend_biases[i]
            
            if self.flag.model.use_bn:
                x = self.batch_norms[i](x.squeeze(1)).unsqueeze(1)
            
            x = self.activation(x)
        
        x = x.matmul(blend_weights[-1]) + blend_biases[-1]
        x = x.squeeze(1)
        
        return x

class OBMoE(BaseMoE):
    def __init__(self, config, flag, device, input_size, hidden_size, output_size, num_experts):
        super().__init__(config, flag, device, input_size, hidden_size, output_size, num_experts)
        
        if flag.model.use_bn:
            self.batch_norms = nn.ModuleList([
                nn.ModuleList([nn.BatchNorm1d(hidden_size) for _ in range(self.num_experts)])
                for _ in range(config.model.layer - 1)
            ])
        
    def forward(self, x, expert_weights, ik_bits=None):
        expert_weights_expanded = expert_weights.unsqueeze(-1)
        outputs = torch.zeros(self.num_experts, x.shape[0], self.output_size).to(self.device)
        
        for expert_idx in range(self.num_experts):
            current_x = x.unsqueeze(1)  # (batch_size, 1, input_size)
            
            for layer_idx in range(self.num_layers - 1):
                current_x = current_x.matmul(self.weights[layer_idx][expert_idx]) + self.biases[layer_idx][expert_idx]
                if self.flag.model.use_bn:
                    current_x = self.batch_norms[layer_idx][expert_idx](current_x.squeeze(1)).unsqueeze(1)
                current_x = self.activation(current_x)
            
            current_x = current_x.matmul(self.weights[-1][expert_idx]) + self.biases[-1][expert_idx]
            outputs[expert_idx] = current_x.squeeze(1)  # (batch_size, output_size)
        
        outputs = outputs.permute(1, 0, 2)
        
        x = (outputs * expert_weights_expanded).sum(dim=1)
        
        return x

class Gating(MLP):
    def __init__(self, config, flag, device, input_size, hidden_size, output_size):
        super().__init__(config, flag, device, input_size, hidden_size, output_size)
        
    def forward(self, x):
        x = super().forward(x)  
        x = F.softmax(x, dim=1)  
        return x
    
def get_posenet_index_gating(config, mode):
    index_gating = []
    
    if mode == 'Rotnet':
        root_channel = config.model.pn_root_channel
        keytraj_channel = config.model.pn_keytraj_channel
    else:
        root_channel = config.model.root_channel
        keytraj_channel = config.model.keytraj_channel

    start_idx = root_channel * config.model.time_window
    for _ in range(config.dataset.num_keyjoint):
        start_idx += config.model.num_past * keytraj_channel
        for _ in range(config.model.num_future):
            index_gating.append(start_idx + config.model.keyjoint_vel_index)
            start_idx += keytraj_channel
    
    return index_gating

def get_rotnet_index_gating(config, use_whole_speed):
    index_gating = []
    
    root_channel = config.model.root_channel
    keytraj_channel = config.model.keytraj_channel

    start_idx = root_channel * config.model.time_window
    
    if use_whole_speed:
        for _ in range(config.dataset.num_keyjoint):
            for _ in range(config.model.time_window):
                index_gating.append(start_idx + VELOCITY_DIM)
                start_idx += keytraj_channel
    else:
        for _ in range(config.dataset.num_keyjoint):
            start_idx += config.model.num_past * keytraj_channel
            for _ in range(config.model.num_future):
                index_gating.append(start_idx + VELOCITY_DIM)
                start_idx += keytraj_channel
    
    return index_gating

def get_gating_input(config, input_data, index_gating, device):
    """Gating 입력 생성 함수 - index_gating 크기로 자동 결정"""
    input_size = len(index_gating)  # 자동으로 크기 결정
    
    gating_input = torch.empty((input_data.shape[0], input_size), device=device)
    
    for i in range(input_size):
        idx = index_gating[i]
        velocity = input_data[..., idx:idx+3]
        gating_input[:, i] = velocity.norm(dim=1)
    
    return gating_input

class Expert(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Expert, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
