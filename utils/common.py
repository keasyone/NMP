"""
Utility functions for neural motion processing.
Refactored version with type hints, docstrings, and improved logic.
"""

import numpy as np
import torch
import torch.nn as nn
import os
from typing import Union, List, Tuple, Optional, Any
from pathlib import Path

class DotDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key, value):
        self[key] = value
        
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for k, v in self.items():
            if isinstance(v, dict):
                self[k] = DotDict(v)

def compare_tensors(tensor1, tensor2, name1, name2, tolerance=1e-6):
    print(f"    📏 {name1}: {tensor1.shape}")
    print(f"    📏 {name2}: {tensor2.shape}")
    
    # 2) 크기가 다르면 비교하지 않음
    if tensor1.shape != tensor2.shape:
        print(f"    ❌ 크기가 다름 - 비교 생략")
        return False
    
    # 3) 크기가 동일할 경우 수치 비교
    if torch.allclose(tensor1, tensor2, atol=tolerance):
        print(f"    ✅ 동일함")
        return True
    else:
        diff = torch.abs(tensor1 - tensor2)
        max_diff = torch.max(diff).item()
        mean_diff = torch.mean(diff).item()
        print(f"    ❌ 다름 (max_diff: {max_diff:.6f}, mean_diff: {mean_diff:.6f})")
        return False

def load_binary_data(bin_path: Union[str, Path], dtype: np.dtype = np.float32, device: Optional[torch.device] = None) -> Union[np.ndarray, torch.Tensor]:
    with open(bin_path, 'rb') as f:
        data = np.fromfile(f, dtype=dtype)
    
    if device is not None:
        return torch.from_numpy(data).float().to(device)
    return data

def update_linear_schedule(epoch: int, total_epochs: int, init_lr: float, final_lr: float) -> float:
    return init_lr - (init_lr - final_lr) * epoch / total_epochs

def clear_directory_files(dir_path: Union[str, Path], postfix: str) -> None:
    dir_path = Path(dir_path)
    for file_path in dir_path.glob(f"*{postfix}"):
        file_path.unlink()

def clear_directory(dir_path: Union[str, Path], postfix: str) -> None:
    """Clear directory of files with specific postfix. Alias for clear_directory_files."""
    clear_directory_files(dir_path, postfix)

def remove_file_if_exists(filepath: Union[str, Path]) -> None:
    filepath = Path(filepath)
    if filepath.exists():
        filepath.unlink()

def euler_rotation(theta: np.ndarray, axis: str) -> np.ndarray:
    mat = np.eye(4)
    rot = rotation_from_angles(theta, axis)
    mat[:3, :3] = rot
    return mat

def get_distance_from_position_sequence(position_seq: np.ndarray) -> np.ndarray:
    return np.diff(position_seq, axis=0, prepend=position_seq[:1])

def get_diff_from_velocity_sequence(velocity_seq: np.ndarray) -> np.ndarray:
    return np.diff(velocity_seq, axis=0, prepend=velocity_seq[:1])

# Rotation matrix generation functions (from mgen)
def _generate_matrix_XZX(c1: float, c2: float, c3: float, s1: float, s2: float, s3: float) -> np.ndarray:
    """Generate XZX rotation matrix."""
    return np.array([
        [c2, -c3*s2, s2*s3],
        [c1*s2, c1*c2*c3 - s1*s3, -c3*s1 - c1*c2*s3],
        [s1*s2, c1*s3 + c2*c3*s1, c1*c3 - c2*s1*s3]
    ])

def _generate_matrix_XYX(c1: float, c2: float, c3: float, s1: float, s2: float, s3: float) -> np.ndarray:
    """Generate XYX rotation matrix."""
    return np.array([
        [c2, s2*s3, c3*s2],
        [s1*s2, c1*c3 - c2*s1*s3, -c1*s3 - c2*c3*s1],
        [-c1*s2, c3*s1 + c1*c2*s3, c1*c2*c3 - s1*s3]
    ])

def _generate_matrix_YXY(c1: float, c2: float, c3: float, s1: float, s2: float, s3: float) -> np.ndarray:
    """Generate YXY rotation matrix."""
    return np.array([
        [c1*c3 - c2*s1*s3, s1*s2, c1*s3 + c2*c3*s1],
        [s2*s3, c2, -c3*s2],
        [-c3*s1 - c1*c2*s3, c1*s2, c1*c2*c3 - s1*s3]
    ])

def _generate_matrix_YZY(c1: float, c2: float, c3: float, s1: float, s2: float, s3: float) -> np.ndarray:
    """Generate YZY rotation matrix."""
    return np.array([
        [c1*c2*c3 - s1*s3, -c1*s2, c3*s1 + c1*c2*s3],
        [c3*s2, c2, s2*s3],
        [-c1*s3 - c2*c3*s1, s1*s2, c1*c3 - c2*s1*s3]
    ])

def _generate_matrix_ZYZ(c1: float, c2: float, c3: float, s1: float, s2: float, s3: float) -> np.ndarray:
    """Generate ZYZ rotation matrix."""
    return np.array([
        [c1*c2*c3 - s1*s3, -c3*s1 - c1*c2*s3, c1*s2],
        [c1*s3 + c2*c3*s1, c1*c3 - c2*s1*s3, s1*s2],
        [-c3*s2, s2*s3, c2]
    ])

def _generate_matrix_ZXZ(c1: float, c2: float, c3: float, s1: float, s2: float, s3: float) -> np.ndarray:
    """Generate ZXZ rotation matrix."""
    return np.array([
        [c1*c3 - c2*s1*s3, -c1*s3 - c2*c3*s1, s1*s2],
        [c3*s1 + c1*c2*s3, c1*c2*c3 - s1*s3, -c1*s2],
        [s2*s3, c3*s2, c2]
    ])

def _generate_matrix_XZY(c1: float, c2: float, c3: float, s1: float, s2: float, s3: float) -> np.ndarray:
    """Generate XZY rotation matrix."""
    return np.array([
        [c2*c3, -s2, c2*s3],
        [s1*s3 + c1*c3*s2, c1*c2, c1*s2*s3 - c3*s1],
        [c3*s1*s2 - c1*s3, c2*s1, c1*c3 + s1*s2*s3]
    ])

def _generate_matrix_XYZ(c1: float, c2: float, c3: float, s1: float, s2: float, s3: float) -> np.ndarray:
    """Generate XYZ rotation matrix."""
    return np.array([
        [c2*c3, -c2*s3, s2],
        [c1*s3 + c3*s1*s2, c1*c3 - s1*s2*s3, -c2*s1],
        [s1*s3 - c1*c3*s2, c3*s1 + c1*s2*s3, c1*c2]
    ])

def _generate_matrix_YXZ(c1: float, c2: float, c3: float, s1: float, s2: float, s3: float) -> np.ndarray:
    """Generate YXZ rotation matrix."""
    return np.array([
        [c1*c3 + s1*s2*s3, c3*s1*s2 - c1*s3, c2*s1],
        [c2*s3, c2*c3, -s2],
        [c1*s2*s3 - c3*s1, c1*c3*s2 + s1*s3, c1*c2]
    ])

def _generate_matrix_YZX(c1: float, c2: float, c3: float, s1: float, s2: float, s3: float) -> np.ndarray:
    """Generate YZX rotation matrix."""
    return np.array([
        [c1*c2, s1*s3 - c1*c3*s2, c3*s1 + c1*s2*s3],
        [s2, c2*c3, -c2*s3],
        [-c2*s1, c1*s3 + c3*s1*s2, c1*c3 - s1*s2*s3]
    ])

def _generate_matrix_ZYX(c1: float, c2: float, c3: float, s1: float, s2: float, s3: float) -> np.ndarray:
    """Generate ZYX rotation matrix."""
    return np.array([
        [c1*c2, c1*s2*s3 - c3*s1, s1*s3 + c1*c3*s2],
        [c2*s1, c1*c3 + s1*s2*s3, c3*s1*s2 - c1*s3],
        [-s2, c2*s3, c2*c3]
    ])

def _generate_matrix_ZXY(c1: float, c2: float, c3: float, s1: float, s2: float, s3: float) -> np.ndarray:
    """Generate ZXY rotation matrix."""
    return np.array([
        [c1*c3 - s1*s2*s3, -c2*s1, c1*s3 + c3*s1*s2],
        [c3*s1 + c1*s2*s3, c1*c2, s1*s3 - c1*c3*s2],
        [-c2*s3, s2, c2*c3]
    ])

def rotation_from_angles(theta: np.ndarray, rotation_sequence: str) -> np.ndarray:
    c1, c2, c3 = np.cos(theta)
    s1, s2, s3 = np.sin(theta)
    
    matrix_generator = globals()[f'_generate_matrix_{rotation_sequence}']
    return matrix_generator(c1, c2, c3, s1, s2, s3)

def gaussian_filter_old(data, sigma):
    window_size = int(6 * sigma)
    if window_size % 2 == 0:
        window_size += 1
    
    new_data = np.zeros((data.size + 2 * window_size,))
    new_data[window_size:-window_size] = data
    new_data[:window_size] = [data[window_size - 1 - i] for i in range(window_size)]
    new_data[-window_size:] = [data[data.size - 1 - i] for i in range(window_size)]
    
    data = new_data
    result = np.copy(data)
        
    window = np.exp(-0.5 * (np.arange(-window_size, window_size + 1) / sigma)**2)
    window /= window.sum()
    for i in range(window_size, len(data) - window_size):
        result[i] = np.sum(data[i - window_size:i + window_size + 1] * window)
    return result[window_size:-window_size]
    
def gaussian_filter(data: np.ndarray, sigma: float) -> np.ndarray:
    window_size = int(6 * sigma)
    if window_size % 2 == 0:
        window_size += 1
    
    # Create padded data with mirror boundary conditions
    padded_data = np.pad(data, window_size, mode='reflect')
    
    # Create Gaussian kernel
    kernel = np.exp(-0.5 * (np.arange(-window_size, window_size + 1) / sigma)**2)
    kernel /= kernel.sum()
    
    # Apply convolution
    result = np.convolve(padded_data, kernel, mode='valid')
    return result

def signed_angle_xz(src: np.ndarray, dest: np.ndarray) -> float:
    sx, sz = src[0], src[2]
    dx, dz = dest[0], dest[2]
    return np.arctan2(dx * sz - dz * sx, dx * sx + dz * sz)

def normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm

def normalize_multi(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return vec / norm

def look_rotation(forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward_norm = normalize(forward)
    if np.linalg.norm(forward_norm) == 0:
        forward_norm = np.array([0., 0., 1.])
    
    side = normalize(np.cross(up, forward_norm))
    up_norm = normalize(np.cross(forward_norm, side))
    
    return np.column_stack([side, up_norm, forward_norm])

def look_rotation_xz(forward: np.ndarray) -> np.ndarray:
    forward_norm = normalize(forward)
    up = np.array([0., 1., 0.])
    side = normalize(np.cross(up, forward_norm))
    
    return np.column_stack([side, up, forward_norm])

def look_rotation_xz_multi(forwards: np.ndarray) -> np.ndarray:
    forward_norm = normalize_multi(forwards)
    up = np.tile([0., 1., 0.], (forwards.shape[0], 1))
    side = normalize_multi(np.cross(up, forward_norm))
    
    return np.stack([side, up, forward_norm], axis=2)

def look_rotation_xz_with_side(side: np.ndarray) -> np.ndarray:
    side_norm = normalize(side)
    up = np.array([0., 1., 0.])
    forward = normalize(np.cross(side_norm, up))
    
    return np.column_stack([side_norm, up, forward])

def look_rotation_xz_with_sides_multi(sides: np.ndarray) -> np.ndarray:
    side_norm = normalize_multi(sides)
    up = np.tile([0., 1., 0.], (sides.shape[0], 1))
    forward = normalize_multi(np.cross(side_norm, up))
    
    return np.stack([side_norm, up, forward], axis=2)

def check_nan(ndarray: np.ndarray) -> Optional[np.ndarray]:
    isnan = np.isnan(ndarray)
    if np.any(isnan):
        return np.argwhere(isnan).flatten()
    return None

def init_weight(rng: np.random.Generator, shape: Tuple[int, ...]) -> torch.Tensor:
    weight_bound = np.sqrt(6.0 / np.prod(shape[-2:]))
    weight = rng.uniform(low=-weight_bound, high=weight_bound, size=shape)
    return torch.from_numpy(weight).float()

def init_bias(shape: Tuple[int, ...]) -> torch.Tensor:
    return torch.zeros(shape)

def y_euler_rotation_single(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c]])

def y_euler_rotation(euler_y: torch.Tensor, device: torch.device) -> torch.Tensor:
    batch_size = euler_y.shape[0]
    
    # Pre-compute trigonometric values
    cos_y = torch.cos(euler_y).view(-1, 1)
    sin_y = torch.sin(euler_y).view(-1, 1)
    
    # Create rotation matrix rows
    row1 = torch.cat([cos_y, torch.zeros_like(cos_y), sin_y], dim=1).view(-1, 1, 3)
    row2 = torch.cat([torch.zeros_like(cos_y), torch.ones_like(cos_y), torch.zeros_like(cos_y)], dim=1).view(-1, 1, 3)
    row3 = torch.cat([-sin_y, torch.zeros_like(cos_y), cos_y], dim=1).view(-1, 1, 3)
    
    return torch.cat([row1, row2, row3], dim=1).reshape(batch_size, 3, 3).to(device)

def y_euler_rotation_old(euler_y, device):
    batch = euler_y.shape[0]
    
    c1 = torch.ones((batch,1)).to(device)
    s1 = torch.zeros((batch,1)).to(device)
    c2 = torch.ones((batch,1)).to(device)
    s2 = torch.zeros((batch,1)).to(device)
    c3 = torch.cos(euler_y).view(-1, 1).to(device)  # batch*1
    s3 = torch.sin(euler_y).view(-1, 1).to(device)  # batch*1

    row1 = torch.cat((c2 * c3, -s2, c2 * s3), 1).view(-1, 1, 3)  # batch*1*3
    row2 = torch.cat((c1 * s2 * c3 + s1 * s3, c1 * c2, c1 * s2 * s3 - s1 * c3), 1).view(-1, 1, 3)  # batch*1*3
    row3 = torch.cat((s1 * s2 * c3 - c1 * s3, s1 * c2, s1 * s2 * s3 + c1 * c3), 1).view(-1, 1, 3)  # batch*1*3

    m = torch.cat((row1, row2, row3), 1).reshape((batch, 3, 3))  # batch*3*3
    return m

def to_torch(numpy_array: np.ndarray, device: Optional[torch.device] = None) -> torch.Tensor:
    tensor = torch.from_numpy(numpy_array).float()
    if device is not None:
        tensor = tensor.to(device)
    return tensor

# =============================================================================
# File I/O Utilities (moved from Blender_addon/operators/file_operations.py)
# =============================================================================

def save_pickle_file(filepath: Union[str, Path], data: Any) -> bool:
    """Pickle 파일 저장 유틸리티"""
    try:
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        return True
    except Exception as e:
        print(f"Error saving pickle file {filepath}: {e}")
        return False

def load_pickle_file(filepath: Union[str, Path]) -> Optional[Any]:
    """Pickle 파일 로드 유틸리티"""
    try:
        import pickle
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Error loading pickle file {filepath}: {e}")
        return None

# =============================================================================
# Advanced Math Utilities (moved from Blender_addon/operators/visualization.py)  
# =============================================================================

def convert_frame(char_frames: torch.Tensor, val: torch.Tensor, device: torch.device, is4d: bool = False) -> Optional[torch.Tensor]:
    """프레임 변환 유틸리티 함수"""
    try:
        cfuu = char_frames.unsqueeze(0).unsqueeze(0)
        if is4d:
            ones = torch.ones_like(val[..., :1])
            val_4d = torch.cat([val, ones], dim=-1)
            globs = (cfuu @ val_4d.unsqueeze(-1)).squeeze(-1)[..., :-1]
        else:
            globs = (cfuu[..., :3, :3] @ val.unsqueeze(-1)).squeeze(-1)
        return globs
    except Exception as e:
        print(f"Error in frame conversion: {e}")
        return None

def bit_proportional_edit(arr):
    arr = arr.astype(float)
    result = np.zeros_like(arr)
    
    n = len(arr)
    
    prev = {'key':0, 'val':arr[0]}

    # _radius = radius

    in_radius = 8
    out_radius = 8

    for i in range(n):
        val = arr[i]
        if val != 0: 
            result[i] = val

        if val == arr[prev['key']]:
            if val != 0.:
                prev['key'] = i; prev['val'] = val 
            # continue

        if not val == arr[prev['key']]: 
            if val - prev['val'] > 0: # 0 -> 1
                distance = (i - prev['key'])
                _radius = min(distance, in_radius)
                for j in range(_radius):
                    influence = 1 - (j / _radius) 
                    result[i - _radius + j] = arr[i] * (1 - influence) + result[i-_radius] * (influence)
                
            else:             # 1 -> 0
                for j in range(out_radius):
                    if i - 1 + j >= n: break
                    influence = 1 - (j / out_radius) 
                    result[i - 1 + j] = arr[i] * (1 - influence) + prev['val'] * (influence)
            
            prev['key'] = i; prev['val'] = result[i]

    return result