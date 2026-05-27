import torch
import torch.nn as nn
from typing import Tuple, List, Any
from training.FKLayer import FKLayer
from utils.common import y_euler_rotation

def get_rt_from_delta(prev_frames: torch.Tensor, delta: torch.Tensor, 
                     flag: Any, device: torch.device) -> torch.Tensor:
    """Compute root transformation from delta values."""
    batch_size = delta.shape[0]
    D = torch.eye(4, device=device).unsqueeze(0).expand(batch_size, -1, -1).clone()
    D[:, :3, 3] = delta[:, :3]
    D[:, :3, :3] = y_euler_rotation(delta[:, 3], device)
    
    return prev_frames @ D

class MSE_FK(nn.Module):
    def __init__(self, config: Any, flag: Any, offsets: torch.Tensor, 
                 Ymean: torch.Tensor, Ystd: torch.Tensor, device: torch.device):
        super().__init__()

        self.mse = nn.MSELoss()
        self.config = config
        self.flag = flag
        self.offsets = offsets
        self.device = device

        # Initialize FK layer
        self.fk = FKLayer('6d', self.device)

        # Set up normalization indices
        idcs = config.model.output_rot_mask
        if idcs is None:
            # Default to all indices if output_rot_mask is not specified
            idcs = list(range(len(Ymean)))
        if flag.model.conimp_rootupdate:
            idcs = [0, 1, 2] + idcs + [len(Ymean) - 4, len(Ymean) - 3, len(Ymean) - 2, len(Ymean) - 1]
            
        self.mean_rot = Ymean[idcs]
        self.std_rot = Ystd[idcs]

    def weighted_mse(self, weight: torch.Tensor, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        """Compute weighted mean squared error with correction for zero weights."""
        num_bits = weight.shape[1]
        
        error = y_pred - y_true

        squared_error = error ** 2

        num_nonzero_bits = torch.sum(weight == 1., dim=1)
        num_nonzero_bits[num_nonzero_bits == 0.] = num_bits
        ratio_corr = torch.full_like(num_nonzero_bits, num_bits) / num_nonzero_bits

        # weight = weight * 10
        weight_shape = weight.view(weight.shape[0], weight.shape[1], *([1] * (squared_error.dim() - 2)))
        weighted_error = squared_error * weight_shape
        
        # mse = torch.mean(weighted_error)
        mse = torch.mean(weighted_error.reshape(weighted_error.shape[0], -1), dim=1)

        corr_mse = torch.mean(ratio_corr * mse)
        
        return corr_mse
    
    def sep_forward_ci(self, _ik_cur_frames: torch.Tensor, ik_res: torch.Tensor, 
                      cur_frames: torch.Tensor, base_pose: torch.Tensor, 
                      base_rt_pos: torch.Tensor, const: torch.Tensor, 
                      const_bit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Separate forward pass for IK loss computation."""
        config = self.config
        flag = self.flag
         
        batch_size = base_pose.shape[0]
         
        gened = base_pose.clone()
        if flag.model.conimp_rootupdate:            
            z = torch.zeros((gened.shape[0], 1)).to(self.device)
            
            _ik_res = torch.cat([z, ik_res[:, :1], z, ik_res[:, 1:]], dim=1)
            iked = gened + _ik_res
        
        else:
            iked = gened + ik_res 
        con = const.clone()
        
        # FK Loss - denormalize dual quaternions
        iked = iked * self.std_rot + self.mean_rot
        gened = gened * self.std_rot + self.mean_rot
        
        if flag.model.conimp_rootupdate:
            ik_cur_frames = get_rt_from_delta(_ik_cur_frames, iked[:, -config.model.ru_channel:], flag, self.device)
        else:
            ik_cur_frames = _ik_cur_frames.clone()
        
        # compute final positions (root space) using standard FK
        fk_positions = self.offsets.repeat(iked.shape[0], 1, 1).to(self.device)
        
        gen_fk_positions = fk_positions.clone().detach()
        gen_fk_positions[:, 0, :3] = base_rt_pos
        gen_rot = gened.clone()
        if flag.model.conimp_rootupdate:
            gen_rot = gen_rot[:, 3:-config.model.ru_channel]

        gened_mat = self.fk(config.dataset.fk_parents, cur_frames, gen_fk_positions, gen_rot)
        
        iked_fk_positions = gen_fk_positions.clone()
        iked_rot = iked.clone()
        if flag.model.conimp_rootupdate:
            iked_fk_positions[:, 0, :3] = iked[:, :3]
            iked_rot = iked_rot[:, 3:-config.model.ru_channel]

        joint_mat = self.fk(config.dataset.fk_parents, ik_cur_frames, iked_fk_positions, iked_rot)
            
        c = con.reshape(con.shape[0], -1, 3)
        ones = torch.ones(c.shape[0], c.shape[1], 1).to(base_pose.device)
        c_4d = torch.cat((c, ones), dim=-1)

        c_wrt_base = cur_frames.unsqueeze(1) @ c_4d.unsqueeze(-1)
        target_pos = c_wrt_base[:, :, :3].squeeze(-1)
        
        preserve_bit = torch.ones((ik_res.shape[0], config.dataset.num_joint)).to(self.device)
        
        mask = const_bit != 0

        bi, ci = mask.nonzero(as_tuple=True)
        ppi = torch.tensor(config.dataset.const_target, device=self.device)[ci]

        preserve_bit[bi, ppi] = 0.
            
        # positions
        loss_ee = self.weighted_mse(const_bit, 
                                    joint_mat[:, config.dataset.const_target, :3, 3],
                                    target_pos)

        # rotations
        loss_pp = self.weighted_mse(preserve_bit,
                                    gened_mat[:, :, :3, :3],
                                    joint_mat[:, :, :3, :3])
    
        loss_rt = 0.

        if flag.model.conimp_rootupdate:
            loss_rt += torch.mean((iked[:, 1] - gened[:, 1]) ** 2)
            loss_rt += torch.mean((iked[:, -config.model.ru_channel:] - gened[:, -config.model.ru_channel:]) ** 2)
        
        return loss_ee, loss_pp, loss_rt

 
