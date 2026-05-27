import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple, List
import math

class FKLayer(nn.Module):
    def __init__(self, rotation_type: str, device: torch.device):
        super(FKLayer, self).__init__()
        self.rotation_type = rotation_type
        self.device = device
        self.EPSILON = 1e-8

    def transforms_multiply(self, t0s: torch.Tensor, t1s: torch.Tensor) -> torch.Tensor:
        return torch.matmul(t0s, t1s)

    def forward(self, parents: torch.Tensor, char_frames: Optional[torch.Tensor], 
                positions: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
        return self.transforms_global(char_frames, parents, positions, rotations)

    def transforms_global(self, char_frames: Optional[torch.Tensor], parents: torch.Tensor, 
                         positions: torch.Tensor, frame_rel_rotations: torch.Tensor) -> torch.Tensor:
        # Convert rotations to local coordinate system
        rotations = self.convert_coord(parents, frame_rel_rotations)
        
        # Create local transformation matrices
        locals = self.transforms_local(positions, rotations)
        globals = self.transforms_blank(rotations)

        # Handle root joint transformation
        if char_frames is None:
            globals = torch.cat([locals[:, 0].unsqueeze(1), globals[:, 1:]], dim=1)
        else:
            root_wrt_world = char_frames @ locals[:, 0]
            globals = torch.cat([root_wrt_world.unsqueeze(1), globals[:, 1:]], dim=1)
        
        # Split into list for easier manipulation
        globals = list(torch.chunk(globals, int(globals.shape[1]), dim=1))

        # Compute global transformations for all joints
        for i in range(1, positions.shape[1]):
            parent_index = parents[0][i].item()
            globals[i] = self.transforms_multiply(
                globals[parent_index][:, 0], 
                locals[:, i]
            )[:, None, :, :]
            
        return torch.cat(globals, dim=1)

    def convert_coord(self, parents: torch.Tensor, frame_rel_rotations_6d: torch.Tensor) -> torch.Tensor:
        # Convert 6D rotations to 3x3 matrices
        frame_rel_rotations = self.transforms_rotations(frame_rel_rotations_6d)
        
        # Initialize rotation matrices with identity for non-root joints
        R = self.rotations_blank(frame_rel_rotations)
        R = torch.cat([frame_rel_rotations[:, 0:1], R[:, 1:]], dim=1)
        R = list(torch.chunk(R, int(R.shape[1]), dim=1))
        
        # Convert to local coordinate system relative to parent
        for i in range(1, frame_rel_rotations.shape[1]):
            parent_index = parents[0][i].item()
            inv = torch.inverse(frame_rel_rotations[:, parent_index])
            R[i] = torch.matmul(inv, frame_rel_rotations[:, i])[:, None, :, :]
            
        return torch.cat(R, dim=1)

    def transforms_rotations(self, rotations: torch.Tensor) -> torch.Tensor:
        if self.rotation_type == '6d':
            return self._convert_6d_to_rotation_matrix(rotations)
        else:
            raise ValueError(f"Unsupported rotation type: {self.rotation_type}")

    def _convert_6d_to_rotation_matrix(self, rotations: torch.Tensor) -> torch.Tensor:
        rotations_reshape = rotations.reshape((-1, 2, 3))
        
        # Extract the two 3D vectors
        z_raw = rotations_reshape[:, 0, :]  # First vector
        y_raw = rotations_reshape[:, 1, :]  # Second vector

        # Gram-Schmidt orthogonalization
        z = self.normalize_vector(z_raw)  # Normalize first vector
        x = self.cross_product(y_raw, z)  # Cross product for orthogonal vector
        x = self.normalize_vector(x)      # Normalize
        y = self.cross_product(z, x)      # Complete orthonormal basis
        y = self.normalize_vector(y)

        # Reshape to column vectors
        x = x.view(-1, 3, 1)
        y = y.view(-1, 3, 1)
        z = z.view(-1, 3, 1)
        
        # Concatenate to form rotation matrix
        m = torch.cat((x, y, z), 2).reshape(
            (rotations.shape[0], int(rotations.shape[1]/6), 3, 3)
        )
        
        return m

    def normalize_vector(self, v: torch.Tensor) -> torch.Tensor:
        batch = v.shape[0]
        v_mag = torch.sqrt(v.pow(2).sum(1))
        v_mag = torch.max(v_mag, torch.tensor([self.EPSILON], device=self.device))
        v_mag = v_mag.view(batch, 1).expand(batch, v.shape[1])
        return v / v_mag

    def cross_product(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:        
        batch = u.shape[0]
        i = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
        j = u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]
        k = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

        return torch.cat((
            i.view(batch, 1), 
            j.view(batch, 1), 
            k.view(batch, 1)
        ), 1)
    
    def rotations_blank(self, rotations: torch.Tensor) -> torch.Tensor:
        diagonal = torch.diag(torch.ones(3, device=self.device))[None, None, :, :]
        return diagonal.repeat(int(rotations.shape[0]), int(rotations.shape[1]), 1, 1)
    
    def transforms_local(self, positions: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
        # Combine rotation and position
        transforms = torch.cat([rotations, positions[:, :, :, None]], dim=-1)
        
        # Add homogeneous coordinates [0, 0, 0, 1]
        zeros = torch.zeros(
            [int(transforms.shape[0]), int(transforms.shape[1]), 1, 3], 
            device=self.device
        )
        ones = torch.ones(
            [int(transforms.shape[0]), int(transforms.shape[1]), 1, 1], 
            device=self.device
        )
        zerosones = torch.cat([zeros, ones], dim=-1)
        transforms = torch.cat([transforms, zerosones], dim=-2)
        
        return transforms

    def transforms_blank(self, rotations: torch.Tensor) -> torch.Tensor:        
        diagonal = torch.diag(torch.ones(4, device=self.device))[None, None, :, :]
        return diagonal.repeat(int(rotations.shape[0]), int(rotations.shape[1]), 1, 1)


class FrameConverter(nn.Module):    
    def __init__(self, device: torch.device):
        super(FrameConverter, self).__init__()
        self.device = device

    def local2global(self, char_frames: torch.Tensor, positions: torch.Tensor, 
                    velocities: torch.Tensor) -> torch.Tensor:        
        # Add homogeneous coordinate
        ones = torch.ones(
            (positions.shape[0], positions.shape[1], positions.shape[2], 1), 
            device=self.device
        )
        position_4d = torch.cat([positions, ones], dim=-1)
        
        # Expand character frames for broadcasting
        cfuu = char_frames.unsqueeze(1).unsqueeze(1)
        
        # Transform positions and velocities
        glob_pos = (cfuu @ position_4d.unsqueeze(-1)).squeeze(-1)
        glob_vel = (cfuu[:, :, :, :3, :3] @ velocities.unsqueeze(-1)).squeeze(-1)

        return torch.cat([glob_pos, glob_vel], dim=-1)
    
    def global2local(self, char_frames: torch.Tensor, positions: torch.Tensor, 
                    velocities: torch.Tensor) -> torch.Tensor:
        """
        Convert global positions and velocities to local coordinates.
        
        Args:
            char_frames: Character root transformation matrices (batch_size, 4, 4)
            positions: Global positions (batch_size, num_joints, num_frames, 3)
            velocities: Global velocities (batch_size, num_joints, num_frames, 3)
            
        Returns:
            Local positions and velocities concatenated
        """
        # Add homogeneous coordinate
        ones = torch.ones(
            (positions.shape[0], positions.shape[1], positions.shape[2], 1), 
            device=self.device
        )
        position_4d = torch.cat([positions, ones], dim=-1)
        
        # Expand character frames for broadcasting
        cfuu = char_frames.unsqueeze(1).unsqueeze(1)
        
        # Compute inverse transformation
        inv_cfuu = torch.inverse(cfuu)
        
        # Transform positions and velocities using inverse transformation
        local_pos = (inv_cfuu @ position_4d.unsqueeze(-1)).squeeze(-1)
        local_vel = (inv_cfuu[:, :, :, :3, :3] @ velocities.unsqueeze(-1)).squeeze(-1)

        return torch.cat([local_pos, local_vel], dim=-1)


def y_euler_rotation(euler_y: torch.Tensor) -> torch.Tensor:
    batch = euler_y.shape[0]
    
    # Pre-compute trigonometric values
    cos_y = torch.cos(euler_y).view(batch, 1)
    sin_y = torch.sin(euler_y).view(batch, 1)
    
    # Create rotation matrix rows
    row1 = torch.cat([cos_y, torch.zeros_like(cos_y), sin_y], dim=1).view(-1, 1, 3)
    row2 = torch.cat([torch.zeros_like(cos_y), torch.ones_like(cos_y), torch.zeros_like(cos_y)], dim=1).view(-1, 1, 3)
    row3 = torch.cat([-sin_y, torch.zeros_like(cos_y), cos_y], dim=1).view(-1, 1, 3)
    
    return torch.cat([row1, row2, row3], dim=1).reshape(batch, 3, 3)


def test():
    fk = FKLayer('6d', 'cpu')
    FK_PARENTS = [[-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]]
    FK_POSITIONS = [[[ 0., 0., 0.],
                    [-0.000008, 7.871193, -1.227325],
                    [-0.001162, 10.834976, -0.814477],
                    [-0.001082, 10.868019, -0.410747],
                    [-0.001294, 27.606796, -1.030611],
                    [-0.000902, 16.421310, 3.142445],
                    [6.105025, 19.820953, -1.117978],
                    [12.655060, -3.923782, -2.600932],
                    [27.404680, 0.002457, -0.000007],
                    [32.598915, 0.002457, 0.000007],
                    [-6.106495, 19.879120, -1.117961],
                    [-12.655020, -3.985245, -2.600894],
                    [-27.404676, -0.002365, 0.000019],
                    [-32.638702, -0.002396, 0.000031],
                    [9.124458, -4.960258, -0.055384],
                    [0.244681, -40.595421, -0.716654],
                    [-0.244669, -42.005417, -2.876142],
                    [0.003368, -9.343148, 18.546801],
                    [-9.124448, -4.960274, -0.055384],
                    [-0.244680, -40.595459, -0.715325],
                    [0.244670, -42.005348, -2.854070],
                    [-0.126757, -9.343141, 18.523344]]]

    torch.set_printoptions(precision=8, sci_mode=False)

    rot_mask = [0] * (22 * 6)
    for i in range(22):
        rot_mask[i*6:(i+1)*6] = list(range(3+(i*9), 3+(i*9) + 6))
                
    rt = torch.tensor([[-0.998760901079121, 0.0, -0.04976488716345455, 3.3418731411447844, 0.0, 1.0, 0.0, 0.0, 0.04976488716345455, 0.0, -0.998760901079121, -0.34510468352571644, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32).to('cpu')
    rt = rt.reshape(-1,4,4)
    rt = rt.repeat(4,1,1)

    xxx = torch.tensor([[-1.494215666753007e-07, 0.9434171915054321, -1.2263790267752483e-06, 1.9198525933461497e-06, 0.12996962666511536, 0.99500572681427, -0.01909884251654148, 0.9984135031700134, -0.13480998575687408, -0.1438891440629959, 0.01719796657562256, 1.032189965248108, -0.017964761704206467, -0.0069552212953567505, 1.0047625303268433, -0.017865167930722237, 1.007572054862976, 0.0015398114919662476, -0.10668571293354034, 0.015506819821894169, 1.0278418064117432, -0.09572946280241013, -0.1977744847536087, 0.9832243919372559, -0.02178521826863289, 0.987812876701355, 0.1915075182914734, -0.07114504277706146, 0.013848924078047276, 1.0190808773040771, -0.09572955220937729, -0.1977744847536087, 0.9832243919372559, -0.021785177290439606, 0.987812876701355, 0.191507488489151, -0.11524441093206406, 0.01548213791102171, 0.996208906173706, -0.12078645825386047, -0.2435944676399231, 0.9613662958145142, -0.10687948763370514, 0.9575324654579163, 0.23546448349952698, -0.22742758691310883, 0.019459253177046776, 0.9381632804870605, -0.10944882035255432, 0.007349088788032532, 0.9914522171020508, 0.0134116904810071, 1.008444905281067, -0.013048291206359863, -0.30008664727211, 0.020335398614406586, 0.9171863794326782, -0.2847890257835388, -0.18994222581386566, 0.9450095891952515, -0.11312174797058105, 0.9889808893203735, 0.1580033004283905, -0.19685356318950653, 0.04198569059371948, 0.9602659344673157, -0.8247984647750854, -0.16043202579021454, 0.5854359269142151, 0.527204692363739, 0.2808341085910797, 0.8214832544326782, -0.18802298605442047, 0.08659107983112335, 0.9752616882324219, -0.8263672590255737, 0.4710727334022522, 0.3370324969291687, 0.5786669850349426, 0.5342568159103394, 0.6345817446708679, -0.17699314653873444, 0.0697183907032013, 0.8182375431060791, -0.3536671996116638, 0.7908298969268799, 0.5541451573371887, 0.9417678117752075, 0.372282475233078, 0.055816277861595154, 0.006733146496117115, -0.2618338465690613, 0.5514509081840515, 0.09883327782154083, -0.17655228078365326, 0.9840662479400635, -0.024223849177360535, 0.9888378381729126, 0.17987124621868134, -0.1950257271528244, -0.006514150183647871, 0.948257565498352, 0.5860052108764648, -0.3176214098930359, 0.7535617351531982, -0.7694990634918213, 0.06389078497886658, 0.6234588623046875, -0.1752556711435318, -0.07036582380533218, 0.9245427846908569, 0.6589350700378418, 0.14340384304523468, 0.7636349201202393, -0.7494311332702637, 0.3488009572029114, 0.5654727220535278, -0.06979351490736008, -0.10519122332334518, 0.9490507245063782, 0.7690145373344421, -0.029223158955574036, 0.6640198826789856, -0.5768724083900452, 0.4731847047805786, 0.6874982118606567, -0.05016949027776718, -0.14921069145202637, 0.8616822957992554, 0.06836813688278198, -0.2001761794090271, 0.9955872893333435, 0.017911627888679504, 1.0084420442581177, 0.19763213396072388, -0.17020706832408905, -0.030508404597640038, 1.0225765705108643, 0.058945901691913605, -0.4747181236743927, 0.8797273635864258, 0.060510724782943726, 0.8799690008163452, 0.4737247824668884, -0.013591792434453964, -0.05841324105858803, 1.006643533706665, 0.05767443776130676, -0.2315187007188797, 0.9637565612792969, 0.014957047998905182, 0.9678500890731812, 0.2222951352596283, 0.05526609718799591, 0.36702772974967957, 0.32317692041397095, 0.06198607385158539, 0.13858768343925476, 0.9781067371368408, -0.007917022332549095, 0.9853724241256714, -0.1456255167722702, -0.02799222245812416, -0.1543789803981781, -0.23477911949157715, -0.038513828068971634, 0.5316895246505737, 0.85294109582901, -0.01988266408443451, 0.8612377643585205, -0.5371310710906982, -0.16771982610225677, 0.0659981369972229, 1.0474270582199097, -0.10103560239076614, 0.25515541434288025, 0.9744473099708557, -0.023808790370821953, 0.9704321622848511, -0.26624566316604614, -0.056666694581508636, 0.02177184447646141, 0.9417903423309326, -0.15028724074363708, 0.18732522428035736, 0.9762272834777832, -0.03844325989484787, 0.9843533635139465, -0.18969719111919403, 0.07160744816064835, -0.12986010313034058, 0.1697189211845398, -0.15541252493858337, 0.534399151802063, 0.8390057682991028, 0.019512534141540527, 0.8475728034973145, -0.5336875319480896, 0.03940276801586151, -0.5420387387275696, 0.08300870656967163, 1.0067903995513916, 0.14430883526802063, -0.004567583557218313, 0.0069570038467645645, 0.03445129841566086]], dtype=torch.float32).to('cpu')

    xxx = xxx.repeat(4,1)

    delta = xxx[:, -3:]
    D = torch.diag(torch.ones(4))[None, :, :].to('cpu')
    D = D.repeat(xxx.shape[0], 1, 1)
    D[:, :3, 3] = delta; D[:,1,3] = 0.
    D[:, :3,:3] = y_euler_rotation(delta[:,1])

    npar = np.array(FK_PARENTS).reshape((1,-1))
    parents = torch.tensor(npar).to('cpu')

    positions = torch.tensor(FK_POSITIONS).to('cpu').reshape((1,-1, 3)) * 0.01
    positions = positions.repeat(4,1,1)
    positions[:, 0] = xxx[:, :3]

    rotations = xxx[:, rot_mask]

    g = fk(parents, rt, positions, rotations)
    print(g)


# Uncomment to run test
# test()