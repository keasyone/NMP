import torch
import torch.nn as nn
import numpy as np

class FKLayer(nn.Module):
    def __init__(self, rotation_type, device):
        super(FKLayer, self).__init__()
        self.rotation_type = rotation_type
        self.device = device


    def transforms_multiply(self, t0s, t1s):
        return torch.matmul(t0s, t1s)

    def forward(self, parents, char_frames, positions, rotations):

        globals = self.transforms_global(char_frames, parents, positions,
                                           rotations)
        # positions = self.transforms_global(char_frames, parents, positions,
                                        #    rotations)[:, :, :, 3]
        
        return globals
        # return positions[:, :, :3] / positions[:, :, 3, None]

    def transforms_global(self, char_frames, parents, positions, frame_rel_rotations):
        rotations = self.convert_coord(parents, frame_rel_rotations)
        
        # position과 rotation으로 4x4 matrix 생성 
        locals = self.transforms_local(positions, rotations)
        globals = self.transforms_blank(rotations)

        if char_frames is None:
            globals = torch.cat([locals[:, 0].unsqueeze(1), globals[:, 1:]], dim=1)
        else:
            root_wrt_world = char_frames @ locals[:, 0]
            globals = torch.cat([root_wrt_world.unsqueeze(1), globals[:, 1:]], dim=1)
        globals = list(torch.chunk(globals, int(globals.shape[1]), dim=1))

        for i in range(1, positions.shape[1]):
            parent_index = parents[0][i].item()
            globals[i] = self.transforms_multiply(globals[parent_index][:, 0],
                                                  locals[:, i])[:, None, :, :]
            
        return torch.cat(globals, dim=1)

    def convert_coord(self, parents, frame_rel_rotations_6d):
        # 6d rotation을 3x3 mats로 변환: char frame에 대한 global joint trs
        frame_rel_rotations = self.transforms_rotations(frame_rel_rotations_6d) # inv(rt) @ glob_jn
        
        # root만 3x3 그대로 가져오고, 나머진 3x3 identity로 
        R = self.rotations_blank(frame_rel_rotations)
        R = torch.cat([frame_rel_rotations[:, 0:1], R[:, 1:]], dim=1)
        R = list(torch.chunk(R, int(R.shape[1]), dim=1))
        
        # R[0] = inv(rt) @ glob_j0
        
        # 3x3 mats를 w.r.t parent로 변환 
        for i in range(1, frame_rel_rotations.shape[1]):
            parent_index = parents[0][i].item()
            inv = torch.inverse(frame_rel_rotations[:, parent_index])   
            # inv = inv(inv(rt) @ glob_par) = inv(glob_par) @ rt
            R[i] = torch.matmul(inv, frame_rel_rotations[:, i])[:, None, :, :]
            # R[i] = inv(glob_par) @ rt @ inv(rt) @ glob_ji = inv(glob_par) @ glob_ji = local_ji
            
        # frame_rel_rotations = self.transforms_rotations(frame_rel_rotations_6d) # inv(rt) @ glob_jn
        # print(frame_rel_rotations)
        
        return torch.cat(R, dim=1)

    def transforms_rotations(self, rotations):
        if self.rotation_type == '6d':
            rotations_reshape = rotations.reshape((-1, 2, 3))
            
            z_raw = rotations_reshape[:, 0, :]  # batch*3
            y_raw = rotations_reshape[:, 1, :]  # batch*3

            z = self.normalize_vector(z_raw)  # batch*3
            x = self.cross_product(y_raw, z)  # batch*3
            x = self.normalize_vector(x)  # batch*3
            y = self.cross_product(z, x)  # batch*3
            y = self.normalize_vector(y)
            # y = y_raw

            x = x.view(-1, 3, 1)
            y = y.view(-1, 3, 1)
            z = z.view(-1, 3, 1)
            m = torch.cat((x, y, z), 2).reshape((rotations.shape[0], int(rotations.shape[1]/6), 3, 3)) # batch*3*3
            
        return m

    def normalize_vector(self, v):
        batch = v.shape[0]
        v_mag = torch.sqrt(v.pow(2).sum(1))  # batch
        v_mag = torch.max(v_mag, torch.autograd.Variable(torch.FloatTensor([1e-8]).to(self.device)))
        v_mag = v_mag.view(batch, 1).expand(batch, v.shape[1])
        v = v / v_mag
        return v

    def cross_product(self, u, v):
        batch = u.shape[0]
        i = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
        j = u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]
        k = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

        out = torch.cat((i.view(batch, 1), j.view(batch, 1), k.view(batch, 1)), 1)  # batch*3

        return out
    
    def rotations_blank(self, rotations):
        diagonal = torch.diag(torch.ones(3))[None, None, :, :].to(self.device)
        rs = diagonal.repeat(int(rotations.shape[0]), int(rotations.shape[1]), 1, 1)
        return rs
    
    def transforms_local(self, positions, rotations):
        transforms = torch.cat([rotations, positions[:, :, :, None]], dim=-1)
        zeros = torch.zeros(
            [int(transforms.shape[0]),
             int(transforms.shape[1]), 1, 3]).to(self.device)
        ones = torch.ones([int(transforms.shape[0]), int(transforms.shape[1]), 1, 1]).to(self.device)
        zerosones = torch.cat([zeros, ones], dim=-1)
        transforms = torch.cat([transforms, zerosones], dim=-2)
        return transforms

    def transforms_blank(self, rotations):
        diagonal = torch.diag(torch.ones(4))[None, None, :, :].to(self.device)
        ts = diagonal.repeat(int(rotations.shape[0]), int(rotations.shape[1]), 1, 1)
        return ts

class FKLayer(nn.Module):
    def __init__(self, rotation_type, device):
        super(FKLayer, self).__init__()
        self.rotation_type = rotation_type
        self.device = device


    def transforms_multiply(self, t0s, t1s):
        return torch.matmul(t0s, t1s)

    def forward(self, parents, char_frames, positions, rotations):

        globals = self.transforms_global(char_frames, parents, positions,
                                           rotations)
        # positions = self.transforms_global(char_frames, parents, positions,
                                        #    rotations)[:, :, :, 3]
        
        return globals
        # return positions[:, :, :3] / positions[:, :, 3, None]

    def transforms_global(self, char_frames, parents, positions, frame_rel_rotations):
        rotations = self.convert_coord(parents, frame_rel_rotations)
        
        # position과 rotation으로 4x4 matrix 생성 
        locals = self.transforms_local(positions, rotations)
        globals = self.transforms_blank(rotations)

        if char_frames is None:
            globals = torch.cat([locals[:, 0].unsqueeze(1), globals[:, 1:]], dim=1)
        else:
            root_wrt_world = char_frames @ locals[:, 0]
            globals = torch.cat([root_wrt_world.unsqueeze(1), globals[:, 1:]], dim=1)
        globals = list(torch.chunk(globals, int(globals.shape[1]), dim=1))

        for i in range(1, positions.shape[1]):
            parent_index = parents[0][i].item()
            globals[i] = self.transforms_multiply(globals[parent_index][:, 0],
                                                  locals[:, i])[:, None, :, :]
            
        return torch.cat(globals, dim=1)

    def convert_coord(self, parents, frame_rel_rotations_6d):
        # 6d rotation을 3x3 mats로 변환: char frame에 대한 global joint trs
        frame_rel_rotations = self.transforms_rotations(frame_rel_rotations_6d) # inv(rt) @ glob_jn
        
        # root만 3x3 그대로 가져오고, 나머진 3x3 identity로 
        R = self.rotations_blank(frame_rel_rotations)
        R = torch.cat([frame_rel_rotations[:, 0:1], R[:, 1:]], dim=1)
        R = list(torch.chunk(R, int(R.shape[1]), dim=1))
        
        # R[0] = inv(rt) @ glob_j0
        
        # 3x3 mats를 w.r.t parent로 변환 
        for i in range(1, frame_rel_rotations.shape[1]):
            parent_index = parents[0][i].item()
            inv = torch.inverse(frame_rel_rotations[:, parent_index])   
            # inv = inv(inv(rt) @ glob_par) = inv(glob_par) @ rt
            R[i] = torch.matmul(inv, frame_rel_rotations[:, i])[:, None, :, :]
            # R[i] = inv(glob_par) @ rt @ inv(rt) @ glob_ji = inv(glob_par) @ glob_ji = local_ji
            
        # frame_rel_rotations = self.transforms_rotations(frame_rel_rotations_6d) # inv(rt) @ glob_jn
        # print(frame_rel_rotations)
        
        return torch.cat(R, dim=1)

    def transforms_rotations(self, rotations):
        if self.rotation_type == '6d':
            rotations_reshape = rotations.reshape((-1, 2, 3))
            
            z_raw = rotations_reshape[:, 0, :]  # batch*3
            y_raw = rotations_reshape[:, 1, :]  # batch*3

            z = self.normalize_vector(z_raw)  # batch*3
            x = self.cross_product(y_raw, z)  # batch*3
            x = self.normalize_vector(x)  # batch*3
            y = self.cross_product(z, x)  # batch*3
            y = self.normalize_vector(y)
            # y = y_raw

            x = x.view(-1, 3, 1)
            y = y.view(-1, 3, 1)
            z = z.view(-1, 3, 1)
            m = torch.cat((x, y, z), 2).reshape((rotations.shape[0], int(rotations.shape[1]/6), 3, 3)) # batch*3*3
            
        return m

    def normalize_vector(self, v):
        batch = v.shape[0]
        v_mag = torch.sqrt(v.pow(2).sum(1))  # batch
        v_mag = torch.max(v_mag, torch.autograd.Variable(torch.FloatTensor([1e-8]).to(self.device)))
        v_mag = v_mag.view(batch, 1).expand(batch, v.shape[1])
        v = v / v_mag
        return v

    def cross_product(self, u, v):
        batch = u.shape[0]
        i = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
        j = u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]
        k = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

        out = torch.cat((i.view(batch, 1), j.view(batch, 1), k.view(batch, 1)), 1)  # batch*3

        return out
    
    def rotations_blank(self, rotations):
        diagonal = torch.diag(torch.ones(3))[None, None, :, :].to(self.device)
        rs = diagonal.repeat(int(rotations.shape[0]), int(rotations.shape[1]), 1, 1)
        return rs
    
    def transforms_local(self, positions, rotations):
        transforms = torch.cat([rotations, positions[:, :, :, None]], dim=-1)
        zeros = torch.zeros(
            [int(transforms.shape[0]),
             int(transforms.shape[1]), 1, 3]).to(self.device)
        ones = torch.ones([int(transforms.shape[0]), int(transforms.shape[1]), 1, 1]).to(self.device)
        zerosones = torch.cat([zeros, ones], dim=-1)
        transforms = torch.cat([transforms, zerosones], dim=-2)
        return transforms

    def transforms_blank(self, rotations):
        diagonal = torch.diag(torch.ones(4))[None, None, :, :].to(self.device)
        ts = diagonal.repeat(int(rotations.shape[0]), int(rotations.shape[1]), 1, 1)
        return ts

class FKLayer_numpy:
    def __init__(self, rotation_type):
        self.rotation_type = rotation_type

    def transforms_multiply(self, t0s, t1s):
        return np.matmul(t0s, t1s)

    def forward(self, parents, char_frames, positions, rotations):
        globals = self.transforms_global(char_frames, parents, positions, rotations)
        return globals

    def transforms_global(self, char_frames, parents, positions, frame_rel_rotations):
        rotations = self.convert_coord(parents, frame_rel_rotations)

        locals = self.transforms_local(positions, rotations)
        globals = self.transforms_blank(rotations)

        if char_frames is None:
            globals = np.concatenate([locals[:, 0, np.newaxis], globals[:, 1:]], axis=1)
        else:
            root_wrt_world = np.matmul(char_frames, locals[:, 0])
            globals = np.concatenate([root_wrt_world[:, np.newaxis], globals[:, 1:]], axis=1)
        
        globals = np.split(globals, globals.shape[1], axis=1)

        for i in range(1, positions.shape[1]):
            parent_index = parents[0][i]
            globals[i] = self.transforms_multiply(globals[parent_index][:, 0], locals[:, i])[:, np.newaxis, :, :]

        return np.concatenate(globals, axis=1)

    def convert_coord(self, parents, frame_rel_rotations_6d):
        frame_rel_rotations = self.transforms_rotations(frame_rel_rotations_6d)

        R = self.rotations_blank(frame_rel_rotations)
        R = np.concatenate([frame_rel_rotations[:, 0:1], R[:, 1:]], axis=1)
        R = np.split(R, R.shape[1], axis=1)

        for i in range(1, frame_rel_rotations.shape[1]):
            parent_index = parents[0][i]
            inv = np.linalg.inv(frame_rel_rotations[:, parent_index])
            R[i] = np.matmul(inv, frame_rel_rotations[:, i])[:, np.newaxis, :, :]

        return np.concatenate(R, axis=1)

    def transforms_rotations(self, rotations):
        if self.rotation_type == '6d':
            rotations_reshape = rotations.reshape((-1, 2, 3))

            z_raw = rotations_reshape[:, 0, :]
            y_raw = rotations_reshape[:, 1, :]

            z = self.normalize_vector(z_raw)
            x = self.cross_product(y_raw, z)
            x = self.normalize_vector(x)
            y = self.cross_product(z, x)
            y = self.normalize_vector(y)

            x = x[:, :, np.newaxis]
            y = y[:, :, np.newaxis]
            z = z[:, :, np.newaxis]
            m = np.concatenate((x, y, z), axis=2).reshape((rotations.shape[0], rotations.shape[1] // 6, 3, 3))

        return m

    def normalize_vector(self, v):
        v_mag = np.linalg.norm(v, axis=1)
        v_mag = np.maximum(v_mag, 1e-8)
        v_mag = v_mag[:, np.newaxis]
        return v / v_mag

    def cross_product(self, u, v):
        i = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
        j = u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]
        k = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        return np.column_stack((i, j, k))

    def rotations_blank(self, rotations):
        diagonal = np.eye(3)[np.newaxis, np.newaxis, :, :]
        return np.tile(diagonal, (rotations.shape[0], rotations.shape[1], 1, 1))

    def transforms_local(self, positions, rotations):
        transforms = np.concatenate([rotations, positions[:, :, :, np.newaxis]], axis=-1)
        zeros = np.zeros([transforms.shape[0], transforms.shape[1], 1, 3])
        ones = np.ones([transforms.shape[0], transforms.shape[1], 1, 1])
        zerosones = np.concatenate([zeros, ones], axis=-1)
        transforms = np.concatenate([transforms, zerosones], axis=-2)
        return transforms

    def transforms_blank(self, rotations):
        diagonal = np.eye(4)[np.newaxis, np.newaxis, :, :]
        return np.tile(diagonal, (rotations.shape[0], rotations.shape[1], 1, 1))
