# import copy
import numpy as np

# import Scripts.System.Util as Util

# class PathInfo:
#     __slots__ = (
#         'name',
#         'cid',
#         'key',
#         'range',
#         'center',
#         'origin',
#         'velocities',
#     )
#     def __init__(self, cid, name, data, _range=None):
#         self.cid = cid
#         self.name = name
#         self.key = Util.name2key(name)

#         if _range:
#             self.range = _range
#             self.origin = [data.vertices[i].co.copy() for i in _range]
#         else:
#             self.range = [i for i in range(len(data.vertices))]
#             self.origin = [v.co.copy() for v in data.vertices]
#         self.center = int((self.range[0] + self.range[-1]) / 2)
#         self.velocities = np.empty((len(self.range),3))

# ### Todo: 4x4 matrix가 가장 효율적.

IDENTITY = np.identity(4)

class PathState:
    __slots__ = (
        'size',
        'key',
        'position',
        'rotation',
        'velocity',
        'update',
    )

    def __init__(self, size, key=-1):
        self.size = size
        self.key = key

        self.position = np.empty((size, 3))
        self.rotation = np.empty((size, 3, 3))
        self.velocity = np.empty((size,3))
        
        self.update = (False, None)

    def __getitem__(self, idx):
#         config = bpy.context.scene.config

        mat = IDENTITY.copy()
        mat[:3,:3] = self.rotation[idx]
        mat[:3,3] = self.position[idx]
        
        return mat
     
    def copy(self, path_state):
        self.size = path_state.size
        self.key = path_state.key

        self.position = path_state.position
        self.rotation = path_state.rotation
        self.velocity = path_state.velocity

        return 

    def update_check(self, diff):
        diff_norm = np.linalg.norm(diff, axis=1)

        for j in range(diff.shape[0]):
            if diff_norm[j] != 0. and self.update[0] == False:
                self.update = (True, j)
                return
        
        return

    # def set_from_vertices(self, vertices, start, end, frame_time):
    #     for i in range(start, end):
    #         prev = i-1 if i > 0 else i

    #         self.position[i] = vertices[i].co
    #         self.velocity[i] = (vertices[i].co - vertices[prev].co) / frame_time

    #     return

#     def cut(self, start, end):
#         self.position = self.position[start:end]
#         self.rotation = self.rotation[start:end]
#         self.velocity = self.velocity[start:end]

#         self.size = end - start
        
#         return

#     def append(self, path_state, path_wrt_self_l2g, frame_time):
#         t_position = np.append(path_state.position, np.ones((path_state.size,1)), axis=1)
#         t_position = ((path_wrt_self_l2g @ t_position.T)[:3,:]).T
#         self.position = np.concatenate((self.position, t_position), axis=0)
#         self.rotation = np.concatenate((self.rotation, (path_wrt_self_l2g[:3,:3] @ path_state.rotation.T).T), axis=0)
#         self.velocity = np.append(self.velocity, np.zeros((path_state.size,3)), axis=0)
#         for i in range(self.size, self.size + path_state.size):
#             self.velocity[i] = (self.position[i] - self.position[i-1]) / frame_time
#         self.size += path_state.size

#         return
        
#     def stitching(self, pivot, _range, frame_time):
#         self.position = Util.smooth_stitch(self.position[:pivot], self.position[pivot:], _range)
#         for i in range(pivot-_range, pivot+_range):
#             self.velocity[i] = (self.position[i] - self.position[i - 1]) / frame_time
            
#         return

#     def insert(self, pivot, path_to_insert, src_wrt_head, tail_wrt_head, frame_time):
#         head_movement_path = copy.deepcopy(self)
#         head_movement_path.cut(0, pivot)
#         tail_movement_path = copy.deepcopy(self)
#         tail_movement_path.cut(pivot, self.size)

#         head_movement_path.append(path_to_insert, src_wrt_head, frame_time)
#         head_movement_path.append(tail_movement_path, tail_wrt_head, frame_time)

#         self.copy(head_movement_path)

#         return
    
def get_path(cur, path_info, future_path_info, last_idx, config):
    x = 1
    num_past = config.model.num_past + x

    traj = PathState(config.model.time_window)
    
    for i in range(num_past):
        idx = i * config.model.context_interval
        traj.position[i] = path_info.position[idx].copy()
        traj.rotation[i] = path_info.rotation[idx].copy()
        traj.velocity[i] = path_info.velocity[idx].copy()
    
    for i in range(config.model.num_future - x):
        idx = (i+x) * config.model.context_interval
        traj.position[num_past+i] = future_path_info.position[idx].copy()
        traj.rotation[num_past+i] = future_path_info.rotation[idx].copy()
        traj.velocity[num_past+i] = future_path_info.velocity[idx].copy()
        
    return traj

def path_point(frame_idx, path_info, last_idx):
    if frame_idx > -1 and frame_idx <= last_idx:
        pos = path_info.position[frame_idx].copy()
        rot = path_info.rotation[frame_idx].copy()
        vel = path_info.velocity[frame_idx].copy()
        
    else:
        # 0 이전 시점
        if frame_idx < 0:
            frame_idx = 0 + (0 - frame_idx)
            if frame_idx > last_idx:
                frame_idx = last_idx
            start_pos = path_info.position[0]
            mirror_pos = path_info.position[frame_idx].copy()
            mirror_rot = path_info.rotation[frame_idx].copy()
            pos = start_pos - (mirror_pos - start_pos)
            rot = mirror_rot
            vel = path_info.velocity[frame_idx].copy()
            
        # 종료 이후 시점
        else:
            frame_idx = last_idx - (frame_idx - last_idx)
            last_pos = path_info.position[last_idx]
            mirror_pos = path_info.position[frame_idx].copy()
            mirror_rot = path_info.rotation[frame_idx].copy()
            pos = last_pos + (last_pos - mirror_pos)
            rot = mirror_rot
            vel = path_info.velocity[frame_idx].copy()

    return pos, rot, vel
