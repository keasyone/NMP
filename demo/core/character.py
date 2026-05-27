import json
from demo.core import FKLayer
import numpy as np
import torch

from data_loaders.Bvh import Bvh
from data_loaders.Motion import Motion

from utils.common import look_rotation, look_rotation_xz, look_rotation_xz_multi, to_torch, y_euler_rotation_single, bit_proportional_edit


# import sys
# import os
# import torch
# import copy
# from mathutils import Euler, Vector, Matrix

# sys.path.insert(0, os.getcwd())

import demo.core.motionpath as MP
import demo.core.IOFormat as IO
from demo.core.FKLayer import FKLayer_numpy
# from Scripts.Animation.Motion import Motion
# from Scripts.Animation.PostProcessing import limbIK

# from Scripts.System.Log import Backup
# import Scripts.System.Util as Util
# import Scripts.Animation.test as Test

# import time

# def from_to_rotation(v1, v2):
#     # Normalize input vectors
#     v1 = v1/np.linalg.norm(v1)
#     v2 = v2/np.linalg.norm(v2)
    
#     # Compute rotation axis
#     axis = np.cross(v1, v2)
#     axis_norm = np.linalg.norm(axis)
    
#     if axis_norm < 1e-7:
#         # Vectors are parallel, no rotation needed
#         return np.eye(3)
    
#     axis = axis / axis_norm
    
#     # Compute rotation angle
#     angle = np.arccos(np.dot(v1, v2))
    
#     # Create rotation matrix using axis and angle (Rodrigues' rotation formula)
#     K = np.array([
#         [0, -axis[2], axis[1]],
#         [axis[2], 0, -axis[0]],
#         [-axis[1], axis[0], 0]
#     ])
#     R = np.eye(3) + np.sin(angle)*K + (1-np.cos(angle))*np.dot(K, K)
    
#     return R
    
class Joint(object):
    __slots__ = ('index', 'parent', 'trs', 'prev_trs', 'glob_trs', 'prev_glob_trs', 'velocity')

    def __init__(self, index, trs, glob_trs, parent=None):
        self.index = index
        self.parent = parent
        self.trs = trs
        self.glob_trs = glob_trs
        self.velocity = np.zeros(3)

class ContextMotionPath:
    __slots__ = (
        'size',
        'movement_path',
        'keyjoint_path',
    )

    def __init__(self, size, keys):
        self.size = size
        
        self.movement_path = MP.PathState(self.size) 
        
        self.keyjoint_path = {}
        for key in keys:
            self.keyjoint_path[key] = MP.PathState(self.size,key)          

    def load_traj_info(self, char, start):
        last_idx = char.frame_count - 1

        for i in range(self.size):
            mvp = self.movement_path
            mvp.position[i], mvp.rotation[i], mvp.velocity[i] = MP.path_point(start+i, char.movement_path, last_idx)
            for key in self.keyjoint_path:
                kjp = self.keyjoint_path[key]
                kjp.position[i], kjp.rotation[i], kjp.velocity[i] = MP.path_point(start+i, char.keyjoint_path[key], last_idx)

        return

class Character(object):
    __slots__ = (   
                 'name', 'network',
                 'frame_count', 'frame_time', 'joints', 'character_coord', 'prev_character_coord',
                 'movement_path', 'keyjoint_path', 'terrain',
                 'is_calc', 'prev_frame',
                 'bones', 'bone_links', 'parents', 'initial_pose',
                 'character_history', 'future_motion_path', 'fk',
                 'const_info', 'smth_const_info',
            )
    
    def __init__(self, filepath, network):
        self.network = network
        if str(filepath).lower().endswith('.json'):
            self.load_info(filepath)
            return
        else:
            pass 

    def _init_joints_from_pose(self, initial_pose):
        joints = []
        for index, trs in enumerate(initial_pose):
            parent_id = self.parents[index]
            if parent_id >= 0:
                glob_trs = joints[parent_id].glob_trs @ trs
            else:
                glob_trs = trs.copy()
            joints.append(Joint(index, trs.copy(), glob_trs.copy()))
            if parent_id > -1:
                joints[-1].parent = joints[parent_id]
        return joints

    def set_pose(self, local_pose):
        if local_pose.shape[0] != len(self.joints):
            raise ValueError("local_pose must have the same joint count as self.joints")

        for index, trs in enumerate(local_pose):
            joint = self.joints[index]
            parent_id = self.parents[index]
            joint.trs = trs.copy()
            if parent_id >= 0:
                joint.glob_trs = self.joints[parent_id].glob_trs @ joint.trs
            else:
                joint.glob_trs = joint.trs.copy()

        return self.joints


    def get_joint_positions(self):
        return np.asarray([joint.glob_trs[:3, 3] for joint in self.joints], dtype=np.float64)


    def _path_velocity_from_positions(self, positions):
        velocity = np.zeros_like(positions)
        if len(positions) > 1:
            velocity[1:] = (positions[1:] - positions[:-1]) / self.frame_time
            velocity[0] = velocity[1]
        return velocity


    def load_info(self, filepath):
        if str(filepath).lower().endswith('.json'):
            with open(filepath, "r", encoding="utf-8") as f:
                spec = json.load(f)

            root_info = spec.get("root_trajectory")
            if isinstance(root_info, dict) and "positions" in root_info:
                root_trajectory = np.asarray(root_info["positions"], dtype=np.float64)
            elif "trajectory" in spec:
                root_trajectory = np.asarray(spec["trajectory"], dtype=np.float64)
            else:
                raise ValueError("JSON must contain root_trajectory.positions or trajectory")

            keyjoints = spec.get("keyjoints")
            keyjoint_trajectory = None
            if isinstance(keyjoints, dict) and "positions" in keyjoints:
                keyjoint_trajectory = np.asarray(keyjoints["positions"], dtype=np.float64)

            initial_pose = np.asarray(spec["initial_pose"], dtype=np.float64)
            if root_trajectory.ndim != 2 or root_trajectory.shape[-1] != 3:
                raise ValueError("root trajectory must have shape [num_frames, 3]")
            if keyjoint_trajectory is not None and (keyjoint_trajectory.ndim != 3 or keyjoint_trajectory.shape[-1] != 3):
                raise ValueError("keyjoint trajectory must have shape [num_frames, num_keyjoint, 3]")
            if initial_pose.ndim != 3 or initial_pose.shape[-2:] != (4, 4):
                raise ValueError("initial_pose must have shape [num_joints, 4, 4]")
            if "parents" not in spec:
                raise ValueError("JSON must contain parents")
            if "bone_offsets" not in spec:
                raise ValueError("JSON must contain bone_offsets")
            if "bones" not in spec:
                raise ValueError("JSON must contain bones")

            self.name = str(filepath).split("/")[-1].split("\\")[-1]
            self.frame_count = root_trajectory.shape[0]
            self.frame_time = 1.0 / 30.0
            self.is_calc = [False] * self.frame_count
            self.prev_frame = 0
            self.initial_pose = initial_pose

            self.movement_path = MP.PathState(self.frame_count, -1)
            self.movement_path.position = root_trajectory
            if isinstance(root_info, dict) and "forward" in root_info:
                self.movement_path.rotation = look_rotation_xz_multi(np.asarray(root_info["forward"], dtype=np.float64))
            else:
                self.movement_path.rotation = np.tile(np.identity(3), (self.frame_count, 1, 1))
            if isinstance(root_info, dict) and "velocity" in root_info:
                self.movement_path.velocity = np.asarray(root_info["velocity"], dtype=np.float64)
            else:
                self.movement_path.velocity = self._path_velocity_from_positions(root_trajectory)

            config = self.network.config
            self.keyjoint_path = {}
            for i, key in enumerate(config.dataset.keyjoint_index):
                kj_path = MP.PathState(self.frame_count, key)
                kj_path.position = keyjoint_trajectory[:, i, :]
                kj_path.rotation = np.tile(np.identity(3), (self.frame_count, 1, 1))
                kj_path.velocity = self._path_velocity_from_positions(kj_path.position)

                self.keyjoint_path[key] = kj_path

            self.terrain = np.zeros((self.frame_count, 3), dtype=np.float64)
            self.bones = np.asarray(spec["bone_offsets"], dtype=np.float64)
            self.bone_links = [tuple(map(int, pair)) for pair in spec["bones"]]
            self.parents = [int(parent) for parent in spec["parents"]]
            # if initial_pose.shape[0] != 22:
            #     raise ValueError("initial_pose must contain 22 joints")
            # if len(self.parents) != initial_pose.shape[0]:
            #     raise ValueError("parents must have the same length as initial_pose")
            # if self.bones.shape != (initial_pose.shape[0], 3):
            #     raise ValueError("bone_offsets must have shape [num_joints, 3]")
            self.joints = self._init_joints_from_pose(initial_pose)

            self.fk = FKLayer_numpy('6d')

            const_info = spec.get("const_info")
            self.const_info = np.asarray(const_info["values"], dtype=np.float64)
            self.smth_const_info = np.zeros_like(self.const_info)
            
            for i,x in enumerate(config.dataset.const_target_f):
                self.smth_const_info[i] = bit_proportional_edit(self.const_info[i])

            self.initiate()
            return 

#         # extra info initiate 
#         self.ee_contact = {}
#         for ee in config.END_EFFECTOR_INDEX:
#             self.ee_contact[ee] = [False] * self.frame_count
            
#         self.cola = {}
#         for ee in config.END_EFFECTOR_INDEX:
#             self.cola[ee] = np.zeros((self.frame_count,3))
            
#         for joint in self.joints:
#             joint.calced_velocities = np.zeros((self.frame_count,3))
#             joint.accels = np.zeros((self.frame_count,3))
            
#             joint.JPE = np.zeros((self.frame_count,))
#             joint.JRE = np.zeros((self.frame_count,))
#             joint.contact_vel = []
#             joint.body_movement = np.zeros((self.frame_count,))
#             joint.jerks = np.zeros((self.frame_count,))
#             joint.path_diff = np.zeros((self.frame_count,))

        # self.initiate()

#         self.origin = Backup(self)

    def initiate(self, motion=None, zero_heights=False, flush_calc=True):
        config = self.network.config; flag = self.network.flag

        for index, joint in enumerate(self.joints):
            joint.trs = self.initial_pose[index].copy()
            joint.prev_trs = joint.trs.copy()
            joint.glob_trs = joint.parent.glob_trs @ joint.trs if joint.parent else joint.trs.copy()
            joint.prev_glob_trs = joint.glob_trs.copy()
            joint.velocity = np.zeros(3)
            
        if zero_heights: 
            self.terrain = np.zeros((self.frame_count,3))
        else:
            self.terrain = self.movement_path.position.copy()

#         # self.const_info = np.zeros((len(config.CONST_TARGET_F), self.frame_count))
#         # self.smth_const_info = np.zeros((len(config.CONST_TARGET_F), self.frame_count))

        self.initiate_sub_properties(0, zero_heights, flush_calc)

        return

    def initiate_sub_properties(self, start_point, zero_heights, flush_calc):
        config = self.network.config
        frame_count = self.frame_count

        if flush_calc:
            for i in range(start_point, frame_count):
                self.is_calc[i] = False

        self.character_coord = self.get_character_coord(start_point)
            
        one_sec = config.model.num_past * config.model.context_interval
        self.character_history = ContextMotionPath(one_sec+1, self.keyjoint_path.keys())
        self.character_history.load_traj_info(self, start_point-one_sec)   # -30 ~ 0
        self.future_motion_path = ContextMotionPath(one_sec+1, self.keyjoint_path.keys())
        self.future_motion_path.load_traj_info(self, start_point)          # 0 ~ 30
        
#         for ee in config.END_EFFECTOR_INDEX:
#             eec = self.ee_contact[ee]
#             for i in range(start_point, frame_count):
#                 eec[i] = False
            
#             cola = self.cola[ee]
#             cola[start_point:] = np.zeros_like((cola[start_point:]))
            
        if zero_heights:
            for joint in self.joints:
                joint.heights[start_point:] = np.zeros_like(joint.heights[start_point:])
            
        # for joint in self.joints:
        #     joint.calced_velocities[start_point:] = np.zeros_like(joint.calced_velocities[start_point:])
        #     joint.accels[start_point:] = np.zeros_like(joint.accels[start_point:])
            
        #     joint.JPE[start_point:] = np.zeros_like(joint.JPE[start_point:])
        #     joint.JRE[start_point:] = np.zeros_like(joint.JRE[start_point:])
        #     joint.body_movement[start_point:] = np.zeros_like(joint.body_movement[start_point:])
        #     joint.contact_vel = []
        #     joint.jerks[start_point:] = np.zeros_like(joint.jerks[start_point:])
        #     joint.path_diff[start_point:] = np.zeros_like(joint.path_diff[start_point:])

        self.prev_frame = start_point

        return
    
    def get_character_coord(self, idx):
        character_coord = self.joints[0].trs.copy()
        character_coord[1,3] = self.terrain[np.clip(idx,0,self.frame_count-1)][1]
        root_forw = character_coord[:3,2]
        root_forw[1] = 0.
        character_coord[:3,:3] = look_rotation_xz(root_forw)
            
        return character_coord

    def _get_joint_trs_dict(self):
        config = self.network.config; flag = self.network.flag
        
        dic = {}
        for joint in self.joints:
            if flag.model.except_finger and joint.index in config.dataset.finger_index:
                continue
            
            dic[joint.index] = joint.trs.copy()

        return dic

#     def get_init_pose(self):
#         config = bpy.context.scene.config

#         pose = np.zeros((config.NUM_JOINT, 4, 4))
#         i = 0
#         for joint in self.joints:
#             if joint.index in config.FINGER_INDEX:
#                 continue

#             pose[i] = joint.local_transforms[0].copy()
#             i += 1

#         return pose

#     def set_init_pose(self, init_pose):
#         config = bpy.context.scene.config

#         i = 0
#         for joint in self.joints:
#             if joint.index in config.FINGER_INDEX:
#                 continue

#             joint.local_transforms[0] = init_pose[i]
#             i += 1

#         return
        
#     def load_backup(self, backup):
#         config = bpy.context.scene.config

#         path_obj = bpy.data.objects[f'{self.name} motion paths']

#         self.movement_path = copy.deepcopy(backup.movement_path)
#         self.keyjoint_path = copy.deepcopy(backup.keyjoint_path)
            
#         Util.ndarray_to_verts(path_obj.data, self.movement_path.position)

#         for key in self.keyjoint_path:            
#             name = f'{self.name} {config.JOINT_LIST[key]}'
#             child_data = bpy.data.objects[name].data
#             Util.ndarray_to_verts(child_data, self.keyjoint_path[key].position)
        
#         self.terrain = copy.deepcopy(backup.terrain)

#         for i, joint in enumerate(self.joints):
#             joint.heights = backup.heights[i].copy()

#         if hasattr(backup, 'contact_point'):
#             self.contact_point = copy.deepcopy(backup.contact_point)

#         if hasattr(backup, 'const_info'):
#             self.const_info = copy.deepcopy(backup.const_info)

#         if hasattr(backup, 'smth_const_info'):
#             self.smth_const_info = copy.deepcopy(backup.smth_const_info)

#         return
        
#     def calculate_global_transform(self, j_idx, predict, character_frame, root_position):
#         config = bpy.context.scene.config
        
#         idx = 3 + j_idx * config.POSE_CHANNEL
#         forward = predict[idx:idx+3]
#         up = predict[idx+3:idx+6]

#         trs_wrt_character_frame = torch.eye(4, device=predict.device)
#         if j_idx == 0:
#             trs_wrt_character_frame[:3, 3] = root_position

#         trs_wrt_character_frame[:3, :3] = Util.torch_look_rotation(forward, up, predict.device)
#         glob_trs = character_frame @ trs_wrt_character_frame

#         return glob_trs[:3, 3]
        
#     def acp_setting(self):
#         config = bpy.context.scene.config
        
#         for i in range(len(config.CONST_TARGET_F)):

#             x = config.CONST_TARGET_F[i]
#             if x in config.END_EFFECTOR_INDEX:
#                 self.const_info[i] = self.contact_point[x]
#                 self.smth_const_info[i] = Util.bit_proportional_edit(self.const_info[i], is_ankle=True)
        
#         return
        
#     def on_frame_count_change(self):
#         config = bpy.context.scene.config

#         self.is_calc = [False] * self.frame_count

#         # extra info initiate 
#         self.ee_contact = {}
#         for ee in config.END_EFFECTOR_INDEX:
#             self.ee_contact[ee] = [False] * self.frame_count
            
#         self.cola = {}
#         for ee in config.END_EFFECTOR_INDEX:
#             self.cola[ee] = np.zeros((self.frame_count,3))
            
#         for joint in self.joints:
#             joint.calced_velocities = np.zeros((self.frame_count,3))
#             joint.accels = np.zeros((self.frame_count,3))
            
#             joint.JPE = np.zeros((self.frame_count,))
#             joint.JRE = np.zeros((self.frame_count,))
#             joint.contact_vel = []
#             joint.body_movement = np.zeros((self.frame_count,))
#             joint.jerks = np.zeros((self.frame_count,))
#             joint.path_diff = np.zeros((self.frame_count,))

#         if self.frame_count > bpy.context.scene.frame_end:
#             bpy.context.scene.frame_end = self.frame_count

#         self.const_info = np.zeros((len(config.CONST_TARGET_F), self.frame_count))
#         self.smth_const_info = np.zeros((len(config.CONST_TARGET_F), self.frame_count))

#         self.prev_ee_glob_traj = {}
#         self.prev_ee_glob_traj[46] = np.zeros((self.frame_count, 3))
#         self.prev_ee_glob_traj[50] = np.zeros((self.frame_count, 3))
#         # self.prev_ee_glob_traj[46][0] = self.joints[46].glob_trs[:3,3]
#         # self.prev_ee_glob_traj[50][0] = self.joints[50].glob_trs[:3,3]
#         self.target_pos = {}
#         self.target_pos[46] = np.zeros((self.frame_count, 3))
#         self.target_pos[50] = np.zeros((self.frame_count, 3))
#         self.target_pos[46][0] = self.joints[46].glob_trs[:3,3]
#         self.target_pos[50][0] = self.joints[50].glob_trs[:3,3]
#         self.acp_lock = {}
#         self.acp_lock[46] = False
#         self.acp_lock[50] = False

    def get_input_trajectory(self, cur):
        config = self.network.config

        last_idx = self.frame_count - 1

        future_info = self.future_motion_path

        past_info = self.character_history

        mv_path = MP.get_path(cur, past_info.movement_path, future_info.movement_path, last_idx, config)
        
        kj_path = {}
        for key in self.keyjoint_path.keys():
            kj_path[key] = MP.get_path(cur, past_info.keyjoint_path[key], future_info.keyjoint_path[key], last_idx, config)
            
        return mv_path, kj_path

    def build_input(self, cur):
        config = self.network.config; flag = self.network.flag

        input_line = np.empty(config.model.input_size)
        input_idx = 0

        frame_count = self.frame_count
        last_idx = frame_count - 1

        cur_root = self.character_coord.copy()
        cur_inv_root = np.linalg.inv(cur_root)

        mv_path_size = config.model.mv_path_size
        kj_path_size = config.model.kj_path_size
        pose_size = config.model.pose_size

        mvp_path, keyjoint_path = self.get_input_trajectory(cur)

        input_line[:mv_path_size] = IO.mvp_path_format(config, mvp_path, cur_inv_root)
        input_idx += mv_path_size
        
        input_line[input_idx:input_idx + kj_path_size] = IO.keyjoint_path_format(config, keyjoint_path, cur_inv_root)
        input_idx += kj_path_size
        
        input_line[input_idx:input_idx+pose_size] = IO.pose_format(config, self.joints, cur_inv_root)
        input_idx += pose_size
                
#         if flag.MODE == 'Rotnet' and flag.EVAL_NOROT02:
#             self.nn.eval_rotinfo = IO.rotnet_output_format(mvp_path, keyjoint_path, cur_inv_root)
               
        input_line = to_torch(input_line, self.network.device)
                
        return input_line

    def parse_pose_with_fk(self, predict, nxt):
        config = self.network.config; flag = self.network.flag

        # 1. Get Current Root Transform
        self.prev_character_coord = self.character_coord.copy()
        character_coord = self.character_coord.copy()
        
        # 2. Update Root Transform   
        root_update = config.constants.identity.copy()
        output_ru = predict[-config.model.ru_channel:]
                

        root_update[:3,3] = output_ru[:3]
        root_update[:3,:3] = y_euler_rotation_single(output_ru[-1])

        character_coord = (character_coord @ root_update)

        # 3. Get Next Root Pose
        fk_positions = config.dataset.fk_positions.clone().numpy()
        fk_positions[0, 0, :3] = predict[:3]
        cur_coord = np.expand_dims(character_coord, axis=0)

        pred_rot = np.expand_dims(predict[config.model.fk_rot_mask], axis=0)

        pred_mat = self.fk.forward(config.dataset.fk_parents, cur_coord, fk_positions, pred_rot)[0]

        idx = 3
        for joint in self.joints:
            if joint.index in config.dataset.finger_index and flag.model.except_finger:
                continue
            
            vel = predict[idx+6:idx+9]
            
            joint.velocity = character_coord[:3,:3] @ vel
        
            idx += config.model.pose_channel

        idx = 0
        for joint in self.joints:
            if joint.index in config.dataset.finger_index and flag.model.except_finger:
                continue
            
            joint.prev_glob_trs = joint.glob_trs.copy()

            joint.glob_trs = pred_mat[idx].copy()

            joint.prev_trs = joint.trs.copy()
            if idx == 0:
                joint.trs = joint.glob_trs.copy()
            else:
                joint.trs = np.linalg.inv(joint.parent.glob_trs) @ joint.glob_trs
            idx += 1
        
            # if joint.index in [46, 50]:
#                 # contact = self.contact_point[joint.index][nxt-1]
#                 cidx = 3 if joint.index == 46 else 4
#                 contact = self.smth_const_info[cidx][nxt-1]
#                 if contact > 0. and self.ee_difference[joint.index] is None:
#                     self.ee_difference[joint.index] = joint.glob_trs[:3,3] - self.keyjoint_path[joint.index].position[nxt-1]
#                 if not contact:
#                     self.ee_difference[joint.index] = None
                    
#                 # if contact > 0. and self.keyjoint_path[joint.index].position[nxt-1,1] < 0.12:
#                 #     self.acp_lock[joint.index] = True
#                 # elif contact == 0.:
#                 #     self.acp_lock[joint.index] = False
                    
                
#                     # Util.print(f'{joint.name} keep target_pos {nxt-1} {contact} {self.keyjoint_path[joint.index].position[nxt-1,1]}')
                
#                 # if self.acp_lock[joint.index]:
#                 #     Util.print(f'{joint.name} acp_locked {nxt-1} {self.target_pos[joint.index][0]}')               
#                 # else:
#                 #     self.target_pos[joint.index][0] = self.keyjoint_path[joint.index].position[nxt-1] 
                
        character_coord[1,3] = self.terrain[np.clip(nxt-1,0,self.frame_count-1)][1]
        self.character_coord = character_coord

        return

#     def joint_trs_update(self):
#         config = bpy.context.scene.config

#         for joint in self.joints:
#             if joint.index in config.FINGER_INDEX and flag.model.except_finger:
#                 continue
            
#             joint.prev_trs = joint.trs.copy()
#             joint.trs = self.local_transform(glob_joint_trs, joint.index) 
#             joint.prev_glob_trs = joint.glob_trs.copy()
        
#         self.update_global_transforms()

#         return

    def parse_contact_label(self, contact_label, nxt):
        config = self.network.config; flag = self.network.flag

#         ik = 0 
#         for i, ee in enumerate(config.END_EFFECTOR_INDEX):
#             end_eff = self.joints[ee]
#             cl = np.clip(contact_label[i], 0., 1.)
#             vel = (end_eff.glob_trs[:3,3] - end_eff.prev_glob_trs[:3,3])
#             if flag.CONTACT_LABEL:
#                 is_contact_preserved = cl > flag.IK_THRESHOLD
#             else:
#                 is_contact_preserved = (np.linalg.norm(vel) < flag.IK_THRESHOLD and end_eff.glob_trs[1,3] < config.HEIGHT_THRESHOLD) and end_eff.contact[nxt-1]
            
#             if 'Terrain' in bpy.data.objects.keys() and flag.FC_ROT: 
#                 self.update_global_transforms()
#                 eu = Matrix(self.joints[ee-1].glob_trs[:3,:3]).to_euler('ZYX')
#                 eu[2] +=  config.FOOT_ROT_ANGLE
#                 foot_normal = np.array(eu.to_matrix()) @ np.array([0.,1.,0.])
#                 foot_normal = self.joints[ee-1].glob_trs[:3,:3] @ np.array([0.,1.,0.]) 

#                 pivot_pos = Vector(self.joints[ee].glob_trs[:,3])
#                 pivot_pos = self.conversion.inverted() @ bpy.data.objects[self.name].matrix_world @ pivot_pos
#                 terrain = bpy.data.objects['Terrain']

#                 success, target_pos, ground_normal, face_idx = terrain.ray_cast(pivot_pos.xyz, Vector((0.,1.,0.)))
#                 if not success:
#                     success, target_pos, ground_normal, face_idx = terrain.ray_cast(pivot_pos.xyz, Vector((0.,-1.,0.)))

#                 if success:
#                     rotation = from_to_rotation(foot_normal, np.array(ground_normal))
#                     quat = Matrix(rotation).to_quaternion()
#                     quat.angle = quat.angle * cl
#                     rotation = np.array(quat.to_matrix())
#                     target_rotation = rotation @ self.joints[ee-1].glob_trs[:3,:3]
                    
#                     self.joints[ee-1].trs[:3,:3] = np.linalg.inv(self.joints[ee-1].parent.glob_trs[:3,:3]) @ target_rotation
                  
#             if flag.IK and is_contact_preserved:
#                 self.update_global_transforms()
#                 target = end_eff
#                 e = cl if flag.CONTINUOUS_IK else 1.

#                 ik_activated, aj_trs, bj_trs = limbIK(target, target.prev_glob_trs[:3,3], e)
#                 ik += ik_activated

#             end_eff.contact = is_contact_preserved
#             self.ee_contact[ee][nxt-1] = 1.0 if is_contact_preserved else 0.
#             self.cola[ee][nxt-1] = [self.joints[ee].glob_trs[0,3], cl, self.joints[ee].glob_trs[2,3]]
            
#         if ik > 0:
#             self.update_global_transforms()

        return

    def update_context_motion_path(self, nxt):
        config = self.network.config; flag = self.network.flag

        one_sec = config.model.context_interval * config.model.num_past
        
        # update history
        root_history = self.character_history.movement_path
        root_history.position[:-1] = root_history.position[1:]
        root_history.rotation[:-1] = root_history.rotation[1:]
        root_history.velocity[:-1] = root_history.velocity[1:]
        
        v = self.joints[0].velocity.copy(); v[1] = 0.
        root_history.velocity[-1] = (self.character_coord[:3,3] - root_history.position[-2]) / self.frame_time
        root_history.position[-1] = self.character_coord[:3,3].copy()
        root_history.rotation[-1] = self.character_coord[:3,:3].copy()
        
        for key in config.dataset.keyjoint_index:
            traj_history = self.character_history.keyjoint_path[key]
            traj_history.position[:-1] = traj_history.position[1:]
            traj_history.rotation[:-1] = traj_history.rotation[1:]
            traj_history.velocity[:-1] = traj_history.velocity[1:]
            
            glob = self.joints[key].glob_trs.copy()
            traj_history.position[-1] = glob[:3,3].copy()
            traj_history.rotation[-1] = glob[:3,:3].copy()
            traj_history.velocity[-1] = self.joints[key].velocity.copy()    

        # # update future
        one_sec = self.future_motion_path.size - 1
        after_onesec = nxt + one_sec
        future_root_info = self.future_motion_path.movement_path
        future_root_info.position[:-1] = future_root_info.position[1:]
        future_root_info.rotation[:-1] = future_root_info.rotation[1:]
        future_root_info.velocity[:-1] = future_root_info.velocity[1:]
        
        p,r,v = MP.path_point(after_onesec, self.movement_path, self.frame_count - 1)
        future_root_info.position[-1] = p
        future_root_info.rotation[-1] = r
        future_root_info.velocity[-1] = v
        
        for key in config.dataset.keyjoint_index:
            future_traj_info = self.future_motion_path.keyjoint_path[key]
            future_traj_info.position[:-1] = future_traj_info.position[1:]
            future_traj_info.rotation[:-1] = future_traj_info.rotation[1:]
            future_traj_info.velocity[:-1] = future_traj_info.velocity[1:]
            
            p,r,v = MP.path_point(after_onesec, self.keyjoint_path[key], self.frame_count - 1)
            future_traj_info.position[-1] = p
            future_traj_info.rotation[-1] = r
            future_traj_info.velocity[-1] = v

        return

#     def evaluation_setting(self, nxt):
#         config = bpy.context.scene.config
#         flag = bpy.context.scene.flag

#         if flag.GT:
#             for joint in self.joints:
#                 joint.glob_trs = joint.global_transforms[nxt]
#                 joint.trs = joint.local_transforms[nxt] 

#         if flag.EVALUATION:
#             for joint in self.joints:
#                 gt_mat = joint.global_transforms[nxt]
#                 jo_mat = joint.glob_trs
#                 lc_mat = joint.local_transforms[nxt]
#                 lj_mat = joint.trs
                
#                 joint.JPE[nxt] = np.linalg.norm(gt_mat[:3,3] - jo_mat[:3,3]) * 100.
#                 # if nxt < 10 and joint.index == 0:
#                 #     Util.print(f'eval setting joint.JPE[{nxt}] {joint.JPE[nxt]} ({gt_mat[:3,3]} - {jo_mat[:3,3]})')
            
#                 lc_rot_vec = Matrix(lc_mat[:3,:3]).to_quaternion().to_axis_angle()
#                 lj_rot_vec = Matrix(lj_mat[:3,:3]).to_quaternion().to_axis_angle()
#                 joint.JRE[nxt] = abs(np.rad2deg(lj_rot_vec[1]) - np.rad2deg(lc_rot_vec[1]))
#                 # gt_rot_vec = Matrix(gt_mat[:3,:3]).to_quaternion().to_axis_angle()
#                 # jo_rot_vec = Matrix(jo_mat[:3,:3]).to_quaternion().to_axis_angle()
#                 # joint.JRE[nxt] = abs(np.rad2deg(jo_rot_vec[1]) - np.rad2deg(gt_rot_vec[1]))
                
#                 if joint.index in config.END_EFFECTOR_INDEX:
#                     is_gt_contact = self.contact_point[joint.index][nxt] 
#                     if is_gt_contact:
#                         vel = (joint.glob_trs[:3,3] - joint.prev_glob_trs[:3,3]) * 100 # cm per frame 
#                         joint.contact_vel.append(np.linalg.norm(vel))
                    
#                 rot_diff = np.linalg.inv(joint.trs[:3,:3]) @ joint.prev_trs[:3,:3]
#                 # rot_diff = np.linalg.inv(joint.glob_trs[:3,:3]) @ joint.prev_glob_trs[:3,:3]
#                 rot_vec = Matrix(rot_diff).to_quaternion().to_axis_angle()
                
#                 cos_theta = (np.trace(rot_diff) - 1) / 2
#                 cos_theta = np.clip(cos_theta, -1, 1)
#                 angle = np.arccos(cos_theta)
                
#                 joint.body_movement[nxt] = abs(np.rad2deg(rot_vec[1])) / self.frame_time
                
#                 if nxt > 0:
#                     joint.calced_velocities[nxt] = (joint.glob_trs[:3,3] - joint.prev_glob_trs[:3,3]) / self.frame_time
#                 if nxt > 1:
#                     joint.accels[nxt] = (joint.calced_velocities[nxt] - joint.calced_velocities[nxt-1]) / self.frame_time
#                 if nxt > 2:
#                     jerk = (joint.accels[nxt] - joint.accels[nxt-1]) / self.frame_time
#                     joint.jerks[nxt] = np.linalg.norm(jerk)
                
#             for key in self.keyjoint_path:
#                 keyjoint = self.joints[key]
                
#                 path_pos = self.keyjoint_path[key].position[nxt]
#                 actual_pos = keyjoint.glob_trs[:3,3]
                
#                 path_diff = np.linalg.norm(path_pos - actual_pos)

#                 keyjoint.path_diff[nxt] = path_diff * 100 # cm 단위

#         return 

    def parse_output(self, predict, nxt):
        config = self.network.config; flag = self.network.flag

        predict = predict.cpu().detach().numpy()
        
#         t = time.time()
        self.parse_pose_with_fk(predict, nxt)

        if flag.model.use_contact_label:
            contact_label = predict[-(config.model.contact_channel + config.model.ru_channel):-config.model.ru_channel]
            self.parse_contact_label(contact_label, nxt)

        # self.update_context_motion_path(nxt)

        # self.evaluation_setting(nxt)
                
        return

    def get_constraints(self, fc):    
        net = self.network
        config = net.config; flag = net.flag; device = net.device

        const = torch.zeros(len(config.dataset.const_target) * 3).to(device)

        cur_char_coord = to_torch(self.character_coord, device)

        for ci, tidx in enumerate(config.dataset.const_target_f):
            inv = torch.inverse(cur_char_coord)

            target_pos = to_torch(self.keyjoint_path[tidx].position[fc], device)
            target_pos = torch.cat((target_pos, torch.tensor([1]).to(device)))

            loc = inv @ target_pos
        
            const[ci*3:(ci+1)*3] = loc[:3]

        return const

    def post_processing(self, imposed, nxt):
        config = self.network.config; flag = self.network.flag

        imposed = imposed.cpu().detach().numpy()

        prev_glob_joint_trs = {}
        glob_joint_trs = {}
        for joint in self.joints:
            if joint.index in config.dataset.finger_index and flag.model.except_finger:
                continue
            
            glob_joint_trs[joint.index] = config.constants.identity.copy()
            prev_glob_joint_trs[joint.index] = joint.glob_trs.copy()
        
        # 1. Get Current Root Transform
        if flag.model.conimp_rootupdate:
            character_coord = self.prev_character_coord.copy()
            
            root_update = config.constants.identity.copy()
            output_ru = imposed[-config.model.ru_channel:]
                    
            root_update[:3,3] = output_ru[:3]
            root_update[:3,:3] = y_euler_rotation_single(output_ru[-1])

            character_coord = (character_coord @ root_update)
        else:
            character_coord = self.character_coord.copy()
        
        # 3. Get Next Root Pose
        root_position = imposed[:3]

        idx = 3
        for joint in self.joints:
            if joint.index in config.dataset.finger_index and flag.model.except_finger:
                continue
            
            forward = imposed[idx+0:idx+3]
            up = imposed[idx+3:idx+6]
            vel = imposed[idx+6:idx+9]
            
            if joint.index == 0:
                trs_wrt_character_coord = config.constants.identity.copy()
                trs_wrt_character_coord[:3,3] = root_position
                trs_wrt_character_coord[:3,:3] = look_rotation(forward, up)
                glob_joint_trs[joint.index] = character_coord @ trs_wrt_character_coord
                
            else:
                rot_wrt_character_coord = look_rotation(forward, up)
                glob_joint_trs[joint.index][:3,:3] = character_coord[:3,:3] @ rot_wrt_character_coord
        
            idx += config.model.pose_channel

        for joint in self.joints:
            if joint.index in config.dataset.finger_index and flag.model.except_finger:
                continue
        
            joint.trs = self.local_transform(glob_joint_trs, joint.index) 
        
        self.update_global_transforms()

        character_coord[1,3] = self.terrain[np.clip(nxt-1,0,self.frame_count-1)][1]
        self.character_coord = character_coord.copy()

        return 
    
    def local_transform(self, globs, key):
        config = self.network.config

        joint = self.joints[key]
        idx = joint.index
        if joint.parent is None:
            return globs[idx]

        else:
            pidx = joint.parent.index
            loc = config.constants.identity.copy()
            
            loc[:3,:3] = np.linalg.inv(globs[pidx][:3,:3]) @ globs[idx][:3,:3]
            # loc[:3,3] = joint.rest_head_local
            loc[:3,3] = joint.trs[:3,3]
            return loc

    def update_global_transforms(self):
        flag = self.network.flag; config = self.network.config

        for joint in self.joints:
            if joint.index in config.dataset.finger_index and flag.model.except_finger:
                continue

            if joint.parent is None:
                joint.glob_trs = joint.trs.copy()
            
            else:
                joint.glob_trs = joint.parent.glob_trs @ joint.trs

        return

#     def reset_joint_trs(self, start_point):
#         config = bpy.context.scene.config

#         if start_point == 0:
#             for joint in self.joints:
#                 joint.trs = joint.local_transforms[0].copy()
#         else:
#             self.get_trs_from_keyframe_points(start_point)
        
#         for joint in self.joints:
#             joint.prev_trs = joint.trs.copy()
#             if joint.parent:
#                 joint.glob_trs = joint.parent.glob_trs @ joint.trs
#             else:
#                 joint.glob_trs = joint.trs.copy()
#             joint.prev_glob_trs = joint.glob_trs.copy()
            
#             joint.velocity = config.ZERO.copy()

#         self.initiate_sub_properties(start_point, zero_heights=False, flush_calc=True)

#         return

#     def reset(self, forced=False):
#         config = bpy.context.scene.config
        
#         if forced:
#             start_point = 0
#         else:
#             start_point = self.frame_count
#             # 가장 초반 변경 시점을 찾음 
#             if self.movement_path.update[0]:
#                 start_point = self.movement_path.update[1]
            
#             for key in self.keyjoint_path:
#                 kjp = self.keyjoint_path[key]
#                 if kjp.update[0] and start_point > kjp.update[1]:
#                     start_point = kjp.update[1]

#             # 저장 가능한 시점을 찾음
#             i = 0
#             for i in range(start_point - config.CONTEXT_INTERVAL * config.NUM_PAST):
#                 if self.is_calc[i] == False:
#                     break

#             start_point = np.clip(i-1, 0, self.frame_count)
        
#         self.reset_joint_trs(start_point)

#         for i in range(config.NUM_KEYJOINT):
#             key = config.KEYJOINT_INDEX[i] 
#             self.keyjoint_path[key].update = (False, None)

#         self.movement_path.update = (False, None)

#         if forced:
#             self.is_calc[0] = True

#         return start_point

#     def get_trs_from_keyframe_points(self, frame_i):
#         config = bpy.context.scene.config
#         flag = bpy.context.scene.flag

#         index = 0
#         action = bpy.data.actions[self.name]

#         for joint in self.joints:
#             cur_trs = joint.trs.copy()

#             if joint.index in config.FINGER_INDEX and flag.model.except_finger:
#                 index += 3
#                 continue

#             if joint.has_loc:
#                 loc_x = action.fcurves[index].keyframe_points[frame_i]
#                 loc_y = action.fcurves[index+1].keyframe_points[frame_i]
#                 loc_z = action.fcurves[index+2].keyframe_points[frame_i]
                
#                 translate_matrix = config.IDENTITY.copy()
#                 translate_matrix[:3,3] = np.array([loc_x.co[1], loc_y.co[1], loc_z.co[1]])
#                 bone_translate_matrix = joint.bone_rest_matrix @ translate_matrix
#                 cur_loc = bone_translate_matrix[:3,3] + joint.rest_head_local

#                 index += 3
#             else:
#                 cur_loc = joint.rest_head_local
            
#             if joint.has_rot:
#                 rot_x = action.fcurves[index].keyframe_points[frame_i]
#                 rot_y = action.fcurves[index+1].keyframe_points[frame_i]
#                 rot_z = action.fcurves[index+2].keyframe_points[frame_i]
                
#                 bone_rotation_matrix = np.array(Euler((rot_x.co[1], rot_y.co[1], rot_z.co[1]), joint.rot_order_str).to_matrix().to_4x4())
#                 rotation_matrix = joint.bone_rest_matrix @ bone_rotation_matrix @ joint.bone_rest_matrix_inv
#                 cur_rot = rotation_matrix[:3,:3]

#                 index += 3
        
#             joint.trs = config.IDENTITY.copy()
#             joint.trs[:3,:3] = cur_rot
#             joint.trs[:3,3] = cur_loc

#         return

#     def pose_calculation(self, start, end, without_acp=False):
#         flag = bpy.context.scene.flag

#         if start > end:
#             Util.print(f'invalid range')
#             return

#         Util.print(f'pose calcuation {start} {end}')

#         if start < 0:
#             start = 1 
            
#         t = time.time()

#         for frame_i in range(start,end):
#             if frame_i % 1000 == 0:
#                 print(f'processing {frame_i} ... ')
#             input_line = self.calcInput(frame_i)
#             self.parse_input(input_line, frame_i)       
#             # self.set_keyframe_points(frame_i)
#             if flag.IKNET:
#                 if flag.IKNET_TYPE == 'LIMB':
#                     self.post_processing_by_limb_ik(frame_i)
#                 else:
#                     self.post_processing(frame_i)
#             else:
#                 self.set_keyframe_points(frame_i)
#             self.update_context_motion_path(frame_i)
#             self.evaluation_setting(frame_i)

#         print(f'pose calc end: {time.time() - t}')
        
#     def cut(self, start, end):
#         config = bpy.context.scene.config

#         for joint in self.joints:
#             joint.local_transforms = joint.local_transforms[start:end]
#             joint.velocities = joint.velocities[start:end]
#             joint.heights = joint.heights[start:end]

#         self.movement_path.cut(start, end)

#         for key in self.keyjoint_path:
#             kjp = self.keyjoint_path[key]

#             kjp.cut(start, end)

#         self.terrain = self.terrain[start:end]
#         for ee in config.END_EFFECTOR_INDEX:
#             self.contact_point[ee] = self.contact_point[ee][start:end]

#         self.frame_count = end - start

#         self.on_frame_count_change()
#         self.initiate()

#         Util.cut_verts(self.name, start, end)

#         action = bpy.data.objects[self.name].animation_data.action
#         for fcurve in action.fcurves:
#             kp = fcurve.keyframe_points
#             size = self.frame_count
#             while(len(kp) > size):
#                 kp.remove(kp[size])

#         bpy.context.view_layer.objects.active = bpy.data.objects[self.name + ' motion paths']
#         bpy.ops.object.mode_set(mode = 'OBJECT')

#         return 

#     def append(self, t_char, head_mw, tail_mw):
#         config = bpy.context.scene.config
        
#         inv_h_l2g = np.linalg.inv(Util.local2global(head_mw))
#         t_l2g = Util.local2global(tail_mw)
#         tail_wrt_head_l2g = inv_h_l2g @ t_l2g

#         for joint in self.joints:
#             t_joint = t_char.joints[joint.index]

#             joint.local_transforms = np.concatenate((joint.local_transforms, tail_wrt_head_l2g @ t_joint.local_transforms), axis=0)
#             joint.global_transforms = np.concatenate((joint.global_transforms, tail_wrt_head_l2g @ t_joint.global_transforms), axis=0)
#             joint.velocities = np.concatenate((joint.velocities, (tail_wrt_head_l2g[:3,:3] @ t_joint.velocities.T).T), axis=0)
        
#         self.movement_path.append(t_char.movement_path, tail_wrt_head_l2g, self.frame_time)
        
#         for key in self.keyjoint_path:
#             kjp = self.keyjoint_path[key]
#             tail_kjp = t_char.keyjoint_path[key]

#             kjp.append(tail_kjp, tail_wrt_head_l2g, self.frame_time)

#         self.terrain = np.append(self.terrain, t_char.terrain, axis=0)
#         for ee in config.END_EFFECTOR_INDEX:
#             self.contact_point[ee] = np.append(self.contact_point[ee], t_char.contact_point[ee], axis=0)
        
#         for i, joint in enumerate(self.joints):
#             joint.heights = np.append(joint.heights, t_char.joints[i].heights, axis=0) 
        
#         self.frame_count = self.frame_count + t_char.frame_count
#         self.on_frame_count_change()
        
#         self.initiate(flush_calc=False)

#         Util.expand_keyframe_points(self.name, t_char.frame_count)

#         return 

#     def stitching(self, pivot, _range):
#         config = bpy.context.scene.config
#         full_stitching = False

#         self.movement_path.stitching(pivot, _range, self.frame_time)

#         for key in self.keyjoint_path:
#             kjp = self.keyjoint_path[key]

#             kjp.stitching(pivot, _range, self.frame_time)

#         rt = bpy.data.objects[f'{self.name} motion paths']
#         for i in range(_range):
#             if full_stitching:
#                 rt.data.vertices[pivot - _range + i].co = self.movement_path.position[pivot - _range + i]
#             rt.data.vertices[pivot + i].co = self.movement_path.position[pivot + i]
            
#         rt.data.validate()
#         rt.data.update()

#         for child in rt.children:
#             key = Util.name2key(child.name.split()[-1])
#             for i in range(_range):
#                 if full_stitching:
#                     child.data.vertices[pivot - _range + i].co = self.keyjoint_path[key].position[pivot - _range + i]
#                 child.data.vertices[pivot + i].co = self.keyjoint_path[key].position[pivot + i]

#             child.data.validate()
#             child.data.update()

#         for key in self.keyjoint_path:
#             if key in config.END_EFFECTOR_INDEX:
#                 for i in range(pivot-_range, pivot+_range):
#                     self.contact_point[key][i] = False 

#         return 
        
#     def insert(self, pivot, src_char):
#         config = bpy.context.scene.config

#         for joint in self.joints:
#             s_joint = src_char.joints[joint.index]

#             head_height = joint.heights[:pivot].copy()
#             head_height = np.concatenate((head_height, s_joint.heights), axis=0)
#             joint.heights = np.concatenate((head_height, joint.heights[pivot:]), axis=0)

#         for ee in config.END_EFFECTOR_INDEX:
#             s_cp = src_char.contact_point[ee]

#             head_cp = self.contact_point[ee][:pivot].copy()
#             head_cp = np.concatenate((head_cp, s_cp), axis=0)
#             self.contact_point[ee] = np.concatenate((head_cp, self.contact_point[ee][pivot:]), axis=0)
            
#         return

#     def expand(self, size):
#         config = bpy.context.scene.config
        
#         size_diff = size - self.frame_count
        
#         if size_diff > 0:
#             for joint in self.joints:
#                 empty_mats = np.tile(config.IDENTITY, (size_diff,1,1))
#                 joint.local_transforms = np.concatenate((joint.local_transforms, empty_mats),axis=0)
#                 joint.global_transforms = np.concatenate((joint.global_transforms, empty_mats), axis=0)
#                 empty_vels = np.zeros((size_diff,3))
#                 joint.velocities = np.concatenate((joint.velocities, empty_vels), axis=0)
#                 empty_heights = np.zeros((size_diff,))
#                 joint.heights = np.concatenate((joint.heights, empty_heights), axis=0)

#             self.terrain = np.concatenate((self.terrain, np.zeros((size_diff,3))), axis=0)
#             for ee in config.END_EFFECTOR_INDEX:
#                 self.contact_point[ee] = np.append(self.contact_point[ee], np.zeros((size_diff,)), axis=0)
        
#         self.movement_path = MP.PathState(size)
#         for key in self.keyjoint_path:
#             self.keyjoint_path[key] = MP.PathState(size, key)

#         self.frame_count = size
#         self.on_frame_count_change()
#         self.initiate()

#         return 
