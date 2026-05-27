from typing import Tuple

import numpy as np
import os
import time

from utils.common import look_rotation_xz_with_sides_multi, look_rotation_xz_multi, normalize, gaussian_filter, signed_angle_xz

class ContactStatus:
    def __init__(self, bound, globs):
        self.bound = bound
        gs = globs[bound[0]:bound[-1]+1,:3,3].copy()
        heights = gs[:,1]
        h = np.argsort(heights)[0]
        self.point = gs[h]
        self.timing = bound[0] + h

    def is_here(self, frame_idx):
        if frame_idx in self.bound:
            return self.point
            
        else:
            return None
      
class PathInfo:
    __slots__ = ('size', 'key', 'trs', 'velocity')

    def __init__(self, size: int, key: int = -1):
        self.size = size
        self.key = key
        self.trs = np.tile(np.identity(4), (size, 1, 1))
        self.velocity = np.zeros((size, 3))

    def __getitem__(self, idx: int) -> np.ndarray:
        return self.trs[idx]

    def get_position(self):
        return self.trs[:, :3, 3]

class Motion:
    __slots__ = (
        'bvh_name',
        'joints',
        'frame_count',
        'frame_time',
        'movement_path',
        'keyjoint_path',
        'contact',
        'ground',
        'terrain'
    )
    
    def __init__(self, config, flag, bvh_data=None):
        if bvh_data:
            self.bvh_name = bvh_data.id
            self.joints = bvh_data.bvh_nodes
            self.frame_count = bvh_data.frame_count
            self.frame_time = bvh_data.frame_time

            self.contact = {}
            for idx in config.dataset.end_effector_index:
                self.contact[idx] = [False] * self.frame_count
            
            self.get_fullbody_motion_path(config, flag)


            self.terrain = np.zeros((self.frame_count,3))
            if flag.model.dataset == 'LaFAN1':
                if bvh_data.id == 'obstacles':
                    self.get_contact_info(config, use_height_threshold=False)
                    self.get_terrain_info(config)
                else:
                    self.get_contact_info(config, use_height_threshold=False)
            elif flag.model.dataset == 'AMASS':
                max_root_height = np.max(self.joints[0].global_transforms[:, 1, 3])
                if max_root_height >= 1.5:  
                    self.get_contact_info(config, use_height_threshold=False)
                    self.get_terrain_info(config)
                    # flat terrain이 아닌 모션을 파일에 기록
                    with open('uneven_terrain.txt', 'a', encoding='utf-8') as f:
                        f.write(f'{bvh_data.id}\n')
                else:
                    self.get_contact_info(config, use_height_threshold=False)

        return
                
    def get_fullbody_motion_path(self, config, flag):
        frame_count = self.frame_count
        frame_time = self.frame_time
        
        movement_path = PathInfo(frame_count)
        root = self.joints[0]
        root_trs = root.global_transforms.copy()
        movement_path.trs[:,:3,3] = root_trs[:,:3,3]
        movement_path.trs[:,1,3] = 0.
        
        root_forw_vec = root_trs[:,:3, 2]
        root_forw_vec[:,1] = 0.
        movement_path.trs[:, :3, :3] = look_rotation_xz_multi(root_forw_vec)
        movement_path.velocity = root.velocities.copy()
        movement_path.velocity[:,1] = 0.
            
        self.movement_path = movement_path
        
        self.keyjoint_path = {}
        for key in config.dataset.keyjoint_index:
            kj = self.joints[key]
            kjp = PathInfo(frame_count, key)

            kj_trs = kj.global_transforms.copy()
            kjp.trs = kj_trs
            kjp.velocity = kj.velocities.copy()
        
            self.keyjoint_path[key] = kjp
            
        return

    def get_movement_path(self, cur: int, last_idx: int, time_window: int, interval: int) -> PathInfo:
        return self._get_path(cur, self.movement_path, last_idx, time_window, interval)

    def get_keyjoint_path(self, cur: int, key: int, last_idx: int, time_window: int, interval: int) -> PathInfo:
        return self._get_path(cur, self.keyjoint_path[key], last_idx, time_window, interval)

    def _get_path(self, cur: int, path_info: PathInfo, last_idx: int, time_window: int, interval: int) -> PathInfo:
        traj = PathInfo(time_window)
        window_size = int(time_window / 2)
        for i in range(time_window):
            idx = cur + (i - window_size) * interval
            traj.trs[i], traj.velocity[i] = self._get_path_point(idx, path_info, last_idx)
        return traj

    def _get_path_point(self, frame_idx: int, path_info: PathInfo, last_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        if 0 <= frame_idx <= last_idx:
            trs = path_info.trs[frame_idx].copy()
            vel = path_info.velocity[frame_idx].copy()
        elif frame_idx < 0:
            # 0 이전 시점: 0 프레임을 기준으로 대칭
            mirror_idx = -frame_idx
            trs = path_info.trs[mirror_idx].copy()
            start_pos = path_info.trs[0, :3, 3]
            mirror_pos = trs[:3, 3].copy()
            trs[:3, 3] = start_pos - (mirror_pos - start_pos)
            vel = path_info.velocity[mirror_idx].copy()
        else:
            # 마지막 프레임 이후: 마지막 프레임을 기준으로 대칭
            mirror_idx = last_idx - (frame_idx - last_idx)
            trs = path_info.trs[mirror_idx].copy()
            last_pos = path_info.trs[last_idx, :3, 3]
            mirror_pos = trs[:3, 3].copy()
            trs[:3, 3] = last_pos + (last_pos - mirror_pos)
            vel = path_info.velocity[mirror_idx].copy()
        return trs, vel

    def get_ground_info(self, config):
        ground = {}    
        for idx in config.dataset.end_effector_index:
            ground[idx] = []    
            con = self.contact[idx]
            open_bound = False
            bound = []
            for i in range(self.frame_count):
                if not con[i]:
                    if open_bound:
                        con_stat = ContactStatus(bound, self.joints[idx].global_transforms)
                        ground[idx].append(con_stat)
                        bound = []
                        open_bound = False
                        
                    continue            
                
                if not open_bound:
                    open_bound = True
                bound.append(i)
        
        for idx in config.dataset.end_effector_index:
            grn = ground[idx]
            if grn[-1].bound[-1] < self.frame_count:
                bound = [i for i in range(grn[-1].bound[-1]+1, self.frame_count)]                
                last_stat = ContactStatus(bound, self.joints[idx].global_transforms)
                grn.append(last_stat)
                
        self.ground = ground

        return 

    def get_contact_info(self, config, use_height_threshold=True):
        n = 0
        for i in range(self.frame_count):
            for idx in config.dataset.end_effector_index:
                joint = self.joints[idx]
                vel = joint.velocities[i]
                spd = np.linalg.norm(vel) < config.dataset.speed_threshold
                if use_height_threshold:
                    height = joint.global_transforms[i][1,3] < config.dataset.height_threshold
                else:
                    height = True
                
                self.contact[idx][i] = spd and height 

        return

    def get_terrain_info(self, config):
        self.get_ground_info(config)
        for cur in range(self.frame_count):
            point = {}
            for idx in config.dataset.end_effector_index:
                x = None; y = None; z = None
                if self.contact[idx][cur]:
                    for j, gr in enumerate(self.ground[idx]):
                        y = gr.is_here(cur)
                        if y is not None:
                            x = self.ground[idx][j-1].point if j > 0 else y.copy()
                            z = self.ground[idx][j+1].point if j < len(self.ground[idx]) - 1 else y.copy()
                            t = gr.timing
                            break
                else:
                    gr_start = 0
                    gr_end = -1
                    ground = self.ground[idx]
                    for j,gr in enumerate(ground):
                        gr_start = gr.bound[0]                            
                        if gr_end < cur and cur < gr_start:
                            prev = j-1 if j > 0 else j
                            current = j
                            _next = j+1 if j < len(ground) - 1 else j
                            
                            y = gr.point
                            x = ground[prev].point
                            z = ground[_next].point
                            t = gr.timing
                            
                        gr_end = gr.bound[-1]

                if y is None:
                    y = self.ground[idx][-1].point
                    x = self.ground[idx][-2].point
                    z = self.ground[idx][-1].point
                    t = self.ground[idx][-1].timing
                point[idx] = {'x':x, 'y':y, 'z':z, 'timing': t}
                
            e1 = config.dataset.end_effector_index[0]; e2 = config.dataset.end_effector_index[1]
            if point[e1]['timing'] > point[e2]['timing']:
                red = e1
                blue = e2
            else:
                red = e2
                blue = e1
                    
            root = self.joints[0]

            p_red = point[red]['y'].copy(); p_red[1] = 0.
            p_blue = point[blue]['y'].copy(); p_blue[1] = 0.
            p_joint = root.global_transforms[cur][:3,3].copy()

            cond = np.dot((p_red - p_blue), (p_joint - p_blue)) > 0.

            if cond:
                a = point[red]['y']
                b = point[blue]['y']
            else:
                a = point[red]['x']
                b = point[blue]['y']

            rt_pos = root.global_transforms[:, :3, 3]
            vel = rt_pos[cur+1] - rt_pos[cur] if cur < self.frame_count - 1 else rt_pos[cur] - rt_pos[cur-1]
                    
            if np.linalg.norm(vel) < 0.1:
                forw = normalize(point[red]['y'] - point[red]['x'])
                if np.linalg.norm(forw) == 0:
                    forw = normalize(point[red]['z'] - point[red]['y'])
            else:
                forw = normalize(vel)
            up = config.constants.up if hasattr(config, 'constants') else np.array([0,1,0])
            norm = normalize(np.cross(up,forw))

            D = -np.dot(norm, rt_pos[cur])
            A,B,C = norm

            da = np.dot(norm, a) + D
            pa = a - da * norm
            db = np.dot(norm, b) + D
            pb = b - db * norm

            a = pa; b = pb

            c = p_joint
            if np.linalg.norm(a-b) < 0.1:
                forw = normalize(point[red]['y'] - point[red]['x'])
                if np.linalg.norm(forw) == 0:
                    forw = normalize(point[red]['z'] - point[red]['y'])
            else:
                forw = normalize(a-b)
            side = normalize(np.cross(config.constants.up, forw))
            norm = normalize(np.cross(forw,side))

            D = -np.dot(norm, a)
            A,B,C = norm

            node.heights[cur] = -1 * (A * c[0] + C * c[2] + D) / B
            if node.heights[cur] < 0.:
                node.heights[cur] = 0. 
            if node.heights[cur] - node.heights[cur-1] > 1.:
                node.heights[cur] = node.heights[cur-1]

            self.terrain[cur] = root.global_transforms[cur,:3,3].copy()
            self.terrain[cur][1] = root.heights[cur]
            
        SIGMA = 3
        for key in self.keyjoint_path:
            node = self.bvh_nodes[key]
            node.heights = gaussian_filter(node.heights, SIGMA)
        self.terrain[:,1] = gaussian_filter(self.terrain[:,1], SIGMA)

        mvp = self.movement_path
        for i in range(self.frame_count):
            mvp.trs[i, 1, 3] = self.terrain[i][1]
            if i > 0:
                mvp.velocity[i][1] = (self.terrain[i][1] - self.terrain[i-1][1]) / self.frame_time
        return

    # IOFormat.py의 함수들을 Motion 클래스의 메소드로 추가
    def root_traj_format(self, config, root_traj, inv):
        input_line = np.zeros(config.model.mv_path_size)
        input_idx = 0
        for i in range(config.model.time_window):
            mat = inv @ root_traj[i]
            position = mat[:3, 3]
            velocity = inv[:3, :3] @ root_traj.velocity[i]
            
            input_line[input_idx:input_idx+3] = position
            input_line[input_idx+3:input_idx+6] = velocity
            input_idx += config.model.root_channel
        return input_line

    def keyjoint_traj_format(self, config, key_traj, inv):
        input_line = np.empty(config.model.kj_path_size)
        input_idx = 0
        for key in config.dataset.keyjoint_index:
            traj = key_traj[key]
            for j in range(config.model.time_window):
                mat = inv @ traj[j]
                position = mat[:3, 3]
                vel = inv[:3, :3] @ traj.velocity[j]
                
                input_line[input_idx:input_idx+3] = position
                input_line[input_idx+3:input_idx+6] = vel
                input_idx += config.model.keytraj_channel
        return input_line

    def pose_format(self, config, joints, io_idx, inv, except_finger):
        input_line = np.empty(config.model.pose_size)
        input_idx = 0
        root_position = (inv @ joints[0].global_transforms[io_idx])[:3, 3]
        input_line[input_idx:input_idx+3] = root_position
        input_idx += 3
        for joint in joints:
            if except_finger and hasattr(config.dataset, 'finger_index') and joint.index in config.dataset.finger_index:
                continue
            mat = inv @ joint.global_transforms[io_idx]
            forward = mat[:3, 2]
            up = mat[:3, 1]
            vel = inv[:3, :3] @ joint.velocities[io_idx]
            
            input_line[input_idx:input_idx+3] = forward
            input_line[input_idx+3:input_idx+6] = up
            input_line[input_idx+6:input_idx+9] = vel
            input_idx += config.model.pose_channel
        
        return input_line

    def output_rotation_format(self, config, root_traj, key_traj, inv):
        input_line = np.empty(config.model.rot_info_size)
        input_idx = 0

        for i in range(config.model.time_window):
            idx = i
            mat = inv @ root_traj[idx]
            forward = mat[:3, 2]
            
            input_line[input_idx] = forward[0]
            input_line[input_idx+1] = forward[2]
            input_idx += config.model.root_rot_channel

        for key in config.dataset.keyjoint_index:
            traj = key_traj[key]
            for j in range(config.model.time_window):
                mat = inv @ traj[j]
                forward = mat[:3, 2]
                up = mat[:3, 1]
                
                input_line[input_idx:input_idx+3] = forward
                input_line[input_idx+3:input_idx+6] = up
                input_idx += config.model.keytraj_rot_channel
        
        return input_line

    def contact_format(self, config, io_idx, contact):
        input_line = np.empty(config.model.contact_channel)
        input_idx = 0
        for idx in config.dataset.end_effector_index:
            if io_idx == 0:
                contact_switch = 0
            else:
                contact_switch = 1 if contact[idx][io_idx-1] and contact[idx][io_idx] else 0
            input_line[input_idx] = contact_switch
            input_idx += 1
        return input_line

    def root_update_format(self, config, flag, cur_inv_root, nxt_root):
        delta = cur_inv_root @ nxt_root
        y_ang = signed_angle_xz(config.constants.forward, delta[:3, 2])
        root_update = delta[:, 3]
        root_update[3] = y_ang
        return root_update

    def char_frame_format(self, char_frame):
        return char_frame.reshape(-1,)

    def kj_position_format(self, config, motion, io_idx):
        input_line = np.empty(config.model.gt_kj_position_size)
        input_idx = 0
        for key in config.dataset.keyjoint_index:
            kj = motion.keyjoint_path[key]
            input_line[input_idx:input_idx+3] = kj.trs[io_idx, :3, 3].copy()
            input_idx += 3
        return input_line

    def constraint_format(self, config, flag, motion, inv_roots, io_idx):
        input_line = np.zeros((len(config.dataset.const_target), 3))
        input_idx = 0
        for ci in range(len(config.dataset.const_target_f)):
            tidx = config.dataset.const_target_f[ci]
            joint = motion.joints[tidx]
            inv = inv_roots[io_idx]
            mat = inv @ joint.global_transforms[io_idx]
            input_line[ci] = mat[:3, 3]
        return input_line
