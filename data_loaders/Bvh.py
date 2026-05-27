import numpy as np
from typing import List, Dict, Optional
from utils.common import euler_rotation, get_distance_from_position_sequence, get_diff_from_velocity_sequence

EUL_ORDER_LOOKUP = {
    (None, None, None): 'XYZ',  
    (0, 1, 2): 'XYZ',
    (0, 2, 1): 'XZY',
    (1, 0, 2): 'YXZ',
    (1, 2, 0): 'YZX',
    (2, 0, 1): 'ZXY',
    (2, 1, 0): 'ZYX',
}

class BvhNode:
    __slots__ = (
        'name', 'parent', 'children', 'rest_head_local', 'rest_head_world', 'rest_tail_local', 'rest_tail_world', 
        'channels', 'rot_order', 'rot_order_str', 'anim_data', 'has_loc', 'has_rot', 'index', 
        'local_transforms', 'global_transforms', 'velocities', 'speeds', 'accels', 'temp',
        
        'bone_rest_matrix', 'bone_rest_matrix_inv',
        'glob_trs', 'trs', 'prev_trs', 'prev_glob_trs', 'velocity', 'heights',
        # for evaluation
        'calced_velocities', 'JPE', 'JRE', 'contact_vel', 'body_movement', 'jerks', 'path_diff'
    )
    def __init__(self, name: str, rest_head_world: np.ndarray, rest_head_local: np.ndarray, parent: Optional['BvhNode'],
                 channels: List[int], rot_order: List[Optional[int]], index: int):
        self.name = name
        self.rest_head_world = rest_head_world
        self.rest_head_local = rest_head_local
        self.rest_tail_world = None
        self.rest_tail_local = None
        self.parent = parent
        self.channels = np.array(channels, dtype=int)
        self.rot_order = tuple(rot_order)
        self.rot_order_str = EUL_ORDER_LOOKUP[self.rot_order]
        self.index = index
        self.has_loc = any(c != -1 for c in channels[:3])
        self.has_rot = any(c != -1 for c in channels[3:])
        self.children = []

    def __repr__(self):
        return f"BvhNode(name='{self.name}', rest_loc={self.rest_head_local})"
    
    def get_local_transform(self, frame_count: int) -> None:
        identity = np.identity(4)
        if self.has_rot:
            rotate_idx = self.channels[3:] % 3
            rot_data = self.anim_data[:, 3:]
            rotate_angle = rot_data[:, rotate_idx]
            axis = [self.rot_order_str] * frame_count
            local_trans = np.array(list(map(euler_rotation, rotate_angle, axis)))
        else:
            local_trans = np.tile(identity.copy(), (frame_count, 1)).reshape(-1, 4, 4)
            
        if self.has_loc:
            loc_idx = self.channels[:3] % 3
            loc_data = self.anim_data[:, :3]
            local_trans[:, :3, 3] = loc_data[:, loc_idx]
        else:
            local_trans[:, :3, 3] = self.rest_head_local
        self.local_transforms = local_trans

    def set_global_transform(self, frame_count: int) -> None:
        self.get_local_transform(frame_count)
        if self.parent is None:
            self.global_transforms = self.local_transforms.copy()
        else:
            self.global_transforms = self.parent.global_transforms @ self.local_transforms

    def get_velocities(self, frame_time: float) -> None:
        pos_seq = self.global_transforms[:, :3, 3].copy()
        self.velocities = get_distance_from_position_sequence(pos_seq) / frame_time
        self.speeds = np.linalg.norm(self.velocities, axis=1)

    def get_accelerations(self, frame_time: float) -> None:
        vel_seq = self.velocities.copy()
        self.accels = get_diff_from_velocity_sequence(vel_seq) / frame_time

    def initial_trs_setting(self):
        self.trs = self.local_transforms[0].copy(); self.prev_trs = self.trs.copy()
        self.glob_trs = self.global_transforms[0].copy(); self.prev_glob_trs = self.glob_trs.copy()
        self.velocity = self.velocities[0].copy()

def sorted_nodes(bvh_nodes: Dict[str, BvhNode]) -> List[BvhNode]:
    bvh_nodes_list = list(bvh_nodes.values())
    bvh_nodes_list.sort(key=lambda bvh_node: bvh_node.index)
    return bvh_nodes_list

class Bvh:
    __slots__ = ('id', 'bvh_nodes', 'frame_count', 'frame_time')

    def __init__(self, filepath: str, unit_scale: float):
        self.id = self._extract_id(filepath)
        file_lines = self._read_file_lines(filepath)
        hierarchy_lines, motion_lines = self._split_hierarchy_motion(file_lines)
        self.bvh_nodes = self._parse_hierarchy(hierarchy_lines)
        self.frame_count, self.frame_time, motion_data = self._parse_motion_header(motion_lines)
        self._node_setting(unit_scale)
        self._parse_motion_data(motion_data, self.bvh_nodes, unit_scale)
        self._postprocess_bvh_nodes(self.bvh_nodes)

    def _extract_id(self, filepath: str) -> str:
        return filepath.split('/')[-1].split('.')[0]

    def _read_file_lines(self, filepath: str):
        with open(filepath, 'r') as file:
            file_lines = file.readlines()
        if len(file_lines) == 1:
            file_lines = file_lines[0].split('\r')
        return [ll for ll in (l.split() for l in file_lines) if ll]

    def _split_hierarchy_motion(self, file_lines):
        for idx, line in enumerate(file_lines):
            if line[0].lower() == 'motion':
                return file_lines[:idx], file_lines[idx:]
        raise Exception("BVH 파일에 'MOTION' 섹션이 없습니다.")

    def _parse_hierarchy(self, hierarchy_lines):
        bvh_nodes = {None: None}
        bvh_nodes_serial = [None]
        channel_index = -1
        line_idx = 0
        while line_idx < len(hierarchy_lines):
            line = hierarchy_lines[line_idx]
            if line[0].lower() in {'root', 'joint'}:
                if len(line) > 2:
                    line[1] = '_'.join(line[1:])
                    line = line[:2]
                name = line[1]
                line_idx += 2  # offset
                rest_head_local = np.array([
                    hierarchy_lines[line_idx][1],
                    hierarchy_lines[line_idx][2],
                    hierarchy_lines[line_idx][3],
                ], dtype=np.float64) 
                line_idx += 1  # channels
                my_channel = [-1, -1, -1, -1, -1, -1]
                my_rot_order = [None, None, None]
                rot_count = 0
                for channel in hierarchy_lines[line_idx][2:]:
                    channel = channel.lower()
                    channel_index += 1
                    if channel == 'xposition':
                        my_channel[0] = channel_index
                    elif channel == 'yposition':
                        my_channel[1] = channel_index
                    elif channel == 'zposition':
                        my_channel[2] = channel_index
                    elif channel == 'xrotation':
                        my_channel[3] = channel_index
                        my_rot_order[rot_count] = 0
                        rot_count += 1
                    elif channel == 'yrotation':
                        my_channel[4] = channel_index
                        my_rot_order[rot_count] = 1
                        rot_count += 1
                    elif channel == 'zrotation':
                        my_channel[5] = channel_index
                        my_rot_order[rot_count] = 2
                        rot_count += 1
                my_parent = bvh_nodes_serial[-1]
                if my_parent is None:
                    rest_head_world = np.array(rest_head_local)
                else:
                    rest_head_world = my_parent.rest_head_world + rest_head_local
                
                bvh_node = bvh_nodes[name] = BvhNode(
                    name,
                    rest_head_world,
                    rest_head_local,
                    my_parent,
                    my_channel,
                    my_rot_order,
                    len(bvh_nodes) - 1,
                )
                bvh_nodes_serial.append(bvh_node)
            if line[0].lower() == 'end' and line[1].lower() == 'site':
                line_idx += 2
                
                rest_tail = np.array([
                    float(hierarchy_lines[line_idx][1]),
                    float(hierarchy_lines[line_idx][2]),
                    float(hierarchy_lines[line_idx][3]),
                ])

                bvh_nodes_serial[-1].rest_tail_world = bvh_nodes_serial[-1].rest_head_world + rest_tail
                bvh_nodes_serial[-1].rest_tail_local = bvh_nodes_serial[-1].rest_head_local + rest_tail

                bvh_nodes_serial.append(None)
                
            if len(line) == 1 and line[0] == '}':
                bvh_nodes_serial.pop()
            line_idx += 1
            
        del bvh_nodes[None]
        del bvh_nodes_serial
        
        return sorted_nodes(bvh_nodes)

    def _parse_motion_header(self, motion_lines):
        frame_count = None
        frame_time = None
        motion_data_start = 0
        for idx, line in enumerate(motion_lines):
            if len(line) == 2 and line[0].lower() == 'frames:':
                frame_count = int(line[1])
            if len(line) == 3 and line[0].lower() == 'frame' and line[1].lower() == 'time:':
                frame_time = float(line[2])
                motion_data_start = idx + 1
                break
        if frame_count is None or frame_time is None:
            raise Exception("BVH 모션 헤더 파싱 실패")
        return frame_count, frame_time, motion_lines[motion_data_start:]

    def _node_setting(self, unit_scale):
        bvh_nodes = self.bvh_nodes
        
        for node in bvh_nodes:
            parent = node.parent
            if parent:
                parent.children.append(node)         
                
        for node in bvh_nodes:
            if node.rest_tail_world is None:
                if len(node.children) == 0:
                    node.rest_tail_world = np.array(node.rest_head_world)
                    node.rest_tail_local = np.array(node.rest_head_local)
                elif len(node.children) == 1:
                    node.rest_tail_world = np.array(node.children[0].rest_head_world)
                    node.rest_tail_local = node.rest_head_local + node.children[0].rest_head_local
                else:
                    rest_tail_world = np.array([0.0, 0.0, 0.0])
                    rest_tail_local = np.array([0.0, 0.0, 0.0])
                    for child in node.children:
                        rest_tail_world += child.rest_head_world
                        rest_tail_local += child.rest_head_local

                    node.rest_tail_world = rest_tail_world * (1.0 / len(node.children))
                    node.rest_tail_local = rest_tail_local * (1.0 / len(node.children))
            
            if np.linalg.norm(node.rest_tail_local - node.rest_head_local) <= 0.001:
                print("\tzero length node found:", node.name)
                node.rest_tail_local[1] = node.rest_tail_local[1] + 1. / 10
                node.rest_tail_world[1] = node.rest_tail_world[1] + 1. / 10

        for node in bvh_nodes:
            node.rest_head_world *= unit_scale
            node.rest_head_local *= unit_scale
            if node.rest_tail_world is not None:
                node.rest_tail_world *= unit_scale
            if node.rest_tail_local is not None:
                node.rest_tail_local *= unit_scale
            
        return bvh_nodes
        

    def _parse_motion_data(self, motion_data, bvh_nodes, unit_scale):
        for node in bvh_nodes:
            node.anim_data = np.empty((self.frame_count, 6))
        for frame_idx, line in enumerate(motion_data):
            for node in bvh_nodes:
                lx = ly = lz = rx = ry = rz = 0.0
                channels = node.channels
                if channels[0] != -1:
                    lx = unit_scale * float(line[channels[0]])
                if channels[1] != -1:
                    ly = unit_scale * float(line[channels[1]])
                if channels[2] != -1:
                    lz = unit_scale * float(line[channels[2]])
                if channels[3] != -1 or channels[4] != -1 or channels[5] != -1:
                    rx = np.radians(float(line[channels[3]]))
                    ry = np.radians(float(line[channels[4]]))
                    rz = np.radians(float(line[channels[5]]))
                node.anim_data[frame_idx] = [lx, ly, lz, rx, ry, rz]

    def _postprocess_bvh_nodes(self, bvh_nodes):
        for node in bvh_nodes:
            node.set_global_transform(self.frame_count)
            node.get_velocities(self.frame_time)
            node.get_accelerations(self.frame_time)
            node.heights = np.zeros((self.frame_count,))
