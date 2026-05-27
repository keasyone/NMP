import yaml
import numpy as np
import torch
import os

from utils.common import DotDict

class Flag:
    def __init__(self, yaml_path="settings/flag.yaml"):
        with open(yaml_path, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        # key를 모두 소문자로 변환하여 DotDict로 저장
        d_lower = {k.lower(): v for k, v in d.items()}
        for k, v in d_lower.items():
            setattr(self, k, v)
        self.__dict__ = DotDict(self.__dict__)
        # 동적으로 변하는 값은 코드에서 별도 처리
        
class Configuration:
    def __init__(self, yaml_path="settings/config.yaml", epochs=None):
        from utils.common import DotDict
        
        with open(yaml_path, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
            
        # 계층 구조를 그대로 DotDict로 저장
        for k, v in d.items():
            setattr(self, k, DotDict(v) if isinstance(v, dict) else v)
        
        for key, value in d['path'].items():
            if isinstance(value, str) and key.endswith('_path'):
                setattr(self.path, key, value)
                
        if epochs is not None:
            self.training.epochs = epochs

    def set_variables(self, flag):
        # flag/데이터셋에 따라 변동되는 값만 동적으로 생성
        if flag.model.dataset == 'LaFAN1':
            self.dataset.unit_scale = 0.01
            self.model.context_interval = 5
            self.dataset.height_threshold = 0.1
            self.dataset.speed_threshold = 0.4
            
            self.dataset.fk_parents = torch.tensor([[-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]])
            self.dataset.fk_positions = torch.tensor([[[ 0., 0., 0.],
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
                                [-0.126757, -9.343141, 18.523344]]])
            self.dataset.fk_positions *= self.dataset.unit_scale
            
            if flag.model.except_finger:
                self.dataset.joint_list = [
                    "Hips", "Spine", "Spine1", "Spine2", "Neck",
                    "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", 
                    "LeftHandThumb1", "LeftHandThumb2", "LeftHandThumb3", "LeftHandIndex1", "LeftHandIndex2",
                    "LeftHandIndex3", "LeftHandMiddle1", "LeftHandMiddle2", "LeftHandMiddle3", "LeftHandRing1",
                    "LeftHandRing2", "LeftHandRing3", "LeftHandPinky1", "LeftHandPinky2", "LeftHandPinky3",
                    "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumb1", 
                    "RightHandThumb2", "RightHandThumb3", "RightHandIndex1", "RightHandIndex2", "RightHandIndex3",
                    "RightHandMiddle1", "RightHandMiddle2", "RightHandMiddle3", "RightHandRing1", "RightHandRing2",
                    "RightHandRing3", "RightHandPinky1", "RightHandPinky2", "RightHandPinky3", "LeftUpLeg", 
                    "LeftLeg", "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", 
                    "RightFoot", "RightToeBase"]
                self.dataset.finger_index = [10, 11, 12, 13, 14,
                                    15, 16, 17, 18, 19,
                                    20, 21, 22, 23, 24,
                                    29, 30, 31, 32, 33,
                                    34, 35, 36, 37, 38,
                                    39, 40, 41, 42, 43]
                if flag.model.joint_type == 'fulljoint':
                    self.dataset.keyjoint_index = [0, 1, 2, 3, 4, 5, 
                                            44, 45, 46, 47, 48, 49, 50, 51,
                                            6, 7, 8, 9, 25, 26, 27, 28]
                    self.dataset.except_finger_keyjoint_index = [0, 1, 2, 3, 4, 5, 14, 15, 16, 17, 18, 19, 20, 21, 6, 7, 8, 9, 10, 11, 12, 13]
                elif flag.model.joint_type == 'keyjoint':
                    self.dataset.keyjoint_index = [0, 3, 5, 
                                            45, 46, 49, 50,
                                            8, 9, 27, 28]
                    self.dataset.except_finger_keyjoint_index = [0, 3, 5, 
                                                                 15, 16, 19, 20,
                                                                 8, 9, 12, 13]
                elif flag.model.joint_type == 'custom':
                    self.dataset.keyjoint_index = [0, 5, 
                                            46, 50,
                                            9, 28]
                    self.dataset.except_finger_keyjoint_index = [0, 5, 
                                                                16, 20, 
                                                                9, 13]
                else:
                    raise ValueError(f"Unknown JOINT_TYPE: {flag.model.joint_type}")
                self.dataset.end_effector_index = [47, 51]
                # CONST_TARGET, CONST_TARGET_F, NON_FINGER_INDEX, EXCEPT_FINGER_KEYJOINT_INDEX
                if flag.model.const_type == 'fulljoint':
                    self.dataset.const_target = [
                        0, 1, 2, 3, 4, 5, 6, 7, 8, 9,  # head
                        10, 11, 12, 13, 14,  # left hand
                        15, 16, 17, 18, 19, 20, 21  # right hand
                    ]
                    self.dataset.const_target_f = [
                        0, 1, 2, 3, 4, 5, 6, 7, 8, 9,  # head
                        25, 26, 27, 28, 44,  # left hand
                        45, 46, 47, 48, 49, 50, 51  # right hand
                    ]
                elif flag.model.const_type == 'endeffector':
                    self.dataset.const_target = [
                        5, 9, 13, 16, 20
                    ]
                    self.dataset.const_target_f = [
                        5, 9, 28, 46, 50
                    ]
                elif flag.model.const_type == 'custom':
                    self.dataset.const_target = [
                        0, 5, 9, 13, 16, 20
                    ]
                    self.dataset.const_target_f = [
                        0, 5, 9, 28, 46, 50
                    ]
                else:
                    raise ValueError(f"Unknown CONST_TYPE: {flag.model.const_type}")

            else:
                self.dataset.joint_list = [
                    "Hips", "Spine", "Spine1", "Spine2", "Neck",
                    "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", 
                    "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftUpLeg", 
                    "LeftLeg", "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", 
                    "RightFoot", "RightToeBase"]
                self.dataset.finger_index = []
                self.dataset.keyjoint_index = [0, 3, 5, 15, 16, 19, 20, 8, 9, 12, 13]
                self.dataset.end_effector_index = [17, 21]
                # CONST_TARGET, CONST_TARGET_F, NON_FINGER_INDEX, EXCEPT_FINGER_KEYJOINT_INDEX
                self.dataset.const_target = [5, 9, 13, 16, 20]
                self.dataset.const_target_f = [5, 9, 28, 46, 50]
                self.dataset.except_finger_keyjoint_index = [0, 3, 5, 15, 16, 19, 20, 8, 9, 12, 13]
        elif flag.model.dataset == 'AMASS':
            self.dataset.unit_scale = 0.01
            self.model.context_interval = 4
            self.dataset.height_threshold = 0.1
            self.dataset.speed_threshold = 0.1
            
            self.dataset.fk_parents = torch.tensor([[-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 11, 14, 15, 16, 11, 18, 19, 20]])
            self.dataset.fk_positions = torch.tensor([[
                [0., 0., 0.],   # 0: pelvis
                [6.951974, -9.140623, -0.681534],    # 1: left_hip
                [3.427655, -37.519860, -0.449580],   # 2: left_knee
                [-1.359570, -39.796036, -4.369333],  # 3: left_ankle
                [2.635814, -5.579088, 11.928840],    # 4: left_foot
                [-6.767048, -9.052168, -0.431982],   # 5: right_hip
                [-3.829005, -38.256901, -0.885003],  # 6: right_knee
                [1.577377, -39.841465, -4.231180],   # 7: right_ankle
                [-2.537175, -4.814396, 12.334795],   # 8: right_foot
                [-0.253286, 10.896323, -2.669631],   # 9: spine1
                [0.548703, 13.518043, 0.109247],     # 10: spine2
                [0.145700, 5.292223, 2.542457],      # 11: spine3
                [-0.277839, 21.387036, -4.285703],   # 12: neck
                [0.515184, 6.496961, 5.134897],      # 13: head
                [7.884474, 12.174930, -3.408961],    # 14: left_collar
                [9.097693, 3.046890, -0.886815],     # 15: left_shoulder
                [25.961225, -1.277206, -2.745644],   # 16: left_elbow
                [24.923363, 0.898603, -0.117092],    # 17: left_wrist
                [-8.175919, 11.883283, -3.861529],   # 18: right_collar
                [-9.601238, 3.255117, -0.914307],    # 19: right_shoulder
                [-25.374196, -1.332922, -2.140098],  # 20: right_elbow
                [-25.529808, 0.777229, -0.555919]    # 21: right_wrist
            ]])
            self.dataset.fk_positions *= self.dataset.unit_scale
            
            if flag.model.except_finger:
                self.dataset.joint_list = [
                    "pelvis", "left_hip", "left_knee", "left_ankle", "left_foot",
                    "right_hip", "right_knee", "right_ankle", "right_foot", "spine1", 
                    "spine2", "spine3", "neck", "head", "left_collar",
                    "left_shoulder", "left_elbow", "left_wrist", "left_index1", "left_index2",
                    "left_index3", "left_middle1", "left_middle2", "left_middle3", "left_pinky1",
                    "left_pinky2", "left_pinky3", "left_ring1", "left_ring2", "left_ring3", 
                    "left_thumb1", "left_thumb2", "left_thumb3", "right_collar", "right_shoulder",
                    "right_elbow", "right_wrist", "right_index1", "right_index2", "right_index3",
                    "right_middle1", "right_middle2", "right_middle3", "right_pinky1", "right_pinky2", 
                    "right_pinky3", "right_ring1", "right_ring2", "right_ring3", "right_thumb1", 
                    "right_thumb2", "right_thumb3"]
                self.dataset.finger_index = [18, 19, 20, 21, 22,
                                    23, 24, 25, 26, 27,
                                    28, 29, 30, 31, 32,
                                    37, 38, 39, 40, 41,
                                    42, 43, 44, 45, 46,
                                    47, 48, 49, 50, 51]

                if flag.model.joint_type == 'fulljoint':
                    self.dataset.keyjoint_index = [0, 9, 10, 11, 12, 13, 
                                                    1, 2, 3, 4, 5, 6, 7, 8, 
                                                    14, 15, 16, 17, 33, 34, 35, 36]
                    self.dataset.except_finger_keyjoint_index = [0, 9,10, 11, 12, 13, 
                                                                 1, 2, 3, 4, 5, 6, 7, 8, 
                                                                 14, 15, 16, 17, 18, 19, 20, 21]
                elif flag.model.joint_type == 'keyjoint':
                    self.dataset.keyjoint_index = [0, 11, 13, 
                                                    2, 4, 6, 8, 
                                                    16, 17, 35, 36]
                    self.dataset.except_finger_keyjoint_index = [0, 11, 13, 
                                                                2, 4, 6, 8, 
                                                                16, 17, 20, 21]
                elif flag.model.joint_type == 'custom':
                    self.dataset.keyjoint_index = [0, 13, 
                                                    17, 21, 
                                                    4, 8]
                    self.dataset.except_finger_keyjoint_index = [0, 13, 
                                                                4, 8, 
                                                                17, 21]

                self.dataset.end_effector_index = [4, 8]

                if flag.model.const_type == 'fulljoint':
                    self.dataset.const_target = [0, 9, 10, 11, 12, 13, 
                                                14, 15, 16, 17, 18, 19, 20, 21, 
                                                1, 2, 3, 4, 5, 6, 7, 8]
                    self.dataset.const_target_f = [0, 9, 10, 11, 12, 13, 
                                                14, 15, 16, 17, 33, 34, 35, 36, 
                                                1, 2, 3, 4, 5, 6, 7, 8]
                elif flag.model.const_type == 'endeffector':
                    self.dataset.const_target = [13, 17, 21, 4, 8]
                    self.dataset.const_target_f = [13, 17, 36, 4, 8]
                elif flag.model.const_type == 'custom':
                    self.dataset.const_target = [0, 13, 17, 21, 4, 8]
                    self.dataset.const_target_f = [0, 13, 17, 36, 4, 8]
                else:
                    raise ValueError(f"Unknown CONST_TYPE: {flag.model.const_type}")
                    
            else:
                print(f"AMASS Except Finger is not implemented")
        else:
            raise ValueError(f"Unknown DATASET: {flag.model.dataset}")

        self.dataset.num_keyjoint = len(self.dataset.keyjoint_index)
        if flag.model.except_finger:
            self.dataset.num_joint = len(self.dataset.joint_list) - len(self.dataset.finger_index)
        else:
            self.dataset.num_joint = len(self.dataset.joint_list)
        # NUM_BITS
        self.dataset.num_bits = len(self.dataset.const_target)

        # Generator specific variables
        if flag.model.mode == 'Norot':
            self.model.root_rot_channel = 0
            self.model.keytraj_rot_channel = 0
        else:
            self.model.root_rot_channel = 2
            self.model.keytraj_rot_channel = 6
        self.model.contact_channel = len(self.dataset.end_effector_index) if flag.model.use_contact_label else 0

        # 기존 flat 변수 할당 대신 계층 구조에 맞게 덮어쓰기
        self.model.mv_path_size = self.model.time_window * self.model.root_channel
        self.model.kj_path_size = self.dataset.num_keyjoint * self.model.time_window * self.model.keytraj_channel
        self.model.pose_size = 3 + self.dataset.num_joint * self.model.pose_channel
        self.model.input_size = self.model.mv_path_size + self.model.kj_path_size + self.model.pose_size
        self.model.rot_info_size = self.model.time_window * self.model.root_rot_channel + self.dataset.num_keyjoint * self.model.time_window * self.model.keytraj_rot_channel
        self.model.output_size = self.model.pose_size + self.model.contact_channel + self.model.ru_channel
        self.model.gt_kj_position_size = self.dataset.num_keyjoint * 3
        self.model.keyjoint_vel_index = 3 + self.model.keytraj_rot_channel
        if flag.model.use_whole_speed_on_rngn_input:
            self.model.rngn_input_size = self.model.time_window * self.dataset.num_keyjoint
        else:
            self.model.rngn_input_size = self.model.num_future * self.dataset.num_keyjoint
        self.model.pngn_input_size = self.model.num_future * self.dataset.num_keyjoint
        self.model.rn_input_size = self.model.input_size - self.model.pose_size
        self.model.pn_root_channel = self.model.root_channel + self.model.root_rot_channel
        self.model.pn_keytraj_channel = self.model.keytraj_channel + self.model.keytraj_rot_channel
        self.model.pn_input_size = self.model.pn_root_channel * self.model.time_window + self.dataset.num_keyjoint * self.model.pn_keytraj_channel * self.model.time_window + self.model.pose_size
        # FK_ROT_MASK, HISTORY_SIZE, ARL_EPOCHS, OUTPUT_ROT_MASK 등도 동일하게 덮어쓰기
        rot_mask = [0] * (self.dataset.num_joint * 6)
        for i in range(self.dataset.num_joint):
            rot_mask[i*6:(i+1)*6] = list(range(3+(i*self.model.pose_channel), 3+(i*self.model.pose_channel) + 6))
        self.model.fk_rot_mask = rot_mask
        self.model.history_size = self.model.num_past * self.model.context_interval + 1
        indices = []
        idx = 3
        for i in range(self.dataset.num_joint):
            indices += [idx + j for j in range(6)]
            idx += 9
        self.model.output_rot_mask = indices
        # MASK 관련
        self.model.history_mask = []
        idx = 0
        nrt = (self.model.num_past + 1) * 6
        self.model.history_mask += [idx + i for i in range(nrt)]
        idx += self.model.time_window * self.model.root_channel
        for key in self.dataset.keyjoint_index:
            nkt = (self.model.num_past + 1) * 6
            self.model.history_mask += [idx + i for i in range(nrt)]
            idx += self.model.time_window * self.model.keytraj_channel
        self.model.future_mask = list(set(range(self.model.mv_path_size + self.model.kj_path_size)) - set(self.model.history_mask))
        idx = 3 + 6
        vels = []
        for i in range(self.dataset.num_joint):
            vels += [idx + j for j in range(3)]
            idx += 9
        self.model.vel_mask = vels
        
        self.const_imposer.num_experts = len(self.dataset.const_target)

        self.constants.identity = np.identity(4)

class BlenderConfiguration(Configuration):
    def __init__(self, yaml_path="settings/config.yaml", user_study=False):
        super().__init__(yaml_path)
        
        # Blender 특화 변수들
        self.eps = 1.0e-5
        self.user_study = user_study
        
        # Optional bpy import
        try:
            import bpy
            from bpy_extras.io_utils import axis_conversion
            self.bpy_available = True
            self.conversion_nzy = axis_conversion(
                from_forward='-Z',
                from_up='Y',
            ).to_4x4()
        except ImportError:
            self.bpy_available = False
            self.conversion_nzy = None
            print("Warning: bpy not available, Blender features disabled")

    def set_variables(self, flag):
        super().set_variables(flag)
