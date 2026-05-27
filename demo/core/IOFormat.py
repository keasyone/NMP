import numpy as np

def mvp_path_format(config, mvp_path, inv, terrain=None):    
    input_line = np.empty(config.model.mv_path_size)
    input_idx = 0
    
    for i in range(config.model.time_window):
        trs = mvp_path[i].copy()
        vel = mvp_path.velocity[i].copy()
        
        mat = inv @ trs
        position = mat[:3,3]
        velocity = (inv[:3,:3] @ vel)
    
        input_line[input_idx:input_idx+3] = position
        input_line[input_idx+3:input_idx+6] = velocity

        input_idx += config.model.root_channel
    
    return input_line

def keyjoint_path_format(config, kjp_path, inv):    
    input_line = np.empty(config.model.kj_path_size)
    input_idx = 0
    
    for key in config.dataset.keyjoint_index:
        kjp_point = kjp_path[key]

        for j in range(config.model.time_window):
            trs = kjp_point[j].copy()
            vel = kjp_point.velocity[j].copy()

            mat = inv @ trs
            position = mat[:3,3]
            vel = (inv[:3,:3] @ vel)
            
            input_line[input_idx:input_idx+3] = position
            input_line[input_idx+3:input_idx+6] = vel
            input_idx += config.model.keytraj_channel

    return input_line

def pose_format(config, joints, inv, except_finger=True):    
    input_line = np.empty(config.model.pose_size)
    input_idx = 0
  
    root_position = (inv @ joints[0].glob_trs)[:3,3]
    input_line[input_idx:input_idx+3] = root_position
    input_idx += 3

    for joint in joints:
        if joint.index in config.dataset.finger_index and except_finger:
            continue

        mat = inv @ joint.glob_trs
        forward = mat[:3,2]
        up = mat[:3,1]
        vel = inv[:3,:3] @ joint.velocity

        input_line[input_idx:input_idx+3] = forward
        input_line[input_idx+3:input_idx+6] = up
        input_line[input_idx+6:input_idx+9] = vel
        input_idx += config.model.pose_channel
    
    return input_line

# def rotnet_output_format(mvp_path, kjp_path, inv):
#     config = bpy.context.scene.config
    
#     input_line = np.empty(config.ROT_INFO_SIZE)
#     input_idx = 0
    
#     for i in range(config.TIME_WINDOW):
#         idx = i
#         mat = inv @ mvp_path[idx]
#         forward = mat[:3,2]
        
#         input_line[input_idx] = forward[0]
#         input_line[input_idx+1] = forward[2]
        
#         input_idx += 2
     
#     for key in config.KEYJOINT_INDEX:
#         kjp_point = kjp_path[key]

#         for j in range(config.TIME_WINDOW):
#             mat = inv @ kjp_point[j]
#             forward = mat[:3,2]
#             up = mat[:3,1]
            
#             input_line[input_idx:input_idx+3] = forward
#             input_line[input_idx+3:input_idx+6] = up
                
#             input_idx += 6    
     
#     return input_line
