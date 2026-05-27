from typing import Any, Dict, Tuple, List
import numpy as np
import torch
import os, time
from tqdm import tqdm
from data_loaders.Bvh import Bvh
from data_loaders.Motion import Motion

def prepare_feature_arrays(config: Any, flag: Any, motion: Any) -> Tuple[List[Any], List[Any], np.ndarray, List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    frame_count = motion.frame_count
    last_idx = frame_count - 1

    root_traj = [None] * frame_count
    keyjoint_traj = [None] * frame_count
    for idx in range(frame_count):
        root_traj[idx] = motion.get_movement_path(idx, last_idx, config.model.time_window, config.model.context_interval)
        kj_traj = {key: motion.get_keyjoint_path(idx, key, last_idx, config.model.time_window, config.model.context_interval) for key in config.dataset.keyjoint_index}
        keyjoint_traj[idx] = kj_traj

    inv_roots = np.empty((frame_count, 4, 4))
    rt_lines, kt_lines, ps_lines, cn_lines = [], [], [], []
    for idx in tqdm(range(frame_count), desc="Preparing features", leave=False):
        inv_root = np.linalg.inv(motion.movement_path[idx])
        inv_roots[idx] = inv_root
        rt_lines.append(motion.root_traj_format(config, root_traj[idx], inv_root))
        kt_lines.append(motion.keyjoint_traj_format(config, keyjoint_traj[idx], inv_root))
        ps_lines.append(motion.pose_format(config, motion.joints, idx, inv_root, except_finger=flag.model.except_finger))
        if flag.model.use_contact_label:
            cn_lines.append(motion.contact_format(config, idx, motion.contact))
        else:
            cn_lines.append(None)
    return root_traj, keyjoint_traj, inv_roots, rt_lines, kt_lines, ps_lines, cn_lines

def extract_io_arrays(config: Any, flag: Any, motion: Any) -> Dict[str, np.ndarray]:
    """
    네트워크 입력/출력, GT, constraint 등 다양한 배열 생성
    """
    io_len = motion.frame_count - 2
    root_traj, keyjoint_traj, inv_roots, rt_lines, kt_lines, ps_lines, cn_lines = prepare_feature_arrays(config, flag, motion)
    data_size = (io_len - (2 * flag.trim))
    input_file = np.empty((data_size, config.model.input_size))
    output_file = np.empty((data_size, config.model.output_size))
    gt_rot_file = np.empty((data_size, config.model.rot_info_size))
    cur_frame_file = np.empty((data_size, config.model.mat_size))
    gt_kj_pos_file = np.empty((data_size, config.model.gt_kj_position_size))
    const_file = np.empty((data_size, len(config.dataset.const_target) * 3))
    was_nan = False
    
    for io_idx in range(flag.trim, io_len - flag.trim):
        file_idx = io_idx - flag.trim
        input_line = np.empty(config.model.input_size)
        input_idx = 0
        input_line[input_idx:input_idx+config.model.mv_path_size] = rt_lines[io_idx]
        input_idx += config.model.mv_path_size
        input_line[input_idx:input_idx+config.model.kj_path_size] = kt_lines[io_idx]
        input_idx += config.model.kj_path_size
        input_line[input_idx:input_idx+config.model.pose_size] = ps_lines[io_idx]
        input_idx += config.model.pose_size
        
        if flag.debug and np.any(np.isnan(input_line)):
            was_nan = True
            print(f'{io_idx}th frame input has nan.')
        input_file[file_idx] = input_line
        
        output_line = np.empty(config.model.output_size)
        output_idx = 0
        output_line[output_idx:output_idx+config.model.pose_size] = ps_lines[io_idx+1]
        output_idx += config.model.pose_size
        if flag.model.use_contact_label:
            output_line[output_idx:output_idx+config.model.contact_channel] = cn_lines[io_idx+1]
            output_idx += config.model.contact_channel
        output_line[output_idx:output_idx+config.model.ru_channel] = motion.root_update_format(config, flag, inv_roots[io_idx], motion.movement_path[io_idx+1])
        output_idx += config.model.ru_channel
        if flag.debug and np.any(np.isnan(output_line)):
            was_nan = True
            print(f'{io_idx}th frame output has nan.')
        output_file[file_idx] = output_line
        
        const_file[file_idx] = motion.constraint_format(config, flag, motion, inv_roots, io_idx+1).reshape(-1)
        if flag.model.use_rotnet_loss:
            gt_rot_file[file_idx] = motion.output_rotation_format(config, root_traj[io_idx], keyjoint_traj[io_idx], inv_roots[io_idx])
        cur_frame_file[file_idx] = motion.char_frame_format(motion.movement_path[io_idx+1])
        gt_kj_pos_file[file_idx] = motion.kj_position_format(config, motion, io_idx+1)
    return {
        'input': input_file,
        'output': output_file,
        'gt_rotnet': gt_rot_file,
        'cur_frame': cur_frame_file,
        'gt_kj_pos': gt_kj_pos_file,
        'const': const_file,
        'was_nan': was_nan
    }

def process_single_file(args):
    fp, bvh_path, config, flag = args

    try:
            if flag.model.dataset not in ['LaFAN1', 'AMASS']:
                raise ValueError(f"Invalid dataset: {flag.model.dataset}")

            bvh_data = Bvh(os.path.join(bvh_path, fp), config.dataset.unit_scale)
            motion = Motion(config, flag, bvh_data)
            iof = extract_io_arrays(config, flag, motion)

            return {
                'filename': fp,
                **iof,
                'success': True,
            }
    except Exception as e:
        return {
            'filename': fp,
            'success': False,
            'error': str(e),
        }

def generate_training_dataset(config, flag, bvh_path, num_workers=None, parallel=True):
    file_list = os.listdir(bvh_path)
    input_ndr = np.zeros((0, config.model.input_size))
    output_ndr = np.zeros((0, config.model.output_size))
    gt_rotnet_ndr = np.zeros((0, config.model.rot_info_size))
    cur_frame_ndr = np.zeros((0, config.model.mat_size))
    gt_kj_pos_ndr = np.zeros((0, config.model.gt_kj_position_size))
    const_ndr = np.zeros((0, len(config.dataset.const_target) * 3))
    end_indices = []
    
    print(f"총 {len(file_list)}개 파일 처리 시작...")
    start_time = time.time()
    
    if parallel:
        from multiprocessing import Pool, cpu_count

        if num_workers is None:
            num_workers = max(1, cpu_count() - 1)  # 1개 코어는 시스템용으로 남겨둠

        print(f"병렬 처리 모드: {num_workers}개 워커 사용")
        
        # 멀티프로세싱 풀 생성
        args_list = [(fp, bvh_path, config, flag) for fp in file_list]
        
        with Pool(processes=num_workers) as pool:
            results = list(tqdm(pool.imap(process_single_file, args_list), 
                                total=len(file_list), 
                                   desc="파일 처리 중"))
            print(f"처리 완료: {len(results)}/{len(file_list)}")

        print("결과 병합 중... (시간이 좀 걸릴 수 있습니다)")
        merge_start = time.time()

        # 리스트에 모아두고 한 번에 병합 (훨씬 빠름!)
        input_list = []
        output_list = []
        gt_rotnet_list = []
        cur_frame_list = []
        gt_kj_pos_list = []
        const_list = []

        for result in results:
            if result['success']:
                if not result['was_nan']:
                    input_list.append(result['input'])
                    output_list.append(result['output'])
                    gt_rotnet_list.append(result['gt_rotnet'])
                    cur_frame_list.append(result['cur_frame'])
                    gt_kj_pos_list.append(result['gt_kj_pos'])
                    const_list.append(result['const'])
                else:
                    if flag.debug: print(f"{result['filename']} was nan.")
            else:
                print(f"실패: {result['filename']} - {result.get('error', 'Unknown error')}")

        # 한 번에 병합 (O(n) 시간 복잡도)
        if input_list:
            input_ndr = np.concatenate(input_list, axis=0)
            output_ndr = np.concatenate(output_list, axis=0)
            gt_rotnet_ndr = np.concatenate(gt_rotnet_list, axis=0)
            cur_frame_ndr = np.concatenate(cur_frame_list, axis=0)
            gt_kj_pos_ndr = np.concatenate(gt_kj_pos_list, axis=0)
            const_ndr = np.concatenate(const_list, axis=0)
        
            # end_indices 계산
            cumsum = 0
            for arr in input_list:
                cumsum += arr.shape[0]
                end_indices.append(cumsum - 1)

        merge_time = time.time() - merge_start
        print(f"결과 병합 완료: {merge_time:.2f}초")

    else: 
        # 순차 처리 모드 (기존 방식)
        print("순차 처리 모드")
        iterator = tqdm(file_list, desc="파일 처리 중")

        if flag.model.dataset not in ['LaFAN1', 'AMASS']:
            raise ValueError(f"Invalid dataset: {flag.model.dataset}")

        for fp in iterator:
            bvh_data = Bvh(f'{bvh_path}/{fp}', config.dataset.unit_scale)
            motion = Motion(config, flag, bvh_data)
            iof = extract_io_arrays(config, flag, motion)

            if not iof['was_nan']:
                input_ndr = np.concatenate((input_ndr, iof['input']), axis=0)
                output_ndr = np.concatenate((output_ndr, iof['output']), axis=0)
                gt_rotnet_ndr = np.concatenate((gt_rotnet_ndr, iof['gt_rotnet']), axis=0)
                cur_frame_ndr = np.concatenate((cur_frame_ndr, iof['cur_frame']), axis=0)
                gt_kj_pos_ndr = np.concatenate((gt_kj_pos_ndr, iof['gt_kj_pos']), axis=0)
                const_ndr = np.concatenate((const_ndr, iof['const']), axis=0)
                end_indices.append(input_ndr.shape[0] - 1)    
            else:
                if flag.debug: print(f'{fp} was nan.')    


    end_indices_ndr = np.array(end_indices, dtype=input_ndr.dtype)

    elapsed_time = time.time() - start_time
    print(f"\n처리 완료! 총 소요 시간: {elapsed_time:.2f}초 ({elapsed_time/60:.2f}분)")
    print(f"파일당 평균 처리 시간: {elapsed_time/len(file_list):.3f}초")
    
    # 데이터 저장
    print(f"\n데이터 저장 중... (파일 크기가 크면 시간이 걸릴 수 있습니다)")
    save_start = time.time()

    np.savez(f'{config.path.data_path}/{bvh_path.split("/")[-1]}-dataset.npz', input=input_ndr, output=output_ndr,
             gt_rotnet=gt_rotnet_ndr, cur_frame=cur_frame_ndr, gt_kj_pos=gt_kj_pos_ndr,
             const=const_ndr, end_indices=end_indices_ndr)

    save_time = time.time() - save_start
    print(f"데이터 저장 완료: {save_time:.2f}초")
    
    # 최종 통계
    total_time = time.time() - start_time
    print(f"\n=== 전체 통계 ===")
    print(f"총 소요 시간: {total_time:.2f}초 ({total_time/60:.2f}분)")
    print(f"- 파일 처리: {elapsed_time:.2f}초 ({elapsed_time/total_time*100:.1f}%)")
    print(f"- 데이터 저장: {save_time:.2f}초 ({save_time/total_time*100:.1f}%)")


