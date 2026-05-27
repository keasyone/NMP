import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import shutil
from settings.setting import Flag, Configuration
from training.MotionDataset import NMPTrainDataset
from training.MotionGenerator import MotionGenerator
from training.ConstImposer import ConstImposer_MLP, ConstImposer_MOE, ConstImposer_EWSEM
from utils.common import clear_directory_files

def main():
    config = Configuration()
    flag = Flag()
    config.set_variables(flag)

    print('Training...')

    # Device 설정
    if torch.cuda.is_available():
        print('GPU 사용: cuda:0')
        device = torch.device('cuda:0')
    else:
        print('GPU 사용 불가, CPU로 진행')
        device = torch.device('cpu')

    # 설정 파일 백업
    backup_settings_yaml(config.path.setting_path)

    # 랜덤 시드 설정
    rng = np.random.RandomState(config.training.random_seed)
    
    # 시드 고정 옵션이 활성화된 경우 PyTorch 시드 설정
    if flag.fix_random_seed:
        torch.manual_seed(12347)
        torch.cuda.manual_seed(12347)
        torch.cuda.manual_seed_all(12347)
        print("🔒 PyTorch 랜덤 시드가 12347로 고정되었습니다.")

    # Motion Generator 훈련
    if flag.train_mogen:
        try:
            print("Motion Generator 훈련 시작...")
            mogen = MotionGenerator(config, flag, device, rng).to(device)
            total_params = sum(p.numel() for p in mogen.parameters())
            print(f"Total parameters: {total_params}")
            
            mogen.train_gen()
            print("Motion Generator 훈련 완료")
            
        except Exception as e:
            print(f"Motion Generator 훈련 중 오류 발생: {e}")
            raise
        finally:
            if 'mogen' in locals():
                print(f"훈련 로그가 저장되었습니다: {mogen.log_file}")
                print("그래프를 보려면: plot_training_log(mogen.log_file)")

    # Constraint Imposer 훈련
    if flag.train_conimp:
        try:
            print("Constraint Imposer 훈련 시작...")
            # 모델 선택 및 초기화
            if flag.model.conimp_model == 'MLP':
                ik_model = ConstImposer_MLP(config, flag, device)
            elif flag.model.conimp_model in ['WBMOE', 'OBMOE']:
                ik_model = ConstImposer_MOE(config, flag, device)
            elif flag.model.conimp_model == 'EWSEM':
                ik_model = ConstImposer_EWSEM(config, flag, device)
            else:
                raise ValueError(f"지원하지 않는 ik_model: {flag.model.conimp_model}")
            
            ik_model = ik_model.to(device)
            ik_model.train_model()
            print("Constraint Imposer 훈련 완료")
            
        except Exception as e:
            print(f"Constraint Imposer 훈련 중 오류 발생: {e}")
            raise

def backup_settings_yaml(target_dir):
    """설정 파일들을 백업 디렉토리로 복사합니다."""
    os.makedirs(os.path.dirname(target_dir), exist_ok=True)
    shutil.copyfile('settings/config.yaml', os.path.join(os.path.dirname(target_dir), 'setting_config.yaml'))
    shutil.copyfile('settings/flag.yaml', os.path.join(os.path.dirname(target_dir), 'setting_flag.yaml'))
    print(f'settings/config.yaml, settings/flag.yaml 파일이 {os.path.dirname(target_dir)}로 복제되었습니다.')
        
if __name__ == '__main__':
    main()
    
