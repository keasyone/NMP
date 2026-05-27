import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from settings.setting import Flag, Configuration
from data_loaders.data_processor import generate_training_dataset

def main():
    config = Configuration()
    flag = Flag()
    config.set_variables(flag)

    print('Preprocessing')

    if flag.train_mogen:
        train_path = f'{config.path.mocap_path}/{flag.model.dataset}-mogen-train'
        generate_training_dataset(config, flag, train_path)
    if flag.train_conimp:
        train_path = f'{config.path.mocap_path}/{flag.model.dataset}-conimp-train'
        generate_training_dataset(config, flag, train_path)

if __name__ == '__main__':
    main()
    
