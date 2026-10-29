from inspect_data import main as load_data
from build_soh_dataset import main as build_features
from eda import main as plot_data
from train_models import main as train

if __name__ == '__main__':
    load_data()
    build_features()
    plot_data()
    train()
