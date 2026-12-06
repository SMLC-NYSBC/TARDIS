#######################################################################
#  TARDIS - Transformer And Rapid Dimensionless Instance Segmentation #
#                                                                     #
#  New York Structural Biology Center                                 #
#  Simons Machine Learning Center                                     #
#                                                                     #
#  Robert Kiewisz, Tristan Bepler                                     #
#  MIT License 2021 - 2025                                            #
#######################################################################

import os

import numpy as np
import torch

from tardis_em.cnn.cnn import build_cnn_network
from tardis_em.cnn.utils.utils import check_model_dict
from tardis_em.utils.dataset import build_test_dataset
from tardis_em.utils.device import get_device
from tardis_em.utils.errors import TardisError
from tardis_em.utils.export_data import NumpyToAmira
from tardis_em.utils.load_data import load_tiff, load_mrc_file
from tardis_em.utils.logo import TardisLogo
from tardis_em.utils.predictor import Predictor, resolve_normalize_px
from tardis_em.utils.utils import EarlyStopping


# TEST device.py
def test_check_device():
    dev = get_device("cpu")
    assert dev == torch.device("cpu")

    dev = get_device("1")

    if torch.cuda.is_available():
        assert dev == torch.device(type="cuda", index=1)
    else:
        assert dev == torch.device("cpu")


# TEST error.py and logo.py
def test_logo():
    logo = TardisLogo()
    # Test short
    logo(title="Test_pytest")

    # Test long
    logo(
        title="Test_pytest",
        text_1="xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
        + "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
    )


def test_error():
    TardisError(id_="20", py="tests/test_utils.py", desc="PyTest Failed!")


# TEST export fiels
def test_am_single_export():
    df = np.zeros((25, 4))
    df_line = np.linspace(0, 5, 25)
    df_line = np.round(df_line)
    df[:, 0] = df_line

    exporter = NumpyToAmira()
    exporter.export_amira(coords=df, file_dir="./test.am")

    assert os.path.isfile("./test.am")
    os.remove("./test.am")


def test_am_multi_export():
    df = np.zeros((25, 4))
    df_line = np.linspace(0, 5, 25)
    df_line = np.round(df_line)
    df[:, 0] = df_line

    df_1 = np.array(df)
    df_2 = np.array(df_1)

    exporter = NumpyToAmira()
    exporter.export_amira(coords=(df_1, df_2), file_dir="./test.am")

    assert os.path.isfile("./test.am")
    os.remove("./test.am")


def test_am_label_export():
    df = np.zeros((25, 4))
    df_line = np.linspace(0, 5, 25)
    df_line = np.round(df_line)
    df[:, 0] = df_line

    df_1 = np.array(df)
    df_2 = np.array(df_1)

    exporter = NumpyToAmira()
    exporter.export_amira(
        coords=(df_1, df_2), file_dir="./test.am", labels=["test1", "test2"]
    )

    assert os.path.isfile("./test.am")
    os.remove("./test.am")


# TEST file readers
def test_tif():
    tif, px = load_tiff(tiff="./tests/test_data/data_type/tif2D.tif")
    assert tif.shape == (64, 32)

    tif, px = load_tiff(tiff="./tests/test_data/data_type/tif3D.tif")
    assert tif.shape == (78, 64, 32)


def test_rec_mrc():
    mrc, px = load_mrc_file(mrc="./tests/test_data/data_type/mrc2D.mrc")
    assert mrc.shape == (64, 32)
    assert px == 23.2

    rec, px = load_mrc_file(mrc="./tests/test_data/data_type/rec2D.rec")
    assert rec.shape == (64, 32)
    assert px == 23.2

    mrc, px = load_mrc_file(mrc="./tests/test_data/data_type/mrc3D.mrc")
    assert mrc.shape == (32, 64, 78)
    assert px == 23.2

    rec, px = load_mrc_file(mrc="./tests/test_data/data_type/rec3D.rec")
    assert rec.shape == (32, 64, 78)
    assert px == 23.2


# TEST utils.py
def test_early_stop():
    er_stop = EarlyStopping()
    assert er_stop.counter == 0

    er_stop(val_loss=0.1)
    assert er_stop.counter == 0

    er_stop(val_loss=0.09)
    assert er_stop.counter == 0

    er_stop(val_loss=0.1)
    assert er_stop.counter == 1

    er_stop = EarlyStopping()
    assert er_stop.counter == 0

    er_stop(f1_score=0.1)
    assert er_stop.counter == 0

    er_stop(f1_score=0.15)
    assert er_stop.counter == 0

    er_stop(f1_score=0.1)
    assert er_stop.counter == 1


# TEST predictor.py
def test_resolve_normalize_px():
    # The user's value comes first, and 0 turns rescaling off
    assert resolve_normalize_px(20.0, 10.0, 15) == 20.0
    assert resolve_normalize_px(0.0, 10.0, 15) is None

    # Then the pixel size stored in the checkpoint, then the default
    assert resolve_normalize_px(None, 10.0, 15) == 10.0
    assert resolve_normalize_px(None, None, 15) == 15
    assert resolve_normalize_px(None, None, None) is None


def test_predictor_reads_train_px():
    structure = {
        "cnn_type": "unet",
        "classification": False,
        "in_channel": 1,
        "out_channel": 1,
        "img_size": 32,
        "dropout": None,
        "num_conv_layers": 2,
        "conv_scaler": 4,
        "conv_kernel": 3,
        "conv_padding": 1,
        "maxpool_kernel": 2,
        "layer_components": "3gcl",
        "attn_features": False,
        "num_group": 4,
        "prediction": False,
        "train_px": 12.5,
    }
    assert check_model_dict(structure)["img_size"] == 32
    assert check_model_dict(structure)["train_px"] == 12.5

    model = build_cnn_network(
        "unet", check_model_dict(structure), img_size=32, prediction=False
    )
    predictor = Predictor(
        device="cpu",
        checkpoint={
            "model_struct_dict": structure,
            "model_state_dict": model.state_dict(),
        },
        img_size=32,
    )
    assert predictor.train_px == 12.5


# TEST dataset.py
def _make_patches(root, names):
    for folder in ("train", "test"):
        for sub in ("imgs", "masks"):
            os.makedirs(root / folder / sub, exist_ok=True)
    for name in names:
        (root / "train" / "imgs" / f"{name}.mrc").touch()
        (root / "train" / "masks" / f"{name}_mask.mrc").touch()


def _list(root, folder, sub):
    return sorted(os.listdir(root / folder / sub))


def test_build_test_dataset_small(tmp_path):
    # Three images with three patches each used to give an empty test set
    _make_patches(tmp_path, [f"{i}_{j}" for i in range(3) for j in range(3)])
    build_test_dataset(dataset_dir=str(tmp_path), dataset_no=3)

    test_imgs = _list(tmp_path, "test", "imgs")
    assert len(test_imgs) >= 1
    assert len(_list(tmp_path, "train", "imgs")) == 9 - len(test_imgs)
    assert _list(tmp_path, "test", "masks") == [f"{n[:-4]}_mask.mrc" for n in test_imgs]


def test_build_test_dataset_edge_cases(tmp_path):
    # A single patch stays for training
    _make_patches(tmp_path / "one", ["0_0"])
    build_test_dataset(dataset_dir=str(tmp_path / "one"), dataset_no=1)
    assert _list(tmp_path / "one", "train", "imgs") == ["0_0.mrc"]
    assert _list(tmp_path / "one", "test", "imgs") == []

    # No patches, as in DIST training: nothing to move
    _make_patches(tmp_path / "none", [])
    build_test_dataset(dataset_dir=str(tmp_path / "none"), dataset_no=0)
    assert _list(tmp_path / "none", "test", "imgs") == []


def test_build_test_dataset_groups_by_image_number(tmp_path):
    # Patches of image 1 start with "1_"; patches of image 10 must not join them
    _make_patches(tmp_path, ["1_0", "10_0", "10_1", "10_2", "10_3", "10_4"])
    build_test_dataset(dataset_dir=str(tmp_path), dataset_no=2)

    assert _list(tmp_path, "test", "imgs") == ["1_0.mrc"]
