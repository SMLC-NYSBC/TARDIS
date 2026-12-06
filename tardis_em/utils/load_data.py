#######################################################################
#  TARDIS - Transformer And Rapid Dimensionless Instance Segmentation #
#                                                                     #
#  New York Structural Biology Center                                 #
#  Simons Machine Learning Center                                     #
#                                                                     #
#  Robert Kiewisz, Tristan Bepler                                     #
#  MIT License 2021 - 2025                                            #
#######################################################################

import logging
from os import listdir
from os.path import isfile, join
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
import tifffile.tifffile as tif
from tardis_em.utils import MRCHeader, header_struct

logger = logging.getLogger(__name__)

try:
    import nd2
except ImportError:
    pass

from numpy import ndarray
from plyfile import PlyData
from sklearn.neighbors import KDTree

from tardis_em.dist_pytorch.utils.utils import (
    RandomDownSampling,
    VoxelDownSampling,
)
from tardis_em.utils.errors import TardisError
from tardis_em.utils.normalization import RescaleNormalize, MeanStdNormalize
from tardis_em.utils import SCANNET_COLOR_MAP_20

from tardis_em_analysis.amira import load_am

import importlib.util as lib_utils


def load_tiff(tiff: str) -> Tuple[np.ndarray, float]:
    """
    Load a TIFF file and return its data as a NumPy array along with an intensity scale
    factor.

    :param tiff: The path to the TIFF file to be loaded.
    :type tiff: str

    :return: A tuple containing the NumPy array representation of the TIFF file and a
        float representing the intensity scale factor.
    :rtype: Tuple[np.ndarray, float]

    :raises TardisError: If the specified TIFF file does not exist.
    """
    if not isfile(tiff):
        TardisError(
            "130",
            "tardis_em/utils/load_data.py",
            f"Indicated .tif  {tiff} file does not exist...",
        )

    return np.array(tif.imread(tiff)), 1.0


def mrc_read_header(mrc: Union[str, bytes, None] = None):
    """
    Reads the header of an MRC file and returns it as a named tuple. This function
    supports input as a file path or raw bytes. If a string is provided, the
    function will open the file in binary mode and read the first 1024 bytes as
    the header. If raw bytes are passed directly, it processes them as the
    header.

    :param mrc: The MRC file path as a string, raw header bytes, or None.

    :return: Named tuple representing the parsed header of the MRC file.
    """
    if isinstance(mrc, str):
        with open(mrc, "rb") as f:
            header = f.read(1024)
    else:
        header = mrc

    return MRCHeader._make(header_struct.unpack(header))


def mrc_write_header(*args) -> bytes:
    """
    Constructs an MRC file header.

    :param args: The arguments required to initialize an `MRCHeader` object.

    :return: Packed binary data representing the MRC header.
    """
    header = MRCHeader(*args)
    return header_struct.pack(*list(header))


def mrc_mode(mode: int, amin: int):
    """
    Determines and returns the appropriate data type or mode based on the
    provided mode and amin values. The function maps image modes to their respective
    data types, handling specific cases for input mode and amin values and also validates
    if the mode corresponds to known types.

    :param mode: The mode to evaluate. It can be either an integer or a specific
        type matching one of the predefined dtype values.
    :type mode: int
    :param amin: Minimum amplitude or intensity value used to refine the data type
        determination for the provided mode. Applicable when the mode is 0.
    :type amin: int

    :return: Returns the corresponding data type or mode index based on the
        provided parameters. For integer mode inputs, it will return the dtype
        associated with the mode or an error will be raised for unsupported modes.
        For non-integer type matching, it will return the corresponding mode index.
    :rtype: Union[numpy.dtype, str, int]
    """
    dtype_m = {
        0: np.uint8,
        1: np.int16,  # Signed 16-bit integer
        2: np.float32,  # Signed 32-bit real
        3: "2h",  # Complex 16-bit integers
        4: np.complex64,  # Complex 32-bit reals
        6: np.uint16,  # Unassigned int16
        12: np.float16,  # Signed 16-bit half-precision real
        16: "3B",  # RGB values
    }

    if mode == 101:
        TardisError(
            "130",
            "tardis_em/utils/load_data.py",
            "4 bit .mrc file are not supported. Ask Dev if you need it!",
        )
    if mode == 1024:
        TardisError(
            "130",
            "tardis_em/utils/load_data.py",
            "Are your trying to load tiff file as mrc?",
        )

    if isinstance(mode, int):
        if mode == 0 and amin >= 0:
            return dtype_m[mode]
        elif mode == 0 and amin < 0:
            return np.int8

        if mode in dtype_m:
            return dtype_m[mode]
        else:
            TardisError(
                "130",
                "tardis_em/utils/load_data.py",
                f"Unknown dtype mode: {str(mode)} and {str(amin)}",
            )
    else:
        if mode in [np.int8, np.uint8]:
            return 0

        for name in dtype_m:
            if mode == dtype_m[name]:
                return name


def load_mrc_file(mrc: str) -> Union[Tuple[np.ndarray, float], Tuple[None, float]]:
    """
    Loads and processes an .mrc file to extract image data and pixel size. The function checks for
    the existence of the .mrc file, reads its header, and computes the appropriate pixel size based
    on dimensions in the header. It attempts to load the image data, ensures file integrity by
    mitigating corrupted file instances, and performs dimensional reshaping where necessary.

    :param mrc: The file path to the .mrc file to be loaded.
    :type mrc: str

    :return: A tuple containing the loaded image data and the pixel size (in Angstroms).
             If the file is corrupted and no valid image data can be retrieved, returns
             a tuple where the image data is None and pixel size is set to 1.0.
    :rtype: Tuple[np.ndarray | None, float]
    """
    if not isfile(mrc):
        TardisError(
            "130",
            "tardis_em/utils/load_data.py",
            f"Indicated .mrc {mrc} file does not exist...",
        )

    header = mrc_read_header(mrc)
    extended_header = header.next

    pixel_size = round(header.xlen / header.nx, 3)
    dtype = mrc_mode(header.mode, header.amin)
    nz, ny, nx = header.nz, header.ny, header.nx
    bit_len = nz * ny * nx

    # Check for corrupted files
    try:
        if nz == 1:
            image = np.fromfile(mrc, dtype=dtype)[-bit_len:].reshape((ny, nx))
        else:
            image = np.fromfile(mrc, dtype=dtype)[-bit_len:].reshape((nz, ny, nx))
    except ValueError:  # File is corrupted try to load as much as possible
        if nz > 1:
            if mrc.endswith(".rec"):
                header_len = 512
            else:
                header_len = 1024 + extended_header
            image = np.fromfile(mrc, dtype=dtype)[header_len:]

            while bit_len >= len(image):
                nz = nz - 1
                bit_len = nz * ny * nx

            image = image[:bit_len]
            image = image.reshape((nz, ny, nx))
        else:
            image = None

    if image is None:
        return None, 1.0

    # Detect wrongly saved cryo-EM mrc files
    if nz > int(ny * 2):
        image = image.transpose((1, 0, 2))  # YZX to ZYX
    elif nz > int(nx * 2):
        image = image.transpose((2, 1, 0))  # XYZ to ZYX

    return image, pixel_size


def load_nd2_file(nd2_dir: str) -> Tuple[np.ndarray, float]:
    """
    Loads an ND2 file and processes the image into a specific format. This function
    is designed to read images from ND2 files, which may include movies or still
    images. It checks the dimensionality of the image and applies transformations
    to standardize the format before calculating certain statistical criteria to
    sort them. The result is the sorted image array and a scaling factor.

    :param nd2_dir: Path to the ND2 file to load.
    :type nd2_dir: str
    :return: A tuple consisting of the processed image data as a numpy array and
        the scaling factor (float).
    :rtype: Tuple[np.ndarray, float]
    """
    try:
        nd2.version("nd2")
    except NameError:
        TardisError(
            id_="2",
            py="tardis_em/utils/load_data.py",
            desc="You are trying to load ND2 file. Please install nd2 library or "
            'install tardis with nd2 by: pip install "tardis_em[nd2]"',
        )
        return None, 1.0

    img = nd2.imread(nd2_dir)
    if img.ndim == 5:
        movie_b = True
    else:
        movie_b = False

    if movie_b:
        img = np.transpose(img, (2, 1, 0, 3, 4))
    else:
        img = np.transpose(img, (1, 0, 2, 3))
        img = img[:, :, np.newaxis, ...]

    criteria = [np.mean(i) / np.std(i) for i in img[:, 0, 0, ...]]
    sorted_indices = np.argsort(criteria)[::-1]
    img = img[sorted_indices, ...]

    return img, 1.0


def load_ply_scannet(
    ply: str, downscaling=0, color: Optional[str] = None
) -> Union[Tuple[ndarray, ndarray], ndarray]:
    """
    Load and process a .ply file of the ScanNet dataset. This function reads the input
    .ply file, extracts point cloud data, and optionally loads RGB features or applies
    downscaling. It also maps ScanNet v2 labels to corresponding classes, if applicable.

    :param ply: Path to the .ply file containing point cloud data.
    :type ply: str
    :param downscaling: Voxel size for downscaling the point cloud. If set to 0, no
        downscaling is applied.
    :type downscaling: int, optional
    :param color:  path to a secondary .ply file containing RGB features
        for the point cloud.
    :type color: str, optional
    :return: Either a tuple containing the downsampled point cloud coordinates and RGB
        features, or the downsampled point cloud coordinates only, depending on whether
        a color file was provided.
    :rtype: Union[Tuple[ndarray, ndarray], ndarray]
    """
    # Load .ply scannet file
    ply = PlyData.read(ply)["vertex"]

    pcd = np.stack(
        (ply["x"], ply["y"], ply["z"], ply["red"], ply["green"], ply["blue"]), axis=-1
    ).astype(np.float32)

    coord = pcd[:, :3]
    label = pcd[:, 3:]

    # Retrieve ScanNet v2 labels after down scaling
    cls_id = np.zeros((len(label), 1))
    get_key_from_value = lambda value: next(
        (key for key, val in SCANNET_COLOR_MAP_20.items() if val == value), None
    )

    for id_, i in enumerate(label):
        cls_id[id_, 0] = get_key_from_value(tuple(i))
    coord = np.hstack((cls_id, coord))

    # Retrieve Node RGB features
    if color is not None:
        ply = PlyData.read(color)["vertex"]

        rgb = np.stack((ply["red"], ply["green"], ply["blue"]), axis=-1).astype(
            np.float32
        )

        if downscaling > 0:
            down_scale = VoxelDownSampling(voxel=downscaling, labels=True)
            coord, rgb = down_scale(coord=coord, rgb=rgb)

        if coord[:, 1:].shape != rgb.shape:
            TardisError(
                "131",
                "tardis_em/utils/load_data.py",
                "RGB shape must be the same as coord! "
                f"But {coord[:, 1:].shape} != {rgb.shape}",
            )
        return coord, rgb
    else:
        # Down scaling point cloud with labels
        if downscaling > 0:
            down_scale = VoxelDownSampling(voxel=downscaling, labels=True)
            coord = down_scale(coord)
        return coord


def load_ply_partnet(ply, downscaling=0) -> np.ndarray:
    """
    Loads a .ply file in the PartNet format and processes its point cloud by extracting coordinates and color information.
    Optionally performs downscaling of the point cloud and assigns unique labels to points based on their colors.

    :param ply: The path or file-like object referring to the .ply file to be loaded.
    :type ply: str or file-like
    :param downscaling: The voxel size used for downscaling the point cloud. If 0, no downscaling is applied.
    :type downscaling: int
    :return: A NumPy array containing the processed point cloud. The array consists of assigned label IDs and the
        downscaled or original coordinates.
    :rtype: np.ndarray
    """
    # Load .ply scannet file
    ply = PlyData.read(ply)["vertex"]

    pcd = np.stack(
        (ply["x"], ply["y"], ply["z"], ply["red"], ply["green"], ply["blue"]), axis=-1
    ).astype(np.float32)

    coord_org = pcd[:, :3]
    label_org = pcd[:, 3:]
    label_uniq = np.unique(label_org, axis=0)

    # Downscaling point cloud with labels
    down_scale = VoxelDownSampling(voxel=downscaling, labels=False)
    if downscaling > 0:
        coord = down_scale(coord_org)
    else:
        coord = coord_org

    label_id = []
    tree = KDTree(coord_org, leaf_size=coord_org.shape[0])
    for i in coord:
        _, match_coord = tree.query(i.reshape(1, -1), k=1)
        match_coord = match_coord[0][0]

        label_id.append(np.where(np.all(label_org[match_coord] == label_uniq, 1))[0][0])

    return np.hstack((np.asarray(label_id)[:, None], coord))


def load_txt_s3dis(
    txt: str, rgb=False, downscaling=0
) -> Union[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Loads a point cloud dataset in `.txt` format and optionally applies
    downscaling and extracts RGB color information if present.

    The function interprets the `.txt` file specified by the ``txt`` parameter
    as a space-separated file containing point cloud data. The first three
    columns are assumed to be the X, Y, and Z coordinates. Any additional
    columns are interpreted as RGB values. Users can optionally apply voxel-based
    downscaling to reduce the resolution of the point cloud.

    The function returns either the coordinates of the point cloud or a tuple
    containing the coordinates and their corresponding RGB values, depending on
    the value of the ``rgb`` argument.

    :param txt: Path to the `.txt` file containing the point cloud data.
    :type txt: str
    :param rgb: A flag indicating whether the RGB values should be extracted.
                 If set to True, the RGB values, if available, are returned along
                 with the coordinates. Defaults to False.
    :type rgb: bool
    :param downscaling: Voxel size for downscaling the point cloud. If set to a
                        value greater than 0, the point cloud will be downsampled
                        to reduce resolution using a voxel-based approach.
                        Defaults to 0 (no downscaling).
    :type downscaling: int
    :return: If ``rgb`` is True, returns a tuple of two numpy arrays:
             the first array containing the downscaled coordinates and the
             second array containing RGB values. If ``rgb`` is False, returns
             a single numpy array containing only the downscaled coordinates.
    :rtype: Union[Tuple[np.ndarray, np.ndarray], np.ndarray]
    """
    coord = pd.read_csv(txt, sep=" ", on_bad_lines="skip").to_numpy()

    rgb_values = coord[:, 3:]
    coord = coord[:, :3]

    # Downscaling point cloud with labels
    down_scale = VoxelDownSampling(voxel=downscaling, labels=False)
    if downscaling > 0:
        coord = down_scale(coord=coord)

        if rgb:
            coord, rgb_values = down_scale(coord=coord, rgb=rgb_values)

    if rgb:
        return coord, rgb_values
    return coord


def load_s3dis_scene(
    dir_s: str, downscaling=0, random_ds=None, rgb=False
) -> Union[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Loads and processes a Stanford Large-Scale 3D Indoor Spaces (S3DIS) scene from a specified
    directory. This function creates a scene containing 3D spatial coordinates and optionally
    RGB color data. It also allows for downscaling of the scene, either with a fixed downscaling
    factor or a random downsampling threshold. The output format depends on whether RGB data
    is included and whether any downscaling is applied.

    :param dir_s: Directory containing the S3DIS scene files.
    :type dir_s: str
    :param downscaling: Downscaling factor to reduce the scene resolution by voxelizing.
        Default is 0, meaning no downscaling is applied.
    :type downscaling: int, optional
    :param random_ds: Random downsampling threshold. Overrides ``downscaling`` if provided.
        Default is None, meaning no random downsampling is applied.
    :type random_ds: float, optional
    :param rgb: Boolean indicating whether to include RGB color data in the output.
        If True, extracts [R, G, B] values along with spatial coordinates. Defaults to False.
    :type rgb: bool, optional
    :return: If ``rgb`` is True, returns a tuple containing the processed coordinate array
        and normalized RGB data as numpy arrays. If ``rgb`` is False, returns only the
        processed coordinate array. If downscaling or random downsampling is applied, the
        data is downscaled accordingly.
    :rtype: Union[Tuple[np.ndarray, np.ndarray], np.ndarray]
    """
    dir_list = [x for x in listdir(dir_s) if x not in [".DS_Store", "Icon"]]

    # Build S3DIS scene with IDs [ID, X, Y, Z] [R, G, B]
    coord_scene = []
    rgb_scene = []
    id_ = 0
    for i in dir_list:
        if rgb:
            coord_inst, rgb_v = load_txt_s3dis(join(dir_s, i), rgb=rgb)
            rgb_scene.append(rgb_v)
        else:
            coord_inst = load_txt_s3dis(join(dir_s, i))

        coord_scene.append(
            np.hstack((np.repeat(id_, len(coord_inst)).reshape(-1, 1), coord_inst))
        )

        id_ += 1
    coord = np.concatenate(coord_scene)
    if rgb:
        rgb_v = np.concatenate(rgb_scene) / 255
    else:
        rgb_v = None

    # Down scale scene
    if downscaling > 0 or random_ds is not None:
        if random_ds is not None:
            down_scale = RandomDownSampling(threshold=random_ds, labels=True)
        else:
            down_scale = VoxelDownSampling(voxel=downscaling, labels=True)

        if rgb:
            return down_scale(coord=coord, rgb=rgb_v)
        else:
            return down_scale(coord=coord)


def load_image(
    image: str,
    normalize=False,
    px=True,
) -> Union[np.ndarray, Tuple[np.ndarray, float]]:
    """
    Loads an image file and processes it based on its type. The function supports
    several image formats including TIFF, MRC, AM, and ND2. Depending on the file
    type, the image is loaded using the respective file-loader function, and
    optional normalization can be applied. Pixel size information may be returned
    for some file types.

    :param image: Path to the image file to be loaded.
    :type image: str
    :param normalize: Flag indicating whether to apply normalization to the
        loaded image. Defaults to False.
    :type normalize: bool
    :param px: Flag indicating whether to return pixel size information
        along with the image. Defaults to True.
    :type px: bool
    :return: The loaded image and optionally the pixel size information as a
        float if `px` is True. If `px` is False, only the image is returned.
    :rtype: Union[np.ndarray, Tuple[np.ndarray, float]]
    """
    px_value = 0.0

    if image.endswith((".tif", ".tiff")):
        image, _ = load_tiff(image)
        px_value = 1.0
    elif image.endswith((".mrc", ".rec", ".map")):
        image, px_value = load_mrc_file(image)
    elif image.endswith(".am"):
        image, px_value, _, _ = load_am(image)
    elif image.endswith(".nd2"):
        library_names = ["nd2"]
        library_installed = False
        for lib in library_names:
            if lib_utils.find_spec(lib) is not None:
                library_installed = True

        assert library_installed, "ND2 library is not installed."

        image, px_value = load_nd2_file(image)

    if normalize:
        mean_std = MeanStdNormalize()
        normalize = RescaleNormalize(clip_range=(1, 99))
        image = normalize(mean_std(image)).astype(np.float32)

    if isinstance(image, str):
        TardisError(
            "130",
            "tardis_em/utils/load_data.py",
            f"Indicated {image} file does not exist...",
        )

    if px:
        return image, px_value
    return image
