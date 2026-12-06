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
import time
from datetime import datetime
from io import BytesIO
from typing import List, Optional, Union

import numpy as np

from tardis_em.utils.errors import TardisError
from tardis_em.utils.load_data import mrc_mode, mrc_write_header, MRCHeader
from tardis_em_analysis.filament_utils import reorder_segments_id
from tardis_em._version import version
import shutil
from io import StringIO
import os

logger = logging.getLogger(__name__)


class NumpyToAmira:
    """
    Handles the conversion of numpy arrays into Amira-compatible format for analysis
    or visualization. This class supports functionalities for exporting 3D spline
    data, point clouds, or spatial graphs. It also provides utilities to validate
    and format data for Amira. The header and data formats are customizable
    via options or additional input parameters.
    """

    def __init__(self, as_point_cloud=False, header: list = None):
        self.as_point_cloud = as_point_cloud

        self.tardis_header = [
            "# ASCII Spatial Graph \n",
            "# TARDIS - Transformer And Rapid Dimensionless "
            "Instance Segmentation (R) \n",
            f"# tardis_em v{version} \r\n",
            f"# MIT License * 2021-{datetime.now().year} * "
            "Robert Kiewisz & Tristan Bepler \n",
            "",
        ]

        if header is not None:
            header = [h + " \n" if not h.endswith("\n") else h for h in header]
            header = ["# " + h if not h.startswith("#") else h for h in header]

            self.tardis_header = self.tardis_header + header

    def check_3d(
        self, coord: Optional[np.ndarray] = List
    ) -> Union[List[np.ndarray], np.ndarray]:
        """
        Check and process the given 3D coordinate data ensuring it adheres to specific
        requirements. Depending on the input type and its shape, transformations are applied
        to make data compatible with the expected format. The method supports numpy arrays
        and iterables like lists or tuples containing numpy arrays. It adjusts or validates
        dimensions where necessary and applies an optional reordering operation for segment
        identifiers.

        :param coord: The input coordinate data array, which can be a numpy array
            or an iterable (list or tuple) containing numpy arrays. It must have
            specific dimensional properties depending on the processing logic.
        :type coord: Optional[np.ndarray], optional List

        :return: Processed coordinate data. The output type depends on the
            `as_point_cloud` attribute. It returns a numpy array if the input
            is a numpy array and `as_point_cloud` is enabled. Otherwise, it
            returns a list of numpy arrays where reordering based on segment
            identifiers has been applied.
        :rtype: Union[List[np.ndarray], np.ndarray]
        """
        if isinstance(coord, np.ndarray):
            # Remove single point filaments
            unique_id, count = np.unique(coord[:, 0], return_counts=True)
            valid_id = unique_id[count > 1]
            coord = coord[np.isin(coord[:, 0], valid_id)]

            if coord.shape[1] == 3 and not self.as_point_cloud:
                TardisError(
                    "132",
                    "tardis_em/utils/export_data.py",
                    "Numpy 3D array may not have IDs for each point.",
                )

            if coord.shape[1] == 2:
                if self.as_point_cloud:
                    z = np.repeat(0, len(coord)).reshape(-1, 1)
                    coord = np.hstack((coord, z))
                else:
                    TardisError(
                        "132",
                        "tardis_em/utils/export_data.py",
                        "Numpy 2D array may not have IDs for each point.",
                    )

            if coord.shape[1] == 4 and self.as_point_cloud:
                coord = coord[:, 1:]
        else:
            if not isinstance(coord, list) and not isinstance(coord, tuple):
                TardisError(
                    "130",
                    "tardis_em/utils/export_data.py",
                    "Expected list of np.ndarrays!",
                )
            coord = list(coord)

            # Remove single point filaments
            for idx, i in enumerate(coord):
                unique_id, count = np.unique(coord[idx][:, 0], return_counts=True)
                valid_id = unique_id[count > 1]
                coord[idx] = coord[idx][np.isin(coord[idx][:, 0], valid_id)]

            # Add dummy Z dimension
            coord = [
                np.hstack((c, np.zeros((c.shape[0], 1)))) if c.shape[1] == 3 else c
                for c in coord
            ]

            # Fixed ordering
            ordered_coord = []
            last_id = 0
            for c in coord:
                ordered_c = reorder_segments_id(c)  # ID starts from 0
                max_id = len(np.unique(ordered_c[:, 0])) + last_id

                ordered_coord.append(reorder_segments_id(c, [last_id, max_id]))
                last_id = max_id

            return ordered_coord

        if self.as_point_cloud:
            return coord
        return [reorder_segments_id(coord)]

    @staticmethod
    def _build_labels(labels: Optional[tuple] = None) -> list:
        """
        Builds a list of labels based on the provided input. The method determines
        the label structure depending on whether the input is a tuple of numpy
        arrays or strings. If no input is provided, a default structure is
        returned.

        :param labels: Optional; A tuple that can contain either numpy arrays
            or strings, influencing the generated labels.
        :type labels: Optional[tuple]

        :return: A list of labels generated based on the provided input.
        :rtype: list
        """
        label = ["LabelGroup"]

        if labels is None:
            return label
        elif isinstance(labels[0], np.ndarray):
            for i in range(len(labels) - 1):
                label.append(f"LabelGroup{i + 2}")
        elif isinstance(labels[0], str):
            label = labels

        return label

    def _build_header(
        self,
        coord: np.ndarray,
        file_dir: str,
        label: Optional[list] = None,
        score: Optional[list[int, list]] = None,
    ):
        """
        Constructs and writes the header section of a Tardis file based on provided
        graph structure data, such as vertex, edges, and point attributes.

        :param coord: Coordinate array defining the spatial structure of graph or point
            cloud data. It is a NumPy array, where its shape[0] represents either the
            number of points or other meaningful data describing the graph structure.
        :type coord: numpy.ndarray
        :param file_dir: File path where the header with graph data will be saved.
            This should be a valid path in the form of a string.
        :type file_dir: str
        :param label: Optional list of labels used to classify or annotate vertices
            and/or edges in the graph. Each label can represent a unique attribute or
            property of the entities within the graph.
        :type label: Optional[list]
        :param score: Optional score or metric-related data, potentially describing
            additional attributes of the structure. It can be a list with an integer
            and additional nested list corresponding to the score types or categories.
        :type score: Optional[list[int, list]]

        :return: The function does not return anything as its purpose is to handle
            file operations and save the header data directly to the specified file.
        :rtype: None
        """
        # Store common data for the header
        if self.as_point_cloud:
            vertex = int(coord.shape[0])
            edge = 0
            point = 0
        else:
            vertex = int(np.max(coord[:, 0]) + 1) * 2  # Number of spline ends
            edge = int(vertex / 2)  # Number of splines
            point = int(coord.shape[0])  # Total number of points

        # Save header
        with open(file_dir, mode="w", encoding="utf-8", newline="") as f:
            for i in self.tardis_header:
                f.write(i)
            f.write("\n")
            f.write(
                f"define VERTEX {vertex} \n"
                f"define EDGE {edge} \n"
                f"define POINT {point} \n"
            )
            f.write("\n")
            f.write("Parameters { \n")
            f.write("    Units { \n" '        Coordinates "Å" \n' "    } \n")
            if not self.as_point_cloud:
                f.write("    SpatialGraphUnitsVertex { \n")
                for i in label:
                    f.write(
                        f"        {i}" + " { \n"
                        "            Unit -1, \n"
                        "            Dimension -1 \n"
                        "        } \n"
                    )
                f.write("    } \n")
                f.write("    SpatialGraphUnitsEdge { \n")
                for i in label:
                    f.write(
                        f"        {i}" + " { \n"
                        "            Unit -1, \n"
                        "            Dimension -1 \n"
                        "        } \n"
                    )
                f.write("    } \n")
                f.write("    SpatialGraphUnitsPoint { \n")
                f.write("        thickness { \n")
                f.write("            Unit -1, \n")
                f.write("            Dimension -1 \n")
                f.write("        } \n")
                f.write("    } \n")
                for id_, i in enumerate(label):
                    f.write(
                        f"    {i}" + " { \n"
                        "		Label0" + " { \n"
                        "			Color 1 0.5 0.5, \n"
                        f"          Id {id_ + 1} \n"
                        "     } \n"
                        "        Id 0, \n"
                        "        Color 1 0 0 \n"
                        "    } \n"
                    )
            f.write('	ContentType "HxSpatialGraph" \n' "} \n")
            f.write("\n")
            f.write(
                "VERTEX { float[3] VertexCoordinates } @1 \n"
                "EDGE { int[2] EdgeConnectivity } @2 \n"
                "EDGE { int NumEdgePoints } @3 \n"
                "POINT { float[3] EdgePointCoordinates } @4 \n"
            )

            label_id = 5
            if not self.as_point_cloud:
                for i in label:
                    f.write("VERTEX { int " + f"{i}" + "} " + f"@{label_id} \n")
                    f.write("EDGE { int " + f"{i}" + "} " + f"@{label_id + 1} \n")
                    label_id += 2

            if score is not None:
                for i in range(score[0]):
                    name_ = score[1][i]
                    f.write("EDGE { float " + f"{name_}" + " } " + f"@{label_id} \n")
                    label_id = label_id + 1

            f.write("\n")
            f.write("# Data section follows")

    def _build_header_V2(
        self,
        coord: np.ndarray,
        file_dir: str,
        history: list = None,
        labels_segment: list = None,
        scores_segment: list = None,
        scores_points: list = None,
    ):
        """
        Constructs and writes the header section of a Tardis file based on provided
        graph structure data, such as vertex, edges, and point attributes.

        :param coord: Coordinate array defining the spatial structure of graph or point
            cloud data. It is a NumPy array, where its shape[0] represents either the
            number of points or other meaningful data describing the graph structure.
        :type coord: numpy.ndarray
        :param file_dir: File path where the header with graph data will be saved.
            This should be a valid path in the form of a string.
        :type file_dir: str
        :param labels_segment: Optional list of labels used to classify or annotate vertices
            and/or edges in the graph. Each label can represent a unique attribute or
            property of the entities within the graph.
        :type labels_segment: list
        :param scores_segment: Optional score or metric-related data, potentially describing
            additional attributes of the structure. It can be a list with an integer
            and additional nested list corresponding to the score types or categories.
        :type scores_segment: list
        :param scores_points: Optional score or metric-related data, potentially describing
            additional attributes of the structure. It can be a list with an integer
            and additional nested list corresponding to the score types or categories.
        :type scores_points: list

        :return: The function does not return anything as its purpose is to handle
            file operations and save the header data directly to the specified file.
        :rtype: None
        """
        # Store common data for the header
        if self.as_point_cloud:
            vertex = int(coord.shape[0])
            edge = 0
            point = 0
        else:
            vertex = int(np.max(coord[:, 0]) + 1) * 2  # Number of spline ends
            edge = int(vertex / 2)  # Number of splines
            point = int(coord.shape[0])  # Total number of points

        # Save header
        with open(file_dir, mode="w", encoding="utf-8", newline="") as f:
            for i in self.tardis_header:
                f.write(i)
            if history is not None:
                f.write("\n")
                f.write("# TARDIS-em history: \n")
                for h in history:
                    f.write("# " + h + "\n")
            f.write("\n")
            f.write(
                f"define VERTEX {vertex} \n"
                f"define EDGE {edge} \n"
                f"define POINT {point} \n"
            )
            f.write("\n")
            f.write("Parameters { \n")
            f.write("    Units { \n" '        Coordinates "Å" \n' "    } \n")
            if not self.as_point_cloud:
                f.write("    SpatialGraphUnitsVertex { \n")
                if labels_segment is not None:
                    for i in labels_segment:
                        f.write(
                            f"        {i}" + " { \n"
                            "            Unit -1, \n"
                            "            Dimension -1 \n"
                            "        } \n"
                        )
                f.write("    } \n")
                f.write("    SpatialGraphUnitsEdge { \n")
                if labels_segment is not None:
                    for i in labels_segment:
                        f.write(
                            f"        {i}" + " { \n"
                            "            Unit -1, \n"
                            "            Dimension -1 \n"
                            "        } \n"
                        )
                f.write("    } \n")
                f.write("    SpatialGraphUnitsPoint { \n")
                f.write("        thickness { \n")
                f.write("            Unit -1, \n")
                f.write("            Dimension -1 \n")
                f.write("        } \n")
                f.write("    } \n")
                if labels_segment is not None:
                    for id_, i in enumerate(labels_segment):
                        f.write(
                            f"    {i}" + " { \n"
                            "		Label0" + " { \n"
                            "			Color 1 0.5 0.5, \n"
                            f"          Id {id_ + 1} \n"
                            "     } \n"
                            "        Id 0, \n"
                            "        Color 1 0 0 \n"
                            "    } \n"
                        )
            f.write('	ContentType "HxSpatialGraph" \n' "} \n")
            f.write("\n")
            f.write(
                "VERTEX { float[3] VertexCoordinates } @1 \n"
                "EDGE { int[2] EdgeConnectivity } @2 \n"
                "EDGE { int NumEdgePoints } @3 \n"
                "POINT { float[3] EdgePointCoordinates } @4 \n"
            )

            label_id = 5
            if not self.as_point_cloud:
                if labels_segment is not None:
                    for i in labels_segment:
                        f.write("VERTEX { int " + f"{i}" + "} " + f"@{label_id} \n")
                        f.write("EDGE { int " + f"{i}" + "} " + f"@{label_id + 1} \n")
                        label_id += 2

            if scores_segment is not None:
                for i in scores_segment:
                    f.write("EDGE { float " + f"{i}" + " } " + f"@{label_id} \n")
                    label_id = label_id + 1
            if scores_points is not None:
                for i in scores_points:
                    f.write("POINT { float " + f"{i}" + " } " + f"@{label_id} \n")
                    label_id = label_id + 1

            f.write("\n")
            f.write("# Data section follows")

    @staticmethod
    def _write_to_amira(data: list, file_dir: str):
        """
        Writes the provided data to an Amira file format. The method appends the data to
        the specified file and ensures the file has the correct `.am` extension. If the
        file does not have an `.am` extension, an error will be raised.

        :param data: List of strings or elements to be written to the file.
        :type data: list
        :param file_dir: Path to the file where the data will be written.
        :type file_dir: str

        :return: None
        :rtype: None
        """
        if not file_dir.endswith(".am"):
            TardisError(
                "133",
                "tardis_em/utils/export_data.py",
                f"{file_dir} must be and .am file!",
            )

        with open(file_dir, mode="a+", encoding="utf-8", newline="") as f:
            f.write("\n")

            for i in data:
                f.write(f"{i} \n")

    def export_amiraV2(
        self,
        file_dir: str,
        coords=np.ndarray,
        labels_segment: dict = None,
        scores_segment: dict = None,
        scores_points: dict = None,
    ):
        coords = self.check_3d(coord=coords)[0]
        segments_idx = len(np.unique(coords[:, 0]))
        point_idx = len(coords)

        if labels_segment is not None:
            labels_segment = {k.rstrip(): v for k, v in labels_segment.items()}

        if scores_segment is not None:
            scores_segment = {k.rstrip(): v for k, v in scores_segment.items()}
            scores_segment = {
                k: v for k, v in scores_segment.items() if len(v) == segments_idx
            }
            if len(scores_segment) == 0:
                scores_segment = None

        if scores_points is not None:
            scores_points = {k.rstrip(): v for k, v in scores_points.items()}
            scores_points = {
                k: v for k, v in scores_points.items() if len(v) == point_idx
            }
            if len(scores_points) == 0:
                scores_points = None

        # Build Amira header
        self._build_header_V2(
            coord=coords,
            file_dir=file_dir,
            labels_segment=(
                list(labels_segment.keys()) if labels_segment is not None else None
            ),
            scores_segment=(
                list(scores_segment.keys()) if scores_segment is not None else None
            ),
            scores_points=(
                list(scores_points.keys()) if scores_points is not None else None
            ),
        )

        # Save only as a point cloud
        if self.as_point_cloud:
            vertex_coord = ["@1"]
            for c in coords[:, 1:]:
                vertex_coord.append(f"{c[0]:.15e} " f"{c[1]:.15e} " f"{c[2]:.15e}")
            self._write_to_amira(data=vertex_coord, file_dir=file_dir)
        else:
            vertex_id_1 = -2
            vertex_id_2 = -1

            vertex_coord = ["@1"]
            vertex_id = ["@2"]
            point_no = ["@3"]
            point_coord = ["@4"]
            for i in range(segments_idx):
                # Collect segment coord and idx
                segment = coords[np.where(coords[:, 0] == i)[0]][:, 1:]

                # Get Coord for vertex #1 and vertex #2
                vertex = np.array((segment[0], segment[-1:][0]), dtype=object)

                # Append vertex #1 (aka Node #1)
                vertex_coord.append(
                    f"{vertex[0][0]:.15e} "
                    f"{vertex[0][1]:.15e} "
                    f"{vertex[0][2]:.15e}"
                )
                # Append vertex #2 (aka Node #2)
                vertex_coord.append(
                    f"{vertex[1][0]:.15e} "
                    f"{vertex[1][1]:.15e} "
                    f"{vertex[1][2]:.15e}"
                )

                # Get Update id number of vertex #1 and #2
                vertex_id_1 += 2
                vertex_id_2 += 2
                vertex_id.append(f"{vertex_id_1} {vertex_id_2}")

                # Get no. of point in edge
                point_no.append(f"{len(segment)}")

                # Get coord of points in edge
                for j in segment:
                    # Append 3D XYZ coord for point
                    point_coord.append(f"{j[0]:.15e} {j[1]:.15e} {j[2]:.15e}")

            self._write_to_amira(data=vertex_coord, file_dir=file_dir)
            self._write_to_amira(data=vertex_id, file_dir=file_dir)
            self._write_to_amira(data=point_no, file_dir=file_dir)
            self._write_to_amira(data=point_coord, file_dir=file_dir)

            # Write down all labels
            label_id = 5
            if labels_segment is not None:
                total_vertex = len(np.unique(coords[:, 0])) * 2
                total_edge = len(np.unique(coords[:, 0]))

                for i in labels_segment.values():
                    vertex_label = [f"@{label_id}"]
                    edge_label = [f"@{label_id + 1}"]

                    lable_edge = np.repeat(0, total_edge)
                    lable_edge[i.astype(int)] = 1

                    edge_label.extend(lable_edge)

                    lable_vertex = np.repeat(0, total_vertex)
                    lable_vertex[(i * 2).astype(int)] = 1
                    lable_vertex[(i + i + 1).astype(int)] = 1
                    vertex_label.extend(lable_vertex)
                    label_id += 2
                    self._write_to_amira(data=vertex_label, file_dir=file_dir)
                    self._write_to_amira(data=edge_label, file_dir=file_dir)

            if scores_segment is not None:
                for v in scores_segment.values():
                    edge_score = [f"@{label_id}"]

                    for j in v:
                        edge_score.append(f"{j:.15e}")

                    self._write_to_amira(data=edge_score, file_dir=file_dir)
                    label_id += 1

            if scores_points is not None:
                for v in scores_points.values():
                    point_score = [f"@{label_id}"]

                    for j in v:
                        point_score.append(f"{j:.15e}")

                    self._write_to_amira(data=point_score, file_dir=file_dir)
                    label_id += 1

    def export_amira(
        self,
        file_dir: str,
        coords: Union[tuple, list, np.ndarray] = np.ndarray,
        labels: Union[tuple, list, None] = None,
        scores: Optional[list] = None,
    ):
        """
        Exports 3D coordinates data into a format compatible with Amira visualization software. This
        function supports exporting point clouds or data with edge and vertex relationships, optionally
        including labels and scores for additional metadata. If exporting as a point cloud, only the coordinates
        are processed and written into the file. In the case of segments, vertices and edges, along with their
        related attributes, are written into structured sections of the Amira file format.

        :param file_dir: Path to the output file where the data will be written.
        :type file_dir: str
        :param coords: Coordinates of 3D points as a tuple, list, or numpy array. When exporting as segments,
            each segment is identified by its index.
        :type coords: Union[tuple, list, np.ndarray]
        :param labels: Optional labels for the coordinates. Labels should align with the number of arrays
            in `coords`. Strings or a list of strings can be provided.
        :type labels: Union[tuple, list, None]
        :param scores: Optional score information for the edges. Can include a list where the second element
            contains scores for corresponding edges.
        :type scores: Optional[list]

        :return: Returns None. The output is written to the file at the specified `file_dir`.
        :rtype: None
        """
        coord_list = self.check_3d(coord=coords)

        if not self.as_point_cloud:
            coords = np.concatenate(coord_list)

        if labels is not None:
            if isinstance(labels, str):
                labels = [labels]

            if len(labels) != len(coord_list):
                TardisError(
                    id_="117",
                    py="tardis_em/utils/export_data.py",
                    desc="Number of labels do not mach number of Arrays!"
                    f"Labels: {len(labels)} != Coord: {len(coord_list)}",
                )

        # Build Amira header
        if scores is not None:
            score = len(scores[0])
            self._build_header(
                coord=coords,
                file_dir=file_dir,
                label=self._build_labels(labels),
                score=[score, scores[0]],
            )
        else:
            score = False
            self._build_header(
                coord=coords,
                file_dir=file_dir,
                label=self._build_labels(labels),
                score=None,
            )

        # Save only as a point cloud
        if self.as_point_cloud:
            vertex_coord = ["@1"]
            for c in coords[:, 1:]:
                vertex_coord.append(f"{c[0]:.15e} " f"{c[1]:.15e} " f"{c[2]:.15e}")
            self._write_to_amira(data=vertex_coord, file_dir=file_dir)
        else:
            segments_idx = len(np.unique(coords[:, 0]))
            vertex_id_1 = -2
            vertex_id_2 = -1

            vertex_coord = ["@1"]
            vertex_id = ["@2"]
            point_no = ["@3"]
            point_coord = ["@4"]
            for i in range(segments_idx):
                # Collect segment coord and idx
                segment = coords[np.where(coords[:, 0] == i)[0]][:, 1:]

                # Get Coord for vertex #1 and vertex #2
                vertex = np.array((segment[0], segment[-1:][0]), dtype=object)

                # Append vertex #1 (aka Node #1)
                vertex_coord.append(
                    f"{vertex[0][0]:.15e} "
                    f"{vertex[0][1]:.15e} "
                    f"{vertex[0][2]:.15e}"
                )
                # Append vertex #2 (aka Node #2)
                vertex_coord.append(
                    f"{vertex[1][0]:.15e} "
                    f"{vertex[1][1]:.15e} "
                    f"{vertex[1][2]:.15e}"
                )

                # Get Update id number of vertex #1 and #2
                vertex_id_1 += 2
                vertex_id_2 += 2
                vertex_id.append(f"{vertex_id_1} {vertex_id_2}")

                # Get no. of point in edge
                point_no.append(f"{len(segment)}")

                # Get coord of points in edge
                for j in segment:
                    # Append 3D XYZ coord for point
                    point_coord.append(f"{j[0]:.15e} {j[1]:.15e} {j[2]:.15e}")

            self._write_to_amira(data=vertex_coord, file_dir=file_dir)
            self._write_to_amira(data=vertex_id, file_dir=file_dir)
            self._write_to_amira(data=point_no, file_dir=file_dir)
            self._write_to_amira(data=point_coord, file_dir=file_dir)

            # Write down all labels
            label_id = 5
            vertex_id = 1
            edge_id = 1

            start = 0
            total_vertex = len(np.unique(coords[:, 0])) * 2
            total_edge = len(np.unique(coords[:, 0]))

            for i in coord_list:
                vertex_label = [f"@{label_id}"]
                edge_label = [f"@{label_id + 1}"]

                edge = len(np.unique(i[:, 0]))
                vertex = edge * 2
                if start == 0:  # 1 1 1 1 0 0 0 0 0
                    vertex_label.extend(list(np.repeat(vertex_id, vertex)))
                    vertex_label.extend(list(np.repeat(0, total_vertex - vertex)))

                    edge_label.extend(list(np.repeat(edge_id, edge)))
                    edge_label.extend(list(np.repeat(0, total_edge - edge)))
                else:  # 0 0 0 0 1 1 1 1 1 1 0 0 0
                    vertex_label.extend(list(np.repeat(0, start * 2)))
                    vertex_label.extend(list(np.repeat(vertex_id, vertex)))
                    fill_up = total_vertex - start * 2 - vertex
                    if fill_up > 0:
                        vertex_label.extend(list(np.repeat(0, fill_up)))

                    edge_label.extend(list(np.repeat(0, start)))
                    edge_label.extend(list(np.repeat(edge_id, edge)))
                    fill_up = total_edge - start - edge
                    if fill_up > 0:
                        edge_label.extend(list(np.repeat(0, fill_up)))

                label_id += 2
                vertex_id += 1
                edge_id += 1
                start += edge

                self._write_to_amira(data=vertex_label, file_dir=file_dir)
                self._write_to_amira(data=edge_label, file_dir=file_dir)

            if isinstance(score, int) and score:
                for i, s in enumerate(scores[1]):
                    label_id = label_id + i
                    edge_score = [f"@{label_id}"]

                    for j in range(segments_idx):
                        edge_score.append(f"{s[j]:.15e}")

                    self._write_to_amira(data=edge_score, file_dir=file_dir)


def to_mrc(
    data: np.ndarray,
    pixel_size: float,
    file_dir: str,
    org_header: MRCHeader = None,
    label: List = None,
):
    """
    Converts numerical array data into an MRC file format and writes it to the specified
    directory. Allows optional parameters for setting the pixel size, header, and label
    information. Handles both 2D and 3D array data for creating appropriate headers
    and labels.

    :param data: The numerical array data to be saved in MRC format.
    :type data: np.ndarray
    :param pixel_size: Size of the pixel in the data.
    :type pixel_size: float
    :param file_dir: Directory or file path where the MRC file will be saved.
    :type file_dir: str
    :param org_header: Optional MRC header to use as a reference when creating the new file.
    :type org_header: MRCHeader, optional
    :param label: Optional list of labels or metadata to be included in the MRC file.
    :type label: List, optional

    :return: None
    """
    data = np.ascontiguousarray(data)

    mode = mrc_mode(mode=data.dtype, amin=data.min())
    time_ = time.asctime()

    text_ = f"Saved with TARDIS {version}                        {time_}"
    if label is not None:
        label = "\n ".join(label)
        if len(label) > 800:
            label = label[:800]

        label = text_ + "\n " + label
    else:
        label = text_

    if org_header is not None:
        labels = org_header.labels.split(b"\x00")[0]

        if len(labels) > 0:
            nlabl = org_header.nlabl + 1
            labels = labels + b"\x00" + bytes(label, "utf-8")
        else:
            nlabl = 1
            labels = bytes(label, "utf-8")
    else:
        nlabl = 1
        labels = bytes(label, "utf-8")

    len_ = 800 - len(labels)
    labels = labels + b"\x00" * len_

    if data.ndim == 3:
        dim_ = 3
        zlen, ylen, xlen = np.multiply(data.shape, pixel_size)
        mz, my, mx = data.shape
    else:
        dim_ = 2
        ylen, xlen = np.multiply(data.shape, pixel_size)
        zlen = 1
        my, mx = data.shape
        mz = 1

    header = mrc_write_header(
        data.shape[2] if dim_ == 3 else data.shape[1],  # nx
        data.shape[1] if dim_ == 3 else data.shape[0],  # ny
        data.shape[0] if dim_ == 3 else zlen,  # nz
        mode,  # mrc dtype mode
        0,  # nxstart
        0,  # nystart
        0,  # nzstart
        mx,  # mx
        my,  # my
        mz,  # mz
        xlen,  # xlen
        ylen,  # ylen
        zlen,  # zlen
        90.000,  # alpha
        90.000,  # beta
        90.000,  # gamma
        1,  # mapc
        2,  # mapr
        3,  # maps
        data.min(),  # amin
        data.max(),  # amax
        data.mean(),  # amean
        0,  # ispg, space group 0 means images or stack of images
        0,  # next
        0,  # creatid
        0,  # nint
        0,  # nreal
        0,  # imodStamp
        0,  # imodFlags
        0,  # idtype
        0,  # lens
        0,  # nd1
        0,  # nd2
        0,  # vd1
        0,  # vd2
        0,  # tilt_ox
        0,  # tilt_oy
        0,  # tilt_oz
        0,  # tilt_cx
        0,  # tilt_cy
        0,  # tilt_cz
        0,  # xorg
        0,  # yorg
        0,  # zorg
        b"MAP\x00",  # cmap
        b"DD\x00\x00",  # stamp
        data.std(),  # rms
        nlabl,  # nlabels
        labels,  # labels
    )

    with open(file_dir, "wb") as f:
        # write the header
        f.write(header)

        # write data
        f.write(data.tobytes())


def _am_lattice_header(
    nz: int, ny: int, nx: int, pixel_size: float, header: list = None
) -> list:
    """
    Code by Robert Kiewisz

    Build the AmiraMesh byte-lattice header lines for an ``(nz, ny, nx)`` volume.
    """
    xLen, yLen, zLen = (
        (nx - 1) * pixel_size,
        (ny - 1) * pixel_size,
        (nz - 1) * pixel_size,
    )
    am = [
        "# AmiraMesh BINARY-LITTLE-ENDIAN 3.0",
        "# TARDIS - Transformer And Rapid Dimensionless Instance Segmentation (R)",
        f"# tardis_em-pytorch v{version}",
        f"# MIT License * 2021-{datetime.now().year} * Robert Kiewisz & Tristan Bepler",
    ]
    if header is not None:
        am = am + ["# " + h if not h.startswith("#") else h for h in header]
    am = am + [
        "",
        "",
        f"define Lattice {nx} {ny} {nz}",
        "",
        "Parameters {",
        "    Units {",
        '       Coordinates "Å"',
        "    }",
        '    DataWindow "0.000000 255.000000",',
        f'    Content "{nx}x{ny}x{nz} byte, uniform coordinates",',
        f"    BoundingBox 0 {xLen} 0 {yLen} 0 {zLen},",
        '    CoordType "uniform"',
        "}",
        "",
        "Lattice { byte Data } @1",
        "",
        "# Data section follows",
        "@1",
    ]
    return am


def to_am_streamed(
    file_dir: str,
    slab_paths,
    shape,
    pixel_size: float,
    header: list = None,
):
    """
    Code by Robert Kiewisz

    Write an AmiraMesh byte volume by concatenating raw ``uint8`` slab files,
    without ever holding the volume in RAM.

    Each path in ``slab_paths`` is a raw C-order ``uint8`` dump of a contiguous
    block of Z-slices (``[z, ny, nx]``); concatenated in order they form the
    ``(nz, ny, nx)`` lattice. The slabs are streamed to the output with
    ``shutil.copyfileobj`` (file → file, small buffer), so peak memory is a few KB
    regardless of volume size — unlike passing a full array / memmap to
    :func:`to_am`, whose pages become resident.

    :param file_dir: output ``.am`` path.
    :param slab_paths: ordered iterable of raw uint8 slab file paths.
    :param shape: full ``(nz, ny, nx)`` lattice shape.
    :param pixel_size: voxel size (Å) for the bounding box.
    :param header: optional extra header lines.
    """
    nz, ny, nx = shape
    am = _am_lattice_header(nz, ny, nx, pixel_size, header)
    with open(file_dir, mode="w", encoding="utf-8", newline="") as f:
        for i in am:
            f.write(f"{i} \n")
    with open(file_dir, mode="ab") as out:
        for p in slab_paths:
            with open(p, "rb") as src:
                shutil.copyfileobj(src, out)
        out.write(b"\n")


def to_am(
    data: np.ndarray,
    pixel_size: float,
    file_dir: str,
    header: list = None,
    z_chunk: Optional[int] = None,
):
    """
    Converts a 3D NumPy array into AmiraMesh format and writes it to a specified file.
    The function generates a header describing the dataset and its attributes,
    alongside the binary data.

    :param data: A 3-dimensional NumPy array representing the lattice data.
    :type data: np.ndarray
    :param pixel_size: Size of the pixel in the dataset. Used to calculate
        bounding box dimensions.
    :type pixel_size: float
    :param file_dir: Path to save the AmiraMesh file.
    :type file_dir: str
    :param header: Optional. A list of additional headers to include in the
        AmiraMesh file. Items not starting with "#" will be prefixed with "#".
        Defaults to None.
    :type header: list or None
    :param z_chunk: Optional. If set, write the lattice to disk in chunks of this
        many Z-slices instead of materialising the whole array in RAM — useful for
        very large volumes or ``np.memmap`` inputs. ``None`` (default) keeps the
        original single-pass ``flatten()`` write. The output file is byte-identical
        either way.
    :type z_chunk: int or None

    :return: None
    """
    nz, ny, nx = data.shape
    am = _am_lattice_header(nz, ny, nx, pixel_size, header)

    with open(file_dir, mode="w", encoding="utf-8", newline="") as f:
        for i in am:
            f.write(f"{i} \n")

    with open(file_dir, mode="ab") as f:
        if z_chunk:
            # Stream the lattice in Z-chunks so a large volume (or a memmap) is
            # never fully materialised in RAM. For C-order data the byte sequence
            # is identical to ``data.flatten().tobytes()`` — row-major slices
            # concatenated in Z — so the output file is unchanged.
            for z0 in range(0, data.shape[0], int(z_chunk)):
                f.write(np.ascontiguousarray(data[z0 : z0 + int(z_chunk)]).tobytes())
        else:
            f.write(data.flatten().tobytes())
        f.write(b"\n")


def to_stl(data: np.ndarray, file_dir: str):
    """
    Converts a given numpy.ndarray data to an STL file and saves it to the specified
    directory. The function processes a MultiBlock dataset, creates separate .stl
    files for each data part, merges them all, and outputs it as a single STL file.
    Helper functions are used to save individual STL files and process the first
    line to include solid names.

    :param data: The point cloud data as a numpy.ndarray. Each unique value in
        the first column is treated as a separate entity to convert into 3D geometry.
    :type data: numpy.ndarray
    :param file_dir: The path to the directory where the combined STL file will
        be saved.
    :type file_dir: str

    :return: None
    """
    # STL save exception for Arm64 machines
    try:
        import pyvista as pv
    except ImportError:
        return

    def change_first_line_of_file(filename, new_first_line):
        fr = open(filename, "r")
        first_line = fr.readline()
        fr.close()
        first_line_len = len(first_line)

        new_first_line_len = len(new_first_line)
        spaces_num = first_line_len - new_first_line_len
        new_first_line = new_first_line + " " * (spaces_num - 1) + "\n"
        fw = StringIO(new_first_line)
        fr = open(filename, "r+")
        shutil.copyfileobj(fw, fr)
        fr.close()
        fw.close()
        return

    def save_multiblock_stl(multiblock, filename):
        names = multiblock.keys()
        oname, ext = os.path.splitext(filename)
        assert ext == ".stl"

        # each stl file saved (output_filenames)
        ofiles = [f"{oname}_{ii}" + ".stl" for ii in range(len(names))]

        for ii, subpart in enumerate(multiblock):
            subpart.save(ofiles[ii], binary=False)
            change_first_line_of_file(
                ofiles[ii], f"solid {names[ii]}"
            )  # basically changes "solid" to "solid <solid_name>"

        # merge files together
        total_stl = ""
        for fn in ofiles:
            f = open(fn)
            total_stl += f.read()
            f.close()

        # writes total stl file
        with open(oname + ".stl", "w") as f:
            f.write(total_stl)

        # deletes previously written stl files
        for fn in ofiles:
            os.remove(fn)

        return

    cloud = pv.MultiBlock()
    for i in np.unique(data[:, 0]):
        cloud.append(
            pv.PolyData(data[np.where(data[:, 0] == i)[0], 1:]).delaunay_2d(alpha=25),
            f"{i}",
        )

    save_multiblock_stl(cloud, file_dir)
