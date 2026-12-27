"""Overlap handling in the stain mosaic, on two side-by-side FOVs that overlap by 4 columns."""

from __future__ import annotations

import numpy as np
import pytest
import zarr
from fixtures.synthetic_dataset import write_stack

from merfishviewerxp.indexing.image_mosaic import OVERLAP_MODES, build_channel_mosaic, data_bounds
from merfishviewerxp.model.dataset import DatasetDescriptor
from merfishviewerxp.model.fov import ChannelDescriptor, FOVDescriptor
from merfishviewerxp.model.transforms import MicroscopeTransformParameters

HEIGHT, WIDTH, PITCH = 6, 10, 6  # FOV 1 starts at column 6: columns 6..9 are covered by both FOVs


def _two_fov_dataset(tmp_path, left: np.ndarray, right: np.ndarray) -> DatasetDescriptor:
    fovs = [
        FOVDescriptor(
            fov_id=fov_id,
            position_x_um=float(fov_id * PITCH),
            position_y_um=0.0,
            image_paths={"nucleus": write_stack(tmp_path, f"raw_nuclear_images{fov_id}", stack)},
            image_shape_zyx=stack.shape,
        )
        for fov_id, stack in enumerate((left, right))
    ]
    return DatasetDescriptor(
        root_path=tmp_path,
        dataset_id="two_fovs",
        fovs=fovs,
        channels=[ChannelDescriptor(channel_id="nucleus", display_name="Nucleus")],
        microscope=MicroscopeTransformParameters(
            flip_horizontal=False, flip_vertical=False, transpose=False, pixel_size_um=1.0
        ),
        codebooks=[],
        barcode_exports=[],
        positions_file=tmp_path / "positions.csv",
        microscope_file=tmp_path / "microscope_parameters.json",
        image_orientation_apply=False,
    )


def _build(tmp_path, dataset, overlap_mode: str) -> np.ndarray:
    out = tmp_path / f"out_{overlap_mode}.zarr"
    build_channel_mosaic(
        dataset, "nucleus", level0_out_path=out, tmp_dir=tmp_path / "tmp", chunk_size=8, overlap_mode=overlap_mode
    )
    return zarr.open_array(str(out), mode="r")[0]


def test_data_bounds_excludes_only_all_zero_border_rows_and_columns():
    stack = np.zeros((2, 6, 8), dtype=np.float32)
    stack[0, 1:5, 2:7] = 3.0
    stack[0, 2, 4] = 0.0  # a zero inside the data is still data
    stack[1, 5, 3] = 1.0  # one non-zero pixel in any plane keeps its row and column

    assert data_bounds(stack) == (1, 6, 2, 7)
    assert data_bounds(np.zeros((2, 6, 8), dtype=np.float32)) == (0, 0, 0, 0)


@pytest.mark.parametrize("overlap_mode", OVERLAP_MODES)
def test_zero_padding_border_does_not_darken_the_neighbouring_fov(tmp_path, overlap_mode):
    """A stack shifted onto another round's frame keeps an all-zero border; where that
    border overlaps a neighbor, the neighbor's pixels must be shown unchanged."""
    left = np.full((1, HEIGHT, WIDTH), 100.0, dtype=np.float32)
    left[:, :, 7:] = 0.0  # padding: the last 3 columns, inside the overlap with FOV 1
    right = np.full((1, HEIGHT, WIDTH), 60.0, dtype=np.float32)

    mosaic = _build(tmp_path, _two_fov_dataset(tmp_path, left, right), overlap_mode)

    np.testing.assert_array_equal(mosaic[:, :6], 100.0)  # FOV 0 only
    np.testing.assert_array_equal(mosaic[:, 7:16], 60.0)  # FOV 0's padding or beyond it: FOV 1 only
    both = {"feather": 80.0, "mean": 80.0, "max": 100.0, "first": 100.0}[overlap_mode]
    np.testing.assert_array_equal(mosaic[:, 6], both)  # the one column where both FOVs have data
