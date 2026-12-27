from __future__ import annotations

import numpy as np
import pytest
import zarr
from fixtures.synthetic_dataset import FOV_POSITIONS, build_synthetic_dataset, write_stack
from typer.testing import CliRunner

from merfishviewerxp.adapters.merlin.images import (
    discover_fov_images,
    discover_fov_masks,
    read_image_shape_dtype,
    read_image_stack,
)
from merfishviewerxp.cli import app
from merfishviewerxp.errors import DatasetValidationError


def _touch(images_dir, *names):
    images_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        (images_dir / name).write_bytes(b"")


def test_raw_naming_is_discovered(tmp_path):
    _touch(tmp_path, "raw_nuclear_images0.tif", "raw_membrane_images0.tif", "segmented_mask0.tif")

    found = discover_fov_images(tmp_path)

    assert found == {0: {"nucleus": tmp_path / "raw_nuclear_images0.tif", "membrane": tmp_path / "raw_membrane_images0.tif"}}


def test_preprocessed_naming_is_the_fallback(tmp_path):
    _touch(
        tmp_path,
        "preprocessed_nuclear_images0.tif",
        "preprocessed_membrane_images0.tif",
        "preprocessed_nuclear_images12.tif",
        "preprocessed_membrane_images12.tif",
        "segmented_mask0.tif",
    )

    found = discover_fov_images(tmp_path)

    assert sorted(found) == [0, 12]
    assert found[12]["nucleus"].name == "preprocessed_nuclear_images12.tif"
    assert found[12]["membrane"].name == "preprocessed_membrane_images12.tif"


def test_raw_wins_when_both_namings_are_present(tmp_path):
    _touch(
        tmp_path,
        "raw_nuclear_images0.tif",
        "raw_membrane_images0.tif",
        "preprocessed_nuclear_images0.tif",
        "preprocessed_membrane_images0.tif",
    )

    found = discover_fov_images(tmp_path)

    assert {path.name for path in found[0].values()} == {"raw_nuclear_images0.tif", "raw_membrane_images0.tif"}


def test_explicit_patterns_replace_the_defaults(tmp_path):
    _touch(tmp_path, "raw_nuclear_images0.tif", "dapi_3.tif")

    found = discover_fov_images(tmp_path, {"nucleus": r"^dapi_(?P<fov>\d+)\.tif$"})

    assert found == {3: {"nucleus": tmp_path / "dapi_3.tif"}}


def test_zarr_stores_are_discovered_like_tiffs(tmp_path):
    stack = np.zeros((2, 4, 5), dtype=np.float32)
    for stem in ("raw_nuclear_images7", "raw_membrane_images7", "segmented_mask7"):
        write_stack(tmp_path, stem, stack, "zarr")
    (tmp_path / "raw_nuclear_images8").mkdir()  # a plain directory is not an image stack

    assert discover_fov_images(tmp_path) == {
        7: {"nucleus": tmp_path / "raw_nuclear_images7.zarr", "membrane": tmp_path / "raw_membrane_images7.zarr"}
    }
    assert discover_fov_masks(tmp_path) == {7: tmp_path / "segmented_mask7.zarr"}


def test_tiff_wins_when_a_stack_exists_in_both_formats(tmp_path):
    stack = np.zeros((1, 4, 5), dtype=np.float32)
    for stem in ("raw_nuclear_images0", "segmented_mask0"):
        write_stack(tmp_path, stem, stack, "tif")
        write_stack(tmp_path, stem, stack, "zarr")

    assert discover_fov_images(tmp_path) == {0: {"nucleus": tmp_path / "raw_nuclear_images0.tif"}}
    assert discover_fov_masks(tmp_path) == {0: tmp_path / "segmented_mask0.tif"}


@pytest.mark.parametrize("image_format", ["tif", "zarr"])
def test_stack_reads_back_identically_from_either_format(tmp_path, image_format):
    stack = np.arange(2 * 4 * 5, dtype=np.float32).reshape(2, 4, 5)
    path = write_stack(tmp_path, "raw_nuclear_images0", stack, image_format)

    assert read_image_shape_dtype(path) == ((2, 4, 5), "float32")
    np.testing.assert_array_equal(read_image_stack(path), stack)


def test_zarr_group_is_rejected_with_a_clear_error(tmp_path):
    path = tmp_path / "raw_nuclear_images0.zarr"
    zarr.open_group(str(path), mode="w").zeros("0", shape=(1, 4, 5))

    with pytest.raises(DatasetValidationError, match="Zarr group"):
        read_image_shape_dtype(path)


def test_no_match_lists_every_pattern_tried(tmp_path):
    _touch(tmp_path, "something_else0.tif")

    with pytest.raises(DatasetValidationError) as excinfo:
        discover_fov_images(tmp_path)

    message = str(excinfo.value)
    assert "raw_nuclear_images" in message
    assert "preprocessed_nuclear_images" in message
    assert "--nucleus-pattern" in message


def test_pattern_without_fov_group_is_rejected(tmp_path):
    _touch(tmp_path, "dapi_3.tif")

    with pytest.raises(DatasetValidationError, match="fov"):
        discover_fov_images(tmp_path, {"nucleus": r"^dapi_\d+\.tif$"})


def test_cli_pattern_flags_reach_discovery(tmp_path):
    root = tmp_path / "experiment"
    build_synthetic_dataset(root)
    images_dir = root / "CellPoseSegment" / "images"
    for fov_id in FOV_POSITIONS:
        (images_dir / f"raw_nuclear_images{fov_id}.tif").rename(images_dir / f"dapi_{fov_id}.tif")
        (images_dir / f"raw_membrane_images{fov_id}.tif").rename(images_dir / f"wga_{fov_id}.tif")

    runner = CliRunner()
    without_flags = runner.invoke(app, ["diagnose", str(root)])
    with_flags = runner.invoke(
        app,
        [
            "diagnose",
            str(root),
            "--nucleus-pattern",
            r"^dapi_(?P<fov>\d+)\.tif$",
            "--membrane-pattern",
            r"^wga_(?P<fov>\d+)\.tif$",
        ],
    )

    assert without_flags.exit_code == 1
    assert "No FOV images matched" in without_flags.output
    assert with_flags.exit_code == 0, with_flags.output
