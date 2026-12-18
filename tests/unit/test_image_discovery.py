from __future__ import annotations

import pytest
from typer.testing import CliRunner

from fixtures.synthetic_dataset import FOV_POSITIONS, build_synthetic_dataset
from merfishviewerxp.adapters.merlin.images import discover_fov_images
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
