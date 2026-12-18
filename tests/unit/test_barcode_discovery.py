from __future__ import annotations

import pytest

from merfishviewerxp.adapters.merlin.barcodes import discover_barcode_exports
from merfishviewerxp.errors import DatasetValidationError


def _export(root, folder, filename="barcodes.csv"):
    path = root / folder
    path.mkdir(parents=True)
    (path / filename).write_text("barcode_id,x,y,fov\n")
    return path / filename


def test_suffixed_exports_map_to_their_codebook_index(tmp_path):
    cb0 = _export(tmp_path, "ExportBarcodes_CB0")
    cb1 = _export(tmp_path, "ExportBarcodes_CB1")

    exports = discover_barcode_exports(tmp_path)

    assert [(e.export_id, e.codebook_index, e.source_file) for e in exports] == [("CB0", 0, cb0), ("CB1", 1, cb1)]


def test_single_codebook_export_is_read_as_cb0(tmp_path):
    csv_path = _export(tmp_path, "ExportBarcodes")
    (tmp_path / "AdaptiveFilterBarcodes" / "barcodes").mkdir(parents=True)  # MERlin keeps per-FOV files here
    _export(tmp_path, "ExportPartitionedBarcodes", "barcodes_per_feature.csv")

    exports = discover_barcode_exports(tmp_path)

    assert [(e.export_id, e.codebook_index, e.source_file) for e in exports] == [("CB0", 0, csv_path)]


def test_unsuffixed_folder_is_ignored_when_suffixed_exports_exist(tmp_path):
    cb0 = _export(tmp_path, "ExportBarcodes_CB0")
    _export(tmp_path, "ExportBarcodes")

    exports = discover_barcode_exports(tmp_path)

    assert [e.source_file for e in exports] == [cb0]


def test_no_export_is_an_error(tmp_path):
    _export(tmp_path, "PartitionBarcodes", "counts_per_cell_0.csv")

    with pytest.raises(DatasetValidationError, match="single-codebook"):
        discover_barcode_exports(tmp_path)
