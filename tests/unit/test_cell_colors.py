from __future__ import annotations

import numpy as np
import pytest

from merfishviewerxp.model.genes import hex_to_rgb
from merfishviewerxp.viewer.layers import (
    DisplayView,
    ProjectedLevel,
    cell_color_contrast_limits,
    cell_color_table,
    cell_colormap,
    color_cell_block,
)


def test_color_table_gives_each_distinct_color_one_display_value():
    table = cell_color_table({30: "#00FF00", 7: "#ff0000", 12: "#00ff00"})
    assert table.palette == ("#00ff00", "#ff0000")
    assert table.cell_ids.tolist() == [7, 12, 30]
    assert table.display_index.tolist() == [3, 2, 2]  # 2 -> "#00ff00", 3 -> "#ff0000"
    assert cell_color_contrast_limits(table) == (0, 3)


def test_block_coloring_maps_background_default_and_overridden_cells():
    block = np.array([[[0, 5, 7], [12, 0, 99]]], dtype=np.uint32)
    table = cell_color_table({7: "#ff0000", 12: "#00ff00"})
    np.testing.assert_array_equal(color_cell_block(block, table), [[[0, 1, 3], [2, 0, 1]]])


def test_block_coloring_without_overrides_is_just_cell_presence():
    block = np.array([[[0, 5], [4_000_000_000, 0]]], dtype=np.uint32)
    table = cell_color_table({})
    assert cell_color_contrast_limits(table) == (0, 1)
    np.testing.assert_array_equal(color_cell_block(block, table), [[[0, 1], [1, 0]]])


def test_colormap_bins_map_each_display_value_to_its_color():
    table = cell_color_table({1: "#00ff00", 2: "#0000ff"})
    cmap = cell_colormap("#ff00ff", table.palette)
    _, hi = cell_color_contrast_limits(table)
    rgba = cmap.map(np.arange(hi + 1) / hi)
    assert rgba[0][3] == 0  # no cell: transparent
    for value, color in [(1, "#ff00ff"), (2, "#0000ff"), (3, "#00ff00")]:
        assert tuple(rgba[value][:3]) == pytest.approx(hex_to_rgb(color), abs=1e-6)
        assert rgba[value][3] == pytest.approx(1.0)


def test_colormap_without_default_color_draws_only_overridden_cells():
    table = cell_color_table({4: "#00ff00"})
    rgba = cell_colormap(None, table.palette).map(np.array([0.0, 0.5, 1.0]))
    assert rgba[0][3] == 0 and rgba[1][3] == 0  # background and non-overridden cells: transparent
    assert tuple(rgba[2]) == pytest.approx((0.0, 1.0, 0.0, 1.0))


def test_projected_level_reads_the_view_at_every_access():
    labels = np.zeros((2, 4, 4), dtype=np.uint32)
    labels[0, 1, 1] = 5
    labels[1, 1, 1] = 9
    view = DisplayView(z_mode="single", z_index=0, face_colors=cell_color_table({9: "#00ff00"}))
    ids = ProjectedLevel(labels, view)
    faces = ProjectedLevel(labels, view, color_table="face_colors")

    assert ids[1, 1] == 5 and faces[1, 1] == 1
    view.z_index = 1
    assert ids[1, 1] == 9 and faces[1, 1] == 2
    view.z_mode = "max_projection"
    assert ids[1, 1] == 9 and faces[...].shape == (4, 4)
