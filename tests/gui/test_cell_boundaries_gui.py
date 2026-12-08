"""GUI coverage for the cell-boundary overlay (offscreen Qt)."""

from __future__ import annotations

import json

import napari
import numpy as np
import pytest
from fixtures.synthetic_dataset import build_synthetic_dataset

from merfishviewerxp.api import MerfishDataset, index_dataset
from merfishviewerxp.config import AppConfig
from merfishviewerxp.indexed_dataset import IndexedDataset
from merfishviewerxp.viewer.app import MerfishViewerXPApp
from merfishviewerxp.viewer.layers import CELL_BOUNDARY_LAYER_NAME, CELL_FACE_LAYER_NAME
from merfishviewerxp.viewer.state import ViewerState


def _make_app(tmp_path, qtbot, *, with_masks: bool, settings: dict | None = None):
    root = tmp_path / "experiment"
    info = build_synthetic_dataset(root, with_masks=with_masks)
    cache_dir = root / "merfishviewerxp_cache"
    index_dataset(MerfishDataset.open(root), cache_dir=cache_dir, config=AppConfig())
    indexed = IndexedDataset.open(cache_dir)
    if settings is not None:
        indexed.cache.settings_path.write_text(json.dumps(settings))
    viewer = napari.Viewer(show=False)
    app = MerfishViewerXPApp(indexed, AppConfig(), viewer=viewer)
    qtbot.addWidget(app.dock_widget)
    app.fixture_info = info
    return app, viewer


@pytest.fixture
def app_with_masks(tmp_path, qtbot):
    app, viewer = _make_app(tmp_path, qtbot, with_masks=True)
    yield app
    viewer.close()


def _cell_interior(app, fov_id: int) -> tuple[float, float]:
    return app.fixture_info["expected_cell_interior_world_um"][fov_id]


def _displayed_value_at(app, x_um: float, y_um: float, *, layer=None) -> int:
    """Display value (0 none, 1 default, 2+ recolored) at a world point, read from level 0
    of the boundary layer (or `layer`)."""
    meta = app.indexed.cell_boundary_metadata()
    ox, oy = meta["origin_world_um"]
    ps = meta["pixel_size_um"][0]
    level0 = np.asarray((layer or app.cell_boundary_layer).data[0])
    return int(level0[round((y_um - oy) / ps), round((x_um - ox) / ps)])


def _face_value_at(app, x_um: float, y_um: float) -> int:
    return _displayed_value_at(app, x_um, y_um, layer=app.cell_face_layer)


def _reload_state(app) -> ViewerState:
    return ViewerState.load_or_default(
        app.indexed.cache.settings_path,
        dataset_id=app.indexed.dataset_id,
        cache_path=app.indexed.cache.cache_dir,
        gene_ids_by_codebook={},
    )


class _FakeMouseEvent:
    def __init__(self, *, position, pos=(100.0, 100.0)):
        self.type = "mouse_press"
        self.position = position
        self.pos = pos


def _simulate_mouse(app, *, position, move_px: float = 0.0) -> None:
    event = _FakeMouseEvent(position=position)
    gen = app._on_canvas_click_for_cell_coloring(app.viewer, event)
    if gen is None:
        return
    try:
        next(gen)
        if move_px:
            event.type = "mouse_move"
            event.pos = (100.0 + move_px, 100.0)
            next(gen)
        event.type = "mouse_release"
        next(gen)
    except StopIteration:
        pass


def test_boundary_layer_exists_and_starts_hidden(app_with_masks):
    app = app_with_masks
    layer = app.cell_boundary_layer
    assert layer is not None
    assert layer.name == CELL_BOUNDARY_LAYER_NAME
    assert layer.visible is False
    assert tuple(layer.contrast_limits) == (0, 1)
    assert app.cell_face_layer is not None and app.cell_face_layer.visible is False
    controls = app.dock_widget.image_panel.cell_boundary_controls
    assert controls is not None
    assert controls.visible_checkbox.isChecked() is False


def test_cell_layers_sit_between_images_and_transcripts_with_faces_under_boundaries(app_with_masks):
    app = app_with_masks
    names = [layer.name for layer in app.viewer.layers]
    face_idx, boundary_idx = names.index(CELL_FACE_LAYER_NAME), names.index(CELL_BOUNDARY_LAYER_NAME)
    assert all(names.index(ch) < face_idx for ch in app.image_layers)
    assert face_idx < boundary_idx
    assert all(names.index(layer.name) > boundary_idx for layer in app.transcript_layers.values())


def test_checkbox_toggles_boundaries_and_persists(app_with_masks):
    app = app_with_masks
    controls = app.dock_widget.image_panel.cell_boundary_controls
    controls.visible_checkbox.setChecked(True)
    assert app.cell_boundary_layer.visible is True
    assert app.state.show_cell_boundaries is True

    reloaded = ViewerState.load_or_default(
        app.indexed.cache.settings_path,
        dataset_id=app.indexed.dataset_id,
        cache_path=app.indexed.cache.cache_dir,
        gene_ids_by_codebook={},
    )
    assert reloaded.show_cell_boundaries is True

    controls.visible_checkbox.setChecked(False)
    assert app.cell_boundary_layer.visible is False


def test_opacity_slider_updates_boundary_layer(app_with_masks):
    app = app_with_masks
    app.dock_widget.image_panel.cell_boundary_controls.opacity_slider.setValue(40)
    assert app.cell_boundary_layer.opacity == pytest.approx(0.4)
    assert app.state.cell_boundary_opacity == pytest.approx(0.4)


def test_z_mode_change_and_recoloring_update_layers_in_place(app_with_masks):
    """Replacing a multiscale layer's data makes napari slice an empty tile while
    zoomed in (see layers.DisplayView), so these updates must never replace it."""
    app = app_with_masks
    layers = [app.cell_boundary_layer, app.cell_face_layer, app.image_layers["nucleus"]]
    levels_before = [list(layer.data) for layer in layers]

    app.dock_widget.image_panel.z_mode_combo.setCurrentText("single")
    app.toggle_cell_color_at(*_cell_interior(app, 0))
    app.dock_widget.image_panel.cell_boundary_controls.face_fill_checkbox.setChecked(True)

    assert app._view.z_mode == "single"
    for layer, before in zip(layers, levels_before, strict=True):
        assert all(a is b for a, b in zip(layer.data, before, strict=True)), layer.name
    assert app.cell_boundary_layer.data[0].ndim == 2


@pytest.fixture
def zoomed_in_multiscale_boundaries(qtbot):
    """A 2-level boundary layer showing a region of level 0 that lies beyond level 1's extent."""
    from merfishviewerxp.viewer.layers import DisplayView, ProjectedLevel, cell_color_table

    ids = np.zeros((1, 2048, 2048), dtype=np.uint32)
    ids[0, 1500:1600, 1500] = 7
    view = DisplayView(z_mode="max_projection", cell_colors=cell_color_table({}))
    levels = [ProjectedLevel(level, view, color_table="cell_colors") for level in (ids, ids[:, ::2, ::2])]
    viewer = napari.Viewer(show=False)
    layer = viewer.add_image(levels, multiscale=True, contrast_limits=(0, 2))
    layer._data_level = 0
    layer.corner_pixels = np.array([[1400, 1400], [1700, 1700]])
    layer.refresh()
    yield layer, view
    viewer.close()


def test_view_change_keeps_zoomed_in_level_and_region(zoomed_in_multiscale_boundaries):
    from merfishviewerxp.viewer.layers import cell_color_table

    layer, view = zoomed_in_multiscale_boundaries
    assert layer._slice.image.raw.shape == (301, 301)

    view.cell_colors = cell_color_table({7: "#00ff00"})
    layer.refresh()

    assert layer.data_level == 0
    assert layer._slice.image.raw.shape == (301, 301)  # never an empty tile
    assert layer._slice.image.raw.max() == 2  # cell 7 now drawn in its override color


def test_default_boundary_color_can_be_changed_and_persists(app_with_masks, monkeypatch):
    from qtpy.QtGui import QColor

    app = app_with_masks
    monkeypatch.setattr(
        "merfishviewerxp.viewer.widgets.image_panel.QColorDialog.getColor", lambda *a, **k: QColor("#00ffff")
    )
    app.dock_widget.image_panel.cell_boundary_controls.default_color_button.click()

    assert app.state.cell_boundary_default_color == "#00ffff"
    assert app.cell_boundary_layer.colormap.map(np.array([1.0]))[0][:3] == pytest.approx([0.0, 1.0, 1.0])
    assert _reload_state(app).cell_boundary_default_color == "#00ffff"


def test_clicking_a_cell_toggles_its_highlight_color(app_with_masks):
    app = app_with_masks
    controls = app.dock_widget.image_panel.cell_boundary_controls
    x, y = _cell_interior(app, 2)
    marker_x, marker_y = app.fixture_info["expected_marker_world_um"][2]
    other_x, other_y = app.fixture_info["expected_marker_world_um"][1]

    highlight = app.state.cell_highlight_color
    assert app.state.cell_click_target == "boundary+face"

    cell_id = app.toggle_cell_color_at(x, y)
    assert cell_id is not None
    assert app.indexed.cell_id_source(cell_id) == (2, 1)
    assert app.state.cell_boundary_colors == {cell_id: highlight}
    assert app.state.cell_face_colors == {cell_id: highlight}
    assert tuple(app.cell_boundary_layer.contrast_limits) == (0, 2)
    assert _displayed_value_at(app, marker_x, marker_y) == 2  # the clicked cell: highlight color
    assert _displayed_value_at(app, other_x, other_y) == 1  # other cells keep the boundary color
    assert _face_value_at(app, x, y) == 2  # its face is filled with the highlight color
    assert _face_value_at(app, *_cell_interior(app, 1)) == 1  # other faces stay unfilled (transparent)
    assert app.cell_face_layer.visible is False  # the segmentation itself is still hidden
    assert "1 cell(s)" in controls.colored_count_label.text()
    assert _reload_state(app).cell_boundary_colors == {cell_id: highlight}
    assert _reload_state(app).cell_face_colors == {cell_id: highlight}

    assert app.toggle_cell_color_at(x, y) == cell_id  # clicking again restores it
    assert app.state.cell_boundary_colors == {} and app.state.cell_face_colors == {}
    assert _displayed_value_at(app, marker_x, marker_y) == 1
    assert tuple(app.cell_boundary_layer.contrast_limits) == (0, 1)


@pytest.mark.parametrize(("target", "boundary_colored", "face_colored"), [("boundary", True, False), ("face", False, True)])
def test_click_target_limits_what_a_click_colors(app_with_masks, target, boundary_colored, face_colored):
    app = app_with_masks
    combo = app.dock_widget.image_panel.cell_boundary_controls.click_target_combo
    combo.setCurrentIndex(combo.findData(target))
    assert app.state.cell_click_target == target

    cell_id = app.toggle_cell_color_at(*_cell_interior(app, 0))
    assert (cell_id in app.state.cell_boundary_colors) is boundary_colored
    assert (cell_id in app.state.cell_face_colors) is face_colored
    assert "1 cell(s)" in app.dock_widget.image_panel.cell_boundary_controls.colored_count_label.text()


def test_fill_all_cells_face_color_and_alpha(app_with_masks, monkeypatch):
    from qtpy.QtGui import QColor

    app = app_with_masks
    controls = app.dock_widget.image_panel.cell_boundary_controls
    controls.visible_checkbox.setChecked(True)
    assert app.cell_face_layer.visible is False  # nothing to fill yet

    controls.face_fill_checkbox.setChecked(True)
    assert app.cell_face_layer.visible is True
    assert _face_value_at(app, *_cell_interior(app, 1)) == 1  # every cell filled with the face color
    assert app.cell_face_layer.colormap.map(np.array([1.0]))[0][3] == pytest.approx(1.0)

    monkeypatch.setattr("merfishviewerxp.viewer.widgets.image_panel.QColorDialog.getColor", lambda *a, **k: QColor("#00ff00"))
    controls.face_color_button.click()
    assert app.cell_face_layer.colormap.map(np.array([1.0]))[0][:3] == pytest.approx([0.0, 1.0, 0.0])

    controls.face_opacity_slider.setValue(55)
    assert app.cell_face_layer.opacity == pytest.approx(0.55)
    assert app.cell_boundary_layer.opacity == pytest.approx(1.0)  # face alpha is independent

    saved = _reload_state(app)
    assert saved.cell_face_fill_all is True
    assert saved.cell_face_default_color == "#00ff00"

    controls.face_fill_checkbox.setChecked(False)
    assert app.cell_face_layer.visible is False
    assert app.cell_face_layer.colormap.map(np.array([1.0]))[0][3] == 0  # unfilled cells are transparent


def test_hiding_the_segmentation_hides_the_faces_too(app_with_masks):
    app = app_with_masks
    controls = app.dock_widget.image_panel.cell_boundary_controls
    controls.visible_checkbox.setChecked(True)
    controls.face_fill_checkbox.setChecked(True)
    assert app.cell_face_layer.visible is True
    controls.visible_checkbox.setChecked(False)
    assert app.cell_face_layer.visible is False and app.cell_boundary_layer.visible is False


def test_clicking_just_outside_a_cell_selects_nothing(app_with_masks):
    app = app_with_masks
    x, y = app.fixture_info["expected_marker_world_um"][0]  # the cell's corner pixel
    pixel = app.indexed.cell_boundary_metadata()["pixel_size_um"][0]
    assert app.pick_cell_id(x, y) is not None
    assert app.pick_cell_id(x, y - pixel) is None  # one pixel outside the cell: background


def test_highlight_color_choice_applies_to_the_next_clicked_cell(app_with_masks, monkeypatch):
    from qtpy.QtGui import QColor

    app = app_with_masks
    monkeypatch.setattr(
        "merfishviewerxp.viewer.widgets.image_panel.QColorDialog.getColor", lambda *a, **k: QColor("#123456")
    )
    app.dock_widget.image_panel.cell_boundary_controls.highlight_color_button.click()
    cell_id = app.toggle_cell_color_at(*_cell_interior(app, 0))
    assert app.state.cell_boundary_colors[cell_id] == "#123456"


def test_mouse_click_colors_a_cell_only_in_coloring_mode_and_not_when_panning(app_with_masks):
    app = app_with_masks
    controls = app.dock_widget.image_panel.cell_boundary_controls
    x, y = _cell_interior(app, 3)

    _simulate_mouse(app, position=(y, x))
    assert app.state.cell_boundary_colors == {}  # coloring mode is off

    controls.color_cells_button.setChecked(True)
    assert controls.visible_checkbox.isChecked()  # turning coloring on shows the boundaries
    _simulate_mouse(app, position=(y, x), move_px=20)
    assert app.state.cell_boundary_colors == {}  # a drag is a pan

    _simulate_mouse(app, position=(y, x))
    assert len(app.state.cell_boundary_colors) == 1


def test_clear_button_restores_all_cells(app_with_masks):
    app = app_with_masks
    for fov_id in (0, 1):
        app.toggle_cell_color_at(*_cell_interior(app, fov_id))
    controls = app.dock_widget.image_panel.cell_boundary_controls
    assert controls.clear_button.isEnabled()

    controls.clear_button.click()
    assert app.state.cell_boundary_colors == {} and app.state.cell_face_colors == {}
    assert not controls.clear_button.isEnabled()
    assert _reload_state(app).cell_boundary_colors == {}
    assert _reload_state(app).cell_face_colors == {}


def test_clicking_away_from_cells_changes_nothing(app_with_masks, monkeypatch):
    shown = []
    monkeypatch.setattr("merfishviewerxp.viewer.app.show_info", shown.append)
    app = app_with_masks
    assert app.toggle_cell_color_at(10_000.0, 10_000.0) is None
    assert app.state.cell_boundary_colors == {}
    assert shown == ["No segmented cell here"]


def test_coloring_a_cell_reports_which_cell_it_was(app_with_masks, monkeypatch):
    shown = []
    monkeypatch.setattr("merfishviewerxp.viewer.app.show_info", shown.append)
    app = app_with_masks
    cell_id = app.toggle_cell_color_at(*_cell_interior(app, 2))
    assert shown == [f"Cell {cell_id} (FOV 2, mask label 1): boundary and face -> {app.state.cell_highlight_color}"]


@pytest.fixture
def reopened_after_coloring(tmp_path, qtbot):
    """A first session that recolors one cell, then a second session on the same cache."""
    app, viewer = _make_app(tmp_path, qtbot, with_masks=True)
    cell_id = app.toggle_cell_color_at(*_cell_interior(app, 1))
    viewer2 = napari.Viewer(show=False)
    app2 = MerfishViewerXPApp(IndexedDataset.open(app.indexed.cache.cache_dir), AppConfig(), viewer=viewer2)
    qtbot.addWidget(app2.dock_widget)
    yield app, app2, cell_id
    viewer2.close()
    viewer.close()


def test_saved_cell_colors_are_restored_when_masks_are_unchanged(reopened_after_coloring):
    app, app2, cell_id = reopened_after_coloring
    assert app2.state.cell_boundary_colors == {cell_id: app.state.cell_highlight_color}
    assert "1 cell(s)" in app2.dock_widget.image_panel.cell_boundary_controls.colored_count_label.text()
    marker_x, marker_y = app.fixture_info["expected_marker_world_um"][1]
    assert _displayed_value_at(app2, marker_x, marker_y) == 2


@pytest.fixture
def app_with_stale_cell_colors(tmp_path, qtbot):
    stale = {
        "cell_boundary_colors": {"1": "#ffff00"},
        "cell_face_colors": {"2": "#ffff00"},
        "cell_boundary_colors_source": "masks-from-an-older-run",
    }
    app, viewer = _make_app(tmp_path, qtbot, with_masks=True, settings=stale)
    yield app
    viewer.close()


def test_saved_cell_colors_are_dropped_when_masks_changed(app_with_stale_cell_colors):
    app = app_with_stale_cell_colors
    assert app.state.cell_boundary_colors == {}
    assert app.state.cell_face_colors == {}
    assert app.state.cell_boundary_colors_source == app.indexed.manifest.fingerprint.mask_inventory_hash


@pytest.fixture
def app_without_masks(tmp_path, qtbot):
    app, viewer = _make_app(tmp_path, qtbot, with_masks=False)
    yield app
    viewer.close()


def test_no_boundary_layer_or_controls_without_masks(app_without_masks):
    app = app_without_masks
    assert app.cell_boundary_layer is None
    assert app.dock_widget.image_panel.cell_boundary_controls is None
    assert CELL_BOUNDARY_LAYER_NAME not in [layer.name for layer in app.viewer.layers]
