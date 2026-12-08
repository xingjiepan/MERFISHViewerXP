"""GUI coverage for per-channel (nucleus/membrane) stain colors (offscreen Qt)."""

from __future__ import annotations

import json

import napari
import numpy as np
import pytest
from fixtures.synthetic_dataset import build_synthetic_dataset
from qtpy.QtGui import QColor

from merfishviewerxp.api import MerfishDataset, index_dataset
from merfishviewerxp.config import AppConfig
from merfishviewerxp.indexed_dataset import IndexedDataset
from merfishviewerxp.viewer.app import MerfishViewerXPApp
from merfishviewerxp.viewer.state import ViewerState


def _make_app(tmp_path, qtbot, *, settings: dict | None = None):
    root = tmp_path / "experiment"
    build_synthetic_dataset(root)
    cache_dir = root / "merfishviewerxp_cache"
    index_dataset(MerfishDataset.open(root), cache_dir=cache_dir, config=AppConfig())
    indexed = IndexedDataset.open(cache_dir)
    if settings is not None:
        indexed.cache.settings_path.write_text(json.dumps(settings))
    viewer = napari.Viewer(show=False)
    app = MerfishViewerXPApp(indexed, AppConfig(), viewer=viewer)
    qtbot.addWidget(app.dock_widget)
    return app, viewer


@pytest.fixture
def make_app(tmp_path, qtbot):
    """Build an app, closing its viewer during fixture teardown.

    Closing the viewer inside a test body instead would delete the dock
    widget before pytest-qt closes the widgets `qtbot.addWidget` registered,
    which raises in teardown.
    """
    built = []

    def _build(settings: dict | None = None):
        app, viewer = _make_app(tmp_path, qtbot, settings=settings)
        built.append((app, viewer))
        return app

    yield _build

    for app, viewer in built:
        # A background query worker can still report after the test is done;
        # swallow it rather than letting it touch torn-down Qt objects.
        app.query_runner.on_result = lambda *a, **k: None
        app.query_runner.on_error = lambda *a, **k: None
        viewer.close()


@pytest.fixture
def app_instance(make_app):
    return make_app()


def _brightest_rgb(layer) -> list[float]:
    """RGB the layer's colormap maps its maximum intensity to."""
    return list(layer.colormap.map(np.array([1.0]))[0][:3])


def _reload_state(app) -> ViewerState:
    return ViewerState.load_or_default(
        app.indexed.cache.settings_path,
        dataset_id=app.indexed.dataset_id,
        cache_path=app.indexed.cache.cache_dir,
        gene_ids_by_codebook={},
    )


def test_channels_start_with_their_default_colors(app_instance):
    app = app_instance
    assert _brightest_rgb(app.image_layers["nucleus"]) == pytest.approx([1.0, 1.0, 1.0])
    assert _brightest_rgb(app.image_layers["membrane"]) == pytest.approx([0.0, 1.0, 1.0])
    # A black floor keeps `additive` blending from washing out the other channel.
    assert list(app.image_layers["nucleus"].colormap.map(np.array([0.0]))[0][:3]) == pytest.approx([0.0, 0.0, 0.0])


def test_channel_swatches_show_the_colors_in_use(app_instance):
    panel = app_instance.dock_widget.image_panel
    assert panel.channel_controls["nucleus"].color_button.color == "#ffffff"
    assert panel.channel_controls["membrane"].color_button.color == "#00ffff"


@pytest.mark.parametrize(
    ("channel_id", "chosen", "expected_rgb"),
    [("nucleus", "#ff0000", [1.0, 0.0, 0.0]), ("membrane", "#00ff00", [0.0, 1.0, 0.0])],
)
def test_choosing_a_channel_color_recolors_its_layer_and_persists(app_instance, monkeypatch, channel_id, chosen, expected_rgb):
    app = app_instance
    monkeypatch.setattr("merfishviewerxp.viewer.widgets.image_panel.QColorDialog.getColor", lambda *a, **k: QColor(chosen))

    app.dock_widget.image_panel.channel_controls[channel_id].color_button.click()

    assert app.state.image_colors[channel_id] == chosen
    assert _brightest_rgb(app.image_layers[channel_id]) == pytest.approx(expected_rgb)
    assert _reload_state(app).image_colors[channel_id] == chosen
    # The other channel keeps its own color.
    other = "membrane" if channel_id == "nucleus" else "nucleus"
    assert other not in app.state.image_colors


def test_cancelling_the_color_dialog_leaves_the_channel_unchanged(app_instance, monkeypatch):
    app = app_instance
    monkeypatch.setattr("merfishviewerxp.viewer.widgets.image_panel.QColorDialog.getColor", lambda *a, **k: QColor())

    app.dock_widget.image_panel.channel_controls["membrane"].color_button.click()

    assert app.state.image_colors == {}
    assert _brightest_rgb(app.image_layers["membrane"]) == pytest.approx([0.0, 1.0, 1.0])


def test_saved_channel_colors_are_restored_at_launch(make_app):
    app = make_app(settings={"image_colors": {"nucleus": "#0000ff"}})

    assert _brightest_rgb(app.image_layers["nucleus"]) == pytest.approx([0.0, 0.0, 1.0])
    assert app.dock_widget.image_panel.channel_controls["nucleus"].color_button.color == "#0000ff"
    # A channel with no saved color still falls back to its default.
    assert _brightest_rgb(app.image_layers["membrane"]) == pytest.approx([0.0, 1.0, 1.0])
