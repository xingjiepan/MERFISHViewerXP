from __future__ import annotations

from collections.abc import Callable

from qtpy.QtCore import Qt
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

# Only used when a caller leaves a channel out of `initial_channel_colors`;
# the app always resolves every channel's color (see layers.default_channel_color).
DEFAULT_SWATCH_COLOR = "#ffffff"


class ColorButton(QPushButton):
    """A swatch button that opens a color dialog and reports the chosen hex color."""

    def __init__(self, color_hex: str, *, title: str, on_color_changed: Callable[[str], None], parent=None) -> None:
        super().__init__(parent)
        self._title = title
        self._on_color_changed = on_color_changed
        self.setFixedWidth(48)
        self.set_color(color_hex)
        self.clicked.connect(self._choose)

    @property
    def color(self) -> str:
        return self._color

    def set_color(self, color_hex: str) -> None:
        self._color = color_hex
        self.setStyleSheet(f"background-color: {color_hex}; border: 1px solid #888;")
        self.setToolTip(f"{self._title}: {color_hex} (click to change)")

    def _choose(self) -> None:
        color = QColorDialog.getColor(QColor(self._color), self, self._title)
        if not color.isValid():
            return
        self.set_color(color.name())
        self._on_color_changed(color.name())


class ChannelControls(QGroupBox):
    def __init__(
        self,
        channel_id: str,
        *,
        initial_visible: bool,
        initial_opacity: float,
        initial_color: str,
        on_visible_changed: Callable[[str, bool], None],
        on_opacity_changed: Callable[[str, float], None],
        on_color_changed: Callable[[str, str], None],
        on_contrast_changed: Callable[[str, float, float], None],
        parent=None,
    ) -> None:
        super().__init__(channel_id.capitalize(), parent)
        self.channel_id = channel_id
        layout = QFormLayout()

        self.visible_checkbox = QCheckBox("Visible")
        self.visible_checkbox.setChecked(initial_visible)
        self.visible_checkbox.toggled.connect(lambda v: on_visible_changed(channel_id, v))
        layout.addRow(self.visible_checkbox)

        self.color_button = ColorButton(
            initial_color,
            title=f"{channel_id.capitalize()} color",
            on_color_changed=lambda c: on_color_changed(channel_id, c),
        )
        layout.addRow("Color", self.color_button)

        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(int(initial_opacity * 100))
        self.opacity_slider.valueChanged.connect(lambda v: on_opacity_changed(channel_id, v / 100.0))
        layout.addRow("Opacity", self.opacity_slider)

        self.contrast_min = QDoubleSpinBox()
        self.contrast_min.setRange(0, 1e9)
        self.contrast_max = QDoubleSpinBox()
        self.contrast_max.setRange(0, 1e9)
        self.contrast_max.setValue(1000.0)

        def _emit_contrast_changed(_v):
            on_contrast_changed(channel_id, self.contrast_min.value(), self.contrast_max.value())

        for w in (self.contrast_min, self.contrast_max):
            w.valueChanged.connect(_emit_contrast_changed)
        layout.addRow("Contrast min", self.contrast_min)
        layout.addRow("Contrast max", self.contrast_max)

        self.setLayout(layout)


# (label, ViewerState.cell_click_target value)
CLICK_TARGETS = (("Boundary + face", "boundary+face"), ("Boundary", "boundary"), ("Face", "face"))


class CellBoundaryControls(QGroupBox):
    def __init__(
        self,
        *,
        initial_visible: bool,
        initial_opacity: float,
        initial_default_color: str,
        initial_face_fill_all: bool,
        initial_face_color: str,
        initial_face_opacity: float,
        initial_click_target: str,
        initial_highlight_color: str,
        initial_colored_cell_count: int,
        on_visible_changed: Callable[[bool], None],
        on_opacity_changed: Callable[[float], None],
        on_default_color_changed: Callable[[str], None],
        on_face_fill_all_changed: Callable[[bool], None],
        on_face_color_changed: Callable[[str], None],
        on_face_opacity_changed: Callable[[float], None],
        on_click_target_changed: Callable[[str], None],
        on_highlight_color_changed: Callable[[str], None],
        on_coloring_mode_changed: Callable[[bool], None],
        on_clear_cell_colors: Callable[[], None],
        parent=None,
    ) -> None:
        super().__init__("Cell segmentation", parent)
        layout = QFormLayout()

        self.visible_checkbox = QCheckBox("Show cell segmentation")
        self.visible_checkbox.setChecked(initial_visible)
        self.visible_checkbox.toggled.connect(on_visible_changed)
        layout.addRow(self.visible_checkbox)

        self.default_color_button = ColorButton(
            initial_default_color, title="Cell boundary color", on_color_changed=on_default_color_changed
        )
        layout.addRow("Boundary color", self.default_color_button)

        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(int(initial_opacity * 100))
        self.opacity_slider.valueChanged.connect(lambda v: on_opacity_changed(v / 100.0))
        layout.addRow("Boundary opacity", self.opacity_slider)

        self.face_fill_checkbox = QCheckBox("Fill all cells")
        self.face_fill_checkbox.setChecked(initial_face_fill_all)
        self.face_fill_checkbox.toggled.connect(on_face_fill_all_changed)
        self.face_color_button = ColorButton(initial_face_color, title="Cell face color", on_color_changed=on_face_color_changed)
        face_row = QHBoxLayout()
        face_row.addWidget(self.face_fill_checkbox, 1)
        face_row.addWidget(self.face_color_button)
        layout.addRow("Face", face_row)

        self.face_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.face_opacity_slider.setRange(0, 100)
        self.face_opacity_slider.setValue(int(initial_face_opacity * 100))
        self.face_opacity_slider.setToolTip("Alpha of every cell face color")
        self.face_opacity_slider.valueChanged.connect(lambda v: on_face_opacity_changed(v / 100.0))
        layout.addRow("Face opacity", self.face_opacity_slider)

        self.click_target_combo = QComboBox()
        for label, target in CLICK_TARGETS:
            self.click_target_combo.addItem(label, target)
        self.click_target_combo.setCurrentIndex(max(self.click_target_combo.findData(initial_click_target), 0))
        self.click_target_combo.currentIndexChanged.connect(
            lambda i: on_click_target_changed(self.click_target_combo.itemData(i))
        )
        layout.addRow("Click colors", self.click_target_combo)

        self.highlight_color_button = ColorButton(
            initial_highlight_color, title="Color for clicked cells", on_color_changed=on_highlight_color_changed
        )
        self.color_cells_button = QPushButton("Click cells to color")
        self.color_cells_button.setCheckable(True)
        self.color_cells_button.setToolTip(
            "While on, clicking a cell gives its boundary and/or face (see 'Click colors') the highlight "
            "color; clicking it again restores the default."
        )
        self.color_cells_button.toggled.connect(on_coloring_mode_changed)
        color_row = QHBoxLayout()
        color_row.addWidget(self.highlight_color_button)
        color_row.addWidget(self.color_cells_button, 1)
        layout.addRow("Highlight", color_row)

        self.colored_count_label = QLabel()
        self.clear_button = QPushButton("Clear cell colors")
        self.clear_button.clicked.connect(on_clear_cell_colors)
        clear_row = QHBoxLayout()
        clear_row.addWidget(self.colored_count_label, 1)
        clear_row.addWidget(self.clear_button)
        layout.addRow(clear_row)
        self.set_colored_cell_count(initial_colored_cell_count)

        self.setLayout(layout)

    def set_colored_cell_count(self, n: int) -> None:
        self.colored_count_label.setText(f"{n} cell(s) recolored")
        self.clear_button.setEnabled(n > 0)


class ImagePanel(QGroupBox):
    def __init__(
        self,
        *,
        channels: list[str],
        z_count: int,
        initial_channel_visibility: dict[str, bool] | None = None,
        initial_channel_opacity: dict[str, float] | None = None,
        initial_channel_colors: dict[str, str] | None = None,
        on_visible_changed: Callable[[str, bool], None],
        on_opacity_changed: Callable[[str, float], None],
        on_color_changed: Callable[[str, str], None],
        on_contrast_changed: Callable[[str, float, float], None],
        on_z_mode_changed: Callable[[str], None],
        on_z_index_changed: Callable[[int], None],
        on_z_range_changed: Callable[[int, int], None],
        cell_boundaries_available: bool = False,
        cell_boundary_options: dict | None = None,
        parent=None,
    ) -> None:
        super().__init__("Images", parent)
        layout = QVBoxLayout()

        visibility = initial_channel_visibility or {}
        opacity = initial_channel_opacity or {}
        colors = initial_channel_colors or {}

        self.channel_controls: dict[str, ChannelControls] = {}
        for channel_id in channels:
            ctrl = ChannelControls(
                channel_id,
                initial_visible=visibility.get(channel_id, True),
                initial_opacity=opacity.get(channel_id, 1.0),
                initial_color=colors.get(channel_id, DEFAULT_SWATCH_COLOR),
                on_visible_changed=on_visible_changed,
                on_opacity_changed=on_opacity_changed,
                on_color_changed=on_color_changed,
                on_contrast_changed=on_contrast_changed,
            )
            self.channel_controls[channel_id] = ctrl
            layout.addWidget(ctrl)

        self.cell_boundary_controls: CellBoundaryControls | None = None
        if cell_boundaries_available:
            # `cell_boundary_options` holds CellBoundaryControls' keyword arguments.
            self.cell_boundary_controls = CellBoundaryControls(**(cell_boundary_options or {}))
            layout.addWidget(self.cell_boundary_controls)

        z_widget = QWidget()
        z_form = QFormLayout()
        self.z_mode_combo = QComboBox()
        self.z_mode_combo.addItems(["max_projection", "single", "max_projection_range"])
        self.z_mode_combo.currentTextChanged.connect(on_z_mode_changed)
        z_form.addRow("Z mode", self.z_mode_combo)

        self.z_index_spin = QSpinBox()
        self.z_index_spin.setRange(0, max(z_count - 1, 0))
        self.z_index_spin.valueChanged.connect(on_z_index_changed)
        z_form.addRow("Z index", self.z_index_spin)

        self.z_range_min = QSpinBox()
        self.z_range_min.setRange(0, max(z_count - 1, 0))
        self.z_range_max = QSpinBox()
        self.z_range_max.setRange(0, max(z_count - 1, 0))
        self.z_range_max.setValue(max(z_count - 1, 0))
        for w in (self.z_range_min, self.z_range_max):
            w.valueChanged.connect(lambda _v: on_z_range_changed(self.z_range_min.value(), self.z_range_max.value()))
        z_form.addRow("Z range min", self.z_range_min)
        z_form.addRow("Z range max", self.z_range_max)

        z_widget.setLayout(z_form)
        layout.addWidget(z_widget)

        layout.addWidget(QLabel(f"{z_count} z-plane(s) available"))
        self.setLayout(layout)
