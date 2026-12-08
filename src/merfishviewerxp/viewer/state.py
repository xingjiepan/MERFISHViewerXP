"""Explicit application state (spec section 26).

GUI controls modify a `ViewerState`; the state drives layer updates. This
keeps behavior testable without a running Qt event loop and avoids hidden
coupling to widget internals.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from ..model.spots import MAX_VISIBLE_POINTS_DEFAULT
from .layers import (
    DEFAULT_CELL_BOUNDARY_COLOR,
    DEFAULT_CELL_FACE_COLOR,
    DEFAULT_CELL_FACE_OPACITY,
    DEFAULT_CELL_HIGHLIGHT_COLOR,
)


class ViewerState(BaseModel):
    dataset_id: str
    cache_path: str

    image_visibility: dict[str, bool] = Field(default_factory=dict)
    image_opacity: dict[str, float] = Field(default_factory=dict)
    image_contrast: dict[str, tuple[float, float] | None] = Field(default_factory=dict)
    # Per-channel display color (hex); a channel without an entry uses
    # layers.default_channel_color (white nucleus, cyan membrane).
    image_colors: dict[str, str] = Field(default_factory=dict)
    z_mode: str = "max_projection"  # "single" | "max_projection" | "max_projection_range"
    z_index: int = 0
    z_range: tuple[int, int] = (0, 0)

    # Deliberately not persisted (see settings_subset): every session starts
    # with transcripts hidden, so a zoomed-out camera position or "show_all"
    # LOD mode left on from a previous session can't make the first launch
    # try to render a huge number of points before the user can react.
    transcripts_visible: bool = False
    # Each codebook gets its own gene selection, decoded-spot symbol, and
    # visibility -- a dataset with one codebook has one entry in each dict.
    active_gene_ids_by_codebook: dict[str, list[int]] = Field(default_factory=dict)
    codebook_symbols: dict[str, str] = Field(default_factory=dict)
    codebook_visible: dict[str, bool] = Field(default_factory=dict)
    # User-chosen color overrides, keyed by the global (codebook-independent)
    # gene_id; a gene without an entry here uses its deterministic default
    # color (see model.genes.gene_color_hex).
    gene_colors: dict[int, str] = Field(default_factory=dict)
    include_blanks: bool = False
    point_size: float = 4.0
    point_opacity: float = 0.9
    lod_mode: str = "auto"
    max_visible_points: int = MAX_VISIBLE_POINTS_DEFAULT

    show_fov_boundaries: bool = False
    show_fov_ids: bool = False

    show_cell_boundaries: bool = False
    cell_boundary_opacity: float = 1.0
    cell_boundary_default_color: str = DEFAULT_CELL_BOUNDARY_COLOR
    # Color applied to cells clicked while cell coloring is on.
    cell_highlight_color: str = DEFAULT_CELL_HIGHLIGHT_COLOR
    # Per-cell boundary color overrides, keyed by dataset-wide cell id.
    cell_boundary_colors: dict[int, str] = Field(default_factory=dict)
    # Cell faces (filled masks): every cell in the default face color when
    # `cell_face_fill_all`, plus per-cell overrides; drawn at `cell_face_opacity`.
    cell_face_fill_all: bool = False
    cell_face_default_color: str = DEFAULT_CELL_FACE_COLOR
    cell_face_opacity: float = DEFAULT_CELL_FACE_OPACITY
    cell_face_colors: dict[int, str] = Field(default_factory=dict)
    # What clicking a cell colors: "boundary" | "face" | "boundary+face".
    cell_click_target: str = "boundary+face"
    # Mask inventory hash the cell ids above refer to; ids are only stable while the masks are unchanged.
    cell_boundary_colors_source: str | None = None

    viewport_bounds_um: tuple[float, float, float, float] | None = None

    def all_active_gene_ids(self) -> set[int]:
        ids: set[int] = set()
        for codebook_ids in self.active_gene_ids_by_codebook.values():
            ids.update(codebook_ids)
        return ids

    def settings_subset(self) -> dict:
        """The part of state that should persist across sessions (spec 14.3).

        `transcripts_visible` and `codebook_visible` are deliberately
        excluded: transcript visibility always starts off at launch (see
        the field docstring above), so persisting it would be misleading.
        """
        return {
            "active_gene_ids_by_codebook": self.active_gene_ids_by_codebook,
            "codebook_symbols": self.codebook_symbols,
            "gene_colors": self.gene_colors,
            "include_blanks": self.include_blanks,
            "lod_mode": self.lod_mode,
            "point_size": self.point_size,
            "point_opacity": self.point_opacity,
            "image_visibility": self.image_visibility,
            "image_opacity": self.image_opacity,
            "image_colors": self.image_colors,
            "show_fov_boundaries": self.show_fov_boundaries,
            "show_fov_ids": self.show_fov_ids,
            "show_cell_boundaries": self.show_cell_boundaries,
            "cell_boundary_opacity": self.cell_boundary_opacity,
            "cell_boundary_default_color": self.cell_boundary_default_color,
            "cell_highlight_color": self.cell_highlight_color,
            "cell_boundary_colors": self.cell_boundary_colors,
            "cell_face_fill_all": self.cell_face_fill_all,
            "cell_face_default_color": self.cell_face_default_color,
            "cell_face_opacity": self.cell_face_opacity,
            "cell_face_colors": self.cell_face_colors,
            "cell_click_target": self.cell_click_target,
            "cell_boundary_colors_source": self.cell_boundary_colors_source,
            "z_mode": self.z_mode,
            "z_index": self.z_index,
            "z_range": self.z_range,
        }

    def save(self, path: Path) -> None:
        """Merge this state's keys into `settings.json`, preserving any other
        top-level keys already there (e.g. AppConfig's dataset-local
        `images`/`spots`/`viewer` overrides, spec section 18) rather than
        clobbering the whole file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        existing: dict = {}
        if path.is_file():
            try:
                existing = json.loads(path.read_text())
            except json.JSONDecodeError:
                existing = {}
        merged = {**existing, **self.settings_subset()}
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(merged, indent=2))
        tmp.replace(path)

    @classmethod
    def load_or_default(
        cls, path: Path, *, dataset_id: str, cache_path: Path, gene_ids_by_codebook: dict[str, list[int]]
    ) -> ViewerState:
        state = cls(
            dataset_id=dataset_id,
            cache_path=str(cache_path),
            active_gene_ids_by_codebook={cb: list(ids) for cb, ids in gene_ids_by_codebook.items()},
        )
        if path.is_file():
            try:
                saved = json.loads(path.read_text())
            except json.JSONDecodeError:
                return state
            for key, value in saved.items():
                if hasattr(state, key):
                    setattr(state, key, value)
            # JSON object keys are always strings, but `gene_colors` is
            # keyed by the integer gene_id everywhere else in the app (see
            # MerfishViewerXPApp._on_gene_color_changed) -- pydantic's plain
            # `setattr` above does not coerce dict key types, so without
            # this a later int-keyed write for the same gene would silently
            # coexist with a stale string-keyed entry instead of replacing it.
            state.gene_colors = {int(k): v for k, v in state.gene_colors.items()}
            state.cell_boundary_colors = {int(k): v for k, v in state.cell_boundary_colors.items()}
            state.cell_face_colors = {int(k): v for k, v in state.cell_face_colors.items()}
        return state
