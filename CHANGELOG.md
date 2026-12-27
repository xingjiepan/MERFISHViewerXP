# Changelog

## Unreleased

- Zarr FOV images: per-FOV stain stacks and segmentation masks under
  `CellPoseSegment/images` can be Zarr v2 directory stores
  (`raw_nuclear_images<fov>.zarr`, `raw_membrane_images<fov>.zarr`,
  `segmented_mask<fov>.zarr`, one `(z, y, x)` array at the store root) as
  well as TIFF files. Cache fingerprints cover a store's metadata and chunk
  files. Caches of TIFF datasets stay valid.
- Mosaic: all-zero border rows/columns of a FOV image (padding left by
  shifting a stack onto another round's frame) no longer take part in overlap
  blending, which had drawn a half-brightness stripe along FOV seams.
- Image discovery falls back to `preprocessed_nuclear_images<fov>.tif` /
  `preprocessed_membrane_images<fov>.tif` when no `raw_*` stacks are present
  (raw still wins when both exist).
- CLI: `--nucleus-pattern` / `--membrane-pattern` for `index`, `view` and
  `diagnose`. The `nucleus_pattern` / `membrane_pattern` config keys were
  previously never applied; they now reach discovery too. A pattern without
  a `(?P<fov>...)` group is rejected with a clear error.
- Single-codebook MERlin runs: an unsuffixed `ExportBarcodes/barcodes.csv`
  is read as codebook CB0 when no `*Barcodes_CB<n>` folders exist.
- Cell segmentation boundaries: `segmented_mask<fov>.tif` label masks under
  `CellPoseSegment/images` are turned into a multiscale boundary overlay
  (`segmentation.zarr/`, max-downsampled so thin lines survive zooming out),
  aligned with the stain mosaic and following its z mode. New "Cell
  boundaries" controls in the Images panel (visibility, opacity; persisted).
- Segmentation is its own cache component with its own fingerprint: adding,
  changing, or removing masks rebuilds only the boundaries. Existing caches
  and manifests stay valid.
- CLI: `--no-segmentation` for `index` and `view`.
- Per-cell boundary colors: boundaries now store dataset-wide cell ids
  (uint32, cache format 2; format-1 caches rebuild only the boundaries).
  New controls set the boundary color for all cells, and color individual
  cells by clicking them with a chosen highlight color (click again to
  restore; "Clear cell colors" resets all). Colors persist in
  `settings.json` and are dropped if the masks change.
- Cell faces: the segmentation cache (format 3) adds a full cell-id label
  mosaic (nearest-pixel pyramid), shown as a "Cell faces" layer under the
  boundaries. Fill all cells with a face color, choose the face opacity
  (alpha), and pick whether clicking a cell colors its boundary, face, or
  both. Clicking now selects the cell whose mask contains the cursor rather
  than the nearest outline.
- Per-channel stain colors: the Images panel's nucleus and membrane sections
  gain a Color swatch that recolors that channel's layer (black -> chosen
  color, additive). Defaults are unchanged (white nucleus, cyan membrane) and
  the choices persist in `settings.json`. The channel visibility and opacity
  controls now also open on their saved values instead of always on/100%.
- Fix: changing the z mode or recoloring cells no longer replaces image
  layers' data. napari reset the layer to its coarsest level while keeping
  the zoomed-in region, slicing an empty tile that some OpenGL drivers reject
  (`GLError: invalid value` in `glTexSubImage2D`). Layers now read the z mode
  and cell colors from shared view settings on every tile fetch and are
  refreshed in place.
- Tests: exit the pytest process with its own status once reporting is done
  when Qt was loaded, avoiding an intermittent PyQt6 segfault in its
  interpreter-exit cleanup after all tests have passed.

## v0.1.0

Initial MVP implementation per `MERFISHViewerXP_SPEC.md`.

- MERlin source adapter (positions, microscope parameters, codebooks,
  barcode exports, FOV image discovery) with documented column-alias
  resolution and empirically-resolved image orientation.
- Multiscale Zarr image mosaic cache with configurable FOV overlap
  blending (feather/mean/max/first), sparse-chunk-aware for datasets whose
  FOVs don't tile a contiguous region.
- Spatially-partitioned Parquet transcript cache with viewport-pruned
  queries and deterministic level-of-detail subsampling.
- Deterministic, codebook-aware gene identity and coloring; blanks are
  disambiguated per codebook so distinct negative controls are never
  merged.
- Atomic, fingerprint-based cache invalidation (spots/genes/images
  invalidated independently based on which source inputs changed).
- napari-based viewer: image/transcript layers, FOV boundary/ID debug
  layer, dock widget (dataset/images/transcripts/genes/QC panels),
  debounced background viewport queries with stale-result cancellation,
  point-click transcript inspection.
- CLI: `view`, `index`, `diagnose`, `clear-cache`.
- Unit, integration (synthetic fixture with known non-trivial
  flip/transpose), and GUI smoke test coverage.
