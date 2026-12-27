"""Discover per-FOV image stacks and resolve the image orientation transform.

Filenames under ``CellPoseSegment/images`` vary across MERlin runs, so
discovery is pattern-based and configurable (spec section 5). Exact
filenames observed in practice: ``raw_nuclear_images<fov>.tif`` /
``raw_membrane_images<fov>.tif``, or ``preprocessed_nuclear_images<fov>.tif``
/ ``preprocessed_membrane_images<fov>.tif`` in MERlin variants that save the
CellPose-preprocessed stacks instead, plus ``segmented_mask<fov>.tif``. The
segmentation mask is a per-FOV cell label image, not a stain channel, so it
is discovered separately (:func:`discover_fov_masks`) and never enters the
intensity mosaic.

Each stack is either a TIFF file or a Zarr directory store with the same
stem (``raw_nuclear_images<fov>.zarr`` ...) holding one (z, y, x) array at
its root. :func:`read_image_stack` and :func:`read_image_shape_dtype` hide
the difference from the rest of the application.

Whether the ``microscope_parameters.json`` flip/transpose flags must be
reapplied to these already-exported per-FOV arrays is resolved empirically
in :func:`resolve_image_orientation` by cross-checking against MERlin's own
decoded barcode global coordinates -- never assumed (spec section 7.3).
"""

from __future__ import annotations

import logging
import math
import os
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import zarr

from ...errors import AmbiguousDiscoveryError, DatasetValidationError
from ...model.fov import FOVDescriptor
from ...model.transforms import MicroscopeTransformParameters, local_pixel_to_world_um

logger = logging.getLogger(__name__)

# Known MERlin naming variants, tried in order when no override is given. The
# first set that matches any file wins; sets are never mixed, so a directory
# holding both raw_* and preprocessed_* stacks keeps using raw_*.
DEFAULT_CHANNEL_PATTERN_SETS: tuple[dict[str, str], ...] = (
    {
        "nucleus": r"^raw_nuclear_images(?P<fov>\d+)\.(?:tiff?|zarr)$",
        "membrane": r"^raw_membrane_images(?P<fov>\d+)\.(?:tiff?|zarr)$",
    },
    {
        "nucleus": r"^preprocessed_nuclear_images(?P<fov>\d+)\.(?:tiff?|zarr)$",
        "membrane": r"^preprocessed_membrane_images(?P<fov>\d+)\.(?:tiff?|zarr)$",
    },
)

DEFAULT_CHANNEL_PATTERNS: dict[str, str] = DEFAULT_CHANNEL_PATTERN_SETS[0]

DEFAULT_MASK_PATTERN = r"^segmented_mask(?P<fov>\d+)\.(?:tiff?|zarr)$"

ZARR_SUFFIX = ".zarr"


def is_zarr_store(path: Path) -> bool:
    return path.suffix.lower() == ZARR_SUFFIX and path.is_dir()


def _image_entries(images_dir: Path) -> list[Path]:
    """Candidate image stacks under ``images_dir``: files, plus ``*.zarr`` directory stores."""
    return [entry for entry in sorted(images_dir.iterdir()) if entry.is_file() or is_zarr_store(entry)]


def _warn_duplicates(duplicates: list[tuple[Path, Path]]) -> None:
    if duplicates:
        kept, ignored = duplicates[0]
        logger.warning(
            "%d image stack(s) exist in more than one format; using the first by name "
            "(e.g. %s over %s)",
            len(duplicates),
            kept.name,
            ignored.name,
        )


def discover_fov_masks(images_dir: Path, mask_pattern: str | None = None) -> dict[int, Path]:
    """Return ``{fov_id: path}`` for per-FOV segmentation label masks under ``images_dir``.

    Masks are optional: a dataset without any returns an empty dict.
    """
    if not images_dir.is_dir():
        return {}
    pattern = re.compile(mask_pattern or DEFAULT_MASK_PATTERN, re.IGNORECASE)
    result: dict[int, Path] = {}
    duplicates: list[tuple[Path, Path]] = []
    for entry in _image_entries(images_dir):
        match = pattern.match(entry.name)
        if not match:
            continue
        fov_id = int(match.group("fov"))
        if fov_id in result:
            duplicates.append((result[fov_id], entry))
        else:
            result[fov_id] = entry
    _warn_duplicates(duplicates)
    if result:
        logger.info("Discovered segmentation masks for %d FOVs under %s", len(result), images_dir)
    return result


def discover_fov_images(
    images_dir: Path, channel_patterns: dict[str, str] | None = None
) -> dict[int, dict[str, Path]]:
    """Return ``{fov_id: {channel_id: path}}`` discovered under ``images_dir``."""
    if not images_dir.is_dir():
        raise DatasetValidationError(
            f"Expected FOV image directory at {images_dir} but it does not exist.\n"
            "MERFISHViewerXP requires nucleus/membrane image stacks under CellPoseSegment/images."
        )

    pattern_sets = (channel_patterns,) if channel_patterns else DEFAULT_CHANNEL_PATTERN_SETS
    entries = _image_entries(images_dir)
    tried: list[dict[str, str]] = []
    for pattern_set in pattern_sets:
        result = _match_channel_images(images_dir, entries, pattern_set)
        if result:
            logger.info("Discovered images for %d FOVs under %s", len(result), images_dir)
            return result
        tried.append(pattern_set)

    tried_text = "\n".join(f"  {pattern_set}" for pattern_set in tried)
    raise DatasetValidationError(
        f"No FOV images matched known filename patterns under {images_dir}.\n"
        f"Tried patterns:\n{tried_text}\n"
        "Provide --nucleus-pattern/--membrane-pattern (a regex with a (?P<fov>\\d+) group) "
        "for this MERlin variant."
    )


def _match_channel_images(
    images_dir: Path, entries: list[Path], channel_patterns: dict[str, str]
) -> dict[int, dict[str, Path]]:
    patterns = {ch: re.compile(pat, re.IGNORECASE) for ch, pat in channel_patterns.items()}
    for channel_id, pattern in patterns.items():
        if "fov" not in pattern.groupindex:
            raise DatasetValidationError(
                f"The {channel_id} filename pattern {pattern.pattern!r} has no (?P<fov>\\d+) group, "
                "so FOV ids cannot be read from filenames."
            )

    result: dict[int, dict[str, Path]] = {}
    ambiguous: list[str] = []
    duplicates: list[tuple[Path, Path]] = []
    for entry in entries:
        hits = []
        for channel_id, pattern in patterns.items():
            match = pattern.match(entry.name)
            if match:
                hits.append((channel_id, int(match.group("fov"))))
        if len(hits) > 1:
            ambiguous.append(entry.name)
            continue
        if len(hits) == 1:
            channel_id, fov_id = hits[0]
            fov_paths = result.setdefault(fov_id, {})
            if channel_id in fov_paths:
                duplicates.append((fov_paths[channel_id], entry))
            else:
                fov_paths[channel_id] = entry

    if ambiguous:
        raise AmbiguousDiscoveryError(
            directory=str(images_dir),
            ambiguous_files=ambiguous,
            suggestion="These files matched more than one channel pattern. Provide explicit "
            "--nucleus-pattern/--membrane-pattern overrides to disambiguate.",
        )
    _warn_duplicates(duplicates)
    return result


def _open_zarr_stack(path: Path) -> zarr.Array:
    try:
        node = zarr.open(str(path), mode="r")
    except Exception as exc:
        raise DatasetValidationError(f"Could not open {path} as a Zarr store: {exc}") from exc
    if not isinstance(node, zarr.Array):
        raise DatasetValidationError(
            f"{path} is a Zarr group, not an array.\n"
            "MERFISHViewerXP expects each per-FOV Zarr store to hold a single (z, y, x) array at its root."
        )
    return node


def read_image_stack(path: Path) -> np.ndarray:
    """Read one per-FOV stack (TIFF file or Zarr store) as a (z, y, x) array in its stored dtype."""
    arr = _open_zarr_stack(path)[...] if is_zarr_store(path) else tifffile.imread(path)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    return arr


def stack_size_and_mtime_ns(path: Path) -> tuple[int, int]:
    """``(size, mtime_ns)`` of one per-FOV stack, for cache fingerprinting.

    A Zarr store is a directory whose own stat barely reflects its content, so
    it is summarized by its top-level entries (array metadata and chunks): their
    total size and latest modification time.
    """
    stat = path.stat()
    if not is_zarr_store(path):
        return stat.st_size, int(stat.st_mtime_ns)
    size, mtime_ns = 0, int(stat.st_mtime_ns)
    with os.scandir(path) as entries:
        for entry in entries:
            entry_stat = entry.stat()
            size += entry_stat.st_size
            mtime_ns = max(mtime_ns, int(entry_stat.st_mtime_ns))
    return size, mtime_ns


def read_image_shape_dtype(path: Path) -> tuple[tuple[int, int, int], str]:
    if is_zarr_store(path):
        arr = _open_zarr_stack(path)
        shape = tuple(arr.shape)
        dtype = str(arr.dtype)
    else:
        with tifffile.TiffFile(path) as tf:
            series = tf.series[0]
            shape = tuple(series.shape)
            dtype = str(series.dtype)
    if len(shape) == 2:
        shape = (1, shape[0], shape[1])
    elif len(shape) != 3:
        raise DatasetValidationError(
            f"Unexpected image array shape {shape} for {path}; expected (z, y, x) or (y, x).\n"
            "MERFISHViewerXP assumes a single-series z-stack per channel per FOV."
        )
    return shape, dtype


@dataclass
class ResolvedOrientation:
    apply_orientation: bool
    residual_identity_um: float
    residual_with_flags_um: float

    @property
    def residual_um(self) -> float:
        return self.residual_with_flags_um if self.apply_orientation else self.residual_identity_um


def resolve_image_orientation(
    *,
    barcode_sample: pd.DataFrame,
    fov_positions: pd.DataFrame,
    fovs_by_id: dict[int, FOVDescriptor],
    microscope: MicroscopeTransformParameters,
    max_plausible_residual_um: float | None = None,
) -> ResolvedOrientation:
    """Empirically resolve whether flip/transpose flags apply to stored FOV images.

    ``barcode_sample`` must have columns ``fov_id``, ``source_x``, ``source_y``,
    ``world_x_um``, ``world_y_um`` taken from MERlin's own decoded barcodes
    (which already carry authoritative global coordinates). We recompute the
    world position from the local pixel coordinate under both hypotheses
    (orientation flags applied vs. identity) and pick whichever matches
    MERlin's own numbers.
    """
    residuals: dict[bool, list[float]] = {True: [], False: []}
    for row in barcode_sample.itertuples(index=False):
        fov = fovs_by_id.get(int(row.fov_id))
        if fov is None or fov.image_shape_zyx is None:
            continue
        if row.source_x != row.source_x or row.source_y != row.source_y:  # NaN check
            continue
        _, height, width = fov.image_shape_zyx
        pos = fov_positions.loc[int(row.fov_id)]
        for apply_flag in (True, False):
            x_um, y_um, _ = local_pixel_to_world_um(
                row.source_y,
                row.source_x,
                fov_origin_x_um=float(pos["x_um"]),
                fov_origin_y_um=float(pos["y_um"]),
                image_height=height,
                image_width=width,
                microscope=microscope,
                apply_orientation=apply_flag,
            )
            residuals[apply_flag].append(math.hypot(x_um - row.world_x_um, y_um - row.world_y_um))

    if not residuals[True] and not residuals[False]:
        raise DatasetValidationError(
            "Could not resolve image orientation: no barcode sample rows had both a "
            "matching FOV image and local pixel coordinates. Provide --nucleus-pattern/"
            "--membrane-pattern overrides or check positions.csv/barcodes.csv alignment."
        )

    mean_with_flags = statistics.fmean(residuals[True]) if residuals[True] else math.inf
    mean_identity = statistics.fmean(residuals[False]) if residuals[False] else math.inf
    apply_orientation = mean_with_flags <= mean_identity
    chosen_residual = min(mean_with_flags, mean_identity)

    tolerance = max_plausible_residual_um if max_plausible_residual_um is not None else microscope.pixel_size_um * 5
    if chosen_residual > tolerance:
        raise DatasetValidationError(
            "Image orientation could not be validated against decoded barcode coordinates: "
            f"best mean residual {chosen_residual:.3f} um exceeds tolerance {tolerance:.3f} um "
            f"(with flip/transpose flags applied: {mean_with_flags:.3f} um; identity: "
            f"{mean_identity:.3f} um).\n"
            "This usually means positions.csv row order does not match fov ids, the pixel "
            "size is wrong, or the local x/y column mapping is swapped. Inspect with "
            "`merfishviewerxp diagnose` and consider a dataset config override."
        )

    logger.info(
        "Resolved image orientation: apply_orientation=%s (residual %.4f um; "
        "with_flags=%.4f um, identity=%.4f um)",
        apply_orientation,
        chosen_residual,
        mean_with_flags,
        mean_identity,
    )
    return ResolvedOrientation(
        apply_orientation=apply_orientation,
        residual_identity_um=mean_identity,
        residual_with_flags_um=mean_with_flags,
    )
