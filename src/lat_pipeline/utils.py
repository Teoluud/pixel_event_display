import io
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
import pandas as pd

# create typing aliases
F32Array = NDArray[np.float32]
F64Array = NDArray[np.float64]
MaskedF64 = np.ma.MaskedArray[tuple[int, ...], np.dtype[np.float64]]


def get_lat_x_edges(config: dict[str, Any]) -> NDArray[np.int64]:
    """Generates the exact 114 edges (113 bins) for the LAT X/Y dimensions."""
    # Load geometry from config
    side_mm = config["geometry"]["side_mm"]
    pitch = config["geometry"]["cal"]["pitch_mm"]
    tower_gap = config["geometry"]["cal"]["tower_gap_mm"]
    ext_gap = config["geometry"]["cal"]["ext_gap_mm"]
    # CREATE CUSTOM EDGES
    edges = [-side_mm]
    current_pos = -side_mm
    # Left outer gap (4 pixels)
    step = ext_gap / 4.0
    for _ in range(4):
        current_pos += step
        edges.append(current_pos)
    # Towers
    for tower in range(4):
        for _ in range(12):
            half_pitch = pitch / 2.0
            current_pos += half_pitch
            edges.append(current_pos)
            current_pos += half_pitch
            edges.append(current_pos)
        # Gaps between towers
        if tower < 3:
            step = tower_gap / 3.0
            for _ in range(3):
                current_pos += step
                edges.append(current_pos)
    # Right outer gap (4 pixels)
    step = ext_gap / 4.0
    for _ in range(4):
        current_pos += step
        edges.append(current_pos)
    return np.array(edges)


def weighted_histogram2d(
    x: NDArray[Any],
    y: NDArray[Any],
    x_edges: NDArray[Any],
    y_edges: NDArray[Any],
    weights: NDArray[Any],
) -> tuple[F64Array, F64Array, F64Array]:
    """Weighted 2D histogram with explicit bin edges.

    The numpy 2.0 stubs (the last release for Python 3.9) only accept integer bin
    edges, so the bins are passed as `Any`. The edges stay float64 at runtime.
    """
    bins = cast(Any, [np.asarray(x_edges, dtype=np.float64), np.asarray(y_edges, dtype=np.float64)])
    return cast(
        tuple[F64Array, F64Array, F64Array],
        np.histogram2d(x, y, bins=bins, weights=weights),
    )


def make_masked(matrix: F64Array, mask: NDArray[np.bool_]) -> MaskedF64:
    """Builds a masked array (the numpy stubs leave np.ma partially unknown)."""
    return cast(MaskedF64, np.ma.MaskedArray(matrix, mask=mask))


def read_csv_lines(lines: list[str]) -> pd.DataFrame:
    """Parses CSV text lines (header first) into a dataframe."""
    return pd.read_csv(io.StringIO("\n".join(lines)))  # pyright: ignore[reportUnknownMemberType]
