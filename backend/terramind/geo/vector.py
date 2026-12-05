"""Raster-to-vector conversion of change objects."""

from __future__ import annotations

import numpy as np
from rasterio.features import shapes
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

from .grid import Grid, to_crs


def polygonise_labels(labels: np.ndarray, n: int, grid: Grid, simplify_m: float | None = None) -> dict[int, Polygon]:
    """Return {label_id: polygon in grid CRS}. Multi-part objects are reduced to their largest part's hull-free
    union; holes are kept. 8-connected labelling upstream; rasterio uses 4-connectivity for shapes, so we union."""
    out: dict[int, list] = {}
    for geom, val in shapes(labels.astype(np.int32), mask=labels > 0, transform=grid.transform, connectivity=8):
        out.setdefault(int(val), []).append(shape(geom))
    polys = {}
    tol = simplify_m if simplify_m is not None else grid.res * 0.5
    for k, parts in out.items():
        g = unary_union(parts)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda p: p.area)
        if tol > 0:
            g2 = g.simplify(tol, preserve_topology=True)
            g = g2 if g2.is_valid and not g2.is_empty else g
        polys[k] = g
    return polys


def to_lonlat(poly: Polygon, grid_crs: str) -> Polygon:
    g = to_crs(poly, grid_crs, 4326)
    if not g.is_valid:
        g = g.buffer(0)
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda p: p.area)
    return g
