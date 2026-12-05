"""Analysis grids: every Area is analysed on a fixed UTM grid so that all sensors/dates are pixel-aligned."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pyproj import CRS, Transformer
from rasterio.transform import Affine, from_origin
from shapely.geometry import Polygon, mapping, shape
import shapely


def utm_epsg_for(lon: float, lat: float) -> int:
    zone = int(math.floor((lon + 180) / 6) % 60) + 1
    return (32600 if lat >= 0 else 32700) + zone


def to_crs(geom, src: str | int, dst: str | int):
    t = Transformer.from_crs(CRS.from_user_input(src), CRS.from_user_input(dst), always_xy=True)
    return shapely.transform(geom, lambda xy: np.column_stack(t.transform(xy[:, 0], xy[:, 1])))


def geodesic_area_km2(geom_4326) -> float:
    c = geom_4326.centroid
    return to_crs(geom_4326, 4326, utm_epsg_for(c.x, c.y)).area / 1e6


@dataclass(frozen=True)
class Grid:
    crs: str            # e.g. "EPSG:32643"
    transform: Affine
    width: int
    height: int

    @property
    def res(self) -> float:
        return float(self.transform.a)

    @property
    def bounds(self):
        x0, y0 = self.transform.c, self.transform.f
        return x0, y0 - self.height * self.res, x0 + self.width * self.res, y0

    def polygon(self) -> Polygon:
        l, b, r, t = self.bounds
        return Polygon([(l, b), (r, b), (r, t), (l, t)])

    def corners_lonlat(self) -> list[list[float]]:
        """Corner coordinates (TL, TR, BR, BL) in lon/lat - the format MapLibre image sources expect."""
        l, b, r, t = self.bounds
        tr = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)
        return [list(tr.transform(x, y)) for x, y in [(l, t), (r, t), (r, b), (l, b)]]

    def to_json(self) -> dict:
        return {"crs": self.crs, "transform": list(self.transform)[:6], "width": self.width, "height": self.height}

    @classmethod
    def from_json(cls, d: dict) -> "Grid":
        return cls(d["crs"], Affine(*d["transform"]), int(d["width"]), int(d["height"]))


MAX_GRID_PIXELS = 4096 * 4096


def grid_for_area(geom_4326, epsg: int, res: float = 10.0, pad_m: float = 0.0) -> Grid:
    g = to_crs(geom_4326, 4326, epsg)
    l, b, r, t = g.bounds
    l, b, r, t = l - pad_m, b - pad_m, r + pad_m, t + pad_m
    # snap to the resolution lattice so grids for overlapping areas share pixel edges
    l, b = math.floor(l / res) * res, math.floor(b / res) * res
    r, t = math.ceil(r / res) * res, math.ceil(t / res) * res
    w, h = int(round((r - l) / res)), int(round((t - b) / res))
    if w <= 0 or h <= 0:
        raise ValueError("area is empty at this resolution")
    if w * h > MAX_GRID_PIXELS:
        raise ValueError(f"area too large for a single analysis grid ({w}x{h} px at {res} m)")
    return Grid(f"EPSG:{epsg}", from_origin(l, t, res, res), w, h)


def area_mask(grid: Grid, geom_4326) -> np.ndarray:
    """Boolean mask of grid pixels whose centre lies inside the area polygon."""
    from rasterio.features import geometry_mask
    g = to_crs(geom_4326, 4326, grid.crs)
    return geometry_mask([mapping(g)], (grid.height, grid.width), grid.transform, invert=True)


def validate_polygon_geojson(geojson: dict, max_km2: float = 2500.0, max_vertices: int = 2000) -> Polygon:
    """Validate a user polygon. Raises ValueError with a human-readable reason."""
    if not isinstance(geojson, dict):
        raise ValueError("geometry must be a GeoJSON object")
    n = sum(len(r) for r in geojson.get("coordinates") or [] if isinstance(r, list | tuple))
    if n > max_vertices:  # checked before shapely parses it, so huge payloads are cheap to refuse
        raise ValueError(f"polygon has {n} vertices; limit is {max_vertices}")
    try:
        g = shape(geojson)
    except Exception as e:  # noqa: BLE001 - shapely raises many types for malformed input
        raise ValueError(f"malformed geometry: {e}") from None
    if g.geom_type != "Polygon":
        raise ValueError("geometry must be a single Polygon")
    if g.is_empty:
        raise ValueError("geometry is empty")
    if not g.is_valid:
        from shapely.validation import explain_validity
        raise ValueError(f"invalid polygon: {explain_validity(g)}")
    minx, miny, maxx, maxy = g.bounds
    if minx < -180 or maxx > 180 or miny < -90 or maxy > 90:
        raise ValueError("coordinates must be lon/lat (EPSG:4326)")
    if maxx - minx > 180:
        raise ValueError("polygons crossing the antimeridian are not supported")
    a = geodesic_area_km2(g)
    if a < 0.01:
        raise ValueError("area smaller than 0.01 km^2 (one 10 m pixel is 0.0001 km^2) - too small to analyse")
    if a > max_km2:
        raise ValueError(f"area {a:.0f} km^2 exceeds limit of {max_km2:.0f} km^2")
    return g
