"""Provider adapter interface. New data sources implement ``ImageryProvider`` and register in ``registry``."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

import numpy as np

from ..geo.grid import Grid


class ProviderUnavailable(RuntimeError):
    """Raised when a provider cannot be reached or is not configured (credentials, offline mode)."""


@dataclass
class SceneRef:
    provider: str
    collection: str
    item_id: str
    acquired_at: datetime
    sensor: str  # sentinel-2 | sentinel-1 | landsat | dem
    platform: str | None
    processing_level: str | None
    cloud_cover: float | None
    footprint: dict  # GeoJSON (EPSG:4326)
    assets: dict[str, dict]  # band name -> {"href":..., "scale":..., "offset":..., "nodata":...}
    properties: dict = field(default_factory=dict)  # selected, sanitised STAC properties

    def to_json(self) -> dict:
        return {
            "provider": self.provider,
            "collection": self.collection,
            "item_id": self.item_id,
            "acquired_at": self.acquired_at.isoformat(),
            "sensor": self.sensor,
            "platform": self.platform,
            "processing_level": self.processing_level,
            "cloud_cover": self.cloud_cover,
            "footprint": self.footprint,
            "assets": self.assets,
            "properties": self.properties,
        }

    @classmethod
    def from_json(cls, d: dict) -> SceneRef:
        d = dict(d)
        d["acquired_at"] = datetime.fromisoformat(d["acquired_at"])
        return cls(**d)


@dataclass
class Materialised:
    data: np.ndarray  # (C,H,W) float32 on the requested grid; NaN = nodata
    band_names: list[str]
    masks: dict[str, np.ndarray]  # nodata / cloud / shadow / snow / water (bool H,W)
    mask_method: str  # e.g. "sentinel2-scl", "heuristic", "landsat-qa_pixel", "none"
    units: str  # "reflectance" | "gamma0_db" | "metres"
    source_hrefs: list[str]
    notes: list[str] = field(default_factory=list)  # radiometric corrections etc., stored with the asset quality


class ImageryProvider(Protocol):
    name: str
    sensors: tuple[str, ...]

    def search(
        self, geom_4326: dict, start: datetime, end: datetime, max_cloud: float | None = None, limit: int = 50
    ) -> list[SceneRef]: ...

    def materialise(self, scene: SceneRef, grid: Grid) -> Materialised: ...
