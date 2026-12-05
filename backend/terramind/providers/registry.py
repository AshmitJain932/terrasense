"""Provider registry. Adding a provider = implement ImageryProvider and add it here."""

from __future__ import annotations

from .base import ImageryProvider
from .context import CopernicusDataSpaceCatalogue
from .stac import EarthSearchCopDEM, EarthSearchSentinel2, PlanetaryComputerLandsat, PlanetaryComputerSentinel1RTC

PROVIDERS: dict[str, ImageryProvider] = {
    "sentinel-2-l2a": EarthSearchSentinel2(),
    "sentinel-1-rtc": PlanetaryComputerSentinel1RTC(),
    "landsat-c2-l2": PlanetaryComputerLandsat(),
    "cop-dem-glo-30": EarthSearchCopDEM(),
}
CATALOGUES = {"cdse": CopernicusDataSpaceCatalogue()}


def get_provider(collection: str) -> ImageryProvider:
    if collection not in PROVIDERS:
        raise KeyError(f"unknown collection {collection!r}; available: {sorted(PROVIDERS)}")
    return PROVIDERS[collection]
