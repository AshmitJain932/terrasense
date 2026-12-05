"""Context-data providers: weather (NASA POWER) and the Copernicus Data Space catalogue (search only).

Weather is used as *context evidence* (e.g. heavy rainfall before an apparent water increase), never as proof.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import httpx

from ..config import get_settings
from .base import ProviderUnavailable, SceneRef
from .stac import UA, _parse_dt, _stac_search


def nasa_power_daily(lon: float, lat: float, start: date, end: date) -> dict:
    """Daily precipitation (mm, PRECTOTCORR) and 2 m temperature (C) from NASA POWER (MERRA-2 based)."""
    s = get_settings()
    if s.offline_mode:
        raise ProviderUnavailable("offline mode")
    params = dict(
        parameters="PRECTOTCORR,T2M",
        community="AG",
        longitude=round(lon, 4),
        latitude=round(lat, 4),
        start=start.strftime("%Y%m%d"),
        end=end.strftime("%Y%m%d"),
        format="JSON",
    )
    try:
        r = httpx.get(s.nasa_power_url, params=params, timeout=40, headers=UA)
        r.raise_for_status()
        p = r.json()["properties"]["parameter"]
    except (httpx.HTTPError, KeyError, ValueError) as e:
        raise ProviderUnavailable(f"NASA POWER request failed: {str(e)[:200]}") from None
    fill = -999.0
    days = sorted(p["PRECTOTCORR"])
    return {
        "source": "NASA POWER (PRECTOTCORR, T2M; daily)",
        "url": s.nasa_power_url,
        "lon": lon,
        "lat": lat,
        "daily": [
            {
                "date": d,
                "precip_mm": None if p["PRECTOTCORR"][d] == fill else p["PRECTOTCORR"][d],
                "t2m_c": None if p["T2M"][d] == fill else p["T2M"][d],
            }
            for d in days
        ],
    }


def precipitation_summary(weather: dict, before: datetime, after: datetime) -> dict:
    vals = [d["precip_mm"] for d in weather["daily"] if d["precip_mm"] is not None]
    last7 = [
        d["precip_mm"]
        for d in weather["daily"]
        if d["precip_mm"] is not None
        and (after.date() - datetime.strptime(d["date"], "%Y%m%d").date()).days in range(0, 8)
    ]
    return {
        "total_mm_between_dates": round(float(sum(vals)), 1),
        "days": len(vals),
        "total_mm_7d_before_after_date": round(float(sum(last7)), 1),
        "source": weather["source"],
    }


class CopernicusDataSpaceCatalogue:
    """Search-only adapter for the CDSE STAC catalogue (no credentials needed for search).

    Pixel download from CDSE requires an account (OAuth). This release reads the *same* Copernicus products
    from Earth Search COGs instead; CDSE search is used to cross-check product availability."""

    name = "cdse"
    sensors = ("sentinel-2", "sentinel-1")

    def search(self, geom_4326, start, end, collection="sentinel-2-l2a", limit=50) -> list[SceneRef]:
        body = {
            "collections": [collection],
            "intersects": geom_4326,
            "datetime": f"{start.astimezone(UTC).isoformat().replace('+00:00', 'Z')}/"
            f"{end.astimezone(UTC).isoformat().replace('+00:00', 'Z')}",
            "limit": min(limit, 100),
        }
        out = []
        for f in _stac_search(get_settings().cdse_stac_url, body, limit):
            p = f.get("properties", {})
            if "datetime" not in p:
                continue
            out.append(
                SceneRef(
                    self.name,
                    collection,
                    f["id"],
                    _parse_dt(p["datetime"]),
                    "sentinel-2" if "sentinel-2" in collection else "sentinel-1",
                    p.get("platform"),
                    None,
                    p.get("eo:cloud_cover"),
                    f.get("geometry") or {},
                    {},
                    {},
                )
            )
        return out

    def materialise(self, scene, grid):
        raise ProviderUnavailable(
            "CDSE pixel access requires CDSE credentials and is not implemented in this "
            "release; ingest the same product via provider 'earth-search'."
        )
