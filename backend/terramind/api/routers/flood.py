"""Surface-water extent from one optical and one SAR acquisition, with disagreement-preserving fusion.

Read-only and cheap (it uses assets already stored on the area's grid), so it runs synchronously. The method and
its measured reliability are in research/exp3_cross_sensor.md.
"""

from __future__ import annotations

import io
import uuid

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from PIL import Image
from sqlalchemy.orm import Session

from ...ai.water import (
    DEFAULT_T_MNDWI,
    DEFAULT_T_VV_DB,
    STATES,
    fuse_states,
    optical_water,
    sar_water,
    summarise_states,
)
from ...db.models import Area, ImageryAsset
from ...db.session import get_db
from ...pipeline.ingest import load_asset
from ..deps import OrgContext, get_owned, require

router = APIRouter(prefix="/api/areas", tags=["flood"])

OPTICAL = {"sentinel-2", "landsat"}
MAX_GAP_DAYS = 3.0
# Display colours: reference categorical slots 1 (blue) and 2 (orange) and sequential blue step 250.
STATE_RGBA = {
    2: (0x25, 0x7D, 0xE0, 230),  # corroborated water
    5: (0x84, 0xB9, 0xF3, 200),  # SAR-only water
    7: (0x84, 0xB9, 0xF3, 200),  # optical-only water
    3: (0xF4, 0x72, 0x30, 220),  # disputed: optical water / SAR dry
    4: (0xF4, 0x72, 0x30, 220),  # disputed: SAR water / optical dry
    0: (0x80, 0x80, 0x80, 90),  # no data
}
RELIABILITY = (
    "Sen1Floods11 hand-labelled test split / Bolivia OOD: corroborated water was labelled water for 98.3% / 95.9% "
    "of pixels; SAR-only water for 61.8% / 58.5%. Of 'optical water, SAR dry' pixels, 78% / 66% were water."
)


def _load_pair(db: Session, area: Area, ctx: OrgContext, optical_id: uuid.UUID, sar_id: uuid.UUID):
    opt = get_owned(db, ImageryAsset, optical_id, ctx)
    sar = get_owned(db, ImageryAsset, sar_id, ctx)
    if opt.area_id != area.id or sar.area_id != area.id:
        raise HTTPException(422, "both assets must belong to this area")
    if opt.sensor not in OPTICAL:
        raise HTTPException(422, f"optical asset must be Sentinel-2 or Landsat, got '{opt.sensor}'")
    if sar.sensor != "sentinel-1":
        raise HTTPException(422, f"SAR asset must be Sentinel-1, got '{sar.sensor}'")
    try:
        ob, om, _ = load_asset(opt)
        sb, sm, _ = load_asset(sar)
    except FileNotFoundError:
        raise HTTPException(409, "asset file is missing from storage") from None
    if "B03" not in ob or "B11" not in ob:
        raise HTTPException(422, "optical asset lacks the green (B03) or SWIR1 (B11) band")
    if "VV" not in sb:
        raise HTTPException(422, "SAR asset lacks the VV band")
    return opt, sar, ob, om, sb, sm


def compute(ob, om, sb, sm):
    ow, ofin = optical_water(ob["B03"], ob["B11"])
    o_valid = ofin & ~om["nodata"] & ~om["cloud"] & ~om["shadow"]
    vv = np.where(sm["nodata"], np.nan, sb["VV"])
    sw, s_valid = sar_water(vv)
    return fuse_states(ow & o_valid, o_valid, sw & s_valid, s_valid)


@router.get("/{area_id}/water-extent")
def water_extent(
    area_id: uuid.UUID,
    optical_asset_id: uuid.UUID,
    sar_asset_id: uuid.UUID,
    format: str = Query("json", pattern="^(json|png)$"),
    ctx: OrgContext = Depends(require("read")),
    db: Session = Depends(get_db),
):
    area = get_owned(db, Area, area_id, ctx)
    opt, sar, ob, om, sb, sm = _load_pair(db, area, ctx, optical_asset_id, sar_asset_id)
    states = compute(ob, om, sb, sm)
    if format == "png":
        rgba = np.zeros((*states.shape, 4), np.uint8)
        for k, c in STATE_RGBA.items():
            rgba[states == k] = c
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=True)
        return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "private, max-age=600"})

    gap_days = abs((opt.acquired_at - sar.acquired_at).total_seconds()) / 86400
    comparable = gap_days <= MAX_GAP_DAYS
    summary = summarise_states(states)
    notes = []
    if not comparable:
        # Different moments: agreement is not independent confirmation of the same water surface.
        summary["water_corroborated_share"] = None
        notes.append(
            f"The acquisitions are {gap_days:.1f} days apart (> {MAX_GAP_DAYS:.0f}). Water can change in that time, "
            "so agreement is NOT reported as corroboration and disagreement may be real change."
        )
    if om.get("_method") == "heuristic":
        notes.append("Optical cloud mask is heuristic (no provider mask); thin cloud may be missed.")
    return {
        "area_id": str(area.id),
        "optical": {"asset_id": str(opt.id), "sensor": opt.sensor, "acquired_at": opt.acquired_at.isoformat()},
        "sar": {"asset_id": str(sar.id), "sensor": sar.sensor, "acquired_at": sar.acquired_at.isoformat()},
        "gap_days": round(gap_days, 2),
        "comparability": "near_coincident" if comparable else "not_comparable",
        "summary_km2": summary,
        "states": STATES,
        "method": {
            "optical": f"MNDWI > {DEFAULT_T_MNDWI} on clear pixels",
            "sar": f"VV < {DEFAULT_T_VV_DB} dB after 5x5 despeckle",
            "fusion": "per-pixel states; only both-valid agreeing pixels are 'corroborated'; disagreements kept",
            "threshold_source": "fitted on Sen1Floods11 train split (S1 sigma0 GRD). Planetary Computer RTC gamma0 "
            "reads ~0.5-1.5 dB higher on flat terrain; open water stays far below the threshold.",
        },
        "measured_reliability": RELIABILITY,
        "notes": notes,
    }
