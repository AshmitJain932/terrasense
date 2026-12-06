"""TerraMind Verify: the end-to-end change verification pipeline for one Analysis.

Steps (each recorded in provenance.steps):
  validate inputs -> co-register -> normalise -> ensemble inference (prob + epistemic uncertainty) ->
  objects -> object features -> calibrated object verifier (model confidence) -> evidence quality ->
  temporal evidence (Temporal Earth Memory) -> SAR evidence -> alternative explanations -> assessment ->
  polygons + observations + temporal events -> artifacts + provenance (hashes, versions, config)
"""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import platform
import subprocess
import tempfile
import threading
from datetime import UTC, datetime, timedelta
from functools import lru_cache

import numpy as np
import rasterio
import torch
from geoalchemy2.shape import from_shape, to_shape
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import __version__
from ..ai.change import candidate_objects
from ..ai.data import S2_MODEL_BANDS, normalise_pair
from ..ai.evidence import (
    PolicyConfig,
    alternative_explanations,
    assess,
    evidence_quality,
    resolution_limit_reason,
    spectral_category,
)
from ..ai.inference import ChangeEnsemble, load_ensemble, sha256_file
from ..ai.sar import log_ratio_db, sar_object_evidence
from ..ai.temporal import object_temporal_evidence
from ..ai.verifier import ObjectVerifier, object_features
from ..config import REPO_ROOT, get_settings
from ..db.models import (
    Analysis,
    Area,
    ChangeObservation,
    EvidenceLevel,
    ImageryAsset,
    ModelVersion,
    SystemAssessment,
    TemporalEvent,
    TemporalSample,
)
from ..geo.grid import area_mask
from ..geo.quality import apply_shift, estimate_shift, spectral_indices
from ..geo.raster import write_grid_tiff
from ..geo.vector import polygonise_labels, to_lonlat
from ..storage import get_storage
from .ingest import load_asset, new_ref

log = logging.getLogger(__name__)
_model_lock = threading.Lock()


class AnalysisInputError(ValueError):
    pass


@lru_cache(maxsize=4)
def _load_models(change_dir: str, verifier_path: str) -> tuple[ChangeEnsemble, ObjectVerifier | None, dict]:
    ens = load_ensemble(change_dir)
    vp = pathlib.Path(verifier_path)
    ver = ObjectVerifier.load(vp) if vp.exists() else None
    if ver is not None and ver.meta.get("change_model") not in (None, ens.name):
        # A verifier is fitted to one change model's outputs; using it with another would be miscalibrated.
        log.warning(
            "verifier was fitted for change model %r but %r is loaded; verifier disabled",
            ver.meta.get("change_model"),
            ens.name,
        )
        ver = None
    vmeta = {
        "path": str(vp.relative_to(REPO_ROOT)) if vp.exists() and REPO_ROOT in vp.parents else str(vp),
        "sha256": sha256_file(vp) if vp.exists() else None,
    }
    return ens, ver, vmeta


def get_models():
    s = get_settings()
    with _model_lock:
        return _load_models(str(s.models_dir / s.change_model), str(s.models_dir / s.verifier_model / "verifier.json"))


def policy_from_card(ver: ObjectVerifier | None) -> PolicyConfig:
    cfg = PolicyConfig()
    if ver and ver.meta.get("policy"):
        for k, v in ver.meta["policy"].items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    return cfg


def register_model_version(db: Session, ens: ChangeEnsemble) -> ModelVersion:
    mv = db.execute(
        select(ModelVersion).where(ModelVersion.name == ens.name, ModelVersion.version_id == ens.version_id)
    ).scalar()
    if mv is None:
        mv = ModelVersion(
            name=ens.name,
            version_id=ens.version_id,
            kind="change_detection",
            architecture=ens.arch,
            card={k: v for k, v in ens.card.items() if k != "members"},
        )
        db.add(mv)
        db.flush()
    return mv


def code_version() -> str:
    try:
        sha = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        sha = ""
    return f"terramind {__version__}" + (f" (git {sha})" if sha else "")


def _hash_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _sun_elev(asset: ImageryAsset) -> float | None:
    v = (asset.meta or {}).get("stac", {}).get("view:sun_elevation")
    return float(v) if v is not None else None


def _primary_index(f: dict) -> str:
    return max([("NDVI", f["abs_dNDVI"]), ("NDBI", f["abs_dNDBI"]), ("MNDWI", f["abs_dMNDWI"])], key=lambda x: x[1])[0]


def _object_series(db: Session, area: Area, sensor: str, obj_masks: dict[int, np.ndarray], indices: dict[int, str]):
    """Per-object index time series from every stored optical asset of the same sensor in the area."""
    rows = db.execute(
        select(TemporalSample, ImageryAsset)
        .join(ImageryAsset, ImageryAsset.id == TemporalSample.asset_id)
        .where(TemporalSample.area_id == area.id, TemporalSample.sensor == sensor)
        .order_by(TemporalSample.acquired_at)
    ).all()
    series: dict[int, list[dict]] = {k: [] for k in obj_masks}
    for ts, asset in rows:
        if ts.valid_fraction < 0.2:
            continue
        try:
            bands, masks, _ = load_asset(asset)
        except Exception as e:  # noqa: BLE001 - a missing file must not abort verification
            log.warning("temporal memory: skipping asset %s (%s)", asset.id, str(e)[:200])
            continue
        if not all(b in bands for b in ("B02", "B03", "B04", "B08", "B11")):
            continue
        idx = spectral_indices(bands)
        bad = masks["nodata"] | masks["cloud"] | masks["shadow"]
        for k, om in obj_masks.items():
            n = om.sum()
            good = om & ~bad
            cf = float(good.sum() / max(n, 1))
            v = idx[indices[k]][good]
            series[k].append(
                {
                    "date": ts.acquired_at,
                    "value": float(np.nanmean(v)) if v.size else None,
                    "clear_frac": cf,
                    "asset_id": str(asset.id),
                }
            )
    return series, len(rows)


def run_analysis(db: Session, analysis: Analysis, progress=None) -> dict:
    steps: list[dict] = []

    def step(name, **kw):
        steps.append({"step": name, "at": datetime.now(UTC).isoformat(), **kw})
        if progress:
            progress(min(len(steps) / 12, 0.99), name)

    area = db.get(Area, analysis.area_id)
    before = db.get(ImageryAsset, analysis.before_asset_id)
    after = db.get(ImageryAsset, analysis.after_asset_id)
    for a, nm in ((before, "before"), (after, "after")):
        if a is None or a.area_id != area.id or a.org_id != analysis.org_id:
            raise AnalysisInputError(f"{nm} asset does not belong to this area")
        if a.sensor not in ("sentinel-2",) or not set(S2_MODEL_BANDS) <= set(a.band_names):
            raise AnalysisInputError(
                f"{nm} asset lacks the Sentinel-2 bands required by the change model "
                f"({', '.join(S2_MODEL_BANDS)}); sensor={a.sensor}"
            )
        if a.acquired_at is None:
            raise AnalysisInputError(f"{nm} asset has no acquisition time")
    if after.acquired_at <= before.acquired_at:
        raise AnalysisInputError("after image must be acquired later than before image")
    bb, mb, grid = load_asset(before)
    ba, ma, grid_a = load_asset(after)
    if grid.to_json() != grid_a.to_json():
        raise AnalysisInputError("assets are not on the same analysis grid")
    aoi = area_mask(grid, to_shape(area.geom))
    step("validate_inputs", before=str(before.id), after=str(after.id), grid=grid.to_json())

    # Co-registration (translation, phase correlation on gradient magnitude of NIR)
    valid_both = ~mb["nodata"] & ~ma["nodata"] & ~mb["cloud"] & ~ma["cloud"]
    sh = estimate_shift(bb["B08"], ba["B08"], valid_both)
    applied = False
    if sh["reliable"] and 0.25 <= np.hypot(sh["dx"], sh["dy"]) <= 3.0:
        for k in list(ba):
            ba[k] = apply_shift(ba[k], sh["dx"], sh["dy"])
        for k in ("nodata", "cloud", "shadow", "snow", "water"):
            ma[k] = apply_shift(ma[k].astype(np.float32), sh["dx"], sh["dy"]) > 0.5
        ma["nodata"] |= ~np.isfinite(ba["B08"])
        applied = True
    resid = estimate_shift(bb["B08"], ba["B08"], ~mb["nodata"] & ~ma["nodata"] & ~mb["cloud"] & ~ma["cloud"])
    registration = {
        "estimated_dx": round(sh["dx"], 3),
        "estimated_dy": round(sh["dy"], 3),
        "response": round(sh["response"], 3),
        "reliable": sh["reliable"],
        "applied": applied,
        "residual_px": round(float(np.hypot(resid["dx"], resid["dy"])), 3)
        if applied
        else round(float(np.hypot(sh["dx"], sh["dy"])), 3),
        "method": "phase correlation on NIR gradient magnitude (OpenCV), translation only",
    }
    step("coregister", **registration)

    valid = aoi & ~mb["nodata"] & ~ma["nodata"]
    if valid.sum() < 100:
        raise AnalysisInputError("fewer than 100 valid pixels shared by both images inside the area")
    A = np.stack([bb[b] for b in S2_MODEL_BANDS])
    B = np.stack([ba[b] for b in S2_MODEL_BANDS])
    clear = valid & ~mb["cloud"] & ~ma["cloud"] & ~mb["shadow"] & ~ma["shadow"]
    stats_mask = clear if clear.sum() > 200 else valid
    an, bn = normalise_pair(np.nan_to_num(A), np.nan_to_num(B), valid, stats_mask=stats_mask)
    an[:, ~valid] = 0
    bn[:, ~valid] = 0
    step("normalise", method="joint per-band median/IQR over clear pixels", clear_pixels=int(clear.sum()))

    ens, ver, vmeta = get_models()
    mv = register_model_version(db, ens)
    analysis.model_version_id = mv.id
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    pred = ens.predict(an, bn)
    for k in pred:
        pred[k][~valid] = 0
    step("inference", model=ens.name, version=ens.version_id, members=len(ens.members))

    det_thr = float((ver.meta.get("detection_threshold") if ver else None) or 0.5)
    min_px = int(analysis.config.get("min_object_pixels", 6))
    pool = (ver.meta.get("candidate_pool") if ver else None) or "model"
    labels, n, cva_only, cva_rel = candidate_objects(
        pred["prob"], det_thr, an, bn, valid & aoi, min_px, use_cva=pool == "model+cva"
    )
    step(
        "objects",
        detection_threshold=det_thr,
        min_pixels=min_px,
        n_objects=int(n),
        candidate_pool=pool,
        n_classical_only=int(cva_only.sum()),
    )

    idx_b, idx_a = spectral_indices(bb), spectral_indices(ba)
    cloud = mb["cloud"] | mb["shadow"] | ma["cloud"] | ma["shadow"]
    feats = object_features(labels, n, pred, idx_b, idx_a, an, bn, cloud, cva_rel, cva_only)
    if ver is not None:
        conf = ver.predict_proba(feats)
        conf_method = "object verifier (logistic regression, fit on held-out validation cities)"
    else:
        conf = np.array([f["p_mean"] for f in feats])
        conf_method = "UNCALIBRATED mean pixel probability (verifier model missing)"
    cfg = policy_from_card(ver)
    step("verifier", method=conf_method, policy=cfg.to_json())

    obj_masks = {f["label"]: labels == f["label"] for f in feats}
    temporal: dict[int, dict] = {}
    if analysis.config.get("use_temporal_memory", True) and feats:
        prim = {f["label"]: _primary_index(f) for f in feats}
        series, n_ts = _object_series(db, area, "sentinel-2", obj_masks, prim)
        for f in feats:
            temporal[f["label"]] = object_temporal_evidence(
                series[f["label"]], before.acquired_at, after.acquired_at, prim[f["label"]]
            )
        step("temporal_evidence", samples_in_memory=n_ts)
    else:
        step("temporal_evidence", skipped=True)

    sar_lr, sar_meta = None, None
    if analysis.sar_before_asset_id and analysis.sar_after_asset_id:
        sb_a = db.get(ImageryAsset, analysis.sar_before_asset_id)
        sa_a = db.get(ImageryAsset, analysis.sar_after_asset_id)
        for a, nm in ((sb_a, "SAR before"), (sa_a, "SAR after")):
            if a is None or a.area_id != area.id or a.sensor != "sentinel-1":
                raise AnalysisInputError(f"{nm} asset must be a Sentinel-1 asset of this area")
        sbb, _, _ = load_asset(sb_a)
        sab, _, _ = load_asset(sa_a)
        sar_lr = log_ratio_db(sbb["VV"], sab["VV"])

        def _geom(a):
            st = (a.meta or {}).get("stac", {})
            return {
                "date": a.acquired_at,
                "relative_orbit": st.get("sat:relative_orbit"),
                "orbit_state": st.get("sat:orbit_state"),
                "asset_id": str(a.id),
            }

        sar_meta = (_geom(sb_a), _geom(sa_a))
        step("sar_log_ratio", before=str(sb_a.id), after=str(sa_a.id))

    weather = None
    if analysis.config.get("use_weather_context", True):
        try:
            from ..providers.context import nasa_power_daily, precipitation_summary

            c = to_shape(area.geom).centroid
            w = nasa_power_daily(c.x, c.y, (before.acquired_at - timedelta(days=1)).date(), after.acquired_at.date())
            weather = precipitation_summary(w, before.acquired_at, after.acquired_at)
            step("weather_context", **weather)
        except Exception as e:  # noqa: BLE001 - context data is optional
            step("weather_context", unavailable=str(e)[:200])

    polys = polygonise_labels(labels, n, grid)
    sun_diff = None
    if _sun_elev(before) is not None and _sun_elev(after) is not None:
        sun_diff = abs(_sun_elev(before) - _sun_elev(after))
    platforms = tuple(p for p in (before.platform, after.platform) if p)

    # remove previous observations of this analysis (re-run) so results are reproducible, not duplicated
    for o in db.execute(select(ChangeObservation).where(ChangeObservation.analysis_id == analysis.id)).scalars():
        db.delete(o)
    db.flush()

    counts: dict[str, int] = {}
    fingerprint = []
    for f, mc in zip(feats, conf):
        k = f["label"]
        om = obj_masks[k]
        eq = evidence_quality(om, mb, ma, registration, sun_diff)
        cat = spectral_category(f)
        tev = temporal.get(k)
        sev = None
        if sar_lr is not None:
            sev = sar_object_evidence(
                om, sar_lr, cat, sar_meta[0], sar_meta[1], before.acquired_at, after.acquired_at, aoi
            )
        alts = alternative_explanations(f, eq, before.acquired_at, after.acquired_at, cfg, tev, platforms)
        status, reasons = assess(float(mc), eq, alts, tev, sev, cfg)
        small = resolution_limit_reason(int(f["area_px"]), float(grid.res))
        if small:
            reasons = [*reasons, small]
        if f.get("cva_only"):
            reasons = [
                *reasons,
                "proposed by the classical change-vector detector, not by the change model (model mean "
                f"probability {f['p_mean']:.2f}); confidence comes from the object verifier",
            ]
        counts[status] = counts.get(status, 0) + 1
        poly = to_lonlat(polys[k], grid.crs)
        evidence_assets = (
            [str(before.id), str(after.id)]
            + ([s["asset_id"] for s in sar_meta] if sar_meta else [])
            + [p["asset_id"] for p in (tev or {}).get("post_observations", []) if p.get("asset_id")]
        )
        obs = ChangeObservation(
            org_id=analysis.org_id,
            project_id=analysis.project_id,
            area_id=area.id,
            analysis_id=analysis.id,
            ref=new_ref(),
            geom=from_shape(poly, srid=4326),
            area_m2=float(f["area_px"] * grid.res**2),
            category=cat,
            before_date=before.acquired_at,
            after_date=after.acquired_at,
            model_confidence=round(float(mc), 4),
            pixel_probability_mean=round(f["p_mean"], 4),
            epistemic_uncertainty=round(f["mi_mean"], 5),
            evidence_quality=eq["score"],
            evidence_level=EvidenceLevel(eq["level"]),
            quality_breakdown=eq["breakdown"],
            system_assessment=SystemAssessment(status),
            assessment_reasons=reasons,
            alternative_explanations=alts,
            temporal_evidence=tev or {"status": "not_evaluated"},
            sensor_evidence=sev or {"agreement": "not_available", "reason": "no SAR pair supplied"},
            spectral_evidence={
                k2: round(f[k2], 4)
                for k2 in ("dNDVI", "dNDBI", "dMNDWI", "dBRIGHT", "spec_mag", "edge_frac", "compactness", "area_px")
            },
            evidence_assets=evidence_assets,
        )
        db.add(obs)
        db.flush()
        if tev and tev.get("status") in (
            "persistent",
            "transient",
            "undetermined",
            "not_diagnostic",
            "insufficient_data",
        ):
            db.add(
                TemporalEvent(
                    org_id=analysis.org_id,
                    area_id=area.id,
                    observation_id=obs.id,
                    event_type=cat,
                    status=tev["status"],
                    first_seen=after.acquired_at,
                    last_checked=datetime.fromisoformat(tev["post_observations"][-1]["date"])
                    if tev.get("post_observations")
                    else None,
                    details={
                        "index": tev.get("index"),
                        "n_post": tev.get("n_post"),
                        "n_anomalous": tev.get("n_anomalous"),
                    },
                )
            )
        fingerprint.append(
            [round(poly.centroid.x, 6), round(poly.centroid.y, 6), round(float(mc), 4), eq["score"], status]
        )
    step("observations", counts=counts)

    # Artifacts: probability + uncertainty rasters
    st = get_storage()
    arts = {}
    with tempfile.TemporaryDirectory() as td:
        for name, arr in (("probability", pred["prob"]), ("epistemic_uncertainty", pred["mutual_info"])):
            out = np.where(valid, arr, np.nan).astype(np.float32)
            p = pathlib.Path(td) / f"{name}.tif"
            write_grid_tiff(p, out, grid, [name])
            uri, sha, _ = st.put_file(p, st.new_key(analysis.org_id, "analysis", ".tif"), move=True)
            arts[name] = {"uri": uri, "sha256": sha}
    analysis.artifacts = arts

    output_hash = _hash_json(sorted(fingerprint))
    analysis.summary = {
        "n_objects": int(n),
        "assessment_counts": counts,
        "detection_threshold": det_thr,
        "valid_fraction": float(valid.sum() / max(aoi.sum(), 1)),
        "clear_fraction_both": float(clear.sum() / max(aoi.sum(), 1)),
        "registration": registration,
        "weather": weather,
        "model_confidence_method": conf_method,
        "before_date": before.acquired_at.isoformat(),
        "after_date": after.acquired_at.isoformat(),
    }
    analysis.provenance = {
        "inputs": [
            {
                "role": r,
                "asset_id": str(a.id),
                "sha256": a.sha256,
                "provider": a.provider,
                "collection": a.collection,
                "external_id": a.external_id,
                "acquired_at": a.acquired_at.isoformat(),
                "source_href": a.source_href,
            }
            for r, a in (("before", before), ("after", after))
        ],
        "model": {
            "name": ens.name,
            "version_id": ens.version_id,
            "architecture": ens.arch,
            "member_sha256": ens.member_hashes,
            "temperature": ens.temperature,
            "bias": ens.bias,
        },
        "verifier": {**vmeta, "method": conf_method},
        "policy": cfg.to_json(),
        "config": analysis.config,
        "config_hash": analysis.config_hash,
        "code_version": code_version(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "rasterio": rasterio.__version__,
            "gdal": rasterio.__gdal_version__,
            "numpy": np.__version__,
        },
        "steps": steps,
        "output_fingerprint_sha256": output_hash,
    }
    return analysis.summary


def config_hash(cfg: dict) -> str:
    return _hash_json(cfg)
