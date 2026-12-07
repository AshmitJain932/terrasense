"""Traceable PDF reports for an analysis (reportlab). Every number in the report is read from stored records."""

from __future__ import annotations

import io
import json
import logging
import uuid
from datetime import UTC, datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from geoalchemy2.shape import to_shape  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from ..ai.evidence import ABSTAIN_TEXT  # noqa: E402
from ..db.models import (  # noqa: E402
    Analysis,
    Area,
    ChangeObservation,
    ImageryAsset,
    Project,
    Report,
    VerificationRecord,
)
from ..geo.grid import to_crs  # noqa: E402
from ..geo.render import stretch  # noqa: E402
from ..pipeline.ingest import load_asset  # noqa: E402
from ..storage import get_storage  # noqa: E402

log = logging.getLogger(__name__)

ASSESS_COLOURS = {
    "supported": "#2b8a3e",
    "corroborated": "#1c7ed6",
    "contradicted": "#c92a2a",
    "insufficient_evidence": "#f59f00",
    "likely_false_positive": "#868e96",
}


def _esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _map_png(asset: ImageryAsset, obs: list[ChangeObservation], title: str) -> bytes:
    bands, masks, grid = load_asset(asset)
    valid = ~masks["nodata"]
    rgb = np.stack([stretch(bands[b], valid=valid) for b in ("B04", "B03", "B02")], -1)
    rgb = np.nan_to_num(rgb)
    l, b, r, t = grid.bounds
    fig, ax = plt.subplots(figsize=(6.4, 6.4 * grid.height / grid.width if grid.width else 6.4), dpi=150)
    ax.imshow(rgb, extent=(l, r, b, t))
    for o in obs:
        g = to_crs(to_shape(o.geom), 4326, grid.crs)
        xs, ys = g.exterior.xy
        ax.plot(xs, ys, color=ASSESS_COLOURS.get(o.system_assessment.value, "white"), lw=1.2)
        if o.model_confidence >= 0.5:
            ax.annotate(o.ref[-4:], (g.centroid.x, g.centroid.y), color="white", fontsize=5)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel(f"Easting (m, {grid.crs})", fontsize=6)
    ax.set_ylabel("Northing (m)", fontsize=6)
    ax.tick_params(labelsize=5)
    for k, c in ASSESS_COLOURS.items():
        ax.plot([], [], color=c, label=k.replace("_", " "))
    ax.legend(fontsize=5, loc="lower right", framealpha=0.7)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def build_pdf(db: Session, an: Analysis, title: str) -> bytes:
    area = db.get(Area, an.area_id)
    project = db.get(Project, an.project_id)
    before = db.get(ImageryAsset, an.before_asset_id)
    after = db.get(ImageryAsset, an.after_asset_id)
    obs = (
        db.execute(
            select(ChangeObservation)
            .where(ChangeObservation.analysis_id == an.id)
            .order_by(ChangeObservation.model_confidence.desc())
        )
        .scalars()
        .all()
    )
    ss = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=ss["BodyText"], fontSize=7.5, leading=9.5)
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9, leading=12)
    h2 = ss["Heading2"]
    story = [
        Paragraph(_esc(title), ss["Title"]),
        Paragraph(
            f"Project: {_esc(project.name)} · Area: {_esc(area.name)} ({area.area_km2:.2f} km²) · "
            f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} · Analysis {an.id}",
            small,
        ),
        Spacer(1, 4 * mm),
    ]
    s = an.summary or {}
    counts = s.get("assessment_counts", {})
    story += [
        Paragraph("1. Summary", h2),
        Paragraph(
            f"Comparison of Sentinel-2 imagery acquired {before.acquired_at.date()} and {after.acquired_at.date()}. "
            f"{len(obs)} change object(s) were detected and individually assessed. System assessments: "
            + ", ".join(f"{k.replace('_', ' ')} = {v}" for k, v in sorted(counts.items()))
            + ". "
            f"Shared clear-sky fraction of the area: {s.get('clear_fraction_both', 0):.0%}.",
            body,
        ),
        Paragraph(
            "<b>How to read this report.</b> Each observation carries three separate measures that must not be "
            "combined: <i>model confidence</i> (calibrated probability from the object verifier that the detected "
            "object is a real surface change of the kind seen in training data - not the probability that a specific "
            "event occurred), <i>evidence quality</i> (measured quality of the pixels behind the object: clouds, "
            "shadows, gaps, registration) and <i>verification status</i> (automated assessment plus human review). "
            f'Where the system abstains it states: "{ABSTAIN_TEXT}"',
            small,
        ),
        Spacer(1, 3 * mm),
    ]
    try:
        story += [
            Image(
                io.BytesIO(_map_png(after, obs, f"After image {after.acquired_at.date()} with change objects")),
                width=150 * mm,
                height=150 * mm * after.height / max(after.width, 1),
            ),
            Spacer(1, 2 * mm),
        ]
    except Exception as e:  # noqa: BLE001 - the report must still be produced if rendering fails
        story.append(Paragraph(f"Map rendering unavailable: {_esc(e)}", small))

    story.append(Paragraph("2. Imagery sources", h2))
    rows = [["Role", "Collection / provider", "Scene id", "Acquired (UTC)", "Clear frac.", "SHA-256 (stored raster)"]]
    for role, a in (("before", before), ("after", after)):
        rows.append(
            [
                role,
                f"{a.collection} / {a.provider}",
                Paragraph(_esc(a.external_id or "upload"), small),
                a.acquired_at.strftime("%Y-%m-%d %H:%M"),
                f"{(a.clear_fraction or 0):.2f}",
                Paragraph(a.sha256[:32] + "…", small),
            ]
        )
    for k in ("sar_before_asset_id", "sar_after_asset_id"):
        aid = getattr(an, k)
        if aid:
            a = db.get(ImageryAsset, aid)
            rows.append(
                [
                    k.replace("_asset_id", "").replace("_", " "),
                    f"{a.collection} / {a.provider}",
                    Paragraph(_esc(a.external_id), small),
                    a.acquired_at.strftime("%Y-%m-%d %H:%M"),
                    "n/a (SAR)",
                    Paragraph(a.sha256[:32] + "…", small),
                ]
            )
    story += [
        _table(rows, [18 * mm, 32 * mm, 50 * mm, 26 * mm, 16 * mm, 40 * mm]),
        Paragraph(
            "Contains modified Copernicus Sentinel data. Imagery accessed via Element84 Earth Search / "
            "Microsoft Planetary Computer.",
            small,
        ),
    ]
    reg = s.get("registration", {})
    story.append(
        Paragraph(
            f"Co-registration: estimated shift ({reg.get('estimated_dx')}, {reg.get('estimated_dy')}) px, "
            f"applied={reg.get('applied')}, residual {reg.get('residual_px')} px, reliable={reg.get('reliable')}.",
            small,
        )
    )
    if s.get("weather"):
        w = s["weather"]
        story.append(
            Paragraph(
                f"Context (not evidence of change): {w['total_mm_between_dates']} mm precipitation between "
                f"the dates ({_esc(w['source'])}).",
                small,
            )
        )

    story += [Paragraph("3. Detected changes", h2)]
    rows = [
        ["Ref", "Category (spectral)", "Area m²", "Model conf.", "Evidence", "Assessment", "Temporal", "SAR", "Review"]
    ]
    for o in obs[:60]:
        rows.append(
            [
                o.ref,
                Paragraph(o.category.replace("_", " "), small),
                f"{o.area_m2:,.0f}",
                f"{o.model_confidence:.2f}",
                f"{o.evidence_level.value} ({o.evidence_quality:.2f})",
                Paragraph(o.system_assessment.value.replace("_", " "), small),
                (o.temporal_evidence or {}).get("status", "-"),
                (o.sensor_evidence or {}).get("agreement", "-"),
                o.review_status.value,
            ]
        )
    story.append(_table(rows, [20 * mm, 30 * mm, 15 * mm, 14 * mm, 22 * mm, 24 * mm, 20 * mm, 18 * mm, 18 * mm]))
    if len(obs) > 60:
        story.append(
            Paragraph(
                f"{len(obs) - 60} further lower-confidence observations omitted from this table; "
                "all are available via the API.",
                small,
            )
        )

    story += [PageBreak(), Paragraph("4. Evidence for the leading observations", h2)]
    for o in obs[:12]:
        hist = (
            db.execute(
                select(VerificationRecord)
                .where(VerificationRecord.observation_id == o.id)
                .order_by(VerificationRecord.created_at)
            )
            .scalars()
            .all()
        )
        c = to_shape(o.geom).centroid
        parts = [
            f"<b>{o.ref}</b> — {o.category.replace('_', ' ')}, {o.area_m2:,.0f} m², centroid {c.y:.5f}°N {c.x:.5f}°E",
            f"Model confidence {o.model_confidence:.2f} (mean pixel probability {o.pixel_probability_mean:.2f}, "
            f"epistemic uncertainty {o.epistemic_uncertainty:.4f} nats). Evidence quality {o.evidence_level.value} "
            f"({o.evidence_quality:.2f}). Assessment: <b>{o.system_assessment.value}</b>.",
            "Reasons: " + _esc("; ".join(o.assessment_reasons)),
        ]
        if o.alternative_explanations:
            parts.append(
                "Alternative explanations: "
                + _esc(
                    "; ".join(
                        f"{a['code']} (strength {a['strength']}): {a['evidence']}" for a in o.alternative_explanations
                    )
                )
            )
        te = o.temporal_evidence or {}
        if te.get("status") not in (None, "not_evaluated"):
            parts.append(
                f"Temporal evidence ({_esc(te.get('method', ''))}): {te.get('status')}; baseline n={te.get('n_baseline')}, "
                f"later observations n={te.get('n_post')}"
                + (f", after-date z={te.get('after_date_z')}" if "after_date_z" in te else "")
                + (f". {_esc(te['reason'])}" if te.get("reason") else "")
            )
        se = o.sensor_evidence or {}
        if se.get("agreement") not in (None, "not_available"):
            parts.append(f"SAR evidence: {se.get('agreement')} — {_esc(se.get('reason', ''))}")
        parts.append(
            "Human review: "
            + (
                "; ".join(
                    f"{h.created_at.date()} {h.previous_status.value}→{h.decision.value}"
                    + (f" ({_esc(h.comment[:200])})" if h.comment else "")
                    for h in hist
                )
                if hist
                else "not yet reviewed"
            )
        )
        story.append(KeepTogether([Paragraph(p, small) for p in parts] + [Spacer(1, 2.5 * mm)]))

    prov = an.provenance or {}
    story += [Paragraph("5. Limitations", h2)]
    lim: list[str] = []
    from ..pipeline.verify import get_models

    try:
        ens, _, _ = get_models()
        lim = list(ens.card.get("limitations", []))
    except Exception as e:  # noqa: BLE001 - the report must still render without model files
        log.warning("report: model card unavailable (%s)", str(e)[:200])
    lim += [
        "Change categories describe spectral behaviour; they do not identify land use, ownership or intent.",
        "Cloud/shadow masks come from the provider scene classification (or, for uploads without one, a heuristic mask with low recall) and can miss thin cloud and haze.",
        "Temporal and SAR corroboration are only as complete as the imagery in the Temporal Earth Memory.",
        "Calibration was measured on the OSCD benchmark cities; reliability elsewhere may differ (see benchmark report).",
    ]
    story += [Paragraph("• " + _esc(x), small) for x in lim]
    story += [
        Paragraph("6. Provenance", h2),
        Paragraph(
            f"Model {prov.get('model', {}).get('name')} version {prov.get('model', {}).get('version_id')} "
            f"({prov.get('model', {}).get('architecture')}); verifier sha256 {str(prov.get('verifier', {}).get('sha256'))[:16]}…; "
            f"config hash {an.config_hash[:16]}…; code {prov.get('code_version')}; output fingerprint "
            f"{str(prov.get('output_fingerprint_sha256'))[:16]}…. Environment: {_esc(json.dumps(prov.get('environment', {})))}",
            small,
        ),
    ]
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=title,
        author="TerraMind Verify",
    )
    doc.build(story)
    return buf.getvalue()


def _table(rows, widths):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2933")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd2d9")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")]),
            ]
        )
    )
    return t


def generate_report(db: Session, analysis_id: uuid.UUID, user_id, title: str | None = None) -> Report:
    an = db.get(Analysis, analysis_id)
    if an is None or an.status.value != "succeeded":
        raise ValueError("analysis not found or not finished")
    area = db.get(Area, an.area_id)
    title = title or f"TerraMind Verify report — {area.name}"
    pdf = build_pdf(db, an, title)
    st = get_storage()
    uri, sha, _ = st.put_bytes(pdf, st.new_key(an.org_id, "reports", ".pdf"))
    rep = Report(
        org_id=an.org_id,
        project_id=an.project_id,
        analysis_id=an.id,
        title=title,
        storage_uri=uri,
        sha256=sha,
        params={"analysis_id": str(an.id)},
        created_by=user_id,
    )
    db.add(rep)
    db.flush()
    return rep
