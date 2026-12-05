"""Geospatial intelligence assistant with grounded, citation-checked answers.

Two modes, same tools and same output contract:
  * deterministic (default, no external service): intent rules -> structured DB queries -> templated answer
  * llm (optional, when TERRAMIND_ANTHROPIC_API_KEY is configured): Claude chooses the same tools in a manual
    tool-use loop; every observation reference in its answer is checked against the tool results it actually
    received. If any reference cannot be verified, the LLM answer is discarded and the deterministic answer
    is returned with a warning, so a fabricated observation never reaches the user.

All tools run with the caller's organisation id (tenant isolation is enforced here, not by the model).
Answers separate MEASURED facts (stored values) from INTERPRETATION (model/policy output).
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime

from geoalchemy2.shape import to_shape
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db.models import (
    Analysis,
    Area,
    ChangeObservation,
    EvidenceLevel,
    ImageryAsset,
    Project,
    ReviewStatus,
    SystemAssessment,
    TemporalEvent,
    TemporalSample,
)

log = logging.getLogger(__name__)
REF_RE = re.compile(r"OBS-[0-9A-F]{8}")
MAX_ROWS = 25


# ----------------------------------------------------------------------------------------------- tools
def _obs_brief(o: ChangeObservation) -> dict:
    c = to_shape(o.geom).centroid
    return {
        "ref": o.ref,
        "id": str(o.id),
        "area_id": str(o.area_id),
        "category": o.category,
        "area_m2": round(o.area_m2),
        "before_date": o.before_date.date().isoformat(),
        "after_date": o.after_date.date().isoformat(),
        "model_confidence": o.model_confidence,
        "evidence_quality": o.evidence_quality,
        "evidence_level": o.evidence_level.value,
        "system_assessment": o.system_assessment.value,
        "review_status": o.review_status.value,
        "temporal_status": (o.temporal_evidence or {}).get("status"),
        "sar_agreement": (o.sensor_evidence or {}).get("agreement"),
        "top_alternative": (o.alternative_explanations or [{}])[0].get("code") if o.alternative_explanations else None,
        "centroid": [round(c.x, 6), round(c.y, 6)],
    }


class Tools:
    def __init__(self, db: Session, org_id: uuid.UUID, project_id: uuid.UUID | None, area_id: uuid.UUID | None):
        self.db, self.org_id, self.project_id, self.area_id = db, org_id, project_id, area_id
        self.seen: dict[str, dict] = {}  # every observation returned by any tool call (for citation checking)

    def _scope(self, q):
        q = q.where(ChangeObservation.org_id == self.org_id)
        if self.project_id:
            q = q.where(ChangeObservation.project_id == self.project_id)
        if self.area_id:
            q = q.where(ChangeObservation.area_id == self.area_id)
        return q

    def _record(self, rows):
        out = [_obs_brief(o) for o in rows]
        for r in out:
            self.seen[r["ref"]] = r
        return out

    def query_observations(
        self,
        category: str | None = None,
        assessment: str | None = None,
        review_status: str | None = None,
        evidence_level: str | None = None,
        min_confidence: float | None = None,
        max_confidence: float | None = None,
        temporal_status: str | None = None,
        after: str | None = None,
        before: str | None = None,
        order: str = "confidence_desc",
        limit: int = MAX_ROWS,
    ) -> dict:
        q = self._scope(select(ChangeObservation))
        if category:
            q = q.where(ChangeObservation.category == category)
        if assessment:
            q = q.where(ChangeObservation.system_assessment == SystemAssessment(assessment))
        if review_status:
            q = q.where(ChangeObservation.review_status == ReviewStatus(review_status))
        if evidence_level:
            q = q.where(ChangeObservation.evidence_level == EvidenceLevel(evidence_level))
        if min_confidence is not None:
            q = q.where(ChangeObservation.model_confidence >= float(min_confidence))
        if max_confidence is not None:
            q = q.where(ChangeObservation.model_confidence <= float(max_confidence))
        if temporal_status:
            q = q.where(ChangeObservation.temporal_evidence["status"].astext == temporal_status)
        if after:
            q = q.where(ChangeObservation.after_date >= datetime.fromisoformat(after))
        if before:
            q = q.where(ChangeObservation.after_date <= datetime.fromisoformat(before))
        total = self.db.execute(select(func.count()).select_from(q.subquery())).scalar()
        ordering = {
            "confidence_desc": ChangeObservation.model_confidence.desc(),
            "confidence_asc": ChangeObservation.model_confidence.asc(),
            "area_desc": ChangeObservation.area_m2.desc(),
            "date_desc": ChangeObservation.after_date.desc(),
        }
        rows = (
            self.db.execute(
                q.order_by(ordering.get(order, ordering["confidence_desc"])).limit(min(int(limit), MAX_ROWS))
            )
            .scalars()
            .all()
        )
        return {"total_matching": total, "returned": len(rows), "observations": self._record(rows)}

    def get_observation(self, ref: str) -> dict:
        o = self.db.execute(self._scope(select(ChangeObservation).where(ChangeObservation.ref == ref))).scalar()
        if o is None:
            return {"error": f"no observation {ref} in scope"}
        b = self._record([o])[0]
        return {
            **b,
            "assessment_reasons": o.assessment_reasons,
            "alternative_explanations": o.alternative_explanations,
            "quality_breakdown": o.quality_breakdown,
            "temporal_evidence": {k: v for k, v in (o.temporal_evidence or {}).items() if k != "post_observations"},
            "sensor_evidence": o.sensor_evidence,
            "spectral_evidence": o.spectral_evidence,
        }

    def summary_statistics(self) -> dict:
        base = self._scope(select(ChangeObservation)).subquery()

        def grp(col):
            return {
                str(k.value if hasattr(k, "value") else k): v
                for k, v in self.db.execute(
                    select(getattr(base.c, col), func.count()).group_by(getattr(base.c, col))
                ).all()
            }

        tot = self.db.execute(select(func.count(), func.coalesce(func.sum(base.c.area_m2), 0)).select_from(base)).one()
        dates = self.db.execute(
            select(func.min(base.c.before_date), func.max(base.c.after_date)).select_from(base)
        ).one()
        return {
            "observations": tot[0],
            "total_area_m2": round(float(tot[1])),
            "by_category": grp("category"),
            "by_system_assessment": grp("system_assessment"),
            "by_review_status": grp("review_status"),
            "by_evidence_level": grp("evidence_level"),
            "period": [
                dates[0].date().isoformat() if dates[0] else None,
                dates[1].date().isoformat() if dates[1] else None,
            ],
        }

    def imagery_inventory(self) -> dict:
        q = select(
            ImageryAsset.sensor,
            func.count(),
            func.min(ImageryAsset.acquired_at),
            func.max(ImageryAsset.acquired_at),
            func.avg(ImageryAsset.clear_fraction),
        ).where(ImageryAsset.org_id == self.org_id)
        if self.area_id:
            q = q.where(ImageryAsset.area_id == self.area_id)
        elif self.project_id:
            q = q.where(ImageryAsset.project_id == self.project_id)
        rows = self.db.execute(q.group_by(ImageryAsset.sensor)).all()
        return {
            "sensors": [
                {
                    "sensor": s,
                    "assets": n,
                    "first": a.date().isoformat() if a else None,
                    "last": b.date().isoformat() if b else None,
                    "mean_clear_fraction": round(float(c or 0), 3),
                }
                for s, n, a, b, c in rows
            ]
        }

    def list_areas(self) -> dict:
        q = select(Area, Project).join(Project, Project.id == Area.project_id).where(Area.org_id == self.org_id)
        if self.project_id:
            q = q.where(Area.project_id == self.project_id)
        return {
            "areas": [
                {"area_id": str(a.id), "name": a.name, "project": p.name, "area_km2": a.area_km2}
                for a, p in self.db.execute(q).all()
            ]
        }

    def area_timeline(self, area_id: str | None = None) -> dict:
        aid = uuid.UUID(area_id) if area_id else self.area_id
        if aid is None:
            return {"error": "area_id required"}
        a = self.db.get(Area, aid)
        if a is None or a.org_id != self.org_id:
            return {"error": "area not found"}
        rows = (
            self.db.execute(
                select(TemporalSample).where(TemporalSample.area_id == aid).order_by(TemporalSample.acquired_at)
            )
            .scalars()
            .all()
        )
        ev = self.db.execute(select(TemporalEvent).where(TemporalEvent.area_id == aid)).scalars().all()
        usable = [r for r in rows if r.usable]
        return {
            "area": a.name,
            "acquisitions": len(rows),
            "usable_acquisitions": len(usable),
            "first": rows[0].acquired_at.date().isoformat() if rows else None,
            "last": rows[-1].acquired_at.date().isoformat() if rows else None,
            "events_by_status": {s: sum(1 for e in ev if e.status == s) for s in {e.status for e in ev}},
        }

    def compare_dates(self, date_a: str, date_b: str) -> dict:
        """Analyses whose before/after acquisitions fall between the two dates (inclusive)."""
        da, dbb = sorted([datetime.fromisoformat(date_a), datetime.fromisoformat(date_b)])
        q = self._scope(select(ChangeObservation)).where(
            func.date(ChangeObservation.before_date) >= da.date(), func.date(ChangeObservation.after_date) <= dbb.date()
        )
        rows = self.db.execute(q.order_by(ChangeObservation.model_confidence.desc()).limit(MAX_ROWS)).scalars().all()
        n_an = self.db.execute(
            select(func.count())
            .select_from(Analysis)
            .where(Analysis.org_id == self.org_id, Analysis.id.in_({o.analysis_id for o in rows} or {uuid.uuid4()}))
        ).scalar()
        return {
            "window": [da.date().isoformat(), dbb.date().isoformat()],
            "analyses": n_an,
            "observations": self._record(rows),
        }

    def call(self, name: str, args: dict) -> dict:
        fn = TOOL_IMPL.get(name)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(self, **args)
        except (TypeError, ValueError) as e:
            return {"error": f"invalid arguments: {e}"}


TOOL_IMPL = {
    "query_observations": Tools.query_observations,
    "get_observation": Tools.get_observation,
    "summary_statistics": Tools.summary_statistics,
    "imagery_inventory": Tools.imagery_inventory,
    "list_areas": Tools.list_areas,
    "area_timeline": Tools.area_timeline,
    "compare_dates": Tools.compare_dates,
}

_NULLABLE_STR = {"type": ["string", "null"]}
_NULLABLE_NUM = {"type": ["number", "null"]}
TOOL_SPECS = [
    {
        "name": "query_observations",
        "description": "Filter stored change observations. Returns refs (OBS-XXXXXXXX) "
        "and stored values only. Enums: category in vegetation_to_built_or_bare, built_or_bare_increase, vegetation_loss, "
        "vegetation_gain, water_increase, water_decrease, surface_change; assessment in supported, corroborated, contradicted, "
        "insufficient_evidence, likely_false_positive; review_status in pending, approved, rejected, inconclusive, "
        "needs_more_evidence; evidence_level in high, medium, low, unusable; temporal_status in persistent, transient, "
        "undetermined, not_diagnostic, insufficient_data. Dates ISO 8601.",
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "category": _NULLABLE_STR,
                "assessment": _NULLABLE_STR,
                "review_status": _NULLABLE_STR,
                "evidence_level": _NULLABLE_STR,
                "min_confidence": _NULLABLE_NUM,
                "max_confidence": _NULLABLE_NUM,
                "temporal_status": _NULLABLE_STR,
                "after": _NULLABLE_STR,
                "before": _NULLABLE_STR,
                "order": {"type": "string", "enum": ["confidence_desc", "confidence_asc", "area_desc", "date_desc"]},
            },
            "required": [
                "category",
                "assessment",
                "review_status",
                "evidence_level",
                "min_confidence",
                "max_confidence",
                "temporal_status",
                "after",
                "before",
                "order",
            ],
        },
    },
    {
        "name": "get_observation",
        "description": "Full evidence record of one observation by its ref.",
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"ref": {"type": "string"}},
            "required": ["ref"],
        },
    },
    {
        "name": "summary_statistics",
        "description": "Counts of observations by category, assessment, review status and evidence level.",
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {}, "required": []},
    },
    {
        "name": "imagery_inventory",
        "description": "Imagery available per sensor: counts, date range, mean clear fraction.",
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {}, "required": []},
    },
    {
        "name": "list_areas",
        "description": "Areas of interest in scope.",
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {}, "required": []},
    },
    {
        "name": "area_timeline",
        "description": "Temporal Earth Memory summary for an area (acquisitions, usable ones, event statuses).",
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"area_id": _NULLABLE_STR},
            "required": ["area_id"],
        },
    },
    {
        "name": "compare_dates",
        "description": "Observations from analyses whose before and after dates fall within [date_a, date_b].",
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"date_a": {"type": "string"}, "date_b": {"type": "string"}},
            "required": ["date_a", "date_b"],
        },
    },
]


# ----------------------------------------------------------------------------------- deterministic mode
DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def _fmt(o: dict) -> str:
    extra = []
    if o.get("temporal_status") and o["temporal_status"] not in ("not_evaluated", None):
        extra.append(f"temporal: {o['temporal_status']}")
    if o.get("sar_agreement") and o["sar_agreement"] != "not_available":
        extra.append(f"SAR: {o['sar_agreement']}")
    if o.get("top_alternative"):
        extra.append(f"alt. explanation: {o['top_alternative']}")
    return (
        f"[{o['ref']}] {o['category'].replace('_', ' ')}, {o['area_m2']:,} m², {o['before_date']} → {o['after_date']}; "
        f"model confidence {o['model_confidence']:.2f}, evidence quality {o['evidence_level']} "
        f"({o['evidence_quality']:.2f}), system assessment: {o['system_assessment']}, review: {o['review_status']}"
        + (f" ({'; '.join(extra)})" if extra else "")
    )


def deterministic_answer(t: Tools, question: str) -> dict:
    q = question.lower()
    measured, interp, calls = [], [], []

    def run(name, **kw):
        calls.append({"tool": name, "args": kw})
        return t.call(name, kw)

    dates = DATE_RE.findall(question)
    if len(dates) >= 2 or "compare" in q and dates:
        r = run("compare_dates", date_a=dates[0], date_b=dates[-1] if len(dates) > 1 else dates[0])
        head = f"Between {r['window'][0]} and {r['window'][1]}, {len(r['observations'])} stored observation(s) from {r['analyses']} analysis run(s):"
        obs = r["observations"]
    elif any(w in q for w in ("low confidence", "uncertain", "unreliable", "low-confidence")):
        r = run("query_observations", max_confidence=0.5, order="confidence_asc")
        head = f"{r['total_matching']} observation(s) have model confidence ≤ 0.50 (showing {r['returned']}):"
        obs = r["observations"]
    elif any(
        w in q
        for w in (
            "manual verification",
            "require review",
            "need review",
            "requires review",
            "verification queue",
            "pending",
            "manual",
        )
    ):
        r = run("query_observations", review_status="pending", order="confidence_desc")
        head = f"{r['total_matching']} observation(s) await human review (showing {r['returned']}):"
        obs = r["observations"]
    elif any(w in q for w in ("abstain", "insufficient evidence", "inconclusive")):
        r = run("query_observations", assessment="insufficient_evidence")
        head = f'The system abstained on {r["total_matching"]} observation(s) ("Insufficient evidence for a reliable conclusion."):'
        obs = r["observations"]
    elif any(w in q for w in ("flood", "water", "inundat")):
        persistent = "persist" in q
        r = run("query_observations", category="water_increase", temporal_status="persistent" if persistent else None)
        head = (
            f"{r['total_matching']} {'persistent ' if persistent else ''}water-increase observation(s) "
            f"(spectral signature consistent with new open water; showing {r['returned']}):"
        )
        obs = r["observations"]
    elif any(w in q for w in ("persist", "permanent", "lasting")):
        r = run("query_observations", temporal_status="persistent")
        head = f"{r['total_matching']} observation(s) were confirmed persistent by later acquisitions:"
        obs = r["observations"]
    elif any(w in q for w in ("infrastructure", "construction", "built", "building", "road", "urban")):
        r1 = run("query_observations", category="vegetation_to_built_or_bare")
        r2 = run("query_observations", category="built_or_bare_increase")
        obs = sorted(r1["observations"] + r2["observations"], key=lambda o: -o["model_confidence"])[:MAX_ROWS]
        head = (
            f"{r1['total_matching'] + r2['total_matching']} observation(s) show a built-up/bare-surface spectral increase "
            f"(the category describes reflectance change, not confirmed construction):"
        )
    elif any(w in q for w in ("imagery", "data available", "sensor", "coverage", "acquisition")):
        r = run("imagery_inventory")
        lines = [
            f"{s['sensor']}: {s['assets']} asset(s) {s['first']} → {s['last']}, mean clear fraction {s['mean_clear_fraction']:.2f}"
            for s in r["sensors"]
        ] or ["No imagery has been ingested in this scope."]
        return {
            "answer": "Imagery inventory (measured):\n" + "\n".join(f"• {x}" for x in lines),
            "mode": "deterministic",
            "measured": lines,
            "interpretation": [],
            "citations": [],
            "tool_calls": calls,
            "warnings": [],
        }
    else:
        r = run("summary_statistics")
        lines = [
            f"{r['observations']} observation(s) covering {r['total_area_m2']:,} m² in period {r['period'][0]} → {r['period'][1]}",
            "by assessment: " + ", ".join(f"{k}={v}" for k, v in r["by_system_assessment"].items()),
            "by category: " + ", ".join(f"{k}={v}" for k, v in r["by_category"].items()),
            "by review: " + ", ".join(f"{k}={v}" for k, v in r["by_review_status"].items()),
        ]
        r2 = run("query_observations", order="confidence_desc", limit=5)
        obs = r2["observations"]
        head = (
            "Summary of stored observations (measured counts):\n"
            + "\n".join(f"• {x}" for x in lines)
            + "\nHighest-confidence observations:"
        )
    measured = [_fmt(o) for o in obs]
    n_ab = sum(1 for o in obs if o["system_assessment"] == "insufficient_evidence")
    if n_ab:
        interp.append(
            f"{n_ab} of the listed observations are abstentions: the system does not claim a real change for them."
        )
    n_fp = sum(1 for o in obs if o["system_assessment"] == "likely_false_positive")
    if n_fp:
        interp.append(f"{n_fp} are assessed as likely false positives due to an alternative explanation.")
    interp.append(
        "Model confidence is a calibrated detector probability, not the probability that an event occurred; "
        "evidence quality and verification status are reported separately."
    )
    body = head + ("\n" + "\n".join(f"• {m}" for m in measured) if measured else "\n• none")
    if interp:
        body += "\n\nInterpretation:\n" + "\n".join(f"• {i}" for i in interp)
    return {
        "answer": body,
        "mode": "deterministic",
        "measured": measured,
        "interpretation": interp,
        "citations": [t.seen[o["ref"]] for o in obs],
        "tool_calls": calls,
        "warnings": [],
    }


# ------------------------------------------------------------------------------------------- LLM mode
SYSTEM_PROMPT = """You are the analysis assistant of TerraMind Verify, a geospatial change-verification system.
You can only know what the tools return. Every observation you mention must be cited with its exact ref in square
brackets, e.g. [OBS-1A2B3C4D], and must come from a tool result in this conversation. Never invent observations,
places, dates, areas or numbers; if the tools return nothing relevant, say so.
Keep three quantities distinct and never merge them: model confidence (calibrated detector probability - NOT the
probability that an event happened), evidence quality (measured data quality), and verification status (system
assessment and human review). Spectral categories describe reflectance change, not confirmed land use or intent.
Structure the answer as: a short direct answer; 'Measured:' bullet points restating stored values with refs;
'Interpretation:' bullet points for anything inferred. Mention abstentions ("Insufficient evidence for a reliable
conclusion.") where relevant. Be concise."""


def llm_answer(t: Tools, question: str) -> dict:
    import anthropic

    s = get_settings()
    client = anthropic.Anthropic(api_key=s.anthropic_api_key)
    tools = [{**spec, "strict": True} for spec in TOOL_SPECS]
    messages: list = [{"role": "user", "content": question}]
    calls = []
    for _ in range(8):
        resp = client.beta.messages.create(
            model=s.assistant_model,
            max_tokens=8000,
            tools=tools,
            system=SYSTEM_PROMPT,
            messages=messages,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("model declined the request")
        if resp.stop_reason == "end_turn":
            break
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("model response truncated")
        uses = [b for b in resp.content if b.type == "tool_use"]
        messages.append({"role": "assistant", "content": resp.content})
        if not uses:
            break
        results = []
        for u in uses:
            args = {k: v for k, v in (u.input or {}).items() if v is not None}
            calls.append({"tool": u.name, "args": args})
            out = t.call(u.name, args)
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": u.id,
                    "content": json.dumps(out, default=str)[:60_000],
                    **({"is_error": True} if "error" in out else {}),
                }
            )
        messages.append({"role": "user", "content": results})
    else:
        raise RuntimeError("tool loop did not finish")
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    refs = sorted(set(REF_RE.findall(text)))
    unknown = [r for r in refs if r not in t.seen]
    if unknown:
        raise ValueError(f"answer cited observations not returned by any tool: {unknown}")
    return {
        "answer": text,
        "mode": "llm",
        "model": resp.model,
        "citations": [t.seen[r] for r in refs],
        "tool_calls": calls,
        "warnings": [],
        "measured": [],
        "interpretation": [],
    }


def answer(db: Session, org_id: uuid.UUID, question: str, project_id=None, area_id=None) -> dict:
    t = Tools(db, org_id, project_id, area_id)
    s = get_settings()
    if s.anthropic_api_key and not s.offline_mode:
        try:
            return llm_answer(t, question)
        except Exception as e:  # noqa: BLE001 - any failure falls back to the grounded deterministic path
            log.warning("LLM assistant fell back to deterministic mode: %s", e)
            out = deterministic_answer(Tools(db, org_id, project_id, area_id), question)
            out["warnings"].append(
                f"LLM answer withheld ({type(e).__name__}: {str(e)[:200]}); deterministic answer shown."
            )
            return out
    return deterministic_answer(t, question)
