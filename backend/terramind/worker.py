"""Background job worker. Jobs are PostgreSQL rows claimed with SELECT ... FOR UPDATE SKIP LOCKED, so any number
of workers can run safely without Redis. Run standalone with ``python -m terramind.worker`` or embedded in the
API process (development default)."""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
import traceback
import uuid
from datetime import UTC, datetime

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from .db.models import Analysis, Area, JobStatus, ProcessingJob
from .db.session import get_sessionmaker

log = logging.getLogger("terramind.worker")
WORKER_ID = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:4]}"
MAX_ATTEMPTS = 2


def _now():
    return datetime.now(UTC)


def claim(db: Session) -> ProcessingJob | None:
    job = db.execute(
        select(ProcessingJob)
        .where(ProcessingJob.status == JobStatus.queued)
        .order_by(ProcessingJob.created_at)
        .limit(1)
        .with_for_update(skip_locked=True)
    ).scalar()
    if job is None:
        db.rollback()
        return None
    job.status = JobStatus.running
    job.started_at = _now()
    job.attempts += 1
    job.locked_by = WORKER_ID
    db.commit()
    return job


def _progress_cb(job_id):
    sm = get_sessionmaker()

    def cb(frac: float, msg: str = ""):
        with sm() as s:
            s.execute(
                update(ProcessingJob)
                .where(ProcessingJob.id == job_id)
                .values(progress=round(float(frac), 3), message=msg[:500])
            )
            s.commit()

    return cb


def handle(db: Session, job: ProcessingJob) -> dict:
    from .pipeline import ingest, verify
    from .providers.base import SceneRef
    from .providers.registry import get_provider

    p = job.params
    cb = _progress_cb(job.id)
    if job.kind == "ingest":
        area = db.get(Area, uuid.UUID(p["area_id"]))
        prov = get_provider(p["collection"])
        scenes = [SceneRef.from_json(s) for s in p.get("scenes") or []]
        if not scenes:
            from geoalchemy2.shape import to_shape
            from shapely.geometry import mapping

            start, end = datetime.fromisoformat(p["start"]), datetime.fromisoformat(p["end"])
            found = prov.search(mapping(to_shape(area.geom)), start, end, limit=500)
            scenes = [s for s in found if s.item_id in set(p["item_ids"])]
        scenes = [s for s in scenes if s.item_id in set(p["item_ids"])]
        if not scenes:
            raise RuntimeError("none of the requested items were found at the provider")
        out = []
        for i, s in enumerate(scenes):
            a, created = ingest.ingest_scene(db, area, s, job.created_by)
            db.commit()
            out.append(
                {"item_id": s.item_id, "asset_id": str(a.id), "created": created, "clear_fraction": a.clear_fraction}
            )
            cb((i + 1) / len(scenes), f"ingested {i + 1}/{len(scenes)}")
        return {"assets": out}
    if job.kind == "temporal_memory":
        area = db.get(Area, uuid.UUID(p["area_id"]))
        return ingest.build_temporal_memory(
            db,
            area,
            p["collection"],
            datetime.fromisoformat(p["start"]),
            datetime.fromisoformat(p["end"]),
            p["max_cloud"],
            p["max_scenes"],
            progress=cb,
            user_id=job.created_by,
        )
    if job.kind == "analysis":
        an = db.get(Analysis, uuid.UUID(p["analysis_id"]))
        an.status = JobStatus.running
        db.commit()
        try:
            summary = verify.run_analysis(db, an, progress=cb)
            an.status = JobStatus.succeeded
            an.finished_at = _now()
            db.commit()
            return {"analysis_id": str(an.id), **summary}
        except Exception:
            db.rollback()
            an = db.get(Analysis, uuid.UUID(p["analysis_id"]))
            an.status = JobStatus.failed
            db.commit()
            raise
    if job.kind == "report":
        from .services.reports import generate_report

        rep = generate_report(db, uuid.UUID(p["analysis_id"]), job.created_by, p.get("title"))
        db.commit()
        return {"report_id": str(rep.id), "sha256": rep.sha256}
    raise ValueError(f"unknown job kind {job.kind!r}")


def run_one(sm=None) -> bool:
    sm = sm or get_sessionmaker()
    with sm() as db:
        job = claim(db)
        if job is None:
            return False
        jid = job.id
        try:
            result = handle(db, job)
            job = db.get(ProcessingJob, jid)
            job.status, job.result, job.progress, job.finished_at = JobStatus.succeeded, result, 1.0, _now()
            job.message = "done"
            db.commit()
        except Exception as e:  # noqa: BLE001 - every failure is recorded on the job row
            db.rollback()
            job = db.get(ProcessingJob, jid)
            log.error("job %s failed: %s", jid, traceback.format_exc())
            job.error = f"{type(e).__name__}: {str(e)[:1500]}"
            retryable = type(e).__name__ in ("ProviderUnavailable", "OperationalError") and job.attempts < MAX_ATTEMPTS
            job.status = JobStatus.queued if retryable else JobStatus.failed
            job.finished_at = None if retryable else _now()
            db.commit()
        return True


class EmbeddedWorker:
    def __init__(self, poll_s: float = 1.0):
        self.poll_s = poll_s
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def start(self):
        self._t = threading.Thread(target=self._loop, name="terramind-worker", daemon=True)
        self._t.start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                if not run_one():
                    self._stop.wait(self.poll_s)
            except Exception:  # noqa: BLE001
                log.exception("worker loop error")
                self._stop.wait(5)

    def stop(self):
        self._stop.set()
        if self._t:
            self._t.join(timeout=10)


def requeue_stale(minutes: int = 120):
    """Jobs left 'running' by a crashed worker are re-queued (or failed after MAX_ATTEMPTS)."""
    from datetime import timedelta

    with get_sessionmaker()() as db:
        cutoff = _now() - timedelta(minutes=minutes)
        for j in db.execute(
            select(ProcessingJob).where(ProcessingJob.status == JobStatus.running, ProcessingJob.started_at < cutoff)
        ).scalars():
            j.status = JobStatus.queued if j.attempts < MAX_ATTEMPTS else JobStatus.failed
            j.error = (j.error or "") + " [worker lost; re-queued]"
        db.commit()


def main():
    logging.basicConfig(level=logging.INFO, format='{"ts":"%(asctime)s","lvl":"%(levelname)s","msg":"%(message)s"}')
    requeue_stale()
    log.info("worker %s started", WORKER_ID)
    while True:
        if not run_one():
            time.sleep(1.0)


if __name__ == "__main__":
    main()
