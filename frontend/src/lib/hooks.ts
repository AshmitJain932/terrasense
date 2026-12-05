import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";

/** Load data from the API; re-runs when `key` changes. Returns [data, error, loading, reload]. */
export function useApi<T>(path: string | null, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!path) {
      setData(null);
      return;
    }
    let live = true;
    setLoading(true);
    api
      .get<T>(path)
      .then((d) => live && (setData(d), setError(null)))
      .catch((e) => live && setError(e.message))
      .finally(() => live && setLoading(false));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, tick, ...deps]);
  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, loading, reload, setData };
}

/** Fetch an authenticated image as an object URL (revoked on change/unmount). */
export function useAuthImage(path: string | null) {
  const [url, setUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!path) {
      setUrl(null);
      return;
    }
    let u: string | null = null;
    let live = true;
    api
      .blobUrl(path)
      .then((x) => {
        u = x;
        if (live) setUrl(x);
        else URL.revokeObjectURL(x);
      })
      .catch((e) => live && setError(e.message));
    return () => {
      live = false;
      if (u) URL.revokeObjectURL(u);
    };
  }, [path]);
  return { url, error };
}

/** Poll a job until it finishes. */
export function useJobPoll(jobId: string | null, onDone?: () => void) {
  const [job, setJob] = useState<import("./types").Job | null>(null);
  const cb = useRef(onDone);
  cb.current = onDone;
  useEffect(() => {
    if (!jobId) return;
    let live = true;
    let t: ReturnType<typeof setTimeout>;
    const tick = async () => {
      try {
        const j = await api.get<import("./types").Job>(`/api/jobs/${jobId}`);
        if (!live) return;
        setJob(j);
        if (j.status === "succeeded" || j.status === "failed") {
          cb.current?.();
          return;
        }
      } catch {
        /* transient; retry */
      }
      t = setTimeout(tick, 1500);
    };
    tick();
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [jobId]);
  return job;
}
