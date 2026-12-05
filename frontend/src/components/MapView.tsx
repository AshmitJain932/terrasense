import * as maplibregl from "maplibre-gl";
import type { GeoJSONSource, Map as MLMap } from "maplibre-gl";
// MapLibre 6 ships its worker as a separate self-contained module; let Vite emit it and tell MapLibre where it is.
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?url";
import { ASSESSMENT_COLOR } from "../lib/format";
import { useEffect, useRef } from "react";

maplibregl.setWorkerUrl(workerUrl);

export interface Overlay {
  id: string;
  url: string;
  coordinates: [[number, number], [number, number], [number, number], [number, number]];
  opacity?: number;
}

interface Props {
  area?: GeoJSON.Polygon | null;
  observations?: GeoJSON.FeatureCollection | null;
  overlays?: Overlay[];
  selectedId?: string | null;
  onSelect?: (id: string) => void;
  drawing?: boolean;
  onDrawn?: (poly: GeoJSON.Polygon) => void;
  className?: string;
}

// Basemap: EOX Sentinel-2 cloudless 2016 (CC BY 4.0). Attribution is required and shown.
const STYLE: maplibregl.StyleSpecification = {
  version: 8,
  sources: {
    s2: {
      type: "raster", tileSize: 256, maxzoom: 15,
      tiles: ["https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg"],
      attribution: 'Sentinel-2 cloudless 2016 © <a href="https://s2maps.eu">EOX IT Services GmbH</a> (contains modified Copernicus Sentinel data 2016)',
    },
  },
  layers: [{ id: "s2", type: "raster", source: "s2" }],
};

const assessColor: maplibregl.ExpressionSpecification = [
  "match", ["get", "system_assessment"],
  ...Object.entries(ASSESSMENT_COLOR).flat(), "#94a3b8",
] as unknown as maplibregl.ExpressionSpecification;

export function bboxOf(g: GeoJSON.Polygon): [number, number, number, number] {
  const xs = g.coordinates[0].map((c) => c[0]);
  const ys = g.coordinates[0].map((c) => c[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

export default function MapView({ area, observations, overlays = [], selectedId, onSelect, drawing, onDrawn, className }: Props) {
  const div = useRef<HTMLDivElement>(null);
  const map = useRef<MLMap | null>(null);
  const ready = useRef(false);
  const pending = useRef<((m: MLMap) => void)[]>([]);
  const draft = useRef<[number, number][]>([]);
  const cbs = useRef({ onSelect, onDrawn, drawing });
  cbs.current = { onSelect, onDrawn, drawing };

  useEffect(() => {
    const m = new maplibregl.Map({ container: div.current!, style: STYLE, center: [73.07, 19.0], zoom: 9, attributionControl: { compact: true } });
    m.addControl(new maplibregl.NavigationControl({ visualizePitch: false }), "top-right");
    m.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");
    m.on("load", () => {
      m.addSource("area", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      m.addLayer({ id: "area-line", type: "line", source: "area", paint: { "line-color": "#facc15", "line-width": 2, "line-dasharray": [2, 1] } });
      m.addSource("obs", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      m.addLayer({ id: "obs-fill", type: "fill", source: "obs", paint: { "fill-color": assessColor, "fill-opacity": 0.35 } });
      m.addLayer({ id: "obs-line", type: "line", source: "obs",
        filter: ["!", ["in", ["get", "system_assessment"], ["literal", ["likely_false_positive", "contradicted"]]]],
        paint: { "line-color": assessColor, "line-width": ["match", ["get", "system_assessment"], "corroborated", 3.5, 1.5] } });
      m.addLayer({ id: "obs-line-rej", type: "line", source: "obs",
        filter: ["in", ["get", "system_assessment"], ["literal", ["likely_false_positive", "contradicted"]]],
        paint: { "line-color": assessColor, "line-width": 1.5, "line-dasharray": [2, 2] } });
      m.addLayer({ id: "obs-sel", type: "line", source: "obs", filter: ["==", ["get", "id"], ""], paint: { "line-color": "#ffffff", "line-width": 3 } });
      m.addSource("draft", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      m.addLayer({ id: "draft-line", type: "line", source: "draft", paint: { "line-color": "#f97316", "line-width": 2 } });
      m.addLayer({ id: "draft-pts", type: "circle", source: "draft", paint: { "circle-color": "#f97316", "circle-radius": 4 } });
      m.on("click", "obs-fill", (e: maplibregl.MapLayerMouseEvent) => {
        if (cbs.current.drawing) return;
        const id = e.features?.[0]?.properties?.id;
        if (id) cbs.current.onSelect?.(String(id));
      });
      m.on("mouseenter", "obs-fill", () => (m.getCanvas().style.cursor = "pointer"));
      m.on("mouseleave", "obs-fill", () => (m.getCanvas().style.cursor = ""));
      ready.current = true;
      const q = pending.current.splice(0);
      q.forEach((fn) => fn(m));
    });
    m.on("click", (e: maplibregl.MapMouseEvent) => {
      if (!cbs.current.drawing) return;
      draft.current.push([e.lngLat.lng, e.lngLat.lat]);
      renderDraft();
    });
    m.on("dblclick", (e: maplibregl.MapMouseEvent) => {
      if (!cbs.current.drawing) return;
      e.preventDefault();
      if (draft.current.length >= 3) {
        const ring = [...draft.current, draft.current[0]];
        cbs.current.onDrawn?.({ type: "Polygon", coordinates: [ring] });
      }
      draft.current = [];
      renderDraft();
    });
    function renderDraft() {
      const pts = draft.current;
      (m.getSource("draft") as GeoJSONSource | undefined)?.setData({
        type: "FeatureCollection",
        features: [
          ...pts.map((p) => ({ type: "Feature" as const, properties: {}, geometry: { type: "Point" as const, coordinates: p } })),
          ...(pts.length > 1 ? [{ type: "Feature" as const, properties: {}, geometry: { type: "LineString" as const, coordinates: pts } }] : []),
        ],
      });
    }
    map.current = m;
    return () => {
      ready.current = false;
      m.remove();
    };
  }, []);

  const whenReady = (fn: (m: MLMap) => void) => {
    const m = map.current;
    if (!m) return;
    if (ready.current) fn(m);
    else pending.current.push(fn);
  };

  useEffect(() => {
    whenReady((m) => {
      m.doubleClickZoom[drawing ? "disable" : "enable"]();
      m.getCanvas().style.cursor = drawing ? "crosshair" : "";
    });
  }, [drawing]);

  useEffect(() => {
    whenReady((m) => {
      (m.getSource("area") as GeoJSONSource).setData(area
        ? { type: "Feature", properties: {}, geometry: area } : { type: "FeatureCollection", features: [] });
      if (area) m.fitBounds(bboxOf(area), { padding: 40, duration: 0 });
    });
  }, [area]);

  useEffect(() => {
    whenReady((m) => (m.getSource("obs") as GeoJSONSource).setData(observations ?? { type: "FeatureCollection", features: [] }));
  }, [observations]);

  useEffect(() => {
    whenReady((m) => m.setFilter("obs-sel", ["==", ["get", "id"], selectedId ?? ""]));
  }, [selectedId]);

  useEffect(() => {
    const ids = overlays.map((o) => o.id);
    whenReady((m) => {
      for (const l of m.getStyle().layers) {
        if (l.id.startsWith("ov-") && !ids.includes(l.id.slice(3))) {
          m.removeLayer(l.id);
          m.removeSource(l.id);
        }
      }
      for (const o of overlays) {
        const sid = `ov-${o.id}`;
        const src = m.getSource(sid) as maplibregl.ImageSource | undefined;
        if (src) src.updateImage({ url: o.url, coordinates: o.coordinates });
        else {
          m.addSource(sid, { type: "image", url: o.url, coordinates: o.coordinates });
          m.addLayer({ id: sid, type: "raster", source: sid, paint: { "raster-opacity": o.opacity ?? 0.85, "raster-fade-duration": 0 } }, "area-line");
        }
        m.setPaintProperty(sid, "raster-opacity", o.opacity ?? 0.85);
      }
    });
  }, [overlays]);

  return <div ref={div} className={className ?? "h-full w-full"} data-testid="map" />;
}
