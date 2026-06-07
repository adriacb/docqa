"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import { X, Layers, Eye } from "lucide-react";
import { fetchHeatmap, pageImageUrl, type HeatmapData } from "@/lib/api";

interface Props {
  docId: string;
  pageNum: number;
  filename: string;
  query: string;
  onClose: () => void;
}

// Viridis-inspired palette: dark blue → teal → yellow
function scoreToRgba(t: number, alpha = 0.65): string {
  // t in [0, 1]
  const stops: [number, number, number][] = [
    [68, 1, 84],    // 0.0  — dark purple
    [59, 82, 139],  // 0.25 — blue
    [33, 145, 140], // 0.5  — teal
    [94, 201, 98],  // 0.75 — green
    [253, 231, 37], // 1.0  — yellow
  ];
  const idx = t * (stops.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(lo + 1, stops.length - 1);
  const f = idx - lo;
  const [r, g, b] = stops[lo].map((v, i) => Math.round(v + f * (stops[hi][i] - v)));
  return `rgba(${r},${g},${b},${alpha})`;
}

function drawHeatmap(
  canvas: HTMLCanvasElement,
  imgEl: HTMLImageElement,
  heatmap: HeatmapData,
) {
  const { scores, grid_h, grid_w } = heatmap;
  const W = imgEl.naturalWidth || imgEl.width;
  const H = imgEl.naturalHeight || imgEl.height;
  canvas.width = W;
  canvas.height = H;

  const ctx = canvas.getContext("2d")!;
  ctx.clearRect(0, 0, W, H);

  const patchW = W / grid_w;
  const patchH = H / grid_h;

  for (let i = 0; i < scores.length; i++) {
    const row = Math.floor(i / grid_w);
    const col = i % grid_w;
    ctx.fillStyle = scoreToRgba(scores[i]);
    ctx.fillRect(col * patchW, row * patchH, patchW, patchH);
  }
}

export default function PageLightbox({ docId, pageNum, filename, query, onClose }: Props) {
  const imgRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [heatmap, setHeatmap] = useState<HeatmapData | null>(null);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [loadingHeatmap, setLoadingHeatmap] = useState(false);
  const [heatmapError, setHeatmapError] = useState<string | null>(null);
  const [imgLoaded, setImgLoaded] = useState(false);

  // Close on Escape
  useEffect(() => {
    const handler = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [onClose]);

  // Load heatmap data
  const loadHeatmap = useCallback(async () => {
    if (heatmap) { setShowHeatmap(true); return; }
    setLoadingHeatmap(true);
    setHeatmapError(null);
    try {
      const data = await fetchHeatmap(docId, pageNum, query);
      setHeatmap(data);
      setShowHeatmap(true);
    } catch (e) {
      setHeatmapError(String(e));
    } finally {
      setLoadingHeatmap(false);
    }
  }, [heatmap, docId, pageNum, query]);

  // Draw heatmap when both image and data are ready
  useEffect(() => {
    if (!showHeatmap || !heatmap || !imgLoaded || !canvasRef.current || !imgRef.current) return;
    drawHeatmap(canvasRef.current, imgRef.current, heatmap);
  }, [showHeatmap, heatmap, imgLoaded]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="relative bg-zinc-900 rounded-2xl shadow-2xl max-w-4xl w-full mx-4 max-h-[92vh] flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-800 flex-shrink-0">
          <div className="min-w-0">
            <p className="text-sm font-medium text-zinc-200 truncate">{filename}</p>
            <p className="text-xs text-zinc-500">Página {pageNum}</p>
          </div>
          <div className="flex items-center gap-2 ml-4">
            <button
              onClick={() => showHeatmap ? setShowHeatmap(false) : loadHeatmap()}
              disabled={loadingHeatmap}
              className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg border transition-colors ${
                showHeatmap
                  ? "border-yellow-500 bg-yellow-900/30 text-yellow-300"
                  : "border-zinc-700 text-zinc-400 hover:border-zinc-500 hover:text-zinc-200"
              } disabled:opacity-40`}
            >
              <Layers size={13} />
              {loadingHeatmap ? "Calculando…" : showHeatmap ? "Ocultar heatmap" : "Ver heatmap"}
            </button>
            <button onClick={onClose} className="text-zinc-500 hover:text-zinc-200 transition-colors p-1">
              <X size={18} />
            </button>
          </div>
        </div>

        {/* Query pill */}
        <div className="px-4 py-2 border-b border-zinc-800 flex-shrink-0">
          <p className="text-xs text-zinc-500">
            Query: <span className="text-zinc-300 italic">"{query}"</span>
          </p>
          {heatmap && showHeatmap && (
            <p className="text-xs text-zinc-600 mt-0.5">
              {heatmap.n_patches} patches · grid {heatmap.grid_h}×{heatmap.grid_w} · amarillo = mayor similitud
            </p>
          )}
          {heatmapError && (
            <p className="text-xs text-red-400 mt-0.5">{heatmapError}</p>
          )}
        </div>

        {/* Image + heatmap */}
        <div className="overflow-auto flex-1 flex items-start justify-center p-4">
          <div className="relative inline-block">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              ref={imgRef}
              src={pageImageUrl(docId, pageNum)}
              alt={`Página ${pageNum}`}
              className="max-w-full rounded-lg block"
              onLoad={() => setImgLoaded(true)}
            />
            {showHeatmap && (
              <canvas
                ref={canvasRef}
                className="absolute inset-0 rounded-lg pointer-events-none"
                style={{ width: "100%", height: "100%" }}
              />
            )}
          </div>
        </div>

        {/* Heatmap legend */}
        {showHeatmap && heatmap && (
          <div className="px-4 py-2 border-t border-zinc-800 flex-shrink-0">
            <div className="flex items-center gap-2">
              <span className="text-xs text-zinc-500">Similitud:</span>
              <div className="flex-1 h-2 rounded-full" style={{
                background: "linear-gradient(to right, rgb(68,1,84), rgb(59,82,139), rgb(33,145,140), rgb(94,201,98), rgb(253,231,37))"
              }} />
              <div className="flex justify-between text-xs text-zinc-500 w-16">
                <span>baja</span>
                <span>alta</span>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
