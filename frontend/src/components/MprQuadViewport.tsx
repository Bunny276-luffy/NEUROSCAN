'use client';

import React, { useEffect, useRef, useState, useCallback } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Crosshair,
  RefreshCw,
  Box,
  Layers,
} from 'lucide-react';
import { Volume3DCanvas } from './Volume3DCanvas';
import type { DecodedVolume, SliceStat, StackInfo, TumorPinpoint } from './volumeUtils';

type PlaneKind = 'axial' | 'coronal' | 'sagittal';
export type VolumeViewMode = 'quad' | 'axial_stack';

interface MprQuadViewportProps {
  volume: DecodedVolume;
  pinpoint: TumorPinpoint | null;
  sliceStats: SliceStat[];
  stackInfo: StackInfo | null;
  modelFile?: string;
  contextMode?: string;
  ttaPasses?: number;
  inferenceMs?: number;
  onReplaceFiles: (files: File[]) => void;
  onSliceIndexChange?: (z: number) => void;
  inputRef: React.RefObject<HTMLInputElement | null>;
}

interface PlaneRect {
  dx: number;
  dy: number;
  dw: number;
  dh: number;
}

function drawMaskRgba(
  mv: number,
  showCore: boolean,
  showMean: boolean,
  showOuter: boolean,
  opacity: number
): [number, number, number, number] | null {
  if (mv === 1 && showOuter) return [16, 185, 129, Math.round(opacity * 115)]; // Emerald
  if (mv === 2 && showMean) return [245, 158, 11, Math.round(opacity * 145)]; // Amber
  if (mv === 3 && showCore) return [239, 68, 68, Math.round(opacity * 175)]; // Red
  return null;
}

function SlicePlaneCanvas({
  plane,
  volume,
  cursorX,
  cursorY,
  cursorZ,
  showCore,
  showMean,
  showOuter,
  showCrosshairs,
  opacity,
  onCursorPick,
  onScrollZ,
  labelTop,
  labelBottom,
  labelLeft,
  labelRight,
  title,
  readout,
}: {
  plane: PlaneKind;
  volume: DecodedVolume;
  cursorX: number;
  cursorY: number;
  cursorZ: number;
  showCore: boolean;
  showMean: boolean;
  showOuter: boolean;
  showCrosshairs: boolean;
  opacity: number;
  onCursorPick: (uNorm: number, vNorm: number) => void;
  onScrollZ?: (delta: number) => void;
  labelTop: string;
  labelBottom: string;
  labelLeft: string;
  labelRight: string;
  title: string;
  readout: string;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rectRef = useRef<PlaneRect>({ dx: 0, dy: 0, dw: 1, dh: 1 });
  const draggingRef = useRef(false);
  const [size, setSize] = useState({ w: 360, h: 280 });

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0]?.contentRect;
      if (r && r.width > 40 && r.height > 40) {
        setSize({ w: Math.round(r.width), h: Math.round(r.height) });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    canvas.width = Math.max(1, Math.round(size.w * dpr));
    canvas.height = Math.max(1, Math.round(size.h * dpr));
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#06080C';
    ctx.fillRect(0, 0, size.w, size.h);

    const { Z, H, W, gray, mask, physScale } = volume;

    let imgW = W;
    let imgH = H;
    let physAspect = 1.0; // display width / height

    if (plane === 'axial') {
      imgW = W;
      imgH = H;
      physAspect = physScale[0] / Math.max(physScale[1], 1e-4);
    } else if (plane === 'coronal') {
      imgW = W;
      imgH = Z;
      physAspect = physScale[0] / Math.max(physScale[2], 1e-4);
    } else {
      imgW = H;
      imgH = Z;
      physAspect = physScale[1] / Math.max(physScale[2], 1e-4);
    }

    // Build native pixel slice onto offscreen canvas for super-fast compositing
    const off = document.createElement('canvas');
    off.width = imgW;
    off.height = imgH;
    const octx = off.getContext('2d');
    if (!octx) return;
    const imgData = octx.createImageData(imgW, imgH);
    const d = imgData.data;

    const cz = Math.max(0, Math.min(Z - 1, Math.round(cursorZ)));
    const cy = Math.max(0, Math.min(H - 1, Math.round(cursorY)));
    const cx = Math.max(0, Math.min(W - 1, Math.round(cursorX)));

    if (plane === 'axial') {
      const zOff = cz * H * W;
      for (let py = 0; py < H; py++) {
        const yOff = zOff + py * W;
        const rowOut = py * W * 4;
        for (let px = 0; px < W; px++) {
          const g = gray[yOff + px];
          const mv = mask[yOff + px];
          let r = g;
          let gr = g;
          let b = g;
          if (mv > 0) {
            const ov = drawMaskRgba(mv, showCore, showMean, showOuter, opacity);
            if (ov) {
              const a = ov[3] / 255;
              r = Math.round(r * (1 - a) + ov[0] * a);
              gr = Math.round(gr * (1 - a) + ov[1] * a);
              b = Math.round(b * (1 - a) + ov[2] * a);
            }
          }
          const oi = rowOut + px * 4;
          d[oi] = r;
          d[oi + 1] = gr;
          d[oi + 2] = b;
          d[oi + 3] = 255;
        }
      }
    } else if (plane === 'coronal') {
      // Superior (Z-1) on top -> py = 0 maps to z = Z-1
      for (let py = 0; py < Z; py++) {
        const zIdx = Z - 1 - py;
        const base = zIdx * H * W + cy * W;
        const rowOut = py * W * 4;
        for (let px = 0; px < W; px++) {
          const g = gray[base + px];
          const mv = mask[base + px];
          let r = g;
          let gr = g;
          let b = g;
          if (mv > 0) {
            const ov = drawMaskRgba(mv, showCore, showMean, showOuter, opacity);
            if (ov) {
              const a = ov[3] / 255;
              r = Math.round(r * (1 - a) + ov[0] * a);
              gr = Math.round(gr * (1 - a) + ov[1] * a);
              b = Math.round(b * (1 - a) + ov[2] * a);
            }
          }
          const oi = rowOut + px * 4;
          d[oi] = r;
          d[oi + 1] = gr;
          d[oi + 2] = b;
          d[oi + 3] = 255;
        }
      }
    } else {
      // Sagittal: Anterior (y=0) on left, Posterior (y=H-1) on right; Superior (Z-1) on top
      for (let py = 0; py < Z; py++) {
        const zIdx = Z - 1 - py;
        const zOff = zIdx * H * W;
        const rowOut = py * H * 4;
        for (let px = 0; px < H; px++) {
          const g = gray[zOff + px * W + cx];
          const mv = mask[zOff + px * W + cx];
          let r = g;
          let gr = g;
          let b = g;
          if (mv > 0) {
            const ov = drawMaskRgba(mv, showCore, showMean, showOuter, opacity);
            if (ov) {
              const a = ov[3] / 255;
              r = Math.round(r * (1 - a) + ov[0] * a);
              gr = Math.round(gr * (1 - a) + ov[1] * a);
              b = Math.round(b * (1 - a) + ov[2] * a);
            }
          }
          const oi = rowOut + px * 4;
          d[oi] = r;
          d[oi + 1] = gr;
          d[oi + 2] = b;
          d[oi + 3] = 255;
        }
      }
    }

    octx.putImageData(imgData, 0, 0);

    // Fit cleanly with real physical aspect ratio + small padding for orientation letters
    const pad = 16;
    const availW = Math.max(20, size.w - pad * 2);
    const availH = Math.max(20, size.h - pad * 2 - 14);
    let dw = availW;
    let dh = dw / physAspect;
    if (dh > availH) {
      dh = availH;
      dw = dh * physAspect;
    }
    const dx = (size.w - dw) / 2;
    const dy = (size.h - dh) / 2 + 6;
    rectRef.current = { dx, dy, dw, dh };

    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, dx, dy, dw, dh);

    // Subtle hairline border around slice frame
    ctx.strokeStyle = '#1E2633';
    ctx.lineWidth = 1;
    ctx.strokeRect(dx, dy, dw, dh);

    // Synchronized crosshair lines
    if (showCrosshairs) {
      let uNorm = 0.5;
      let vNorm = 0.5;
      if (plane === 'axial') {
        uNorm = cx / Math.max(W - 1, 1);
        vNorm = cy / Math.max(H - 1, 1);
      } else if (plane === 'coronal') {
        uNorm = cx / Math.max(W - 1, 1);
        vNorm = 1 - cz / Math.max(Z - 1, 1);
      } else {
        uNorm = cy / Math.max(H - 1, 1);
        vNorm = 1 - cz / Math.max(Z - 1, 1);
      }
      const lx = dx + uNorm * dw;
      const ly = dy + vNorm * dh;

      ctx.save();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.78)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(dx, ly);
      ctx.lineTo(dx + dw, ly);
      ctx.moveTo(lx, dy);
      ctx.lineTo(lx, dy + dh);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = '#38BDF8';
      ctx.beginPath();
      ctx.arc(lx, ly, 3.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }, [plane, volume, cursorX, cursorY, cursorZ, showCore, showMean, showOuter, showCrosshairs, opacity, size]);

  useEffect(() => {
    draw();
  }, [draw]);

  const pickAtEvent = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const { dx, dy, dw, dh } = rectRef.current;
    const u = Math.max(0, Math.min(1, (px - dx) / Math.max(dw, 1)));
    const v = Math.max(0, Math.min(1, (py - dy) / Math.max(dh, 1)));
    onCursorPick(u, v);
  };

  return (
    <div
      ref={containerRef}
      className="relative w-full h-full min-h-[240px] bg-[#06080C] select-none overflow-hidden"
    >
      <canvas
        ref={canvasRef}
        onPointerDown={(e) => {
          draggingRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          pickAtEvent(e);
        }}
        onPointerMove={(e) => {
          if (draggingRef.current) pickAtEvent(e);
        }}
        onPointerUp={() => {
          draggingRef.current = false;
        }}
        onPointerLeave={() => {
          draggingRef.current = false;
        }}
        onWheel={(e) => {
          if (onScrollZ) {
            e.preventDefault();
            onScrollZ(e.deltaY > 0 ? -1 : 1);
          }
        }}
        className="w-full h-full block cursor-crosshair"
      />

      {/* Plane Title & Coordinate Readout */}
      <div className="pointer-events-none absolute top-2 left-2.5 right-2.5 flex items-center justify-between text-[10px] font-mono">
        <span className="text-[#E2E8F0] font-semibold tracking-wider uppercase">{title}</span>
        <span className="text-[#94A3B8] tabular-nums">{readout}</span>
      </div>

      {/* Radiological Orientation Markers */}
      <span className="pointer-events-none absolute top-6 left-1/2 -translate-x-1/2 text-[9px] font-mono text-[#64748B]">
        {labelTop}
      </span>
      <span className="pointer-events-none absolute bottom-1.5 left-1/2 -translate-x-1/2 text-[9px] font-mono text-[#64748B]">
        {labelBottom}
      </span>
      <span className="pointer-events-none absolute left-1.5 top-1/2 -translate-y-1/2 text-[9px] font-mono text-[#64748B]">
        {labelLeft}
      </span>
      <span className="pointer-events-none absolute right-1.5 top-1/2 -translate-y-1/2 text-[9px] font-mono text-[#64748B]">
        {labelRight}
      </span>
    </div>
  );
}

export function MprQuadViewport({
  volume,
  pinpoint,
  sliceStats,
  stackInfo,
  modelFile,
  contextMode,
  ttaPasses,
  inferenceMs,
  onReplaceFiles,
  onSliceIndexChange,
  inputRef,
}: MprQuadViewportProps) {
  const { Z, H, W } = volume;

  const initZ = pinpoint ? Math.max(0, Math.min(Z - 1, pinpoint.peak_slice_index)) : Math.floor(Z / 2);
  const initX = pinpoint
    ? Math.max(0, Math.min(W - 1, Math.round(pinpoint.centroid.x_norm * (W - 1))))
    : Math.floor(W / 2);
  const initY = pinpoint
    ? Math.max(0, Math.min(H - 1, Math.round(pinpoint.centroid.y_norm * (H - 1))))
    : Math.floor(H / 2);

  const [viewMode, setViewMode] = useState<VolumeViewMode>('quad');
  const [cursorX, setCursorX] = useState(initX);
  const [cursorY, setCursorY] = useState(initY);
  const [cursorZ, setCursorZ] = useState(initZ);

  const [showCore, setShowCore] = useState(true);
  const [showMean, setShowMean] = useState(true);
  const [showOuter, setShowOuter] = useState(true);
  const [showCrosshairs, setShowCrosshairs] = useState(true);
  const [opacity, setOpacity] = useState(0.72);
  const [isDraggingFiles, setIsDraggingFiles] = useState(false);

  const setZSafe = (next: number) => {
    const clamped = Math.max(0, Math.min(Z - 1, Math.round(next)));
    setCursorZ(clamped);
    onSliceIndexChange?.(clamped);
  };

  const jumpToPeak = () => {
    if (!pinpoint) return;
    setZSafe(pinpoint.peak_slice_index);
    setCursorX(Math.round(pinpoint.centroid.x_norm * (W - 1)));
    setCursorY(Math.round(pinpoint.centroid.y_norm * (H - 1)));
  };

  const activeStat = sliceStats[cursorZ];
  const maxSliceArea = Math.max(1, ...sliceStats.map((s) => s.area_mean_px));

  const toggleBtnClass = (active: boolean) =>
    `inline-flex items-center gap-1 px-1.5 py-1 text-[10px] font-medium rounded border transition-colors whitespace-nowrap ${
      active
        ? 'bg-[#161B26] border-[#2C3749] text-[#E2E8F0]'
        : 'bg-transparent border-[#1E2633] text-[#64748B] hover:text-[#94A3B8]'
    }`;

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDraggingFiles(false);
    const dropped = Array.from(e.dataTransfer.files || []);
    if (dropped.length > 0) onReplaceFiles(dropped);
  };

  return (
    <section
      onDrop={handleDrop}
      onDragOver={(e) => {
        e.preventDefault();
        setIsDraggingFiles(true);
      }}
      onDragLeave={() => setIsDraggingFiles(false)}
      className={`flex flex-col bg-[#12161F] border border-[#1E2633] rounded-md overflow-hidden min-h-[calc(100vh-84px)] ${
        isDraggingFiles ? 'ring-2 ring-inset ring-sky-400/70' : ''
      }`}
    >
      {/* Top Toolbar — compact single row */}
      <div className="flex items-center justify-between gap-1.5 px-2.5 py-2 bg-[#12161F] border-b border-[#1E2633] flex-wrap xl:flex-nowrap">
        {/* View Mode Switcher */}
        <div className="flex items-center gap-0.5 bg-[#0B0E14] border border-[#1E2633] p-0.5 rounded shrink-0">
          <button
            type="button"
            onClick={() => setViewMode('quad')}
            className={`inline-flex items-center gap-1 px-2 py-1 text-[10px] font-medium rounded-[3px] whitespace-nowrap transition-colors ${
              viewMode === 'quad'
                ? 'bg-[#161B26] text-[#F1F5F9] border border-[#2C3749]'
                : 'text-[#64748B] hover:text-[#CBD5E1] border border-transparent'
            }`}
          >
            <Box size={11} />
            3D Volume + MPR Quad View
          </button>
          <button
            type="button"
            onClick={() => setViewMode('axial_stack')}
            className={`inline-flex items-center gap-1 px-2 py-1 text-[10px] font-medium rounded-[3px] whitespace-nowrap transition-colors ${
              viewMode === 'axial_stack'
                ? 'bg-[#161B26] text-[#F1F5F9] border border-[#2C3749]'
                : 'text-[#64748B] hover:text-[#CBD5E1] border border-transparent'
            }`}
          >
            <Layers size={11} />
            Axial Stack
          </button>
        </div>

        {/* Layer Toggles */}
        <div className="flex items-center gap-1 shrink-0">
          <button type="button" onClick={() => setShowCore((v) => !v)} className={toggleBtnClass(showCore)}>
            <span className="w-1.5 h-1.5 rounded-[1px] bg-[#EF4444]" />
            Core
          </button>
          <button type="button" onClick={() => setShowMean((v) => !v)} className={toggleBtnClass(showMean)}>
            <span className="w-1.5 h-1.5 rounded-[1px] bg-[#F59E0B]" />
            Mean
          </button>
          <button type="button" onClick={() => setShowOuter((v) => !v)} className={toggleBtnClass(showOuter)}>
            <span className="w-1.5 h-1.5 rounded-[1px] bg-[#10B981]" />
            Safety
          </button>
          <button
            type="button"
            onClick={() => setShowCrosshairs((v) => !v)}
            title="Toggle Synchronized Crosshairs"
            className={toggleBtnClass(showCrosshairs)}
          >
            <Crosshair size={10} className="text-sky-400" />
          </button>
        </div>

        {/* Opacity + Jump Peak + Replace */}
        <div className="flex items-center gap-1.5 shrink-0">
          <input
            type="range"
            aria-label="Overlay Opacity"
            title={`Overlay Opacity: ${Math.round(opacity * 100)}%`}
            min={0.1}
            max={1}
            step={0.05}
            value={opacity}
            onChange={(e) => setOpacity(parseFloat(e.target.value))}
            className="pacs-slider w-12"
          />
          {pinpoint?.has_tumor && (
            <button
              type="button"
              onClick={jumpToPeak}
              className="inline-flex items-center px-1.5 py-1 text-[10px] font-mono bg-[#0B0E14] hover:bg-[#1E2633] border border-[#2C3749] text-sky-300 rounded whitespace-nowrap transition-colors"
            >
              Peak #{pinpoint.peak_slice_1based}
            </button>
          )}
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="inline-flex items-center gap-1 px-2 py-1 text-[10px] font-medium bg-[#161B26] hover:bg-[#1E2633] border border-[#2C3749] text-[#E2E8F0] rounded whitespace-nowrap transition-colors"
          >
            <RefreshCw size={10} />
            Replace
          </button>
        </div>
      </div>

      {/* Main Viewport Grid */}
      {viewMode === 'quad' ? (
        <div className="flex-1 grid grid-cols-1 md:grid-cols-2 gap-px bg-[#1E2633] min-h-[540px]">
          <Volume3DCanvas
            volume={volume}
            pinpoint={pinpoint}
            cursorX={cursorX}
            cursorY={cursorY}
            cursorZ={cursorZ}
            showCore={showCore}
            showMean={showMean}
            showOuter={showOuter}
            showCrosshairs={showCrosshairs}
            opacity={opacity}
          />

          <SlicePlaneCanvas
            plane="axial"
            volume={volume}
            cursorX={cursorX}
            cursorY={cursorY}
            cursorZ={cursorZ}
            showCore={showCore}
            showMean={showMean}
            showOuter={showOuter}
            showCrosshairs={showCrosshairs}
            opacity={opacity}
            title="Axial (XY)"
            readout={`Z ${cursorZ + 1}/${Z}`}
            labelTop="A"
            labelBottom="P"
            labelLeft="R"
            labelRight="L"
            onCursorPick={(u, v) => {
              setCursorX(Math.round(u * (W - 1)));
              setCursorY(Math.round(v * (H - 1)));
            }}
            onScrollZ={(d) => setZSafe(cursorZ + d)}
          />

          <SlicePlaneCanvas
            plane="coronal"
            volume={volume}
            cursorX={cursorX}
            cursorY={cursorY}
            cursorZ={cursorZ}
            showCore={showCore}
            showMean={showMean}
            showOuter={showOuter}
            showCrosshairs={showCrosshairs}
            opacity={opacity}
            title="Coronal (XZ)"
            readout={`Y ${cursorY}/${H - 1}`}
            labelTop="S"
            labelBottom="I"
            labelLeft="R"
            labelRight="L"
            onCursorPick={(u, v) => {
              setCursorX(Math.round(u * (W - 1)));
              setZSafe(Math.round((1 - v) * (Z - 1)));
            }}
            onScrollZ={(d) => setCursorY((prev) => Math.max(0, Math.min(H - 1, prev + d)))}
          />

          <SlicePlaneCanvas
            plane="sagittal"
            volume={volume}
            cursorX={cursorX}
            cursorY={cursorY}
            cursorZ={cursorZ}
            showCore={showCore}
            showMean={showMean}
            showOuter={showOuter}
            showCrosshairs={showCrosshairs}
            opacity={opacity}
            title="Sagittal (YZ)"
            readout={`X ${cursorX}/${W - 1}`}
            labelTop="S"
            labelBottom="I"
            labelLeft="A"
            labelRight="P"
            onCursorPick={(u, v) => {
              setCursorY(Math.round(u * (H - 1)));
              setZSafe(Math.round((1 - v) * (Z - 1)));
            }}
            onScrollZ={(d) => setCursorX((prev) => Math.max(0, Math.min(W - 1, prev + d)))}
          />
        </div>
      ) : (
        <div className="flex-1 min-h-[540px] bg-[#06080C] flex">
          <SlicePlaneCanvas
            plane="axial"
            volume={volume}
            cursorX={cursorX}
            cursorY={cursorY}
            cursorZ={cursorZ}
            showCore={showCore}
            showMean={showMean}
            showOuter={showOuter}
            showCrosshairs={showCrosshairs}
            opacity={opacity}
            title="Axial Stack (Full Viewport)"
            readout={`Slice ${cursorZ + 1}/${Z} · ${activeStat?.filename ?? ''}`}
            labelTop="A"
            labelBottom="P"
            labelLeft="R"
            labelRight="L"
            onCursorPick={(u, v) => {
              setCursorX(Math.round(u * (W - 1)));
              setCursorY(Math.round(v * (H - 1)));
            }}
            onScrollZ={(d) => setZSafe(cursorZ + d)}
          />
        </div>
      )}

      {/* Synchronized Z-Slice Scrubber Bar with Tumor-Presence Indicator Ticks */}
      <div className="px-3.5 py-2.5 bg-[#0E121A] border-t border-[#1E2633] flex flex-col gap-1.5">
        <div className="flex items-center justify-between text-[10px] font-mono tabular-nums text-[#94A3B8]">
          <div className="flex items-center gap-2">
            <span className="text-[#E2E8F0] font-semibold">
              Z-SLICE {cursorZ + 1} / {Z}
            </span>
            {pinpoint?.has_tumor && (
              <span className="text-[#64748B]">
                Tumor Range: #{pinpoint.affected_slice_range_1based[0]}–#
                {pinpoint.affected_slice_range_1based[1]}
              </span>
            )}
          </div>
          <div className="flex items-center gap-3">
            {activeStat && (
              <>
                <span>
                  Area:{' '}
                  <strong className={activeStat.has_tumor ? 'text-amber-300' : 'text-[#CBD5E1]'}>
                    {activeStat.area_mean_px} px
                  </strong>
                </span>
                <span>
                  Peak P:{' '}
                  <strong className={activeStat.max_prob >= 50 ? 'text-rose-300' : 'text-[#CBD5E1]'}>
                    {activeStat.max_prob.toFixed(1)}%
                  </strong>
                </span>
                <span>
                  Cursor: <strong className="text-[#CBD5E1]">({cursorX}, {cursorY}, {cursorZ})</strong>
                </span>
              </>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setZSafe(cursorZ - 1)}
            disabled={cursorZ <= 0}
            className="p-1 bg-[#161B26] hover:bg-[#1E2633] border border-[#2C3749] rounded disabled:opacity-35 text-[#CBD5E1]"
            aria-label="Previous slice"
          >
            <ChevronLeft size={12} />
          </button>

          <div className="relative flex-1 flex flex-col gap-0.5">
            {/* Tumor-presence tick track */}
            <div className="flex items-end h-3 gap-[1px] px-0.5">
              {sliceStats.map((s) => {
                const isPeak = pinpoint?.has_tumor && s.z === pinpoint.peak_slice_index;
                const isCurrent = s.z === cursorZ;
                const hPct = s.has_tumor
                  ? Math.max(25, Math.round((s.area_mean_px / maxSliceArea) * 100))
                  : 12;
                const bg = isCurrent
                  ? 'bg-sky-400'
                  : isPeak
                    ? 'bg-[#EF4444]'
                    : s.has_tumor
                      ? 'bg-[#F59E0B]/80'
                      : s.area_outer_px > 12
                        ? 'bg-[#10B981]/50'
                        : 'bg-[#1E2633]';
                return (
                  <button
                    key={s.z}
                    type="button"
                    title={`Slice ${s.z + 1}: ${s.area_mean_px} px (${s.max_prob.toFixed(1)}%)`}
                    onClick={() => setZSafe(s.z)}
                    className={`flex-1 rounded-[1px] transition-opacity hover:opacity-100 ${bg}`}
                    style={{ height: `${hPct}%` }}
                  />
                );
              })}
            </div>

            <input
              type="range"
              aria-label="Z-Slice Scrubber"
              min={0}
              max={Math.max(0, Z - 1)}
              step={1}
              value={cursorZ}
              onChange={(e) => setZSafe(parseInt(e.target.value, 10))}
              className="pacs-slider w-full"
            />
          </div>

          <button
            type="button"
            onClick={() => setZSafe(cursorZ + 1)}
            disabled={cursorZ >= Z - 1}
            className="p-1 bg-[#161B26] hover:bg-[#1E2633] border border-[#2C3749] rounded disabled:opacity-35 text-[#CBD5E1]"
            aria-label="Next slice"
          >
            <ChevronRight size={12} />
          </button>
        </div>
      </div>

      {/* Compact DICOM-Style Metadata Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-4 divide-x divide-[#1E2633] border-t border-[#1E2633] bg-[#0B0E14] text-[11px] font-mono tabular-nums">
        <div className="px-3 py-2 truncate">
          <span className="text-[#64748B] mr-1.5">STACK</span>
          <span className="text-[#CBD5E1]">
            {Z} slices ({volume.W}×{volume.H})
          </span>
        </div>
        <div className="px-3 py-2 truncate">
          <span className="text-[#64748B] mr-1.5">SORT</span>
          <span className="text-[#CBD5E1]">{stackInfo?.sort_source ?? 'auto'}</span>
        </div>
        <div className="px-3 py-2 truncate">
          <span className="text-[#64748B] mr-1.5">CTX</span>
          <span className="text-[#CBD5E1]">
            {contextMode ?? '2.5D'} ({ttaPasses ?? 4}x)
          </span>
        </div>
        <div className="px-3 py-2 truncate">
          <span className="text-[#64748B] mr-1.5">MODEL / LAT</span>
          <span className="text-[#CBD5E1]">
            {modelFile ?? 'brain_unet.onnx'} · {inferenceMs !== undefined ? `${inferenceMs} ms` : '—'}
          </span>
        </div>
      </div>
    </section>
  );
}
