'use client';

import React, { useEffect, useRef, useState, useCallback } from 'react';
import { RotateCcw } from 'lucide-react';
import type { DecodedVolume, TumorPinpoint } from './volumeUtils';

interface Volume3DCanvasProps {
  volume: DecodedVolume;
  pinpoint: TumorPinpoint | null;
  cursorX: number; // in volume coords [0..W-1]
  cursorY: number; // in volume coords [0..H-1]
  cursorZ: number; // in volume coords [0..Z-1]
  showCore: boolean;
  showMean: boolean;
  showOuter: boolean;
  showCrosshairs: boolean;
  opacity: number;
}

interface ProjectedItem {
  sx: number;
  sy: number;
  depth: number;
  kind: 0 | 1 | 2 | 3; // 0=brain, 1=outer, 2=mean, 3=core
  val: number;
}

export function Volume3DCanvas({
  volume,
  pinpoint,
  cursorX,
  cursorY,
  cursorZ,
  showCore,
  showMean,
  showOuter,
  showCrosshairs,
  opacity,
}: Volume3DCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{ active: boolean; lx: number; ly: number }>({
    active: false,
    lx: 0,
    ly: 0,
  });

  // Camera state: oblique superior-anterior-left clinical viewing angle
  const [yaw, setYaw] = useState(-0.62);
  const [pitch, setPitch] = useState(0.52);
  const [zoom, setZoom] = useState(1.18);
  const [size, setSize] = useState({ w: 480, h: 320 });

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect && rect.width > 40 && rect.height > 40) {
        setSize({ w: Math.round(rect.width), h: Math.round(rect.height) });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const renderScene = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    canvas.width = Math.max(1, Math.round(size.w * dpr));
    canvas.height = Math.max(1, Math.round(size.h * dpr));
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = size.w;
    const H = size.h;
    ctx.fillStyle = '#06080C';
    ctx.fillRect(0, 0, W, H);

    const cxScreen = W / 2;
    const cyScreen = H / 2 + 4;
    const scaleBase = Math.min(W, H) * 0.36 * zoom;
    const fov = 4.2;

    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);

    // Coordinate mapping:
    // Volume x (left=Right, right=Left), y (top=Ant, bot=Post), z (0=Inf, Z-1=Sup)
    // Map to 3D right-handed screen: X = vx, Y = -vz (so Superior points UP), Z = vy
    const project = (vx: number, vy: number, vz: number): [number, number, number] => {
      const wx = vx;
      const wy = -vz;
      const wz = vy;

      const rx = wx * cosY + wz * sinY;
      const rz1 = -wx * sinY + wz * cosY;

      const ry = wy * cosP - rz1 * sinP;
      const rz = wy * sinP + rz1 * cosP;

      const persp = fov / Math.max(1.2, fov + rz);
      return [cxScreen + rx * scaleBase * persp, cyScreen + ry * scaleBase * persp, rz];
    };

    const [hx, hy, hz] = volume.physScale;

    // 1. Subtle 3D bounding wireframe box
    const corners: [number, number, number][] = [
      [-hx, -hy, -hz],
      [hx, -hy, -hz],
      [hx, hy, -hz],
      [-hx, hy, -hz],
      [-hx, -hy, hz],
      [hx, -hy, hz],
      [hx, hy, hz],
      [-hx, hy, hz],
    ];
    const pCorners = corners.map(([x, y, z]) => project(x, y, z));
    const edges: [number, number][] = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    ctx.strokeStyle = 'rgba(30, 38, 51, 0.9)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const [a, b] of edges) {
      ctx.moveTo(pCorners[a][0], pCorners[a][1]);
      ctx.lineTo(pCorners[b][0], pCorners[b][1]);
    }
    ctx.stroke();

    // 2. Faint active axial Z-slice plane frame
    const nzActive = ((cursorZ / Math.max(volume.Z - 1, 1)) * 2 - 1) * hz;
    const sliceRect = [
      project(-hx, -hy, nzActive),
      project(hx, -hy, nzActive),
      project(hx, hy, nzActive),
      project(-hx, hy, nzActive),
    ];
    ctx.fillStyle = 'rgba(56, 189, 248, 0.04)';
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(sliceRect[0][0], sliceRect[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(sliceRect[i][0], sliceRect[i][1]);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // 3. Gather & depth-sort translucent brain silhouette + 3-zone CRC tumor surface
    const items: ProjectedItem[] = [];
    for (let i = 0; i < volume.brainPoints.length; i++) {
      const p = volume.brainPoints[i];
      const [sx, sy, depth] = project(p.x, p.y, p.z);
      items.push({ sx, sy, depth, kind: 0, val: p.val });
    }

    for (let i = 0; i < volume.tumorPoints.length; i++) {
      const p = volume.tumorPoints[i];
      const k = p.val as 1 | 2 | 3;
      if ((k === 1 && !showOuter) || (k === 2 && !showMean) || (k === 3 && !showCore)) continue;
      const [sx, sy, depth] = project(p.x, p.y, p.z);
      items.push({ sx, sy, depth, kind: k, val: p.val });
    }

    // Back-to-front painter's algorithm (larger rz = farther)
    items.sort((a, b) => b.depth - a.depth);

    const tumorAlpha = Math.max(0.25, Math.min(1, opacity));
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const depthShade = Math.max(0.45, Math.min(1.0, 0.85 - it.depth * 0.25));
      if (it.kind === 0) {
        const a = Math.max(0.05, Math.min(0.24, it.val * 0.22 * depthShade));
        ctx.fillStyle = `rgba(148, 163, 184, ${a.toFixed(3)})`;
        const r = it.val > 0.5 ? 1.35 : 1.05;
        ctx.fillRect(it.sx - r * 0.5, it.sy - r * 0.5, r, r);
      } else if (it.kind === 1) {
        // Outer 90% CRC Safety Margin — Emerald (#10B981)
        const a = tumorAlpha * 0.30 * depthShade;
        ctx.fillStyle = `rgba(16, 185, 129, ${a.toFixed(3)})`;
        ctx.fillRect(it.sx - 1.4, it.sy - 1.4, 2.8, 2.8);
      } else if (it.kind === 2) {
        // Expected Mean — Amber (#F59E0B)
        const a = tumorAlpha * 0.65 * depthShade;
        ctx.fillStyle = `rgba(245, 158, 11, ${a.toFixed(3)})`;
        ctx.fillRect(it.sx - 1.7, it.sy - 1.7, 3.4, 3.4);
      } else {
        // Definite Core — Red (#EF4444)
        const a = tumorAlpha * 0.92 * depthShade;
        ctx.fillStyle = `rgba(239, 68, 68, ${a.toFixed(3)})`;
        ctx.fillRect(it.sx - 1.9, it.sy - 1.9, 3.8, 3.8);
      }
    }

    // 4. 3D Crosshair Target Lines piercing the active (cursorX, cursorY, cursorZ)
    if (showCrosshairs) {
      const tx = ((cursorX / Math.max(volume.W - 1, 1)) * 2 - 1) * hx;
      const ty = ((cursorY / Math.max(volume.H - 1, 1)) * 2 - 1) * hy;
      const tz = nzActive;

      const axisLines: Array<[[number, number, number], [number, number, number], string]> = [
        [[-hx, ty, tz], [hx, ty, tz], 'rgba(56, 189, 248, 0.72)'],
        [[tx, -hy, tz], [tx, hy, tz], 'rgba(56, 189, 248, 0.72)'],
        [[tx, ty, -hz], [tx, ty, hz], 'rgba(56, 189, 248, 0.72)'],
      ];

      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      for (const [p0, p1, col] of axisLines) {
        const a = project(p0[0], p0[1], p0[2]);
        const b = project(p1[0], p1[1], p1[2]);
        ctx.strokeStyle = col;
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();
      }
      ctx.restore();

      const [px, py] = project(tx, ty, tz);
      ctx.strokeStyle = '#E0F2FE';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#38BDF8';
      ctx.beginPath();
      ctx.arc(px, py, 2, 0, Math.PI * 2);
      ctx.fill();
    }

    // 5. Primary Tumor Centroid Marker (if distinct from active cursor)
    if (pinpoint?.has_tumor) {
      const mx = (pinpoint.centroid.x_norm * 2 - 1) * hx;
      const my = (pinpoint.centroid.y_norm * 2 - 1) * hy;
      const mz = (pinpoint.centroid.z_norm * 2 - 1) * hz;
      const [cxp, cyp] = project(mx, my, mz);
      ctx.strokeStyle = '#FCA5A5';
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(cxp - 6, cyp);
      ctx.lineTo(cxp + 6, cyp);
      ctx.moveTo(cxp, cyp - 6);
      ctx.lineTo(cxp, cyp + 6);
      ctx.stroke();
    }

    // 6. Subtle 3D Orientation Compass (top-right corner)
    const ox = W - 40;
    const oy = 40;
    const axisLen = 20;
    const axes: Array<{ label: string; v: [number, number, number]; color: string }> = [
      { label: 'L', v: [1, 0, 0], color: '#94A3B8' },
      { label: 'P', v: [0, 1, 0], color: '#94A3B8' },
      { label: 'S', v: [0, 0, 1], color: '#38BDF8' },
    ];
    ctx.font = '600 9px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const ax of axes) {
      const wx = ax.v[0];
      const wy = -ax.v[2];
      const wz = ax.v[1];
      const rx = wx * cosY + wz * sinY;
      const rz1 = -wx * sinY + wz * cosY;
      const ry = wy * cosP - rz1 * sinP;
      const ex = ox + rx * axisLen;
      const ey = oy + ry * axisLen;
      ctx.strokeStyle = ax.color;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.fillStyle = ax.color;
      ctx.fillText(ax.label, ox + rx * (axisLen + 8), oy + ry * (axisLen + 8));
    }
  }, [volume, pinpoint, cursorX, cursorY, cursorZ, showCore, showMean, showOuter, showCrosshairs, opacity, yaw, pitch, zoom, size]);

  useEffect(() => {
    renderScene();
  }, [renderScene]);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    dragRef.current = { active: true, lx: e.clientX, ly: e.clientY };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragRef.current.active) return;
    const dx = e.clientX - dragRef.current.lx;
    const dy = e.clientY - dragRef.current.ly;
    dragRef.current.lx = e.clientX;
    dragRef.current.ly = e.clientY;
    setYaw((prev) => prev + dx * 0.0085);
    setPitch((prev) => Math.max(-1.42, Math.min(1.42, prev + dy * 0.0085)));
  };

  const handlePointerUp = () => {
    dragRef.current.active = false;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    setZoom((prev) => Math.max(0.65, Math.min(2.4, prev - e.deltaY * 0.0008)));
  };

  const setPreset = (preset: 'iso' | 'a' | 'c' | 's') => {
    if (preset === 'iso') {
      setYaw(-0.62);
      setPitch(0.52);
      setZoom(1.18);
    } else if (preset === 'a') {
      setYaw(0);
      setPitch(1.42);
      setZoom(1.15);
    } else if (preset === 'c') {
      setYaw(0);
      setPitch(0);
      setZoom(1.18);
    } else {
      setYaw(Math.PI / 2);
      setPitch(0);
      setZoom(1.18);
    }
  };

  return (
    <div
      ref={containerRef}
      className="relative w-full h-full min-h-[240px] bg-[#06080C] select-none overflow-hidden"
    >
      <canvas
        ref={canvasRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={handlePointerUp}
        onWheel={handleWheel}
        onDoubleClick={() => setPreset('iso')}
        className="w-full h-full block cursor-grab active:cursor-grabbing"
      />

      {/* Top-Left Plane Tag */}
      <div className="pointer-events-none absolute top-2 left-2.5 flex items-center gap-2 text-[10px] font-mono">
        <span className="text-[#E2E8F0] font-semibold tracking-wider">3D VOLUME</span>
        <span className="text-[#64748B]">DRAG TO ORBIT · SCROLL ZOOM</span>
      </div>

      {/* Bottom-Left Camera Presets */}
      <div className="absolute bottom-2 left-2.5 flex items-center gap-1">
        {(
          [
            { id: 'iso', label: '3D' },
            { id: 'a', label: 'AX' },
            { id: 'c', label: 'CO' },
            { id: 's', label: 'SA' },
          ] as const
        ).map((btn) => (
          <button
            key={btn.id}
            type="button"
            onClick={() => setPreset(btn.id)}
            className="px-1.5 py-0.5 text-[9px] font-mono bg-[#12161F]/90 hover:bg-[#1E2633] border border-[#2C3749] text-[#CBD5E1] rounded-[2px] transition-colors"
          >
            {btn.label}
          </button>
        ))}
        <button
          type="button"
          title="Reset 3D View"
          onClick={() => setPreset('iso')}
          className="p-0.5 bg-[#12161F]/90 hover:bg-[#1E2633] border border-[#2C3749] text-[#94A3B8] hover:text-[#E2E8F0] rounded-[2px] transition-colors"
        >
          <RotateCcw size={10} />
        </button>
      </div>

      {/* Bottom-Right Subtle Region Badge */}
      {pinpoint?.has_tumor && (
        <div className="pointer-events-none absolute bottom-2 right-2.5 text-[10px] font-mono tabular-nums text-[#CBD5E1] bg-[#0B0E14]/85 border border-[#1E2633] px-2 py-0.5 rounded-[2px]">
          {pinpoint.anatomical_region} · {pinpoint.volume_cm3.mean.toFixed(2)} cm³
        </div>
      )}
    </div>
  );
}
