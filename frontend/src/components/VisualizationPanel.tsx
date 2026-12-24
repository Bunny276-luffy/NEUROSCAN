'use client';

import React, { useRef, useEffect, useCallback, useState } from 'react';
import { Eye, Focus, Layers } from 'lucide-react';

interface HeatmapPoint {
  x: number;
  y: number;
  value: number;
}

interface VisualizationPanelProps {
  originalImageSrc: string | null;
  overlayPngBase64?: string | null;
  heatmapData: HeatmapPoint[];
  boundingBoxes: number[][];
  isProcessing: boolean;
  contextMode?: string;
}

export function VisualizationPanel({
  originalImageSrc,
  overlayPngBase64,
  heatmapData,
  boundingBoxes,
  isProcessing,
  contextMode,
}: VisualizationPanelProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [showCRCZones, setShowCRCZones] = useState(true);
  const [showUncertainty, setShowUncertainty] = useState(false);
  const [showBoxes, setShowBoxes] = useState(true);

  const drawVisualization = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const W = canvas.width;
    const H = canvas.height;

    const drawVectorOverlays = () => {
      if (showUncertainty && heatmapData && heatmapData.length > 0) {
        for (const pt of heatmapData) {
          const x = pt.x * W;
          const y = pt.y * H;
          const r = Math.max(8, pt.value * 22);
          const grad = ctx.createRadialGradient(x, y, 0, x, y, r);
          grad.addColorStop(0, `rgba(168, 85, 247, ${Math.min(0.65, pt.value)})`);
          grad.addColorStop(1, 'rgba(168, 85, 247, 0)');
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(x, y, r, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (showBoxes && boundingBoxes && boundingBoxes.length > 0) {
        ctx.strokeStyle = '#f87171';
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 3]);
        for (const box of boundingBoxes) {
          const bx = box[0] * W;
          const by = box[1] * H;
          const bw = box[2] * W;
          const bh = box[3] * H;
          const conf = box[4];
          ctx.strokeRect(bx, by, bw, bh);
          if (conf !== undefined) {
            ctx.setLineDash([]);
            ctx.fillStyle = 'rgba(239, 68, 68, 0.9)';
            ctx.font = 'bold 11px sans-serif';
            const text = `${(conf * 100).toFixed(1)}%`;
            const tw = ctx.measureText(text).width;
            ctx.fillRect(bx, Math.max(0, by - 18), tw + 8, 18);
            ctx.fillStyle = '#ffffff';
            ctx.fillText(text, bx + 4, Math.max(12, by - 5));
            ctx.setLineDash([5, 3]);
          }
        }
        ctx.setLineDash([]);
      }
    };

    const drawCRCAndOverlays = () => {
      if (showCRCZones && overlayPngBase64) {
        const overlayImg = new Image();
        overlayImg.onload = () => {
          ctx.drawImage(overlayImg, 0, 0, W, H);
          drawVectorOverlays();
        };
        overlayImg.src = `data:image/png;base64,${overlayPngBase64}`;
      } else {
        drawVectorOverlays();
      }
    };

    if (originalImageSrc) {
      const img = new Image();
      img.onload = () => {
        ctx.drawImage(img, 0, 0, W, H);
        if (!isProcessing) {
          drawCRCAndOverlays();
        }
      };
      img.src = originalImageSrc;
    } else {
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = '#334155';
      ctx.font = '14px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Upload a Brain MRI scan to render 3-zone CRC margins', W / 2, H / 2);
    }
  }, [originalImageSrc, overlayPngBase64, heatmapData, boundingBoxes, isProcessing, showCRCZones, showUncertainty, showBoxes]);

  useEffect(() => {
    drawVisualization();
  }, [drawVisualization]);

  return (
    <div className="panel lg:col-span-1 flex flex-col">
      <div className="panel-header justify-between">
        <div className="flex items-center gap-2">
          <Eye className="text-blue-400" size={20} />
          <h3 className="panel-title m-0">3-Zone CRC Visualization</h3>
        </div>
        {contextMode && (
          <span className="text-[10px] font-medium bg-slate-800 border border-slate-700 text-slate-300 px-2 py-0.5 rounded-full">
            {contextMode}
          </span>
        )}
      </div>

      {/* Layer toggles */}
      <div className="flex items-center gap-2 mb-3 flex-wrap">
        <Layers size={12} className="text-slate-500" />
        <button
          type="button"
          onClick={() => setShowCRCZones((v) => !v)}
          className={`text-[10px] px-2 py-0.5 rounded-full border transition-colors ${showCRCZones ? 'bg-emerald-500/20 border-emerald-500/40 text-emerald-300' : 'bg-slate-900 border-slate-700 text-slate-500'}`}
        >
          CRC 3-Zones
        </button>
        <button
          type="button"
          onClick={() => setShowUncertainty((v) => !v)}
          className={`text-[10px] px-2 py-0.5 rounded-full border transition-colors ${showUncertainty ? 'bg-purple-500/20 border-purple-500/40 text-purple-300' : 'bg-slate-900 border-slate-700 text-slate-500'}`}
        >
          Epistemic MI Map
        </button>
        <button
          type="button"
          onClick={() => setShowBoxes((v) => !v)}
          className={`text-[10px] px-2 py-0.5 rounded-full border transition-colors ${showBoxes ? 'bg-red-500/20 border-red-500/40 text-red-300' : 'bg-slate-900 border-slate-700 text-slate-500'}`}
        >
          ROI Box
        </button>
      </div>

      <div className="flex-1 relative bg-slate-950 rounded-lg overflow-hidden border border-slate-800">
        <canvas
          ref={canvasRef}
          width={512}
          height={512}
          className={`w-full h-auto aspect-square object-cover transition-opacity duration-300 ${isProcessing ? 'opacity-50 blur-sm' : 'opacity-100'}`}
        />

        {isProcessing && (
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="flex flex-col items-center gap-3 bg-slate-900/80 p-4 rounded-xl border border-slate-700 backdrop-blur-md">
              <Focus className="text-violet-400 animate-spin" size={32} />
              <span className="text-slate-200 text-sm font-medium">Running 4-way TTA + CRC…</span>
            </div>
          </div>
        )}
      </div>

      <div className="mt-3 grid grid-cols-3 gap-1.5 text-[10px] text-slate-400">
        <div className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-sm bg-red-500/80 border border-red-400" />
          <span className="truncate">Definite Core</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-sm bg-amber-500/80 border border-amber-400" />
          <span className="truncate">Expected Mean</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500/80 border border-emerald-400" />
          <span className="truncate">90% Safety Margin</span>
        </div>
      </div>
    </div>
  );
}
