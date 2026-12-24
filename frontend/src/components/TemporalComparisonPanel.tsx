'use client';

import React, { useState, useRef, useEffect, useCallback } from 'react';
import { Upload } from 'lucide-react';
import axios from 'axios';

interface HeatmapPoint {
  x: number;
  y: number;
  value: number;
}

interface ScanResult {
  prediction: { has_tumor: boolean; tumor_probability: number };
  heatmap_data: HeatmapPoint[];
  bounding_boxes: number[][];
  overlay_png_base64?: string;
  base_image_png?: string;
}

interface ComparisonMetrics {
  probability_delta: number;
  volume_delta_percent: number;
  uncertainty_delta: number;
  vdt_days: number | null;
  vdt_interpretation: string | null;
  severity: 'stable' | 'moderate' | 'critical';
}

interface CompareResponse {
  status: string;
  scan_a: ScanResult;
  scan_b: ScanResult;
  metrics: ComparisonMetrics;
}

function DualCanvas({
  imageFile,
  baseImagePng,
  overlayB64,
  label,
}: {
  imageFile: File | null;
  baseImagePng?: string;
  overlayB64?: string;
  label: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);

  const draw = useCallback(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const W = canvas.width;
    const H = canvas.height;
    ctx.fillStyle = '#06080C';
    ctx.fillRect(0, 0, W, H);
    if (!imageFile && !baseImagePng) return;

    const url = baseImagePng
      ? `data:image/png;base64,${baseImagePng}`
      : imageFile
      ? URL.createObjectURL(imageFile)
      : '';
    const img = new Image();
    img.onload = () => {
      const s = Math.min(W / img.width, H / img.height);
      const dw = img.width * s;
      const dh = img.height * s;
      const dx = (W - dw) / 2;
      const dy = (H - dh) / 2;
      ctx.drawImage(img, dx, dy, dw, dh);
      if (overlayB64) {
        const ov = new Image();
        ov.onload = () => {
          ctx.save();
          ctx.globalAlpha = 0.7;
          ctx.drawImage(ov, dx, dy, dw, dh);
          ctx.restore();
        };
        ov.src = `data:image/png;base64,${overlayB64}`;
      }
      if (!baseImagePng && url) URL.revokeObjectURL(url);
    };
    img.src = url;
  }, [imageFile, baseImagePng, overlayB64]);

  useEffect(() => {
    draw();
  }, [draw]);

  return (
    <div className="bg-[#06080C] border border-[#1E2633] rounded overflow-hidden">
      <div className="px-3 py-1.5 border-b border-[#1E2633] bg-[#0E121A] text-[11px] font-mono text-[#94A3B8]">
        {label}
      </div>
      <canvas ref={ref} width={384} height={384} className="w-full h-auto aspect-square object-contain" />
    </div>
  );
}

export function TemporalComparisonPanel({
  apiBase,
  organ = 'BRAIN',
}: {
  apiBase: string;
  organ?: string;
}) {
  const [scanA, setScanA] = useState<File | null>(null);
  const [scanB, setScanB] = useState<File | null>(null);
  const [dateA, setDateA] = useState('');
  const [dateB, setDateB] = useState('');
  const [result, setResult] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleCompare = async () => {
    if (!scanA || !scanB) {
      setError('Select both baseline and follow-up scans.');
      return;
    }
    setLoading(true);
    setError('');
    setResult(null);
    const fd = new FormData();
    fd.append('scan_a', scanA);
    fd.append('scan_b', scanB);
    fd.append('organ', organ);
    if (dateA) fd.append('timestamp_a', dateA);
    if (dateB) fd.append('timestamp_b', dateB);
    try {
      const res = await axios.post<CompareResponse>(`${apiBase}/compare`, fd);
      setResult(res.data);
    } catch (err) {
      let msg = 'Comparison failed.';
      if (axios.isAxiosError(err) && err.response?.data?.detail) {
        msg = String(err.response.data.detail);
      }
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  const m = result?.metrics;

  return (
    <section className="bg-[#12161F] border border-[#1E2633] rounded-md overflow-hidden">
      <div className="flex items-center justify-between px-4 py-3 border-b border-[#1E2633]">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-[#E2E8F0]">
          Temporal Comparison &amp; Volume Doubling Time
        </h2>
        <button
          type="button"
          onClick={handleCompare}
          disabled={!scanA || !scanB || loading}
          className="px-3 py-1 text-xs font-medium bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/40 text-sky-300 rounded disabled:opacity-40"
        >
          {loading ? 'Running…' : 'Run Comparison'}
        </button>
      </div>

      <div className="p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
        {(['a', 'b'] as const).map((side) => {
          const file = side === 'a' ? scanA : scanB;
          const setFile = side === 'a' ? setScanA : setScanB;
          const date = side === 'a' ? dateA : dateB;
          const setDate = side === 'a' ? setDateA : setDateB;
          const title = side === 'a' ? 'BASELINE SCAN' : 'FOLLOW-UP SCAN';
          const prob =
            side === 'a' ? result?.scan_a.prediction.tumor_probability : result?.scan_b.prediction.tumor_probability;
          const ov = side === 'a' ? result?.scan_a.overlay_png_base64 : result?.scan_b.overlay_png_base64;
          const basePng = side === 'a' ? result?.scan_a.base_image_png : result?.scan_b.base_image_png;

          return (
            <div key={side} className="flex flex-col gap-2">
              <div className="flex items-center gap-2">
                <label className="flex-1 inline-flex items-center gap-2 cursor-pointer px-3 py-1.5 bg-[#0B0E14] border border-[#1E2633] hover:border-[#2C3749] rounded text-xs text-[#CBD5E1] truncate">
                  <Upload size={12} className="text-[#64748B] shrink-0" />
                  <input
                    type="file"
                    accept="image/*,.dcm,.tif,.tiff"
                    className="hidden"
                    onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                  />
                  <span className="truncate font-mono">{file ? file.name : `Load ${title.toLowerCase()}…`}</span>
                </label>
                <input
                  type="date"
                  value={date}
                  onChange={(e) => setDate(e.target.value)}
                  className="bg-[#0B0E14] border border-[#1E2633] rounded px-2 py-1.5 text-xs font-mono text-[#CBD5E1]"
                />
              </div>
              <DualCanvas
                imageFile={file}
                baseImagePng={basePng}
                overlayB64={ov}
                label={prob !== undefined ? `${title} · Peak Prob ${prob.toFixed(1)}%` : title}
              />
            </div>
          );
        })}
      </div>

      {error && (
        <div className="mx-4 mb-4 px-3 py-2 bg-red-500/10 border border-red-500/30 rounded text-xs text-red-300 font-mono">
          {error}
        </div>
      )}

      {m && (
        <div className="grid grid-cols-2 sm:grid-cols-4 divide-x divide-[#1E2633] border-t border-[#1E2633] bg-[#0E121A] text-xs font-mono tabular-nums">
          <div className="px-4 py-3">
            <span className="block text-[10px] text-[#64748B] uppercase">Probability Δ</span>
            <span className="text-sm font-semibold text-[#E2E8F0]">
              {m.probability_delta > 0 ? '+' : ''}
              {m.probability_delta.toFixed(2)}%
            </span>
          </div>
          <div className="px-4 py-3">
            <span className="block text-[10px] text-[#64748B] uppercase">Volume Δ</span>
            <span className="text-sm font-semibold text-[#E2E8F0]">
              {m.volume_delta_percent > 0 ? '+' : ''}
              {m.volume_delta_percent.toFixed(2)}%
            </span>
          </div>
          <div className="px-4 py-3">
            <span className="block text-[10px] text-[#64748B] uppercase">Uncertainty Δ</span>
            <span className="text-sm font-semibold text-[#E2E8F0]">
              {m.uncertainty_delta > 0 ? '+' : ''}
              {m.uncertainty_delta.toFixed(2)}%
            </span>
          </div>
          <div className="px-4 py-3">
            <span className="block text-[10px] text-[#64748B] uppercase">Assessment / VDT</span>
            <span className="text-sm font-semibold uppercase text-sky-300">
              {m.severity}
              {m.vdt_days !== null ? ` · ${m.vdt_days} d` : ''}
            </span>
          </div>
        </div>
      )}
    </section>
  );
}
