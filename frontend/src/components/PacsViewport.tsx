'use client';

import React, { useRef, useEffect, useCallback, useState } from 'react';
import { Upload, Loader2, RefreshCw, FolderOpen } from 'lucide-react';

export interface HeatmapPoint {
  x: number;
  y: number;
  value: number;
}

export interface ZoneMasksMeta {
  corePx: number;
  meanPx: number;
  outerPx: number;
}

interface PacsViewportProps {
  originalImageSrc: string | null;
  baseImagePng?: string | null;
  fileName: string | null;
  fileSizeBytes: number | null;
  overlayPngBase64: string | null;
  heatmapData: HeatmapPoint[];
  boundingBoxes: number[][];
  isProcessing: boolean;
  modelFile?: string;
  contextMode?: string;
  ttaPasses?: number;
  inferenceMs?: number;
  onFileSelected: (file: File) => void;
  onFilesSelected?: (files: File[]) => void;
  processingLabel?: string;
}

async function readAllFilesFromDataTransfer(dt: DataTransfer): Promise<File[]> {
  const items = dt.items;
  if (!items || items.length === 0) {
    return Array.from(dt.files || []);
  }
  const files: File[] = [];

  const traverseEntry = async (entry: FileSystemEntry): Promise<void> => {
    if (entry.isFile) {
      const f = await new Promise<File>((resolve, reject) => {
        (entry as FileSystemFileEntry).file(resolve, reject);
      });
      files.push(f);
    } else if (entry.isDirectory) {
      const reader = (entry as FileSystemDirectoryEntry).createReader();
      const readAllEntries = async (): Promise<FileSystemEntry[]> => {
        const all: FileSystemEntry[] = [];
        while (true) {
          const batch = await new Promise<FileSystemEntry[]>((resolve, reject) => {
            reader.readEntries(resolve, reject);
          });
          if (!batch.length) break;
          all.push(...batch);
        }
        return all;
      };
      const entries = await readAllEntries();
      for (const child of entries) {
        await traverseEntry(child);
      }
    }
  };

  const entries: FileSystemEntry[] = [];
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    if (item.kind === 'file' && typeof item.webkitGetAsEntry === 'function') {
      const entry = item.webkitGetAsEntry();
      if (entry) entries.push(entry);
    }
  }
  if (entries.length > 0) {
    for (const e of entries) {
      await traverseEntry(e);
    }
    return files;
  }
  return Array.from(dt.files || []);
}

export function PacsViewport({
  originalImageSrc,
  baseImagePng,
  fileName,
  fileSizeBytes,
  overlayPngBase64,
  heatmapData,
  boundingBoxes,
  isProcessing,
  modelFile,
  contextMode,
  ttaPasses,
  inferenceMs,
  onFileSelected,
  onFilesSelected,
  processingLabel,
}: PacsViewportProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);

  const [showCore, setShowCore] = useState(true);
  const [showMean, setShowMean] = useState(true);
  const [showOuter, setShowOuter] = useState(true);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [showRoiBox, setShowRoiBox] = useState(false);
  const [opacity, setOpacity] = useState(0.75);
  const [isDragging, setIsDragging] = useState(false);

  // Prefer backend-decoded PNG so .tif/.tiff/.dcm render natively in Chrome without black viewports
  const displaySrc = baseImagePng ? `data:image/png;base64,${baseImagePng}` : originalImageSrc;

  const drawFrame = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#06080C';
    ctx.fillRect(0, 0, W, H);

    if (!displaySrc) return;

    const baseImg = new Image();
    baseImg.onload = () => {
      // Fit image cleanly preserving aspect ratio (DICOM-style letterboxing)
      const scale = Math.min(W / baseImg.width, H / baseImg.height);
      const dw = baseImg.width * scale;
      const dh = baseImg.height * scale;
      const dx = (W - dw) / 2;
      const dy = (H - dh) / 2;
      ctx.drawImage(baseImg, dx, dy, dw, dh);

      if (isProcessing) return;

      const drawVectorLayers = () => {
        if (showHeatmap && heatmapData.length > 0) {
          ctx.save();
          ctx.globalAlpha = opacity;
          for (const pt of heatmapData) {
            const x = dx + pt.x * dw;
            const y = dy + pt.y * dh;
            const r = Math.max(8, pt.value * 24);
            const g = ctx.createRadialGradient(x, y, 0, x, y, r);
            g.addColorStop(0, `rgba(56, 189, 248, ${Math.min(0.7, pt.value)})`);
            g.addColorStop(1, 'rgba(56, 189, 248, 0)');
            ctx.fillStyle = g;
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.restore();
        }

        if (showRoiBox && boundingBoxes.length > 0) {
          ctx.save();
          ctx.strokeStyle = '#E2E8F0';
          ctx.lineWidth = 1.5;
          ctx.setLineDash([4, 3]);
          for (const box of boundingBoxes) {
            const bx = dx + box[0] * dw;
            const by = dy + box[1] * dh;
            const bw = box[2] * dw;
            const bh = box[3] * dh;
            ctx.strokeRect(bx, by, bw, bh);
            if (box[4] !== undefined) {
              ctx.setLineDash([]);
              ctx.fillStyle = '#0B0E14';
              const label = `${(box[4] * 100).toFixed(1)}%`;
              ctx.font = '600 11px ui-monospace, monospace';
              const tw = ctx.measureText(label).width;
              ctx.fillRect(bx, Math.max(dy, by - 16), tw + 8, 16);
              ctx.fillStyle = '#E2E8F0';
              ctx.fillText(label, bx + 4, Math.max(dy + 12, by - 4));
              ctx.setLineDash([4, 3]);
            }
          }
          ctx.restore();
        }
      };

      // Filter CRC RGBA PNG pixels selectively by toggled zone color
      if (overlayPngBase64 && (showCore || showMean || showOuter)) {
        const overlay = new Image();
        overlay.onload = () => {
          const off = document.createElement('canvas');
          off.width = overlay.width;
          off.height = overlay.height;
          const octx = off.getContext('2d');
          if (octx) {
            octx.drawImage(overlay, 0, 0);
            if (!(showCore && showMean && showOuter)) {
              const imgData = octx.getImageData(0, 0, off.width, off.height);
              const d = imgData.data;
              for (let i = 0; i < d.length; i += 4) {
                if (d[i + 3] === 0) continue;
                const r = d[i];
                const g = d[i + 1];
                const b = d[i + 2];
                const isRed = r > 180 && g < 110;
                const isAmber = r > 180 && g >= 110 && b < 90;
                const isGreen = g > 140 && r < 90;
                if ((isRed && !showCore) || (isAmber && !showMean) || (isGreen && !showOuter)) {
                  d[i + 3] = 0;
                }
              }
              octx.putImageData(imgData, 0, 0);
            }
            ctx.save();
            ctx.globalAlpha = opacity;
            ctx.drawImage(off, dx, dy, dw, dh);
            ctx.restore();
          }
          drawVectorLayers();
        };
        overlay.src = `data:image/png;base64,${overlayPngBase64}`;
      } else {
        drawVectorLayers();
      }
    };
    baseImg.src = displaySrc;
  }, [
    displaySrc,
    overlayPngBase64,
    heatmapData,
    boundingBoxes,
    isProcessing,
    showCore,
    showMean,
    showOuter,
    showHeatmap,
    showRoiBox,
    opacity,
  ]);

  useEffect(() => {
    drawFrame();
  }, [drawFrame]);

  const dispatchFiles = (files: File[]) => {
    if (files.length === 0) return;
    if (files.length === 1) {
      onFileSelected(files[0]);
    } else if (onFilesSelected) {
      onFilesSelected(files);
    } else {
      onFileSelected(files[0]);
    }
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const files = await readAllFilesFromDataTransfer(e.dataTransfer);
    dispatchFiles(files);
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    dispatchFiles(files);
    e.target.value = '';
  };

  const handleFolderChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    if (files.length > 0 && onFilesSelected) {
      onFilesSelected(files);
    } else {
      dispatchFiles(files);
    }
    e.target.value = '';
  };

  const toggleBtnClass = (active: boolean, dotColor: string) =>
    `inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium rounded border transition-colors ${
      active
        ? 'bg-[#161B26] border-[#2C3749] text-[#E2E8F0]'
        : 'bg-transparent border-[#1E2633] text-[#64748B] hover:text-[#94A3B8]'
    } ${dotColor}`;

  return (
    <section className="flex flex-col bg-[#12161F] border border-[#1E2633] rounded-md overflow-hidden min-h-[calc(100vh-84px)]">
      {/* Viewport Layer Toolbar */}
      <div className="flex items-center justify-between gap-3 px-3 py-2 bg-[#12161F] border-b border-[#1E2633] flex-wrap">
        <div className="flex items-center gap-1.5 flex-wrap">
          <button type="button" onClick={() => setShowCore((v) => !v)} className={toggleBtnClass(showCore, '')}>
            <span className="w-2 h-2 rounded-[2px] bg-[#EF4444]" />
            Core
          </button>
          <button type="button" onClick={() => setShowMean((v) => !v)} className={toggleBtnClass(showMean, '')}>
            <span className="w-2 h-2 rounded-[2px] bg-[#F59E0B]" />
            Mean
          </button>
          <button type="button" onClick={() => setShowOuter((v) => !v)} className={toggleBtnClass(showOuter, '')}>
            <span className="w-2 h-2 rounded-[2px] bg-[#10B981]" />
            90% Safety
          </button>
          <button type="button" onClick={() => setShowHeatmap((v) => !v)} className={toggleBtnClass(showHeatmap, '')}>
            <span className="w-2 h-2 rounded-full bg-[#38BDF8]" />
            Uncertainty
          </button>
          <button type="button" onClick={() => setShowRoiBox((v) => !v)} className={toggleBtnClass(showRoiBox, '')}>
            ROI Box
          </button>
        </div>

        <div className="flex items-center gap-3">
          <label className="flex items-center gap-2 text-[11px] text-[#94A3B8]">
            <span>Opacity</span>
            <input
              type="range"
              min={0.1}
              max={1}
              step={0.05}
              value={opacity}
              onChange={(e) => setOpacity(parseFloat(e.target.value))}
              className="pacs-slider w-20"
            />
            <span className="font-mono tabular-nums text-[#E2E8F0] w-8 text-right">
              {Math.round(opacity * 100)}%
            </span>
          </label>

          <button
            type="button"
            onClick={() => folderInputRef.current?.click()}
            disabled={isProcessing}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium bg-[#161B26] hover:bg-[#1E2633] border border-[#2C3749] text-[#E2E8F0] rounded transition-colors disabled:opacity-50"
          >
            <FolderOpen size={12} />
            Load Stack
          </button>

          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            disabled={isProcessing}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium bg-[#161B26] hover:bg-[#1E2633] border border-[#2C3749] text-[#E2E8F0] rounded transition-colors disabled:opacity-50"
          >
            {originalImageSrc ? <RefreshCw size={12} /> : <Upload size={12} />}
            {originalImageSrc ? 'Replace Scan' : 'Load Scan'}
          </button>
        </div>
      </div>

      {/* Main Dark Radiology Canvas */}
      <div
        onDrop={handleDrop}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        className={`relative flex-1 bg-[#06080C] flex items-center justify-center p-4 min-h-[460px] ${
          isDragging ? 'ring-2 ring-inset ring-sky-400/70' : ''
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          multiple
          accept="image/*,.dcm,.dicom,.tif,.tiff"
          className="hidden"
          onChange={handleInputChange}
        />
        <input
          ref={folderInputRef}
          type="file"
          multiple
          // @ts-expect-error webkitdirectory is supported in Chromium/Safari/Firefox
          webkitdirectory=""
          directory=""
          className="hidden"
          onChange={handleFolderChange}
        />

        {!displaySrc ? (
          <div className="w-full max-w-md border border-dashed border-[#2C3749] hover:border-sky-500/60 bg-[#0B0E14] rounded-md px-8 py-10 flex flex-col items-center gap-4 transition-colors">
            <Upload size={24} className="text-[#64748B]" />
            <div className="text-center">
              <p className="text-sm font-medium text-[#E2E8F0]">
                Drop a single MRI slice or entire patient folder (20+ slices)
              </p>
              <p className="text-xs text-[#64748B] mt-1 font-mono">
                PNG · JPEG · TIFF · DICOM (.dcm) · auto Z-sort · skips *_mask
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#161B26] hover:bg-[#1E2633] border border-[#2C3749] text-[#E2E8F0] rounded transition-colors"
              >
                <Upload size={12} />
                Select File(s)
              </button>
              <button
                type="button"
                onClick={() => folderInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#0B0E14] hover:bg-[#161B26] border border-[#2C3749] text-sky-300 rounded transition-colors"
              >
                <FolderOpen size={12} />
                Select Patient Folder
              </button>
            </div>
          </div>
        ) : (
          <canvas
            ref={canvasRef}
            width={768}
            height={768}
            className="w-full max-w-[680px] h-auto aspect-square object-contain"
          />
        )}

        {isProcessing && (
          <div className="absolute inset-0 bg-[#06080C]/75 flex items-center justify-center">
            <div className="flex items-center gap-2.5 bg-[#12161F] border border-[#2C3749] px-4 py-2.5 rounded text-xs font-mono text-[#E2E8F0]">
              <Loader2 size={14} className="animate-spin text-sky-400" />
              {processingLabel || 'Running 4-way TTA + Conformal Risk Control…'}
            </div>
          </div>
        )}
      </div>

      {/* Compact DICOM-Style Metadata Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-4 divide-x divide-[#1E2633] border-t border-[#1E2633] bg-[#0E121A] text-[11px] font-mono tabular-nums">
        <div className="px-3 py-2 truncate">
          <span className="text-[#64748B] mr-1.5">FILE</span>
          <span className="text-[#CBD5E1]">{fileName ?? '—'}</span>
          {fileSizeBytes !== null && (
            <span className="text-[#64748B] ml-1.5">({(fileSizeBytes / 1024).toFixed(1)} KB)</span>
          )}
        </div>
        <div className="px-3 py-2 truncate">
          <span className="text-[#64748B] mr-1.5">MODEL</span>
          <span className="text-[#CBD5E1]">{modelFile ?? 'brain_unet.onnx'}</span>
        </div>
        <div className="px-3 py-2 truncate">
          <span className="text-[#64748B] mr-1.5">CTX</span>
          <span className="text-[#CBD5E1]">
            {contextMode ? `${contextMode} (${ttaPasses ?? 8}x)` : '—'}
          </span>
        </div>
        <div className="px-3 py-2 truncate">
          <span className="text-[#64748B] mr-1.5">LAT</span>
          <span className="text-[#CBD5E1]">{inferenceMs !== undefined ? `${inferenceMs} ms` : '—'}</span>
        </div>
      </div>
    </section>
  );
}
