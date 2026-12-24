'use client';

import React, { useCallback, useEffect, useRef, useState } from 'react';
import axios from 'axios';
import toast from 'react-hot-toast';
import { FileDown, AlertCircle, Crosshair } from 'lucide-react';
import { PacsViewport, HeatmapPoint } from '../components/PacsViewport';
import { MprQuadViewport } from '../components/MprQuadViewport';
import {
  decodeVolumePayload,
  type DecodedVolume,
  type SliceStat,
  type StackInfo,
  type TumorPinpoint,
  type VolumePayload,
} from '../components/volumeUtils';
import { ClinicalQADrawer, VQAScanContext } from '../components/ClinicalQADrawer';
import { ReviewQueuePanel } from '../components/ReviewQueuePanel';
import { TemporalComparisonPanel } from '../components/TemporalComparisonPanel';
import { API_BASE } from '../lib/api';

type OrganKey = 'BRAIN' | 'LUNG' | 'LIVER' | 'PROSTATE';
type ModeTab = 'analysis' | 'temporal' | 'queue';

interface OrganRegistryEntry {
  organ: OrganKey;
  display_name: string;
  available: boolean;
  model_file: string | null;
}

interface RadiomicsFeature {
  name: string;
  label?: string;
  value: number;
  mean?: number;
  std?: number;
  cv_percent?: number;
  stable?: boolean;
  status?: string;
  unit: string;
}

interface AnalysisResults {
  prediction: {
    has_tumor: boolean;
    tumor_probability: number;
    confidence_score: number;
  };
  uncertainty: {
    aleatoric: number;
    epistemic: number;
    total: number;
    is_high_uncertainty: boolean;
    abstain?: boolean;
    abstention_reason?: string | null;
    epistemic_threshold_percent?: number;
    review_queue_id?: number;
  };
  conformal: {
    lower_bound: number;
    upper_bound: number;
    coverage: number;
    alpha?: number;
    lambda_hat?: number;
    calibrated?: boolean;
    thresholds?: { core: number; mean: number; outer: number };
    zone_areas_px?: { core: number; mean: number; outer: number; margin_band: number; total_px: number };
    estimated_fnr?: number;
    prediction_set: string[];
    overlay_png_base64?: string;
  };
  visualizations: {
    bounding_boxes: number[][];
    heatmap_data: HeatmapPoint[];
    overlay_png_base64?: string;
    base_image_png?: string;
  };
  metadata: {
    patient_age: string;
    modality: string;
    slice_thickness: string;
    dicom_valid: boolean;
    model_used: string;
    model_file?: string;
    inference_time_ms: number;
    calibrated: boolean;
    organ: string;
    organ_label: string;
    context_mode?: string;
    tta_passes?: number;
    num_slices?: number;
    sort_source?: string;
    skipped_masks_count?: number;
  };
  tumor_pinpoint?: TumorPinpoint;
  slice_stats?: SliceStat[];
  volume?: VolumePayload;
}

interface UPRadiomicsPayload {
  feature_list: RadiomicsFeature[];
  retention_percent: number;
  cv_threshold: number;
}

interface AnalyzeApiResponse {
  status: string;
  results: AnalysisResults;
  radiomics: RadiomicsFeature[];
  up_radiomics?: UPRadiomicsPayload;
  review_queue_id?: number | null;
  stack_info?: StackInfo;
}

const ORGAN_SHORT_LABELS: Record<OrganKey, string> = {
  BRAIN: 'Brain MRI',
  LUNG: 'Lung CT',
  LIVER: 'Liver CT',
  PROSTATE: 'Prostate MRI',
};

export default function WorkstationPage() {
  const [activeTab, setActiveTab] = useState<ModeTab>('analysis');
  const [selectedOrgan, setSelectedOrgan] = useState<OrganKey>('BRAIN');
  const [organStatus, setOrganStatus] = useState<Partial<Record<OrganKey, boolean>>>({
    BRAIN: true,
    LUNG: false,
    LIVER: false,
    PROSTATE: false,
  });

  const [isProcessing, setIsProcessing] = useState(false);
  const [processingLabel, setProcessingLabel] = useState<string | undefined>(undefined);
  const [scanUrl, setScanUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [fileSize, setFileSize] = useState<number | null>(null);

  const [results, setResults] = useState<AnalysisResults | null>(null);
  const [radiomics, setRadiomics] = useState<RadiomicsFeature[]>([]);
  const [upRadiomics, setUpRadiomics] = useState<UPRadiomicsPayload | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // Volumetric 3D stack state (populated when bulk multi-slice upload runs)
  const [decodedVolume, setDecodedVolume] = useState<DecodedVolume | null>(null);
  const [pinpoint, setPinpoint] = useState<TumorPinpoint | null>(null);
  const [sliceStats, setSliceStats] = useState<SliceStat[]>([]);
  const [stackInfo, setStackInfo] = useState<StackInfo | null>(null);
  const [, setActiveSliceIdx] = useState<number>(0);
  const replaceMultiInputRef = useRef<HTMLInputElement>(null);

  const [hideUnstable, setHideUnstable] = useState(false);
  const [queueRefresh, setQueueRefresh] = useState(0);
  const [pendingCount, setPendingCount] = useState(0);
  const [calibratedFnrPct, setCalibratedFnrPct] = useState<number | null>(null);

  useEffect(() => {
    axios
      .get<{ organs: OrganRegistryEntry[] }>(`${API_BASE}/organs`)
      .then((res) => {
        const next: Partial<Record<OrganKey, boolean>> = {};
        for (const o of res.data.organs) next[o.organ] = o.available;
        setOrganStatus(next);
      })
      .catch(() => {
        /* ignore */
      });

    axios
      .get<{ FNR?: number }>(`${API_BASE}/benchmarks`)
      .then((res) => {
        if (typeof res.data.FNR === 'number') {
          setCalibratedFnrPct(res.data.FNR * 100);
        }
      })
      .catch(() => {
        /* ignore */
      });

    axios
      .get<{ items: Array<{ status: string }> }>(`${API_BASE}/review-queue`)
      .then((res) => {
        setPendingCount((res.data.items ?? []).filter((i) => i.status === 'pending').length);
      })
      .catch(() => {
        /* ignore */
      });
  }, [queueRefresh]);

  const handleSliceIndexChange = useCallback((z: number) => {
    setActiveSliceIdx(z);
  }, []);

  const handleFileSelected = async (file: File) => {
    setScanUrl(URL.createObjectURL(file));
    setFileName(file.name);
    setFileSize(file.size);
    setIsProcessing(true);
    setProcessingLabel('Running 4-way TTA + Conformal Risk Control…');
    setResults(null);
    setRadiomics([]);
    setUpRadiomics(null);
    setDecodedVolume(null);
    setPinpoint(null);
    setSliceStats([]);
    setStackInfo(null);
    setErrorBanner(null);

    const fd = new FormData();
    fd.append('file', file);
    fd.append('auto_calibrate', 'false');
    fd.append('organ', selectedOrgan);
    fd.append('alpha', '0.10');

    try {
      const res = await axios.post<AnalyzeApiResponse>(`${API_BASE}/analyze`, fd);
      setResults(res.data.results);
      setRadiomics(res.data.radiomics ?? []);
      setUpRadiomics(res.data.up_radiomics ?? null);
      if (res.data.review_queue_id) setQueueRefresh((n) => n + 1);
    } catch (error) {
      let msg = `Analysis request failed (${API_BASE}). Verify the FastAPI backend API is reachable.`;
      if (axios.isAxiosError(error) && error.response?.data) {
        const detail = error.response.data.detail;
        if (typeof detail === 'string') {
          msg = detail;
        } else if (detail && typeof detail === 'object' && 'message' in detail) {
          msg = String((detail as { message: unknown }).message);
          setQueueRefresh((n) => n + 1);
        } else if (error.response.status) {
          msg = `Analysis request failed with HTTP ${error.response.status}.`;
        }
      } else if (axios.isAxiosError(error) && error.message) {
        msg = `Analysis request failed (${error.message}). Verify the backend is awake at ${API_BASE}.`;
      }
      setErrorBanner(msg);
      toast.error(msg);
    } finally {
      setIsProcessing(false);
    }
  };

  const handleFilesSelected = async (files: File[]) => {
    if (files.length === 0) return;
    if (files.length === 1) {
      await handleFileSelected(files[0]);
      return;
    }

    setIsProcessing(true);
    setProcessingLabel(`Assembling ${files.length} files → Z-order 2.5D volume inference…`);
    setResults(null);
    setRadiomics([]);
    setUpRadiomics(null);
    setDecodedVolume(null);
    setPinpoint(null);
    setSliceStats([]);
    setStackInfo(null);
    setFileName(`${files.length} files (bulk stack)`);
    setFileSize(files.reduce((sum, f) => sum + f.size, 0));
    setErrorBanner(null);

    const fd = new FormData();
    for (const f of files) {
      // Send clean filename (webkitRelativePath if folder upload, else name)
      fd.append('files', f, f.webkitRelativePath || f.name);
    }
    fd.append('auto_calibrate', 'false');
    fd.append('organ', selectedOrgan);
    fd.append('alpha', '0.10');

    try {
      const res = await axios.post<AnalyzeApiResponse>(`${API_BASE}/analyze-volume`, fd);
      const r = res.data.results;
      setResults(r);
      setRadiomics(res.data.radiomics ?? []);
      setUpRadiomics(res.data.up_radiomics ?? null);
      setPinpoint(r.tumor_pinpoint ?? null);
      setSliceStats(r.slice_stats ?? []);
      setStackInfo(res.data.stack_info ?? null);
      if (r.volume && r.tumor_pinpoint) {
        const decoded = await decodeVolumePayload(r.volume, r.tumor_pinpoint.voxel_spacing);
        setDecodedVolume(decoded);
        setActiveSliceIdx(r.tumor_pinpoint.peak_slice_index);
      }
      if (res.data.review_queue_id) setQueueRefresh((n) => n + 1);
      const sCount = res.data.stack_info?.num_slices ?? r.metadata.num_slices ?? files.length;
      const skipped = res.data.stack_info?.skipped_masks_count ?? 0;
      toast.success(
        `3D volume ready: ${sCount} sorted slices${skipped > 0 ? ` (${skipped} masks skipped)` : ''}`
      );
    } catch (error) {
      let msg = `Bulk volume analysis failed (${API_BASE}). Verify the FastAPI backend API is reachable.`;
      if (axios.isAxiosError(error) && error.response?.data) {
        const detail = error.response.data.detail;
        if (typeof detail === 'string') {
          msg = detail;
        } else if (detail && typeof detail === 'object' && 'message' in detail) {
          msg = String((detail as { message: unknown }).message);
          setQueueRefresh((n) => n + 1);
        } else if (error.response.status) {
          msg = `Bulk volume analysis failed with HTTP ${error.response.status}.`;
        }
      } else if (axios.isAxiosError(error) && error.message) {
        msg = `Bulk volume analysis failed (${error.message}). Verify the backend is awake at ${API_BASE}.`;
      }
      setErrorBanner(msg);
      toast.error(msg);
    } finally {
      setIsProcessing(false);
    }
  };

  const handleExportPdf = async () => {
    if (!results) return;
    try {
      // Omit large compressed volume/slice arrays from PDF payload
      const { volume: _vol, slice_stats: _stats, ...compactResults } = results;
      void _vol;
      void _stats;
      const fd = new FormData();
      fd.append(
        'results_json',
        JSON.stringify({ results: compactResults, radiomics, up_radiomics: upRadiomics ?? {} })
      );
      const res = await axios.post(`${API_BASE}/report`, fd, { responseType: 'blob' });
      const url = URL.createObjectURL(new Blob([res.data]));
      const a = document.createElement('a');
      a.href = url;
      a.download = 'NEUROSCAN_Report.pdf';
      document.body.appendChild(a);
      a.click();
      a.remove();
      toast.success('PDF report exported.');
    } catch {
      toast.error('PDF export failed.');
    }
  };

  const vqaContext: VQAScanContext | null = results
    ? {
        tumor_probability: results.prediction.tumor_probability,
        epistemic_uncertainty: results.uncertainty.epistemic,
        aleatoric_uncertainty: results.uncertainty.aleatoric,
        total_uncertainty: results.uncertainty.total,
        has_tumor: results.prediction.has_tumor,
        confidence_score: results.prediction.confidence_score,
        bounding_boxes: results.visualizations.bounding_boxes,
        dicom_metadata: {
          patient_age: results.metadata.patient_age,
          modality: results.metadata.modality,
          slice_thickness: results.metadata.slice_thickness,
          dicom_valid: results.metadata.dicom_valid,
        },
        organ: selectedOrgan,
        abstain: results.uncertainty.abstain,
        crc_coverage: results.conformal.coverage,
        crc_estimated_fnr: results.conformal.estimated_fnr,
        up_radiomics_retention_percent: upRadiomics?.retention_percent,
      }
    : null;

  const visibleFeatures = hideUnstable ? radiomics.filter((f) => f.stable !== false) : radiomics;
  const stableCount = radiomics.filter((f) => f.stable !== false).length;

  return (
    <div className="min-h-screen bg-[#0B0E14] text-[#E2E8F0] flex flex-col">
      {/* Compact Single Top Workstation Bar */}
      <header className="h-12 px-4 bg-[#12161F] border-b border-[#1E2633] flex items-center justify-between gap-4 sticky top-0 z-40">
        {/* Product Mark + Organ/Modality Selector */}
        <div className="flex items-center gap-4 min-w-0">
          <div className="flex items-center gap-2 whitespace-nowrap">
            <span className="text-sm font-semibold tracking-tight text-[#F1F5F9]">NEUROSCAN</span>
            <span className="text-[#475569]">·</span>
            <span className="text-xs text-[#94A3B8] hidden sm:inline">Research Workstation</span>
          </div>

          <div className="h-4 w-px bg-[#1E2633] hidden md:block" />

          <select
            aria-label="Organ and Modality Registry"
            value={selectedOrgan}
            onChange={(e) => {
              setSelectedOrgan(e.target.value as OrganKey);
              setErrorBanner(null);
            }}
            className="bg-[#0B0E14] border border-[#2C3749] rounded px-2.5 py-1 text-xs font-mono text-[#E2E8F0] outline-none focus:border-sky-400"
          >
            {(['BRAIN', 'LUNG', 'LIVER', 'PROSTATE'] as OrganKey[]).map((key) => {
              const ready = organStatus[key] ?? false;
              return (
                <option key={key} value={key}>
                  {ORGAN_SHORT_LABELS[key]} [{ready ? 'Active' : 'Unavailable'}]
                </option>
              );
            })}
          </select>
        </div>

        {/* Mode Tabs */}
        <nav className="flex items-center h-full">
          {(
            [
              { id: 'analysis', label: 'Scan Analysis' },
              { id: 'temporal', label: 'Temporal Comparison' },
              { id: 'queue', label: `Review Queue${pendingCount > 0 ? ` (${pendingCount})` : ''}` },
            ] as const
          ).map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`h-full px-3.5 text-xs font-medium border-b-2 transition-colors whitespace-nowrap ${
                  active
                    ? 'border-sky-400 text-[#F1F5F9]'
                    : 'border-transparent text-[#94A3B8] hover:text-[#E2E8F0]'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </nav>

        {/* Actions + Single Subtle Non-Clinical Badge */}
        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={handleExportPdf}
            disabled={!results || isProcessing}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium bg-[#161B26] hover:bg-[#1E2633] border border-[#2C3749] text-[#E2E8F0] rounded disabled:opacity-40 transition-colors"
          >
            <FileDown size={13} />
            Export PDF
          </button>
          <span className="hidden xl:inline-flex text-[10px] font-mono uppercase tracking-wider text-[#94A3B8] border border-[#1E2633] bg-[#0B0E14] px-2 py-0.5 rounded">
            Non-Clinical Research Prototype
          </span>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 p-3 max-w-[1680px] w-full mx-auto">
        {errorBanner && (
          <div className="mb-3 px-3.5 py-2 bg-red-500/10 border border-red-500/30 rounded flex items-center gap-2 text-xs text-red-300 font-mono">
            <AlertCircle size={14} className="text-red-400 shrink-0" />
            <span>{errorBanner}</span>
          </div>
        )}

        {activeTab === 'analysis' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-start">
            {/* Shared hidden file picker for replacing multi-slice volume from Quad View */}
            <input
              ref={replaceMultiInputRef}
              type="file"
              multiple
              accept="image/*,.dcm,.dicom,.tif,.tiff"
              className="hidden"
              onChange={(e) => {
                const picked = Array.from(e.target.files || []);
                if (picked.length > 0) void handleFilesSelected(picked);
                e.target.value = '';
              }}
            />

            {/* Left / Center Viewport — 60% width (7 of 12 cols) */}
            <div className="lg:col-span-7">
              {decodedVolume && !isProcessing ? (
                <MprQuadViewport
                  key={`${decodedVolume.Z}-${pinpoint?.peak_slice_index ?? 0}-${stackInfo?.first_slice ?? ''}-${results?.metadata.inference_time_ms ?? 0}`}
                  volume={decodedVolume}
                  pinpoint={pinpoint}
                  sliceStats={sliceStats}
                  stackInfo={stackInfo}
                  modelFile={results?.metadata.model_file}
                  contextMode={results?.metadata.context_mode}
                  ttaPasses={results?.metadata.tta_passes}
                  inferenceMs={results?.metadata.inference_time_ms}
                  onReplaceFiles={(files) => void handleFilesSelected(files)}
                  onSliceIndexChange={handleSliceIndexChange}
                  inputRef={replaceMultiInputRef}
                />
              ) : (
                <PacsViewport
                  originalImageSrc={scanUrl}
                  baseImagePng={results?.visualizations.base_image_png ?? null}
                  fileName={fileName}
                  fileSizeBytes={fileSize}
                  overlayPngBase64={
                    results?.conformal.overlay_png_base64 ?? results?.visualizations.overlay_png_base64 ?? null
                  }
                  heatmapData={results?.visualizations.heatmap_data ?? []}
                  boundingBoxes={results?.visualizations.bounding_boxes ?? []}
                  isProcessing={isProcessing}
                  processingLabel={processingLabel}
                  modelFile={results?.metadata.model_file}
                  contextMode={results?.metadata.context_mode}
                  ttaPasses={results?.metadata.tta_passes}
                  inferenceMs={results?.metadata.inference_time_ms}
                  onFileSelected={handleFileSelected}
                  onFilesSelected={(files) => void handleFilesSelected(files)}
                />
              )}
            </div>

            {/* Right Clinical Inspector — 40% width (5 of 12 cols) */}
            <aside className="lg:col-span-5 flex flex-col gap-3">
              {/* 0. 3D Tumor Pinpoint Summary (shown when volumetric stack is loaded) */}
              {pinpoint && decodedVolume && (
                <section className="bg-[#12161F] border border-[#1E2633] rounded-md overflow-hidden">
                  <div className="flex items-center justify-between px-3.5 py-2.5 border-b border-[#1E2633]">
                    <div className="flex items-center gap-2">
                      <Crosshair size={12} className="text-sky-400" />
                      <h2 className="text-xs font-semibold uppercase tracking-wider text-[#CBD5E1]">
                        3D Tumor Pinpoint
                      </h2>
                    </div>
                    <span className="text-[10px] font-mono tabular-nums text-[#94A3B8]">
                      {decodedVolume.Z} slices
                      {stackInfo && stackInfo.skipped_masks_count > 0
                        ? ` · ${stackInfo.skipped_masks_count} masks skipped`
                        : ''}
                    </span>
                  </div>

                  <div className="divide-y divide-[#1E2633]">
                    <div className="grid grid-cols-2 divide-x divide-[#1E2633]">
                      <div className="px-3.5 py-2">
                        <span className="block text-[10px] uppercase tracking-wider text-[#64748B]">
                          Anatomical Region
                        </span>
                        <span className="text-xs font-semibold text-[#F1F5F9]">
                          {pinpoint.anatomical_region}
                        </span>
                      </div>
                      <div className="px-3.5 py-2">
                        <span className="block text-[10px] uppercase tracking-wider text-[#64748B]">
                          3D Centroid (x, y, z)
                        </span>
                        <span className="text-xs font-semibold font-mono tabular-nums text-sky-300">
                          ({pinpoint.centroid.x.toFixed(1)}, {pinpoint.centroid.y.toFixed(1)},{' '}
                          {pinpoint.centroid.z.toFixed(1)})
                        </span>
                      </div>
                    </div>

                    <div className="grid grid-cols-2 divide-x divide-[#1E2633]">
                      <div className="px-3.5 py-2">
                        <span className="block text-[10px] uppercase tracking-wider text-[#64748B]">
                          Peak Slice / Range
                        </span>
                        <span className="text-xs font-semibold font-mono tabular-nums text-[#E2E8F0]">
                          #{pinpoint.peak_slice_1based}{' '}
                          <span className="text-[#64748B] font-normal">
                            (#{pinpoint.affected_slice_range_1based[0]}–#{pinpoint.affected_slice_range_1based[1]})
                          </span>
                        </span>
                      </div>
                      <div className="px-3.5 py-2">
                        <span className="block text-[10px] uppercase tracking-wider text-[#64748B]">
                          Est. Volume (Mean)
                        </span>
                        <span className="text-xs font-semibold font-mono tabular-nums text-amber-300">
                          {pinpoint.volume_cm3.mean.toFixed(2)} cm³
                        </span>
                      </div>
                    </div>

                    <div className="grid grid-cols-3 divide-x divide-[#1E2633] bg-[#0E121A] text-[11px] font-mono tabular-nums">
                      <div className="px-3 py-1.5">
                        <span className="block text-[9px] text-[#94A3B8]">CORE VOL</span>
                        <span className="text-[#EF4444] font-semibold">
                          {pinpoint.volume_cm3.core.toFixed(2)} cm³
                        </span>
                      </div>
                      <div className="px-3 py-1.5">
                        <span className="block text-[9px] text-[#94A3B8]">MEAN VOL</span>
                        <span className="text-[#F59E0B] font-semibold">
                          {pinpoint.volume_cm3.mean.toFixed(2)} cm³
                        </span>
                      </div>
                      <div className="px-3 py-1.5">
                        <span className="block text-[9px] text-[#94A3B8]">90% SAFETY</span>
                        <span className="text-[#10B981] font-semibold">
                          {pinpoint.volume_cm3.outer_safety.toFixed(2)} cm³
                        </span>
                      </div>
                    </div>

                    <div className="px-3.5 py-1.5 flex items-center justify-between text-[10px] font-mono text-[#64748B] tabular-nums">
                      <span>
                        Spacing: {pinpoint.voxel_spacing.x_mm}×{pinpoint.voxel_spacing.y_mm}×
                        {pinpoint.voxel_spacing.z_mm} mm
                      </span>
                      <span>
                        {pinpoint.voxel_spacing.source === 'dicom_metadata'
                          ? 'DICOM calibrated'
                          : '1×1×3 mm calibration'}
                      </span>
                    </div>
                  </div>
                </section>
              )}

              {/* 1. Conformal Risk & Uncertainty Summary */}
              <section className="bg-[#12161F] border border-[#1E2633] rounded-md overflow-hidden">
                <div className="flex items-center justify-between px-3.5 py-2.5 border-b border-[#1E2633]">
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-[#CBD5E1]">
                    Conformal Risk &amp; Uncertainty
                  </h2>
                  {results ? (
                    <span
                      className={`text-[10px] font-mono font-semibold uppercase px-2 py-0.5 rounded border ${
                        results.uncertainty.abstain
                          ? 'bg-rose-500/10 border-rose-500/40 text-rose-300'
                          : 'bg-emerald-500/10 border-emerald-500/40 text-emerald-300'
                      }`}
                    >
                      {results.uncertainty.abstain ? 'Abstain → Review Queue' : 'Pass'}
                    </span>
                  ) : (
                    <span className="text-[10px] font-mono text-[#64748B]">Awaiting scan</span>
                  )}
                </div>

                {!results ? (
                  <div className="px-3.5 py-6 text-xs text-[#64748B] font-mono">
                    Load a scan to inspect CRC 3-zone bounds and BALD uncertainty metrics.
                  </div>
                ) : (
                  <div className="divide-y divide-[#1E2633]">
                    {/* Primary quantitative grid */}
                    <div className="grid grid-cols-2 divide-x divide-[#1E2633]">
                      <div className="px-3.5 py-2.5">
                        <span className="block text-[10px] uppercase tracking-wider text-[#64748B]">
                          Peak Tumor Probability
                        </span>
                        <span className="text-base font-semibold font-mono tabular-nums text-[#F1F5F9]">
                          {results.prediction.tumor_probability.toFixed(2)}%
                        </span>
                      </div>
                      <div className="px-3.5 py-2.5">
                        {(() => {
                          const estFnrPct = (results.conformal.estimated_fnr ?? 0) * 100;
                          const isElevated = estFnrPct > 10.0 || Boolean(results.uncertainty.abstain);
                          return (
                            <>
                              <span className="block text-[10px] uppercase tracking-wider text-[#64748B]">
                                {isElevated ? 'Estimated Miss Risk' : 'Est. FNR (Cal ≤10%)'}
                              </span>
                              <div className="flex items-baseline gap-2 flex-wrap">
                                <span
                                  className={`text-base font-semibold font-mono tabular-nums ${
                                    isElevated
                                      ? estFnrPct > 20
                                        ? 'text-rose-400'
                                        : 'text-amber-300'
                                      : 'text-emerald-400'
                                  }`}
                                >
                                  {estFnrPct.toFixed(2)}%
                                </span>
                                {calibratedFnrPct !== null && (
                                  <span className="text-[10px] font-mono tabular-nums text-[#64748B]">
                                    Calibrated FNR: {calibratedFnrPct.toFixed(2)}%
                                  </span>
                                )}
                              </div>
                            </>
                          );
                        })()}
                      </div>
                    </div>

                    <div className="grid grid-cols-2 divide-x divide-[#1E2633]">
                      <div className="px-3.5 py-2.5">
                        <span className="block text-[10px] uppercase tracking-wider text-[#64748B]">
                          Epistemic MI
                        </span>
                        <span className="text-sm font-semibold font-mono tabular-nums text-[#E2E8F0]">
                          {results.uncertainty.epistemic.toFixed(2)}%
                        </span>
                        <span className="ml-1.5 text-[10px] font-mono text-[#64748B]">
                          (thr {results.uncertainty.epistemic_threshold_percent ?? 25}%)
                        </span>
                      </div>
                      <div className="px-3.5 py-2.5">
                        <span className="block text-[10px] uppercase tracking-wider text-[#64748B]">
                          Aleatoric Entropy
                        </span>
                        <span className="text-sm font-semibold font-mono tabular-nums text-[#E2E8F0]">
                          {results.uncertainty.aleatoric.toFixed(2)}%
                        </span>
                        <span className="ml-1.5 text-[10px] font-mono text-[#64748B]">
                          (tot {results.uncertainty.total.toFixed(2)}%)
                        </span>
                      </div>
                    </div>

                    {/* 3-Zone Margin Areas */}
                    {results.conformal.zone_areas_px && results.conformal.thresholds && (
                      <div className="grid grid-cols-3 divide-x divide-[#1E2633] bg-[#0E121A] text-[11px] font-mono tabular-nums">
                        <div className="px-3 py-2">
                          <span className="flex items-center gap-1.5 text-[10px] text-[#94A3B8]">
                            <span className="w-1.5 h-1.5 rounded-[1px] bg-[#EF4444]" />
                            CORE (≥{results.conformal.thresholds.core})
                          </span>
                          <span className="text-[#E2E8F0] font-semibold">
                            {results.conformal.zone_areas_px.core} px
                          </span>
                        </div>
                        <div className="px-3 py-2">
                          <span className="flex items-center gap-1.5 text-[10px] text-[#94A3B8]">
                            <span className="w-1.5 h-1.5 rounded-[1px] bg-[#F59E0B]" />
                            MEAN (≥{results.conformal.thresholds.mean})
                          </span>
                          <span className="text-[#E2E8F0] font-semibold">
                            {results.conformal.zone_areas_px.mean} px
                          </span>
                        </div>
                        <div className="px-3 py-2">
                          <span className="flex items-center gap-1.5 text-[10px] text-[#94A3B8]">
                            <span className="w-1.5 h-1.5 rounded-[1px] bg-[#10B981]" />
                            OUTER (≥{results.conformal.thresholds.outer})
                          </span>
                          <span className="text-[#E2E8F0] font-semibold">
                            {results.conformal.zone_areas_px.outer} px
                          </span>
                        </div>
                      </div>
                    )}

                    <div className="px-3.5 py-2 flex items-center justify-between text-[11px] font-mono tabular-nums text-[#94A3B8]">
                      <span>
                        CRC {results.conformal.calibrated ? 'Calibrated' : 'Default'} · λ̂ ={' '}
                        {results.conformal.lambda_hat?.toFixed(5) ?? '—'}
                      </span>
                      <span>
                        Margin band: {results.conformal.zone_areas_px?.margin_band ?? 0} px
                      </span>
                    </div>
                  </div>
                )}
              </section>

              {/* 2. UP-Radiomics Compact Data Table */}
              <section className="bg-[#12161F] border border-[#1E2633] rounded-md overflow-hidden">
                <div className="flex items-center justify-between px-3.5 py-2.5 border-b border-[#1E2633]">
                  <div className="flex items-center gap-2.5">
                    <h2 className="text-xs font-semibold uppercase tracking-wider text-[#CBD5E1]">
                      UP-Radiomics
                    </h2>
                    {radiomics.length > 0 && (
                      <span className="text-[10px] font-mono tabular-nums text-[#94A3B8]">
                        {stableCount}/{radiomics.length} stable ({upRadiomics?.retention_percent.toFixed(1)}%)
                      </span>
                    )}
                  </div>
                  {radiomics.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setHideUnstable((v) => !v)}
                      className={`text-[10px] font-mono px-2 py-0.5 rounded border transition-colors ${
                        hideUnstable
                          ? 'bg-sky-500/15 border-sky-500/40 text-sky-300'
                          : 'bg-[#0B0E14] border-[#1E2633] text-[#94A3B8] hover:text-[#E2E8F0]'
                      }`}
                    >
                      {hideUnstable ? 'Stable Only' : 'Filter >10%'}
                    </button>
                  )}
                </div>

                {radiomics.length === 0 ? (
                  <div className="px-3.5 py-6 text-xs text-[#64748B] font-mono">
                    Perturbation stability table (CV ≤ 10%) populates after scan analysis.
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-[11px]">
                      <thead className="bg-[#0E121A] border-b border-[#1E2633] text-[10px] uppercase tracking-wider text-[#64748B]">
                        <tr>
                          <th className="px-3.5 py-2 font-medium">Feature</th>
                          <th className="px-3 py-2 font-medium text-right">Value ± SD</th>
                          <th className="px-3 py-2 font-medium text-right">CV %</th>
                          <th className="px-3.5 py-2 font-medium text-right">Status</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1E2633] font-mono tabular-nums">
                        {visibleFeatures.map((f) => {
                          const isStable = f.stable !== false;
                          const meanV = f.mean ?? f.value;
                          const stdV = f.std ?? 0;
                          const cvV = f.cv_percent ?? 0;
                          return (
                            <tr key={f.name} className="hover:bg-[#161B26]/50">
                              <td className="px-3.5 py-1.5 font-sans text-[#CBD5E1] whitespace-nowrap">
                                {f.label ?? f.name}
                              </td>
                              <td className="px-3 py-1.5 text-right text-[#E2E8F0] whitespace-nowrap">
                                {meanV.toFixed(4)} ± {stdV.toFixed(4)}
                              </td>
                              <td
                                className={`px-3 py-1.5 text-right whitespace-nowrap ${
                                  isStable ? 'text-emerald-400' : 'text-rose-400'
                                }`}
                              >
                                {cvV.toFixed(2)}%
                              </td>
                              <td className="px-3.5 py-1.5 text-right whitespace-nowrap">
                                <span
                                  className={`text-[10px] px-1.5 py-0.5 rounded border ${
                                    isStable
                                      ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                                      : 'bg-rose-500/10 border-rose-500/30 text-rose-300'
                                  }`}
                                >
                                  {isStable ? 'Stable' : 'Filtered'}
                                </span>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>

              {/* 3. Collapsible Grounded Clinical Q&A Drawer */}
              <ClinicalQADrawer scanContext={vqaContext} apiBase={API_BASE} />
            </aside>
          </div>
        )}

        {activeTab === 'temporal' && (
          <TemporalComparisonPanel apiBase={API_BASE} organ={selectedOrgan} />
        )}

        {activeTab === 'queue' && (
          <ReviewQueuePanel
            apiBase={API_BASE}
            refreshTrigger={queueRefresh}
            onPendingCountChange={setPendingCount}
          />
        )}
      </main>
    </div>
  );
}
