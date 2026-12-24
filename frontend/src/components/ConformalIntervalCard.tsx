'use client';

import React, { useState } from 'react';
import { Shield, HelpCircle } from 'lucide-react';

export interface ConformalResult {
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
}

function InfoTooltip() {
  const [open, setOpen] = useState(false);
  return (
    <div className="relative inline-flex">
      <button
        type="button"
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        className="text-slate-500 hover:text-slate-300 transition-colors"
      >
        <HelpCircle size={13} />
      </button>
      {open && (
        <div className="absolute bottom-full right-0 mb-1.5 w-72 bg-slate-800 border border-slate-600 rounded-lg p-3 text-[10px] text-slate-300 leading-relaxed shadow-xl z-50">
          Conformal Risk Control (CRC) calibrates lambda_hat on a patient-disjoint held-out
          split so the outer safety margin controls expected False Negative Rate E[FNR] &le; alpha.
          Masks are strictly nested: Core &sube; Mean &sube; Outer Safety Margin.
        </div>
      )}
    </div>
  );
}

export const ConformalIntervalCard: React.FC<{ conformal: ConformalResult | null }> = ({ conformal }) => {
  if (!conformal) {
    return (
      <div className="bg-slate-900 border border-slate-700 rounded-lg p-3">
        <span className="block text-xs text-slate-500 mb-1">3-Zone Conformal Risk Control</span>
        <span className="text-slate-600 text-sm italic">Awaiting analysis…</span>
      </div>
    );
  }

  const lower = (conformal.lower_bound * 100).toFixed(1);
  const upper = (conformal.upper_bound * 100).toFixed(1);
  const coveragePct = Math.round(conformal.coverage * 100);
  const estFnrPct = conformal.estimated_fnr !== undefined ? (conformal.estimated_fnr * 100).toFixed(2) : null;
  const areas = conformal.zone_areas_px;
  const thresholds = conformal.thresholds;

  return (
    <div className="bg-slate-900 border border-slate-700 rounded-lg p-3 flex flex-col gap-2.5">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5">
          <Shield size={13} className="text-emerald-400" />
          <span className="text-xs font-semibold text-slate-300">Conformal Risk Control (CRC)</span>
        </div>
        <InfoTooltip />
      </div>

      <div className="flex items-center justify-between">
        <span className="text-[10px] bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 px-2 py-0.5 rounded-full">
          {coveragePct}% Safety Target ({conformal.calibrated ? 'Calibrated' : 'Uncalibrated'})
        </span>
        {conformal.lambda_hat !== undefined && (
          <span className="text-[10px] text-slate-400 tabular-nums">
            &lambda;&#770; = {conformal.lambda_hat.toFixed(3)}
          </span>
        )}
      </div>

      {areas && thresholds && (
        <div className="grid grid-cols-3 gap-1.5 text-[10px]">
          <div className="bg-red-500/10 border border-red-500/20 rounded p-1.5">
            <span className="block text-red-300 font-semibold">Core</span>
            <span className="text-slate-200 tabular-nums font-bold">{areas.core} px</span>
            <span className="block text-slate-500">p &ge; {thresholds.core}</span>
          </div>
          <div className="bg-amber-500/10 border border-amber-500/20 rounded p-1.5">
            <span className="block text-amber-300 font-semibold">Mean</span>
            <span className="text-slate-200 tabular-nums font-bold">{areas.mean} px</span>
            <span className="block text-slate-500">p &ge; {thresholds.mean}</span>
          </div>
          <div className="bg-emerald-500/10 border border-emerald-500/20 rounded p-1.5">
            <span className="block text-emerald-300 font-semibold">Safety</span>
            <span className="text-slate-200 tabular-nums font-bold">{areas.outer} px</span>
            <span className="block text-slate-500">p &ge; {thresholds.outer}</span>
          </div>
        </div>
      )}

      <div className="flex items-center justify-between text-[10px] border-t border-slate-800 pt-2">
        <span className="text-slate-400">Scalar Interval: <strong className="text-indigo-300">[{lower}%, {upper}%]</strong></span>
        {estFnrPct !== null && (
          <span className="text-slate-400">Est. FNR: <strong className="text-emerald-300">{estFnrPct}%</strong></span>
        )}
      </div>

      {conformal.prediction_set.length > 0 && (
        <div className="flex gap-1 flex-wrap items-center">
          {conformal.prediction_set.map((cls) => (
            <span
              key={cls}
              className={`text-[10px] px-1.5 py-0.5 rounded font-medium ${cls === 'TUMOR' ? 'bg-red-500/20 text-red-300' : 'bg-emerald-500/20 text-emerald-300'}`}
            >
              {cls}
            </span>
          ))}
          <span className="text-[10px] text-slate-500">in prediction set</span>
        </div>
      )}
    </div>
  );
};
