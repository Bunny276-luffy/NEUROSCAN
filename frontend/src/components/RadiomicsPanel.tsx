'use client';

import React, { useState } from 'react';
import { Activity, ShieldCheck, Filter } from 'lucide-react';

export interface RadiomicsFeature {
  name: string;
  label?: string;
  value: number;
  mean?: number;
  std?: number;
  cv_percent?: number;
  stable?: boolean;
  status?: string;
  unit: string;
  color: 'green' | 'amber' | 'red';
  high_desc: string;
  low_desc: string;
}

interface RadiomicsPanelProps {
  features: RadiomicsFeature[];
  retentionPercent?: number;
  cvThreshold?: number;
}

const FeatureCard: React.FC<{ feature: RadiomicsFeature }> = ({ feature }) => {
  const isStable = feature.stable !== false;
  const meanVal = feature.mean ?? feature.value;
  const stdVal = feature.std ?? 0;
  const cvVal = feature.cv_percent ?? 0;
  const statusLabel = feature.status ?? (isStable ? 'Stable' : 'Filtered: Boundary-Unstable');

  const boxClass = isStable
    ? 'bg-emerald-500/5 border-emerald-500/25'
    : 'bg-red-500/5 border-red-500/25 opacity-80';
  const badgeClass = isStable
    ? 'bg-emerald-500/20 text-emerald-300'
    : 'bg-red-500/20 text-red-300';
  const textClass = isStable ? 'text-emerald-400' : 'text-red-400';

  return (
    <div className={`rounded-lg border p-3 flex flex-col gap-1.5 ${boxClass}`}>
      <div className="flex items-start justify-between gap-1">
        <span className="text-xs font-semibold text-slate-200 leading-tight">
          {feature.label ?? feature.name}
        </span>
        <span className={`text-[9px] font-medium px-1.5 py-0.5 rounded-full whitespace-nowrap ${badgeClass}`}>
          {isStable ? 'Stable' : 'Filtered'}
        </span>
      </div>
      <div className={`text-sm font-bold tabular-nums ${textClass}`}>
        {meanVal.toFixed(4)} <span className="text-xs font-normal text-slate-400">&plusmn; {stdVal.toFixed(4)}</span>
        {feature.unit && feature.unit !== '—' && (
          <span className="text-[10px] font-normal text-slate-500 ml-1">{feature.unit}</span>
        )}
      </div>
      <div className="flex items-center justify-between text-[10px]">
        <span className="text-slate-400 tabular-nums">CV: <strong className={textClass}>{cvVal.toFixed(2)}%</strong></span>
        <span className="text-slate-500 truncate max-w-[130px]" title={statusLabel}>{statusLabel}</span>
      </div>
    </div>
  );
};

export const RadiomicsPanel: React.FC<RadiomicsPanelProps> = ({
  features,
  retentionPercent,
  cvThreshold = 10,
}) => {
  const [hideUnstable, setHideUnstable] = useState(false);

  if (!features || features.length === 0) {
    return (
      <div className="bg-slate-900 border border-slate-700 rounded-xl p-5">
        <div className="flex items-center gap-2 mb-3">
          <Activity className="text-cyan-400" size={20} />
          <h3 className="text-slate-100 font-semibold text-sm">UP-Radiomics Perturbation Stability</h3>
        </div>
        <p className="text-slate-500 text-xs italic">
          Perturbation radiomics (mean &plusmn; std, CV% &le; {cvThreshold}%) will appear after analysis.
        </p>
      </div>
    );
  }

  const stableCount = features.filter((f) => f.stable !== false).length;
  const unstableCount = features.length - stableCount;
  const pct = retentionPercent ?? (stableCount / features.length) * 100;
  const visible = hideUnstable ? features.filter((f) => f.stable !== false) : features;

  return (
    <div className="bg-slate-900 border border-slate-700 rounded-xl p-5 flex flex-col gap-4">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <div className="flex items-center gap-2">
          <Activity className="text-cyan-400" size={20} />
          <h3 className="text-slate-100 font-semibold text-sm">UP-Radiomics Perturbation Stability</h3>
          <span className="text-[10px] bg-cyan-500/15 text-cyan-300 border border-cyan-500/25 px-2 py-0.5 rounded-full flex items-center gap-1">
            <ShieldCheck size={11} />
            {pct.toFixed(1)}% Retained (CV &le; {cvThreshold}%)
          </span>
        </div>

        <div className="flex items-center gap-2 text-[10px]">
          <span className="bg-emerald-500/15 text-emerald-300 px-2 py-0.5 rounded-full">{stableCount} Stable</span>
          {unstableCount > 0 && (
            <span className="bg-red-500/15 text-red-300 px-2 py-0.5 rounded-full">{unstableCount} Boundary-Unstable</span>
          )}
          <button
            type="button"
            onClick={() => setHideUnstable((v) => !v)}
            className={`flex items-center gap-1 px-2 py-0.5 rounded-full border transition-colors ${hideUnstable ? 'bg-slate-700 border-slate-500 text-white' : 'bg-slate-800 border-slate-700 text-slate-400 hover:text-slate-200'}`}
          >
            <Filter size={10} />
            {hideUnstable ? 'Showing Stable Only' : 'Filter Unstable'}
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
        {visible.map((feature) => (
          <FeatureCard key={feature.name} feature={feature} />
        ))}
      </div>

      <p className="text-[10px] text-slate-500">
        Computed across multi-mask perturbations (CRC core, eroded mean, mean, dilated mean, and outer safety mask). Features with CV &gt; {cvThreshold}% are automatically flagged as Filtered: Boundary-Unstable.
      </p>
    </div>
  );
};
