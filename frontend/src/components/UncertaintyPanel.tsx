'use client';

import React from 'react';
import { ShieldAlert, Info, AlertTriangle, CheckCircle2 } from 'lucide-react';

export interface UncertaintyResult {
  aleatoric: number;
  epistemic: number;
  total: number;
  aleatoric_entropy?: number;
  epistemic_mi?: number;
  predictive_entropy?: number;
  is_high_uncertainty: boolean;
  abstain?: boolean;
  abstention_reason?: string | null;
  epistemic_threshold_percent?: number;
  review_queue_id?: number;
  method?: string;
}

interface UncertaintyPanelProps {
  results: { uncertainty: UncertaintyResult } | null;
}

export function UncertaintyPanel({ results }: UncertaintyPanelProps) {
  const unc = results?.uncertainty;

  return (
    <div className="panel flex flex-col">
      <div className="panel-header">
        <ShieldAlert className="text-rose-400" size={20} />
        <h3 className="panel-title m-0">Uncertainty &amp; Abstention</h3>
      </div>

      {!unc ? (
        <div className="flex-1 flex items-center justify-center min-h-[120px]">
          <p className="text-sm text-slate-500 italic">No data yet</p>
        </div>
      ) : (
        <div className="space-y-4 flex-1">
          {/* Selective Abstention Banner */}
          {unc.abstain ? (
            <div className="p-2.5 bg-amber-500/15 border border-amber-500/40 rounded-lg flex items-start gap-2">
              <AlertTriangle size={15} className="text-amber-400 mt-0.5 shrink-0" />
              <div className="text-[11px] leading-snug">
                <span className="font-bold text-amber-300 block">
                  Abstained → Radiologist Review Queue {unc.review_queue_id ? `#${unc.review_queue_id}` : ''}
                </span>
                <span className="text-amber-200/80">
                  {unc.abstention_reason ?? 'Epistemic Mutual Information exceeded threshold.'}
                </span>
              </div>
            </div>
          ) : (
            <div className="p-2.5 bg-emerald-500/10 border border-emerald-500/30 rounded-lg flex items-center gap-2">
              <CheckCircle2 size={14} className="text-emerald-400 shrink-0" />
              <span className="text-[11px] text-emerald-300">
                Below epistemic threshold ({unc.epistemic_threshold_percent ?? 8}%) — auto-released.
              </span>
            </div>
          )}

          {/* Epistemic Mutual Information */}
          <div className="space-y-1.5">
            <div className="flex justify-between items-end">
              <div>
                <span className="block text-xs font-semibold text-slate-300">Epistemic Mutual Information</span>
                <span className="text-[10px] text-slate-500">H(E[p]) &minus; E[H(p)] (model knowledge gap)</span>
              </div>
              <span className="text-sm font-bold text-rose-400 tabular-nums">{unc.epistemic.toFixed(2)}%</span>
            </div>
            <div className="h-2 w-full bg-slate-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-rose-600 to-rose-400 rounded-full"
                style={{ width: `${Math.min(100, unc.epistemic * 2)}%` }}
              />
            </div>
          </div>

          {/* Aleatoric Entropy */}
          <div className="space-y-1.5">
            <div className="flex justify-between items-end">
              <div>
                <span className="block text-xs font-semibold text-slate-300">Aleatoric Entropy</span>
                <span className="text-[10px] text-slate-500">E[H(p)] (data noise &amp; boundary ambiguity)</span>
              </div>
              <span className="text-sm font-bold text-amber-400 tabular-nums">{unc.aleatoric.toFixed(2)}%</span>
            </div>
            <div className="h-2 w-full bg-slate-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-amber-600 to-amber-400 rounded-full"
                style={{ width: `${Math.min(100, unc.aleatoric)}%` }}
              />
            </div>
          </div>

          <div className="flex justify-between text-[11px] text-slate-400 pt-1">
            <span>Total Predictive Entropy</span>
            <span className="font-semibold text-slate-200 tabular-nums">{unc.total.toFixed(2)}%</span>
          </div>

          <div className="pt-2 border-t border-slate-800 flex items-start gap-2">
            <Info size={13} className="text-slate-500 mt-0.5 shrink-0" />
            <p className="text-[10px] text-slate-400 leading-tight">
              {unc.method ?? '4-way TTA + Spatial Perturbation BALD Mutual Information.'}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
