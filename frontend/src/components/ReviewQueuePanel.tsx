'use client';

import React, { useCallback, useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import axios from 'axios';
import toast from 'react-hot-toast';

export interface QueueItem {
  id: number;
  payload: {
    filename?: string;
    organ?: string;
    reason?: string;
    tumor_probability?: number;
    epistemic_percent?: number;
    aleatoric_percent?: number;
  };
  status: 'pending' | 'reviewed';
  decision: string | null;
  notes: string | null;
  ts: number;
  resolved_ts: number | null;
}

export function ReviewQueuePanel({
  apiBase,
  refreshTrigger = 0,
  onPendingCountChange,
}: {
  apiBase: string;
  refreshTrigger?: number;
  onPendingCountChange?: (count: number) => void;
}) {
  const [items, setItems] = useState<QueueItem[]>([]);
  const [loading, setLoading] = useState(false);

  const loadQueue = useCallback(async () => {
    setLoading(true);
    try {
      const res = await axios.get<{ count: number; items: QueueItem[] }>(`${apiBase}/review-queue`);
      const list = res.data.items ?? [];
      setItems(list);
      onPendingCountChange?.(list.filter((i) => i.status === 'pending').length);
    } catch {
      /* backend unreachable */
    } finally {
      setLoading(false);
    }
  }, [apiBase, onPendingCountChange]);

  useEffect(() => {
    loadQueue();
  }, [loadQueue, refreshTrigger]);

  const handleResolve = async (id: number, decision: string) => {
    try {
      await axios.post(`${apiBase}/review-queue/${id}/resolve`, {
        decision,
        notes: 'Reviewed via NEUROSCAN workstation',
      });
      toast.success(`Item #${id} marked ${decision}`);
      loadQueue();
    } catch {
      toast.error('Failed to update review item.');
    }
  };

  const pendingCount = items.filter((i) => i.status === 'pending').length;

  return (
    <section className="bg-[#12161F] border border-[#1E2633] rounded-md overflow-hidden">
      <div className="flex items-center justify-between px-4 py-3 border-b border-[#1E2633]">
        <div className="flex items-center gap-3">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[#E2E8F0]">
            Radiologist Review Queue
          </h2>
          <span className="text-[11px] font-mono tabular-nums px-2 py-0.5 rounded bg-[#161B26] border border-[#2C3749] text-amber-300">
            {pendingCount} Pending
          </span>
        </div>
        <button
          type="button"
          onClick={loadQueue}
          disabled={loading}
          className="inline-flex items-center gap-1.5 text-[11px] font-medium px-2.5 py-1 bg-[#161B26] hover:bg-[#1E2633] border border-[#2C3749] text-[#CBD5E1] rounded"
        >
          <RefreshCw size={12} className={loading ? 'animate-spin' : ''} />
          Refresh
        </button>
      </div>

      {items.length === 0 ? (
        <div className="px-4 py-12 text-center text-xs text-[#64748B]">
          No queued scans. High-epistemic scans and OOD rejections persist here automatically via SQLite.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#0E121A] border-b border-[#1E2633] text-[10px] uppercase tracking-wider text-[#64748B]">
              <tr>
                <th className="px-4 py-2 font-medium">ID</th>
                <th className="px-4 py-2 font-medium">File</th>
                <th className="px-4 py-2 font-medium">Organ</th>
                <th className="px-4 py-2 font-medium">Trigger Reason</th>
                <th className="px-4 py-2 font-medium text-right">Epistemic MI</th>
                <th className="px-4 py-2 font-medium">Status</th>
                <th className="px-4 py-2 font-medium text-right">Disposition</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1E2633]">
              {items.map((item) => (
                <tr key={item.id} className="hover:bg-[#161B26]/60">
                  <td className="px-4 py-2.5 font-mono tabular-nums text-[#94A3B8]">#{item.id}</td>
                  <td className="px-4 py-2.5 font-mono text-[#E2E8F0] max-w-[200px] truncate">
                    {item.payload.filename ?? '—'}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-[#CBD5E1]">{item.payload.organ ?? 'BRAIN'}</td>
                  <td className="px-4 py-2.5 text-[#94A3B8] max-w-[380px] truncate" title={item.payload.reason ?? ''}>
                    {item.payload.reason ?? 'High epistemic uncertainty'}
                  </td>
                  <td className="px-4 py-2.5 font-mono tabular-nums text-right text-[#CBD5E1]">
                    {item.payload.epistemic_percent !== undefined
                      ? `${item.payload.epistemic_percent.toFixed(2)}%`
                      : 'OOD'}
                  </td>
                  <td className="px-4 py-2.5">
                    <span
                      className={`text-[10px] font-mono uppercase px-2 py-0.5 rounded border ${
                        item.status === 'pending'
                          ? 'bg-amber-500/10 border-amber-500/30 text-amber-300'
                          : 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                      }`}
                    >
                      {item.status === 'pending' ? 'Pending' : item.decision ?? 'Reviewed'}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-right whitespace-nowrap">
                    {item.status === 'pending' ? (
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => handleResolve(item.id, 'confirmed_tumor')}
                          className="text-[11px] px-2 py-1 rounded bg-[#161B26] hover:bg-red-500/20 border border-[#2C3749] hover:border-red-500/40 text-red-300"
                        >
                          Confirm
                        </button>
                        <button
                          type="button"
                          onClick={() => handleResolve(item.id, 'benign_normal')}
                          className="text-[11px] px-2 py-1 rounded bg-[#161B26] hover:bg-emerald-500/20 border border-[#2C3749] hover:border-emerald-500/40 text-emerald-300"
                        >
                          Benign
                        </button>
                        <button
                          type="button"
                          onClick={() => handleResolve(item.id, 'needs_repeat_scan')}
                          className="text-[11px] px-2 py-1 rounded bg-[#161B26] hover:bg-[#1E2633] border border-[#2C3749] text-[#CBD5E1]"
                        >
                          Repeat
                        </button>
                      </div>
                    ) : (
                      <span className="text-[11px] font-mono text-[#64748B]">Resolved</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
