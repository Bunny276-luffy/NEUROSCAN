'use client';

import React, { useState } from 'react';
import { ChevronDown, ChevronRight, Send, Loader2 } from 'lucide-react';

export interface VQAScanContext {
  tumor_probability: number;
  epistemic_uncertainty: number;
  aleatoric_uncertainty: number;
  total_uncertainty: number;
  has_tumor: boolean;
  confidence_score: number;
  bounding_boxes: number[][];
  dicom_metadata: {
    patient_age: string;
    modality: string;
    slice_thickness: string;
    dicom_valid: boolean;
  };
  organ: string;
  abstain?: boolean;
  crc_coverage?: number;
  crc_estimated_fnr?: number;
  up_radiomics_retention_percent?: number;
}

interface Message {
  role: 'user' | 'assistant';
  content: string;
}

export function ClinicalQADrawer({
  scanContext,
  apiBase,
}: {
  scanContext: VQAScanContext | null;
  apiBase: string;
}) {
  const [open, setOpen] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [streaming, setStreaming] = useState(false);

  const sendQuestion = async (q: string) => {
    if (!q.trim() || !scanContext || streaming) return;
    setMessages((prev) => [...prev, { role: 'user', content: q }, { role: 'assistant', content: '' }]);
    setInput('');
    setStreaming(true);

    try {
      const res = await fetch(`${apiBase}/vqa/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q, scan_context: scanContext }),
      });
      if (!res.body) throw new Error('No stream');
      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buf = '';
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() ?? '';
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const payload = line.slice(6).trim();
          if (payload === '[DONE]') {
            setStreaming(false);
            break;
          }
          try {
            const parsed = JSON.parse(payload) as { chunk?: string };
            if (parsed.chunk) {
              setMessages((prev) => {
                const next = [...prev];
                next[next.length - 1] = {
                  ...next[next.length - 1],
                  content: next[next.length - 1].content + parsed.chunk,
                };
                return next;
              });
            }
          } catch {
            /* ignore */
          }
        }
      }
    } catch {
      setMessages((prev) => {
        const next = [...prev];
        next[next.length - 1] = {
          role: 'assistant',
          content: 'Backend Q&A stream unavailable.',
        };
        return next;
      });
    } finally {
      setStreaming(false);
    }
  };

  return (
    <div className="bg-[#12161F] border border-[#1E2633] rounded-md overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="w-full flex items-center justify-between px-3.5 py-2.5 text-left hover:bg-[#161B26] transition-colors"
      >
        <div className="flex items-center gap-2">
          {open ? (
            <ChevronDown size={14} className="text-[#94A3B8]" />
          ) : (
            <ChevronRight size={14} className="text-[#94A3B8]" />
          )}
          <span className="text-xs font-semibold uppercase tracking-wider text-[#CBD5E1]">
            Clinical Q&amp;A (Grounded)
          </span>
        </div>
        <span className="text-[10px] font-mono text-[#64748B]">
          {scanContext ? 'Ready' : 'Load scan first'}
        </span>
      </button>

      {open && (
        <div className="border-t border-[#1E2633] p-3 flex flex-col gap-2.5">
          {!scanContext ? (
            <p className="text-[11px] text-[#64748B]">Analyze a scan to query grounded numerical metrics.</p>
          ) : (
            <>
              <div className="max-h-44 overflow-y-auto space-y-2 pr-1">
                {messages.length === 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {[
                      'Summarize CRC margin coverage.',
                      'Explain epistemic vs aleatoric uncertainty.',
                      'Why were radiomics features filtered?',
                    ].map((s) => (
                      <button
                        key={s}
                        type="button"
                        onClick={() => sendQuestion(s)}
                        className="text-[11px] text-[#94A3B8] hover:text-[#E2E8F0] bg-[#0B0E14] border border-[#1E2633] hover:border-[#2C3749] rounded px-2 py-1"
                      >
                        {s}
                      </button>
                    ))}
                  </div>
                )}
                {messages.map((m, i) => (
                  <div
                    key={i}
                    className={`text-[11px] leading-relaxed p-2 rounded border ${
                      m.role === 'user'
                        ? 'bg-[#161B26] border-[#2C3749] text-[#E2E8F0] ml-8'
                        : 'bg-[#0B0E14] border-[#1E2633] text-[#CBD5E1] mr-4'
                    }`}
                  >
                    {m.content}
                  </div>
                ))}
              </div>
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && sendQuestion(input)}
                  placeholder="Query scan metrics…"
                  className="flex-1 bg-[#0B0E14] border border-[#1E2633] focus:border-sky-500 rounded px-2.5 py-1.5 text-xs text-[#E2E8F0] outline-none"
                />
                <button
                  type="button"
                  onClick={() => sendQuestion(input)}
                  disabled={streaming || !input.trim()}
                  className="p-1.5 bg-[#161B26] hover:bg-[#1E2633] border border-[#2C3749] rounded text-[#CBD5E1] disabled:opacity-40"
                >
                  {streaming ? <Loader2 size={13} className="animate-spin" /> : <Send size={13} />}
                </button>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
