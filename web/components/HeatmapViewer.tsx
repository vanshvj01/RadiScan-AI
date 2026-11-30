'use client';

import { useEffect, useState } from 'react';

import { api, type Finding } from '@/lib/api';

/**
 * Fetch an authenticated image as an object URL.
 *
 * Returns null while loading (or when ``path`` is null) and undefined if the
 * fetch failed. The URL is cleared as soon as ``path`` changes, and a response
 * that arrives after the path has changed is discarded, so a slow request for
 * the previous scan can never overwrite the current one.
 */
function useAuthedImage(path: string | null): string | null | undefined {
  const [url, setUrl] = useState<string | null | undefined>(null);
  useEffect(() => {
    setUrl(null);
    if (!path) return;
    let created: string | null = null;
    let cancelled = false;
    api
      .authedImage(path)
      .then((u) => {
        if (cancelled) {
          URL.revokeObjectURL(u);
          return;
        }
        created = u;
        setUrl(u);
      })
      .catch(() => {
        if (!cancelled) setUrl(undefined);
      });
    return () => {
      cancelled = true;
      if (created) URL.revokeObjectURL(created);
    };
  }, [path]);
  return url;
}

/**
 * Side-by-side original (or its cleaned-up version) and Grad-CAM overlay.
 *
 * Both images sit behind authentication, so they are fetched as blobs rather
 * than pointed at with a bare <img src>, and the object URLs are revoked on
 * unmount to avoid leaking them across scans.
 */
export function HeatmapViewer({
  scanId,
  findings,
  enhancedUrl = null,
  enhancementSteps = [],
}: {
  scanId: number;
  findings: Finding[];
  enhancedUrl?: string | null;
  enhancementSteps?: string[];
}) {
  const withMaps = findings.filter((f) => f.heatmap_url);
  const [selected, setSelected] = useState(withMaps[0]?.label ?? '');
  const [view, setView] = useState<'enhanced' | 'original'>(enhancedUrl ? 'enhanced' : 'original');

  // A different scan (another patient, or a prior study opened from the
  // history) must start from a clean slate: its own first finding and its own
  // default view. Without this, the previous scan's selection survived and its
  // X-ray / heatmap stayed on screen.
  useEffect(() => {
    setSelected(withMaps[0]?.label ?? '');
    setView(enhancedUrl ? 'enhanced' : 'original');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scanId]);

  const selectedFinding = withMaps.find((f) => f.label === selected);
  const original = useAuthedImage(`/api/v1/predict/image/${scanId}`);
  const enhanced = useAuthedImage(enhancedUrl);
  const overlay = useAuthedImage(selectedFinding?.heatmap_url ?? null);
  const error =
    selectedFinding?.heatmap_url && overlay === undefined ? 'Heatmap unavailable for this finding.' : null;

  const leftSrc = view === 'enhanced' && enhanced ? enhanced : original;
  const leftLabel = view === 'enhanced' && enhanced ? 'Enhanced' : 'Original';

  const viewToggle = enhancedUrl && (
    <div className="inline-flex shrink-0 overflow-hidden rounded-md border border-slate-200 text-xs dark:border-slate-700">
      {(['enhanced', 'original'] as const).map((v) => (
        <button
          key={v}
          type="button"
          onClick={() => setView(v)}
          className={`px-2.5 py-1 capitalize ${
            view === v
              ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
              : 'text-slate-600 dark:text-slate-300'
          }`}
          aria-pressed={view === v}
        >
          {v}
        </button>
      ))}
    </div>
  );

  const stepsList = view === 'enhanced' && enhancementSteps.length > 0 && (
    <ul className="mt-2 space-y-0.5 text-xs text-slate-500">
      {enhancementSteps.map((s) => (
        <li key={s}>{'\u2713'} {s}</li>
      ))}
    </ul>
  );

  if (withMaps.length === 0) {
    return (
      <div className="card">
        <div className="mb-3 flex items-center justify-between gap-3">
          <h2 className="text-sm font-semibold">Image</h2>
          {viewToggle}
        </div>
        {leftSrc ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={leftSrc} alt={`${leftLabel} radiograph`} className="w-full rounded-lg" />
        ) : (
          <div className="aspect-square animate-pulse rounded-lg bg-slate-100 dark:bg-slate-800" />
        )}
        {stepsList}
        <p className="mt-2 text-sm text-slate-500">No saliency maps were stored for this scan.</p>
      </div>
    );
  }

  return (
    <div className="card">
      <div className="mb-3 flex items-center justify-between gap-3">
        <h2 className="text-sm font-semibold">Grad-CAM saliency</h2>
        <div className="flex flex-wrap items-center justify-end gap-2">
        {viewToggle}
        <select
          className="input w-auto max-w-[14rem] text-xs"
          value={selected}
          onChange={(e) => setSelected(e.target.value)}
        >
          {withMaps.map((f) => (
            <option key={f.label} value={f.label}>
              {f.label} — {(f.probability * 100).toFixed(0)}%
            </option>
          ))}
        </select>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <figure>
          {leftSrc ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={leftSrc} alt={`${leftLabel} radiograph`} className="w-full rounded-lg" />
          ) : (
            <div className="aspect-square animate-pulse rounded-lg bg-slate-100 dark:bg-slate-800" />
          )}
          <figcaption className="mt-1 text-xs text-slate-500">{leftLabel}</figcaption>
          {stepsList}
        </figure>
        <figure>
          {overlay ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={overlay} alt={`Saliency for ${selected}`} className="w-full rounded-lg" />
          ) : (
            <div className="aspect-square animate-pulse rounded-lg bg-slate-100 dark:bg-slate-800" />
          )}
          <figcaption className="mt-1 text-xs text-slate-500">{selected} — Grad-CAM</figcaption>
        </figure>
      </div>

      {error && <p className="mt-2 text-xs text-red-600">{error}</p>}

      <p className="mt-3 text-xs leading-relaxed text-slate-500">
        Saliency shows where the network&apos;s score was most sensitive — a correlation, not a
        causal explanation. A known failure mode is the model attending to chest drains, leads or
        laterality markers rather than pathology. Read these maps as a sanity check on the
        prediction, never as localisation of a finding.
      </p>
    </div>
  );
}
