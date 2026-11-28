'use client';

import { useEffect, useMemo, useRef, useState } from 'react';

import { api, friendlyError, type MRIStudy } from '@/lib/api';

const NAMES: Record<string, string> = {
  glioma: 'Glioma',
  meningioma: 'Meningioma',
  notumor: 'No tumour',
  pituitary: 'Pituitary tumour',
};
const VIDEO = /\.(mp4|avi|mov|webm|mkv|m4v|mpe?g)$/i;

/** Colour for a tumour probability: green (low) -> amber -> red (high). */
function heat(p: number) {
  const h = Math.round(120 * (1 - Math.min(Math.max(p, 0), 1)));
  return `hsl(${h} 75% 45%)`;
}

/**
 * MRI "CD player": upload a video of a scrolled MRI series or a zip of the DICOM
 * files from a patient CD, play it, and see the per-frame tumour probability as
 * a strip under the player. Clicking the strip seeks to that frame.
 */
export function MRIPlayer() {
  const [installed, setInstalled] = useState<boolean | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [study, setStudy] = useState<MRIStudy | null>(null);
  const [current, setCurrent] = useState(0);
  const [showCam, setShowCam] = useState(true);
  const [playing, setPlaying] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);

  const videoUrl = useMemo(() => (file && VIDEO.test(file.name) ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => { if (videoUrl) URL.revokeObjectURL(videoUrl); }, [videoUrl]);

  useEffect(() => {
    api.mriStatus().then((s) => setInstalled(s.installed)).catch(() => setInstalled(null));
  }, []);

  // slide-show playback for DICOM series (videos use the native player)
  useEffect(() => {
    if (!playing || !study || videoUrl) return;
    const id = window.setInterval(() => setCurrent((c) => (c + 1) % study.n_frames), 250);
    return () => window.clearInterval(id);
  }, [playing, study, videoUrl]);

  function onTimeUpdate() {
    const v = videoRef.current;
    if (!v || !study) return;
    let best = 0;
    study.frames.forEach((f, i) => { if (f.t <= v.currentTime + 1e-3) best = i; });
    setCurrent(best);
  }

  function seek(i: number) {
    setCurrent(i);
    if (videoRef.current && study) videoRef.current.currentTime = study.frames[i].t;
  }

  async function analyse() {
    if (!file) return;
    setBusy(true);
    setError(null);
    setStudy(null);
    try {
      const s = await api.mriAnalyze(file);
      setStudy(s);
      seek(s.key_frame);
    } catch (e) {
      setError(friendlyError(e));
    } finally {
      setBusy(false);
    }
  }

  const fr = study?.frames[current];

  return (
    <div className="space-y-6">
      <div className="card space-y-3">
        <h2 className="text-sm font-semibold">MRI CD player (brain)</h2>
        <p className="text-xs text-slate-500">
          Upload a video of the MRI series being scrolled (mp4, mov, webm…) or a .zip of the
          DICOM folder from the patient&apos;s CD. Each frame is classified as glioma,
          meningioma, pituitary tumour or no tumour, with Monte Carlo uncertainty; uncertain
          studies are referred for review.
        </p>
        {installed === false && (
          <p className="rounded bg-amber-50 p-2 text-xs text-amber-900 dark:bg-amber-950 dark:text-amber-200">
            The MRI model is not installed on the server yet.
          </p>
        )}
        <div className="flex flex-wrap items-center gap-3">
          <input
            type="file"
            accept="video/*,.zip,.dcm,application/dicom,application/zip"
            onChange={(e) => { setFile(e.target.files?.[0] ?? null); setStudy(null); }}
            className="text-sm"
          />
          <button className="btn btn-primary" onClick={analyse} disabled={!file || busy}>
            {busy ? 'Analysing…' : 'Analyse'}
          </button>
        </div>
        {error && <p role="alert" className="text-sm text-red-600">{error}</p>}
      </div>

      {(videoUrl || study) && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1fr_360px]">
          <div className="card space-y-3">
            {videoUrl ? (
              <video ref={videoRef} src={videoUrl} controls className="w-full rounded bg-black" onTimeUpdate={onTimeUpdate} />
            ) : study ? (
              <div className="space-y-2">
                <img
                  alt={`slice ${current + 1}`}
                  className="mx-auto aspect-square w-full max-w-md rounded bg-black object-contain [image-rendering:pixelated]"
                  src={`data:image/png;base64,${study.thumbnails[current]}`}
                />
                <div className="flex items-center justify-center gap-2 text-sm">
                  <button className="btn btn-ghost" onClick={() => seek(Math.max(current - 1, 0))}>◀</button>
                  <button className="btn btn-ghost" onClick={() => setPlaying((p) => !p)}>{playing ? 'Pause' : 'Play'}</button>
                  <button className="btn btn-ghost" onClick={() => seek(Math.min(current + 1, study.n_frames - 1))}>▶</button>
                  <span className="text-xs text-slate-500">slice {current + 1} / {study.n_frames}</span>
                </div>
              </div>
            ) : null}

            {study && (
              <div>
                <div className="mb-1 flex justify-between text-xs text-slate-500">
                  <span>Tumour probability per frame (click to jump)</span>
                  <span>key frame ★</span>
                </div>
                <div className="flex h-8 w-full overflow-hidden rounded" role="list">
                  {study.frames.map((f, i) => (
                    <button
                      key={i}
                      role="listitem"
                      title={`frame ${i + 1}: ${(100 * f.p_tumour).toFixed(0)}% tumour, ${NAMES[f.top_class]}`}
                      onClick={() => seek(i)}
                      className={`relative flex-1 ${i === current ? 'outline outline-2 outline-sky-500' : ''}`}
                      style={{ background: heat(f.p_tumour) }}
                    >
                      {i === study.key_frame && <span className="absolute inset-0 text-[10px] leading-8 text-white">★</span>}
                    </button>
                  ))}
                </div>
                {fr && (
                  <p className="mt-2 text-xs text-slate-600 dark:text-slate-300">
                    Frame {current + 1}: {NAMES[fr.top_class]} ({(100 * fr.probs[fr.top_class]).toFixed(1)}%), tumour{' '}
                    {(100 * fr.p_tumour).toFixed(1)}%, MC spread ±{(100 * fr.std_top).toFixed(1)}%
                  </p>
                )}
              </div>
            )}
          </div>

          {study && (
            <div className="space-y-4">
              <div className={`card ${study.decision === 'deferred' ? 'border-amber-400' : ''}`}>
                <h3 className="text-sm font-semibold">Study result</h3>
                <p className="mt-1 text-2xl font-semibold">
                  {study.decision === 'deferred' ? 'Refer for review' : study.label_display}
                </p>
                <p className="text-xs text-slate-500">
                  Tumour score {(100 * study.tumour_score).toFixed(1)}% (mean of the 5 most abnormal frames) ·{' '}
                  {study.n_frames} frames analysed
                </p>
                {study.deferral_reasons.length > 0 && (
                  <ul className="mt-2 list-disc pl-5 text-xs text-amber-800 dark:text-amber-300">
                    {study.deferral_reasons.map((r) => <li key={r}>{r}</li>)}
                  </ul>
                )}
                <dl className="mt-3 space-y-1 text-xs">
                  {Object.entries(study.type_probabilities).map(([k, v]) => (
                    <div key={k} className="flex items-center gap-2">
                      <dt className="w-28">{NAMES[k]}</dt>
                      <dd className="h-2 flex-1 rounded bg-slate-200 dark:bg-slate-800">
                        <div className="h-2 rounded bg-sky-600" style={{ width: `${100 * v}%` }} />
                      </dd>
                      <span className="w-10 text-right">{(100 * v).toFixed(0)}%</span>
                    </div>
                  ))}
                </dl>
                <p className="mt-2 text-[11px] text-slate-400">Tumour-type split among the top frames; agreement {(100 * study.type_agreement).toFixed(0)}%.</p>
              </div>

              <div className="card">
                <div className="mb-2 flex items-center justify-between">
                  <h3 className="text-sm font-semibold">Key frame</h3>
                  <label className="text-xs">
                    <input type="checkbox" checked={showCam} onChange={(e) => setShowCam(e.target.checked)} /> Grad-CAM ({NAMES[study.gradcam_class]})
                  </label>
                </div>
                <img
                  alt="key frame"
                  className="w-full rounded"
                  src={`data:image/png;base64,${showCam ? study.key_frame_gradcam_png : study.key_frame_png}`}
                />
                <button className="mt-2 text-xs underline" onClick={() => seek(study.key_frame)}>Go to key frame</button>
              </div>
              <p className="text-[11px] text-slate-400">{study.disclaimer}</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
