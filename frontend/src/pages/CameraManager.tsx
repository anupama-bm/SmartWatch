// CameraManager.tsx — Feature 1: Camera & CCTV Management
// Add cameras, upload footage, trigger analysis, playback with looping
// UI style matches the rest of the app exactly (same card/btn classes, same spacing)
import React, { useState, useRef, useCallback } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { camerasApi, analysisApi } from '../lib/api'
import {
  Plus, Trash2, Upload, Play, RefreshCw, Video,
  CheckCircle, Clock, AlertCircle, Camera, X
} from 'lucide-react'

// ─── Types ─────────────────────────────────────────────────────────────────

interface CamRecord {
  id: string
  name: string
  source_type: string
  source_uri?: string
  enabled: boolean
  created_at: string
  video_count: number
  latest_video?: { id: number; original_name: string; uploaded_at: string; status: string } | null
}

interface VideoRecord {
  id: number
  cam_id: string
  filename: string
  original_name: string
  file_size: number
  duration_secs?: number
  format?: string
  width?: number
  height?: number
  fps?: number
  uploaded_at: string
  status: string
}

interface AnalysisJob {
  id: number
  video_id: number
  cam_id: string
  status: string
  started_at?: string
  finished_at?: string
  frames_analyzed: number
  detections_found: number
  alerts_generated: number
  error_msg?: string
  original_name?: string
}

// ─── Small helpers ──────────────────────────────────────────────────────────

const STATUS_COLORS: Record<string, string> = {
  ready: '#16a34a', processing: '#f59f00', analyzed: '#3b5bdb',
  queued: '#7c3aed', running: '#f76707', done: '#16a34a', error: '#e03131'
}

function StatusBadge({ status }: { status: string }) {
  const color = STATUS_COLORS[status] ?? '#64748b'
  return (
    <span style={{
      fontSize: 11, fontWeight: 600, borderRadius: 4, padding: '2px 7px',
      background: color + '18', color, border: `1px solid ${color}40`
    }}>{status}</span>
  )
}

function formatBytes(b: number) {
  if (b < 1024) return b + ' B'
  if (b < 1024 * 1024) return (b / 1024).toFixed(1) + ' KB'
  return (b / 1024 / 1024).toFixed(1) + ' MB'
}

function formatDuration(s?: number) {
  if (!s) return '—'
  const m = Math.floor(s / 60), sec = Math.floor(s % 60)
  return m > 0 ? `${m}m ${sec}s` : `${sec}s`
}

// ─── Video Player with infinite loop ───────────────────────────────────────

function VideoPlayer({ camId, videoId, onClose }: { camId: string; videoId: number; onClose: () => void }) {
  const url = camerasApi.videoStreamUrl ? camerasApi.videoStreamUrl(camId, videoId) : `/api/cameras/${camId}/videos/${videoId}/stream`
  return (
    <div style={{
      position: 'fixed', inset: 0, zIndex: 1000,
      background: 'rgba(0,0,0,0.88)',
      display: 'flex', alignItems: 'center', justifyContent: 'center',
    }}
      onClick={onClose}
    >
      <div onClick={(e) => e.stopPropagation()} style={{ position: 'relative', maxWidth: '90vw', maxHeight: '85vh' }}>
        {/* loop attribute ensures zero-lag infinite restart */}
        <video
          src={url}
          controls
          autoPlay
          loop            /* ← Feature 1: infinite loop, restarts instantly */
          playsInline
          style={{
            maxWidth: '90vw', maxHeight: '80vh',
            borderRadius: 12, boxShadow: '0 24px 64px rgba(0,0,0,0.5)',
          }}
        />
        <button
          onClick={onClose}
          style={{
            position: 'absolute', top: -12, right: -12,
            background: '#e03131', border: 'none', borderRadius: '50%',
            width: 28, height: 28, cursor: 'pointer',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
          }}
        >
          <X size={14} color="white" />
        </button>
        <div style={{ color: '#94a3b8', fontSize: 11, textAlign: 'center', marginTop: 8 }}>
          Video loops automatically · Click outside to close
        </div>
      </div>
    </div>
  )
}

// ─── Upload dropzone ────────────────────────────────────────────────────────

function UploadZone({ camId, onDone }: { camId: string; onDone: () => void }) {
  const [progress, setProgress] = useState<number | null>(null)
  const [msg, setMsg] = useState('')
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const qc = useQueryClient()

  const upload = useCallback(async (file: File) => {
    if (!file) return
    setMsg('')
    setProgress(0)
    try {
      const resp = await camerasApi.uploadVideo(camId, file, setProgress)
      const d = resp.data
      setMsg(`Uploaded "${file.name}" · Analysis job #${d.analysis_job_id} queued`)
      setProgress(null)
      qc.invalidateQueries({ queryKey: ['cam-videos', camId] })
      qc.invalidateQueries({ queryKey: ['managed-cameras'] })
      qc.invalidateQueries({ queryKey: ['analysis-jobs'] })
      onDone()
    } catch (e: unknown) {
      const err = e as Error
      setMsg('Upload failed: ' + err.message)
      setProgress(null)
    }
  }, [camId, qc, onDone])

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault(); setDragging(false)
    const file = e.dataTransfer.files[0]
    if (file) upload(file)
  }

  return (
    <div style={{ marginTop: 12 }}>
      <div
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        style={{
          border: `2px dashed ${dragging ? 'var(--col-primary)' : 'var(--col-border)'}`,
          borderRadius: 8, padding: '20px 16px', textAlign: 'center',
          cursor: progress !== null ? 'default' : 'pointer',
          background: dragging ? 'var(--col-primary-light)' : 'var(--col-surface-2)',
          transition: 'all 0.15s',
        }}
      >
        <Upload size={20} color={dragging ? 'var(--col-primary)' : 'var(--col-text-muted)'} style={{ marginBottom: 6 }} />
        <div style={{ fontSize: 13, fontWeight: 500 }}>
          {progress !== null ? `Uploading… ${progress}%` : 'Click or drag video file here'}
        </div>
        <div style={{ fontSize: 11, color: 'var(--col-text-muted)', marginTop: 3 }}>
          MP4, AVI, MKV, MOV, WebM · Max 500 MB
        </div>
        {progress !== null && (
          <div style={{ marginTop: 10, height: 4, background: 'var(--col-border)', borderRadius: 2, overflow: 'hidden' }}>
            <div style={{ height: '100%', width: progress + '%', background: 'var(--col-primary)', transition: 'width 0.2s' }} />
          </div>
        )}
      </div>
      <input
        ref={inputRef} type="file"
        accept=".mp4,.avi,.mkv,.mov,.webm,.m4v"
        style={{ display: 'none' }}
        onChange={(e) => { const f = e.target.files?.[0]; if (f) upload(f) }}
      />
      {msg && (
        <div style={{
          marginTop: 8, fontSize: 12, padding: '6px 10px', borderRadius: 6,
          background: msg.includes('failed') ? '#fff5f5' : '#f0fdf4',
          color: msg.includes('failed') ? 'var(--col-critical)' : '#15803d',
          border: `1px solid ${msg.includes('failed') ? '#ffc9c9' : '#bbf7d0'}`,
        }}>{msg}</div>
      )}
    </div>
  )
}

// ─── Camera row (expanded) ──────────────────────────────────────────────────

function CameraRow({ cam, onDeleted }: { cam: CamRecord; onDeleted: () => void }) {
  const [expanded, setExpanded] = useState(false)
  const [playVideo, setPlayVideo] = useState<{ camId: string; videoId: number } | null>(null)
  const qc = useQueryClient()

  const { data: videosData, refetch: refetchVideos } = useQuery({
    queryKey: ['cam-videos', cam.id],
    queryFn: () => camerasApi.listVideos(cam.id),
    enabled: expanded,
  })
  const videos: VideoRecord[] = videosData?.data?.videos ?? []

  const deleteCam = useMutation({
    mutationFn: () => camerasApi.delete(cam.id),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['managed-cameras'] }); onDeleted() },
  })

  const deleteVideo = useMutation({
    mutationFn: (vid: number) => camerasApi.deleteVideo(cam.id, vid),
    onSuccess: () => refetchVideos(),
  })

  const analyzeVideo = useMutation({
    mutationFn: (vid: number) => camerasApi.analyzeVideo(cam.id, vid),
    onSuccess: () => { refetchVideos(); qc.invalidateQueries({ queryKey: ['analysis-jobs'] }) },
  })

  return (
    <>
      {playVideo && (
        <VideoPlayer camId={playVideo.camId} videoId={playVideo.videoId} onClose={() => setPlayVideo(null)} />
      )}
      <div style={{ borderBottom: '1px solid var(--col-border)' }}>
        {/* Camera header row */}
        <div
          onClick={() => setExpanded(!expanded)}
          style={{ display: 'flex', alignItems: 'center', gap: 14, padding: '14px 16px', cursor: 'pointer' }}
        >
          <div style={{ width: 36, height: 36, borderRadius: 8, background: '#e0f2fe', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0 }}>
            <Camera size={18} color="#0284c7" />
          </div>
          <div style={{ flex: 1 }}>
            <div style={{ fontWeight: 600, fontSize: 14 }}>{cam.name}</div>
            <div style={{ fontSize: 12, color: 'var(--col-text-muted)' }}>
              {cam.id} · {cam.source_type} · {cam.video_count} video{cam.video_count !== 1 ? 's' : ''}
              {cam.latest_video && ` · latest: ${cam.latest_video.original_name}`}
            </div>
          </div>
          <StatusBadge status={cam.enabled ? 'active' : 'disabled'} />
          <span style={{ fontSize: 11, color: 'var(--col-text-muted)', fontFamily: 'monospace' }}>
            {new Date(cam.created_at).toLocaleDateString()}
          </span>
          <button
            onClick={(e) => { e.stopPropagation(); if (confirm(`Delete camera "${cam.name}" and all its videos?`)) deleteCam.mutate() }}
            style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--col-critical)', padding: 4 }}
          >
            <Trash2 size={15} />
          </button>
          <span style={{ fontSize: 12, color: 'var(--col-text-muted)' }}>{expanded ? '▲' : '▼'}</span>
        </div>

        {/* Expanded: videos + upload */}
        {expanded && (
          <div style={{ padding: '0 16px 16px', background: 'var(--col-surface-2)' }}>
            {/* Video list */}
            {videos.length > 0 && (
              <div style={{ marginBottom: 12 }}>
                {videos.map((v) => (
                  <div key={v.id} style={{
                    display: 'flex', alignItems: 'center', gap: 10,
                    padding: '10px 12px', background: 'white',
                    border: '1px solid var(--col-border)', borderRadius: 8, marginBottom: 6,
                  }}>
                    <Video size={16} color="var(--col-text-muted)" style={{ flexShrink: 0 }} />
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div style={{ fontWeight: 500, fontSize: 13, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {v.original_name}
                      </div>
                      <div style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>
                        {formatBytes(v.file_size)} · {formatDuration(v.duration_secs)}
                        {v.width && v.height ? ` · ${v.width}×${v.height}` : ''}
                        {v.fps ? ` · ${v.fps.toFixed(0)} fps` : ''}
                        · {new Date(v.uploaded_at).toLocaleString()}
                      </div>
                    </div>
                    <StatusBadge status={v.status} />
                    {/* Play button — opens zero-lag looping player */}
                    <button
                      onClick={() => setPlayVideo({ camId: cam.id, videoId: v.id })}
                      style={{ background: 'none', border: '1px solid var(--col-border)', borderRadius: 6, cursor: 'pointer', padding: '5px 10px', display: 'flex', alignItems: 'center', gap: 4, fontSize: 12 }}
                    >
                      <Play size={12} /> Play
                    </button>
                    {/* Re-analyze */}
                    <button
                      onClick={() => analyzeVideo.mutate(v.id)}
                      title="Re-run analysis"
                      style={{ background: 'none', border: '1px solid var(--col-border)', borderRadius: 6, cursor: 'pointer', padding: '5px 8px' }}
                    >
                      <RefreshCw size={12} />
                    </button>
                    {/* Delete video */}
                    <button
                      onClick={() => { if (confirm(`Delete "${v.original_name}"?`)) deleteVideo.mutate(v.id) }}
                      style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--col-critical)', padding: 4 }}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                ))}
              </div>
            )}
            {/* Upload dropzone */}
            <UploadZone camId={cam.id} onDone={() => refetchVideos()} />
          </div>
        )}
      </div>
    </>
  )
}

// ─── Analysis Jobs Panel ────────────────────────────────────────────────────

function AnalysisJobsPanel() {
  const { data, refetch } = useQuery({
    queryKey: ['analysis-jobs'],
    queryFn: () => analysisApi.jobs(),
    refetchInterval: 5_000,
  })
  const jobs: AnalysisJob[] = data?.data?.jobs ?? []

  if (jobs.length === 0) return (
    <div style={{ padding: '16px', color: 'var(--col-text-muted)', fontSize: 13, textAlign: 'center' }}>
      No analysis jobs yet — upload a video to start
    </div>
  )

  return (
    <div style={{ overflow: 'hidden' }}>
      {jobs.map((j) => (
        <div key={j.id} style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '11px 16px', borderBottom: '1px solid var(--col-border)', fontSize: 13 }}>
          <div style={{ flexShrink: 0 }}>
            {j.status === 'done' ? <CheckCircle size={15} color="#16a34a" />
              : j.status === 'error' ? <AlertCircle size={15} color="#e03131" />
              : <Clock size={15} color="#f59f00" />}
          </div>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div style={{ fontWeight: 500 }}>
              Job #{j.id} · {j.cam_id}
              {j.original_name && <span style={{ color: 'var(--col-text-muted)', fontWeight: 400 }}> — {j.original_name}</span>}
            </div>
            {j.status === 'done' && (
              <div style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>
                {j.frames_analyzed} frames · {j.detections_found} detections · {j.alerts_generated} alerts fired
              </div>
            )}
            {j.status === 'error' && j.error_msg && (
              <div style={{ fontSize: 11, color: 'var(--col-critical)' }}>{j.error_msg}</div>
            )}
            {j.status === 'running' && (
              <div style={{ fontSize: 11, color: '#f76707' }}>
                Analyzing… {j.frames_analyzed} frames processed
              </div>
            )}
          </div>
          <StatusBadge status={j.status} />
          {j.started_at && (
            <span style={{ fontSize: 11, color: 'var(--col-text-muted)', fontFamily: 'monospace' }}>
              {new Date(j.started_at).toLocaleTimeString()}
            </span>
          )}
        </div>
      ))}
    </div>
  )
}

// ─── Add Camera Modal ───────────────────────────────────────────────────────

function AddCameraModal({ onClose, onAdded }: { onClose: () => void; onAdded: () => void }) {
  const [name, setName] = useState('')
  const [sourceType, setSourceType] = useState<'upload' | 'rtsp' | 'webcam'>('upload')
  const [sourceUri, setSourceUri] = useState('')
  const [msg, setMsg] = useState('')
  const qc = useQueryClient()

  const createMut = useMutation({
    mutationFn: () => camerasApi.create({ name: name.trim(), source_type: sourceType, source_uri: sourceUri || undefined }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['managed-cameras'] })
      onAdded()
      onClose()
    },
    onError: (e: Error) => setMsg('Error: ' + e.message),
  })

  return (
    <div style={{ position: 'fixed', inset: 0, zIndex: 500, background: 'rgba(0,0,0,0.45)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}
      onClick={onClose}>
      <div onClick={(e) => e.stopPropagation()} className="card" style={{ width: 420, padding: 24 }}>
        <h3 style={{ fontSize: 17, marginBottom: 18 }}>Add Camera</h3>
        <div style={{ marginBottom: 14 }}>
          <label style={{ fontSize: 13, fontWeight: 500, display: 'block', marginBottom: 5 }}>Camera Name *</label>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g. Front Entrance"
            style={{ width: '100%', padding: '8px 10px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13, outline: 'none' }}
          />
        </div>
        <div style={{ marginBottom: 14 }}>
          <label style={{ fontSize: 13, fontWeight: 500, display: 'block', marginBottom: 5 }}>Source Type</label>
          <select value={sourceType} onChange={(e) => setSourceType(e.target.value as 'upload' | 'rtsp' | 'webcam')}
            style={{ width: '100%', padding: '8px 10px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13 }}>
            <option value="upload">Upload footage</option>
            <option value="rtsp">RTSP stream</option>
            <option value="webcam">Webcam / USB</option>
          </select>
        </div>
        {sourceType !== 'upload' && (
          <div style={{ marginBottom: 14 }}>
            <label style={{ fontSize: 13, fontWeight: 500, display: 'block', marginBottom: 5 }}>
              {sourceType === 'rtsp' ? 'RTSP URL' : 'Device Index or Path'}
            </label>
            <input
              value={sourceUri}
              onChange={(e) => setSourceUri(e.target.value)}
              placeholder={sourceType === 'rtsp' ? 'rtsp://192.168.1.x/stream' : '0'}
              style={{ width: '100%', padding: '8px 10px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13 }}
            />
          </div>
        )}
        {msg && <div style={{ fontSize: 12, color: 'var(--col-critical)', marginBottom: 12 }}>{msg}</div>}
        <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
          <button onClick={onClose} style={{ padding: '8px 16px', border: '1px solid var(--col-border)', borderRadius: 8, background: 'white', cursor: 'pointer', fontSize: 13 }}>
            Cancel
          </button>
          <button
            onClick={() => createMut.mutate()}
            disabled={!name.trim() || createMut.isPending}
            className="btn-primary"
          >
            {createMut.isPending ? 'Adding…' : 'Add Camera'}
          </button>
        </div>
      </div>
    </div>
  )
}

// ─── Main Page ──────────────────────────────────────────────────────────────

export default function CameraManager() {
  const [showAdd, setShowAdd] = useState(false)
  const [_, forceUpdate] = useState(0)
  const qc = useQueryClient()

  const { data, isLoading, refetch } = useQuery({
    queryKey: ['managed-cameras'],
    queryFn: () => camerasApi.list(),
    refetchInterval: 15_000,
  })
  const cameras: CamRecord[] = data?.data?.cameras ?? []

  return (
    <div>
      {showAdd && <AddCameraModal onClose={() => setShowAdd(false)} onAdded={() => refetch()} />}

      {/* Header — identical style to other pages */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 }}>
        <div>
          <h1 style={{ fontSize: 22, marginBottom: 2 }}>Camera Manager</h1>
          <p style={{ fontSize: 13, color: 'var(--col-text-muted)' }}>
            {isLoading ? 'Loading…' : `${cameras.length} camera${cameras.length !== 1 ? 's' : ''} registered`}
          </p>
        </div>
        <button onClick={() => setShowAdd(true)} className="btn-primary" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <Plus size={15} /> Add Camera
        </button>
      </div>

      {/* Camera list */}
      <div className="card" style={{ overflow: 'hidden', marginBottom: 20 }}>
        <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--col-border)', fontWeight: 600, fontSize: 14, display: 'flex', alignItems: 'center', gap: 8 }}>
          <Camera size={15} /> Cameras ({cameras.length})
        </div>
        {isLoading ? (
          <div style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)' }}>Loading cameras…</div>
        ) : cameras.length === 0 ? (
          <div style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)' }}>
            <Camera size={32} color="var(--col-border)" style={{ marginBottom: 10 }} />
            <div style={{ fontWeight: 500 }}>No cameras yet</div>
            <div style={{ fontSize: 13, marginTop: 6 }}>Click <strong>Add Camera</strong> to register your first camera</div>
          </div>
        ) : cameras.map((cam) => (
          <CameraRow key={cam.id} cam={cam} onDeleted={() => { qc.invalidateQueries({ queryKey: ['managed-cameras'] }); forceUpdate(n => n + 1) }} />
        ))}
      </div>

      {/* Analysis jobs panel */}
      <div className="card" style={{ overflow: 'hidden' }}>
        <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--col-border)', fontWeight: 600, fontSize: 14, display: 'flex', alignItems: 'center', gap: 8 }}>
          <RefreshCw size={15} /> Analysis Jobs
        </div>
        <AnalysisJobsPanel />
      </div>
    </div>
  )
}
