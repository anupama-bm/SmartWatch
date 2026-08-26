// EvidenceViewer.tsx
// Phase 2 — dedicated Evidence Viewer page: search, filter, sort, play,
// view, and download saved violence incident evidence.
//
// Follows the same conventions as ViolenceReview.tsx (inline styles,
// var(--col-*) CSS variables, react-query, incidentsApi client) rather
// than introducing a new styling approach.

import React, { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { incidentsApi } from '../lib/api'
import { Play, ImageIcon, Download, X, Search, ArrowUpDown } from 'lucide-react'

interface IncidentRow {
  incident_id: string
  camera_id: string
  prediction: string
  confidence_score: number
  severity: string
  timestamp: number
}

interface CameraOption {
  camera_id: string
  camera_name: string
}

type SortBy = 'timestamp' | 'confidence_score' | 'severity' | 'camera_id' | 'incident_id'
type SortOrder = 'asc' | 'desc'

const SEVERITY_COLORS: Record<string, string> = {
  HIGH: '#e03131',
  MEDIUM: '#f76707',
  LOW: '#868e96',
}

export default function EvidenceViewer() {
  // ── Filter / search / sort state ──────────────────────────────────
  const [incidentId, setIncidentId] = useState('')
  const [cameraId, setCameraId] = useState('')
  const [severity, setSeverity] = useState('')
  const [minConfidence, setMinConfidence] = useState('')
  const [startDate, setStartDate] = useState('')
  const [endDate, setEndDate] = useState('')
  const [sortBy, setSortBy] = useState<SortBy>('timestamp')
  const [sortOrder, setSortOrder] = useState<SortOrder>('desc')

  // ── Modal state (video / screenshot viewer) ───────────────────────
  const [videoModal, setVideoModal] = useState<string | null>(null)
  const [imageModal, setImageModal] = useState<string | null>(null)

  const params = useMemo(() => {
    const p: Record<string, unknown> = { sort_by: sortBy, sort_order: sortOrder, limit: 200 }
    if (incidentId.trim()) p.incident_id = incidentId.trim()
    if (cameraId) p.camera_id = cameraId
    if (severity) p.severity = severity
    if (minConfidence) p.min_confidence = Number(minConfidence) / 100
    if (startDate) p.start_date = new Date(startDate).getTime() / 1000
    if (endDate) p.end_date = new Date(endDate).getTime() / 1000 + 86399 // include full end day
    return p
  }, [incidentId, cameraId, severity, minConfidence, startDate, endDate, sortBy, sortOrder])

  const { data, isLoading } = useQuery({
    queryKey: ['evidence-viewer-incidents', params],
    queryFn: () => incidentsApi.list(params),
    refetchInterval: 30_000,
  })
  const incidents: IncidentRow[] = data?.data?.incidents ?? []
  const total: number = data?.data?.total ?? 0

  const { data: camerasData } = useQuery({
    queryKey: ['evidence-viewer-cameras'],
    queryFn: () => incidentsApi.camerasList(),
  })
  const cameras: CameraOption[] = camerasData?.data?.cameras ?? []

  const toggleSort = (col: SortBy) => {
    if (sortBy === col) {
      setSortOrder((prev) => (prev === 'asc' ? 'desc' : 'asc'))
    } else {
      setSortBy(col)
      setSortOrder('desc')
    }
  }

  const clearFilters = () => {
    setIncidentId(''); setCameraId(''); setSeverity('')
    setMinConfidence(''); setStartDate(''); setEndDate('')
  }

  const thStyle: React.CSSProperties = {
    textAlign: 'left', fontSize: 11, fontWeight: 600, textTransform: 'uppercase',
    color: 'var(--col-text-muted)', padding: '10px 12px', cursor: 'pointer',
    userSelect: 'none', whiteSpace: 'nowrap',
  }
  const tdStyle: React.CSSProperties = {
    padding: '10px 12px', fontSize: 13, borderTop: '1px solid var(--col-border)',
  }
  const inputStyle: React.CSSProperties = {
    fontSize: 12, padding: '6px 8px', borderRadius: 6, border: '1px solid var(--col-border)',
    background: 'var(--col-surface)', color: 'var(--col-text)',
  }

  return (
    <div>
      <h1 style={{ fontSize: 22, marginBottom: 4 }}>Evidence Viewer</h1>
      <p style={{ fontSize: 13, color: 'var(--col-text-muted)', marginBottom: 20 }}>
        Search, filter, and review saved violence incident evidence · {total} total
      </p>

      {/* ── Filter bar ─────────────────────────────────────────────── */}
      <div className="card" style={{ padding: 14, marginBottom: 16 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'flex-end' }}>
          <div>
            <label style={{ fontSize: 11, color: 'var(--col-text-muted)', display: 'block', marginBottom: 3 }}>
              Incident ID
            </label>
            <div style={{ position: 'relative' }}>
              <Search size={13} style={{ position: 'absolute', left: 7, top: 8, color: 'var(--col-text-muted)' }} />
              <input
                value={incidentId}
                onChange={(e) => setIncidentId(e.target.value)}
                placeholder="e.g. event_004"
                style={{ ...inputStyle, paddingLeft: 24, width: 140 }}
              />
            </div>
          </div>

          <div>
            <label style={{ fontSize: 11, color: 'var(--col-text-muted)', display: 'block', marginBottom: 3 }}>
              Camera
            </label>
            <select value={cameraId} onChange={(e) => setCameraId(e.target.value)} style={{ ...inputStyle, width: 150 }}>
              <option value="">All cameras</option>
              {cameras.map((c) => (
                <option key={c.camera_id} value={c.camera_id}>{c.camera_name || c.camera_id}</option>
              ))}
            </select>
          </div>

          <div>
            <label style={{ fontSize: 11, color: 'var(--col-text-muted)', display: 'block', marginBottom: 3 }}>
              Severity
            </label>
            <select value={severity} onChange={(e) => setSeverity(e.target.value)} style={{ ...inputStyle, width: 110 }}>
              <option value="">All</option>
              <option value="HIGH">HIGH</option>
              <option value="MEDIUM">MEDIUM</option>
              <option value="LOW">LOW</option>
            </select>
          </div>

          <div>
            <label style={{ fontSize: 11, color: 'var(--col-text-muted)', display: 'block', marginBottom: 3 }}>
              Min confidence %
            </label>
            <input
              type="number" min={0} max={100} value={minConfidence}
              onChange={(e) => setMinConfidence(e.target.value)}
              placeholder="0-100"
              style={{ ...inputStyle, width: 90 }}
            />
          </div>

          <div>
            <label style={{ fontSize: 11, color: 'var(--col-text-muted)', display: 'block', marginBottom: 3 }}>
              From
            </label>
            <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} style={inputStyle} />
          </div>

          <div>
            <label style={{ fontSize: 11, color: 'var(--col-text-muted)', display: 'block', marginBottom: 3 }}>
              To
            </label>
            <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)} style={inputStyle} />
          </div>

          <button
            onClick={clearFilters}
            style={{
              fontSize: 12, padding: '6px 12px', borderRadius: 6, border: '1px solid var(--col-border)',
              background: 'transparent', color: 'var(--col-text-muted)', cursor: 'pointer',
            }}
          >
            Clear filters
          </button>
        </div>
      </div>

      {/* ── Results table ──────────────────────────────────────────── */}
      <div className="card" style={{ overflow: 'hidden' }}>
        {isLoading ? (
          <div style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)' }}>Loading…</div>
        ) : incidents.length === 0 ? (
          <div style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)' }}>
            No incidents match these filters
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse' }}>
              <thead>
                <tr style={{ background: 'var(--col-surface-2)' }}>
                  {([
                    ['incident_id', 'Incident ID'],
                    ['timestamp', 'Timestamp'],
                    ['camera_id', 'Camera'],
                    ['confidence_score', 'Confidence'],
                    ['severity', 'Severity'],
                  ] as [SortBy, string][]).map(([col, label]) => (
                    <th key={col} style={thStyle} onClick={() => toggleSort(col)}>
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                        {label}
                        <ArrowUpDown size={11} style={{ opacity: sortBy === col ? 1 : 0.3 }} />
                      </span>
                    </th>
                  ))}
                  <th style={thStyle}>Prediction</th>
                  <th style={thStyle}>Evidence</th>
                </tr>
              </thead>
              <tbody>
                {incidents.map((inc) => (
                  <tr key={inc.incident_id}>
                    <td style={{ ...tdStyle, fontFamily: 'monospace', fontSize: 12 }}>{inc.incident_id}</td>
                    <td style={{ ...tdStyle, fontSize: 12, color: 'var(--col-text-muted)' }}>
                      {new Date(inc.timestamp * 1000).toLocaleString()}
                    </td>
                    <td style={tdStyle}>{inc.camera_id}</td>
                    <td style={tdStyle}>
                      <strong style={{ color: (inc.confidence_score ?? 0) >= 0.85 ? '#e03131' : 'var(--col-text)' }}>
                        {((inc.confidence_score ?? 0) * 100).toFixed(1)}%
                      </strong>
                    </td>
                    <td style={tdStyle}>
                      <span style={{
                        fontSize: 11, fontWeight: 700, padding: '2px 8px', borderRadius: 99,
                        color: 'white', background: SEVERITY_COLORS[inc.severity] ?? '#868e96',
                      }}>
                        {inc.severity}
                      </span>
                    </td>
                    <td style={tdStyle}>{inc.prediction}</td>
                    <td style={tdStyle}>
                      <div style={{ display: 'flex', gap: 6 }}>
                        <button
                          title="Play video"
                          onClick={() => setVideoModal(inc.incident_id)}
                          style={iconBtnStyle}
                        >
                          <Play size={14} />
                        </button>
                        <button
                          title="View screenshot"
                          onClick={() => setImageModal(inc.incident_id)}
                          style={iconBtnStyle}
                        >
                          <ImageIcon size={14} />
                        </button>
                        <a
                          title="Download video"
                          href={incidentsApi.videoUrl(inc.incident_id)}
                          download={`${inc.incident_id}_clip.mp4`}
                          style={{ ...iconBtnStyle, textDecoration: 'none' }}
                        >
                          <Download size={14} />
                        </a>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* ── Video modal (fullscreen-capable via native controls) ─────── */}
      {videoModal && (
        <Modal onClose={() => setVideoModal(null)}>
          <video
            src={incidentsApi.videoUrl(videoModal)}
            controls
            autoPlay
            style={{ width: '100%', maxHeight: '80vh', borderRadius: 8, background: 'black' }}
          />
          <div style={{ marginTop: 10, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span style={{ fontSize: 12, color: 'var(--col-text-muted)' }}>{videoModal}</span>
            <a
              href={incidentsApi.videoUrl(videoModal)}
              download={`${videoModal}_clip.mp4`}
              style={{ fontSize: 12, color: 'var(--col-primary)', display: 'flex', alignItems: 'center', gap: 4 }}
            >
              <Download size={13} /> Download
            </a>
          </div>
        </Modal>
      )}

      {/* ── Screenshot modal ───────────────────────────────────────── */}
      {imageModal && (
        <Modal onClose={() => setImageModal(null)}>
          <img
            src={incidentsApi.screenshotUrl(imageModal)}
            alt={imageModal}
            style={{ width: '100%', maxHeight: '80vh', objectFit: 'contain', borderRadius: 8 }}
          />
          <div style={{ marginTop: 10, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span style={{ fontSize: 12, color: 'var(--col-text-muted)' }}>{imageModal}</span>
            <a
              href={incidentsApi.screenshotUrl(imageModal)}
              download={`${imageModal}_screenshot.jpg`}
              style={{ fontSize: 12, color: 'var(--col-primary)', display: 'flex', alignItems: 'center', gap: 4 }}
            >
              <Download size={13} /> Download
            </a>
          </div>
        </Modal>
      )}
    </div>
  )
}

const iconBtnStyle: React.CSSProperties = {
  display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
  width: 28, height: 28, borderRadius: 6, border: '1px solid var(--col-border)',
  background: 'var(--col-surface)', color: 'var(--col-text)', cursor: 'pointer',
}

function Modal({ children, onClose }: { children: React.ReactNode; onClose: () => void }) {
  return (
    <div
      onClick={onClose}
      style={{
        position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.6)',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        zIndex: 1000, padding: 24,
      }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="card"
        style={{ maxWidth: 800, width: '100%', padding: 16, position: 'relative' }}
      >
        <button
          onClick={onClose}
          style={{
            position: 'absolute', top: -12, right: -12, width: 28, height: 28, borderRadius: '50%',
            border: 'none', background: 'var(--col-surface)', boxShadow: '0 2px 8px rgba(0,0,0,0.2)',
            display: 'flex', alignItems: 'center', justifyContent: 'center', cursor: 'pointer',
          }}
        >
          <X size={14} />
        </button>
        {children}
      </div>
    </div>
  )
}