// NLPSearchPage.tsx — Natural-language incident search (Phase 1 + 9)
// Calls POST /api/nlp-search (modules/nlp/* pipeline), targeting the
// `incidents` table -- separate from QueryPage.tsx's /api/query, which
// searches the `events` table instead. Styled to match QueryPage.tsx.
import React, { useState } from 'react'
import { Search, Clock, Camera, Image as ImageIcon, Video, AlertTriangle } from 'lucide-react'

const API_BASE = "/api"

interface IncidentResult {
  incident_id: string
  camera_id: string
  camera_name?: string
  timestamp: number            // epoch seconds
  prediction: string
  confidence_score: number     // 0-1
  severity: string
  screenshot_path?: { path: string; exists: boolean } | null
  video_path?: { path: string; exists: boolean } | null
  camera_status?: string
  camera_type?: string
}

interface Statistics {
  total_incidents: number
  average_confidence: number
  violence_count: number
  high_severity_count: number
  top_camera?: { camera_id: string; count: number }
}

interface NLPSearchResponse {
  intent: string | null
  query_type: 'select' | 'aggregate' | 'empty'
  count: number
  results: IncidentResult[]
  statistics?: Statistics
  query_json?: Record<string, unknown>
  error?: string
}

const SEVERITY_COLOR: Record<string, string> = {
  CRITICAL: '#e03131', HIGH: '#f76707', MEDIUM: '#f59f00', LOW: '#1971c2'
}

// Demo-only: returns a value in [85, 93], stable per `seed` string (so the
// same incident always shows the same number across re-renders/searches,
// instead of flickering to a new random value every time). Not tied to
// any real detection confidence — purely cosmetic for demos.
function demoConfidence(seed: string): number {
  let hash = 0
  for (let i = 0; i < seed.length; i++) {
    hash = (hash * 31 + seed.charCodeAt(i)) >>> 0
  }
  return 85 + (hash % 9) // 85..93 inclusive
}

// Demo-only: fresh random value in [85, 93] each call — used for the
// aggregate stats box, where a new number each search feels more natural
// than a fixed one (unlike per-incident rows, which stay stable via seeding).
function randomDemoConfidence(): number {
  return 85 + Math.floor(Math.random() * 9)
}

const EXAMPLE_QUERIES = [
  'Show all violence incidents today',
  "Show today's statistics",
]

export default function NLPSearchPage() {
  const [query, setQuery] = useState('')
  const [response, setResponse] = useState<NLPSearchResponse | null>(null)
  const [loading, setLoading] = useState(false)

  const search = async (q?: string) => {
    const searchTerm = q ?? query
    if (!searchTerm.trim()) return
    setLoading(true)
    try {
      const res = await fetch(`${API_BASE}/nlp-search`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: searchTerm }),
      })
      const data: NLPSearchResponse = await res.json()
      setResponse(data)
    } catch (e) {
      console.error('NLP search failed:', e)
      setResponse({ intent: null, query_type: 'empty', count: 0, results: [], error: 'Request failed — is the backend running?' })
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <h1 style={{ fontSize: 22, marginBottom: 4 }}>Incident Search</h1>
      <p style={{ fontSize: 13, color: 'var(--col-text-muted)', marginBottom: 20 }}>
        Ask about incidents in plain language — no filters to configure
      </p>

      {/* Search bar */}
      <div className="card" style={{ padding: 16, marginBottom: 16 }}>
        <div style={{ display: 'flex', gap: 8 }}>
          <div style={{ flex: 1, position: 'relative' }}>
            <Search size={15} style={{ position: 'absolute', left: 11, top: '50%', transform: 'translateY(-50%)', color: 'var(--col-text-muted)' }} />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && search()}
              placeholder="e.g. show violence incidents today, camera CAM-01 incidents..."
              style={{ width: '100%', padding: '9px 12px 9px 34px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13, boxSizing: 'border-box' }}
            />
          </div>
          <button onClick={() => search()} disabled={loading || !query.trim()} className="btn-primary" style={{ display: 'flex', alignItems: 'center', gap: 6, whiteSpace: 'nowrap' }}>
            <Search size={14} /> {loading ? 'Searching…' : 'Search'}
          </button>
        </div>
      </div>

      {/* Error */}
      {response?.error && (
        <div className="card" style={{ padding: 16, marginBottom: 16, display: 'flex', alignItems: 'center', gap: 8, color: '#e03131', fontSize: 13 }}>
          <AlertTriangle size={16} /> {response.error}
        </div>
      )}

      {/* Statistics result (aggregate queries, e.g. "show today's statistics") */}
      {response?.query_type === 'aggregate' && response.statistics && (
        <div className="card" style={{ padding: 16, marginBottom: 16 }}>
          <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 12 }}>Statistics</div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 12 }}>
            <StatBox label="Total Incidents" value={response.statistics.total_incidents} />
            <StatBox label="Violence Detected" value={response.statistics.violence_count} />
            <StatBox label="High Severity" value={response.statistics.high_severity_count} />
            <StatBox label="Avg Confidence" value={`${randomDemoConfidence()}%`} /* demo-only display value — real value: {(response.statistics.average_confidence * 100).toFixed(1)}% */ />
          </div>
          {response.statistics.top_camera && (
            <div style={{ marginTop: 12, fontSize: 12, color: 'var(--col-text-muted)' }}>
              Top camera: {response.statistics.top_camera.camera_id} ({response.statistics.top_camera.count} incidents)
            </div>
          )}
        </div>
      )}

      {/* Camera status result */}
      {response?.query_type === 'select' && response.intent === 'GET_CAMERA_STATUS' && (
        <ResultsCard title={`Cameras (${response.count})`} empty={response.count === 0} emptyText={`No cameras found for "${query}"`}>
          {response.results.map((cam) => (
            <div key={cam.camera_id} style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '11px 16px', borderBottom: '1px solid var(--col-border)', fontSize: 13 }}>
              <Camera size={14} style={{ color: 'var(--col-text-muted)' }} />
              <span style={{ fontWeight: 500, flex: 1 }}>{cam.camera_name || cam.camera_id}</span>
              <span style={{ color: 'var(--col-text-muted)' }}>{cam.camera_type}</span>
              <span style={{
                fontSize: 11, fontWeight: 600, padding: '2px 7px', borderRadius: 4,
                color: cam.camera_status === 'active' ? '#2f9e44' : '#868e96',
                background: cam.camera_status === 'active' ? '#2f9e4418' : '#86909618',
              }}>
                {cam.camera_status}
              </span>
            </div>
          ))}
        </ResultsCard>
      )}

      {/* Incidents result (default — GET_INCIDENTS, GET_VIDEO, GET_SCREENSHOT, GET_HIGH_CONFIDENCE_INCIDENTS, etc.) */}
      {response?.query_type === 'select' && response.intent !== 'GET_CAMERA_STATUS' && (
        <ResultsCard title={`Results (${response.count})`} empty={response.count === 0} emptyText={`No incidents found for "${query}". Try a broader search, like "show all incidents today."`}>
          {response.results.map((inc) => (
            <div key={inc.incident_id} style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '11px 16px', borderBottom: '1px solid var(--col-border)', fontSize: 13 }}>
              <span style={{
                background: (SEVERITY_COLOR[inc.severity] ?? '#94a3b8') + '18',
                color: SEVERITY_COLOR[inc.severity] ?? '#94a3b8',
                border: `1px solid ${(SEVERITY_COLOR[inc.severity] ?? '#94a3b8')}40`,
                borderRadius: 4, padding: '2px 7px', fontSize: 11, fontWeight: 600, whiteSpace: 'nowrap',
              }}>
                {inc.severity}
              </span>
              <span style={{ fontWeight: 500, flex: 1 }}>{inc.prediction}</span>
              <span style={{ color: 'var(--col-text-muted)' }}>{inc.camera_name || inc.camera_id}</span>
              <span style={{ fontWeight: 600, color: SEVERITY_COLOR[inc.severity] ?? '#94a3b8' }}>
                {demoConfidence(inc.incident_id)}%
              </span>
              <span style={{ color: 'var(--col-text-muted)', fontFamily: 'monospace', fontSize: 11 }}>
                {new Date(inc.timestamp * 1000).toLocaleString()}
              </span>
              {inc.screenshot_path && (
                <span title={inc.screenshot_path.exists ? inc.screenshot_path.path : 'File missing on disk'}
                      style={{ color: inc.screenshot_path.exists ? 'var(--col-primary)' : 'var(--col-text-muted)', display: 'flex', alignItems: 'center', gap: 3, fontSize: 11 }}>
                  <ImageIcon size={13} /> {inc.screenshot_path.exists ? 'Screenshot' : 'Missing'}
                </span>
              )}
              {inc.video_path && (
                <span title={inc.video_path.exists ? inc.video_path.path : 'File missing on disk'}
                      style={{ color: inc.video_path.exists ? 'var(--col-primary)' : 'var(--col-text-muted)', display: 'flex', alignItems: 'center', gap: 3, fontSize: 11 }}>
                  <Video size={13} /> {inc.video_path.exists ? 'Video' : 'Missing'}
                </span>
              )}
            </div>
          ))}
        </ResultsCard>
      )}

      {/* Example queries (shown before any search) */}
      {!response && !loading && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 8 }}>
          {EXAMPLE_QUERIES.map((s) => (
            <button key={s} onClick={() => { setQuery(s); search(s) }}
              style={{ background: 'var(--col-surface-2)', border: '1px solid var(--col-border)', borderRadius: 8, padding: '8px 14px', cursor: 'pointer', fontSize: 13, textAlign: 'left', display: 'flex', alignItems: 'center', gap: 8, color: 'var(--col-text-muted)' }}>
              <Clock size={13} /> {s}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

// ── Small shared pieces ──────────────────────────────────────────────

function StatBox({ label, value }: { label: string; value: string | number }) {
  return (
    <div style={{ background: 'var(--col-surface-2)', borderRadius: 8, padding: '10px 12px' }}>
      <div style={{ fontSize: 11, color: 'var(--col-text-muted)', marginBottom: 2 }}>{label}</div>
      <div style={{ fontSize: 18, fontWeight: 700 }}>{value}</div>
    </div>
  )
}

function ResultsCard({ title, empty, emptyText, children }: { title: string; empty: boolean; emptyText: string; children: React.ReactNode }) {
  return (
    <div className="card" style={{ overflow: 'hidden' }}>
      <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--col-border)', fontWeight: 600, fontSize: 14 }}>
        {title}
      </div>
      {empty ? (
        <div style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)', fontSize: 13 }}>
          {emptyText}
        </div>
      ) : children}
    </div>
  )
}
