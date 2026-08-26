// ViolenceReview.tsx
import React from 'react'
import { useQuery } from '@tanstack/react-query'
import { eventsApi, incidentsApi } from '../lib/api'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts'

interface IncidentRecord {
  incident_id: string
  camera_id: string
  prediction: string
  confidence_score?: number
  confidence?: number
  timestamp: number
  screenshot_path?: string
  video_clip_path?: string
  evidence?: { screenshot_path?: string; video_clip_path?: string }
}

export default function ViolenceReview() {
  const { data } = useQuery({ queryKey: ['violence'], queryFn: () => eventsApi.violence({ limit: 100 }), refetchInterval: 20_000 })
  const events: Array<{ id?: number; timestamp: string; cam_id: string; p1_score?: number; p2_indicators?: number; p3_score?: number; fpss_checks_passed?: string[]; risk_score?: number }> = data?.data?.events ?? []

  const { data: incidentsData } = useQuery({
    queryKey: ['incidents'],
    queryFn: () => incidentsApi.list({ limit: 20 }),
    refetchInterval: 20_000,
  })
  const incidents: IncidentRecord[] = incidentsData?.data?.incidents ?? []

  const chartData = events.slice(0, 20).map((e, i) => ({
    name: `#${i + 1}`,
    P1: Number((e.p1_score ?? 0).toFixed(2)),
    P2: Number(((e.p2_indicators ?? 0) / 7).toFixed(2)),
    P3: Number((e.p3_score ?? 0).toFixed(2)),
  }))

  return (
    <div>
      <h1 style={{ fontSize: 22, marginBottom: 4 }}>Violence Review</h1>
      <p style={{ fontSize: 13, color: 'var(--col-text-muted)', marginBottom: 20 }}>
        Per-pathway confidence breakdown · FPSS audit trail
      </p>
      {chartData.length > 0 && (
        <div className="card" style={{ padding: 16, marginBottom: 20 }}>
          <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 12 }}>Pathway Confidence (last 20 events)</div>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="name" tick={{ fontSize: 11 }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v: number) => v.toFixed(3)} />
              <Bar dataKey="P1" fill="#e03131" name="P1 SlowFast" />
              <Bar dataKey="P2" fill="#f76707" name="P2 MediaPipe" />
              <Bar dataKey="P3" fill="#f59f00" name="P3 MLP" />
            </BarChart>
          </ResponsiveContainer>
          <div style={{ display: 'flex', gap: 16, justifyContent: 'center', fontSize: 12, marginTop: 8 }}>
            {[['#e03131', 'P1 SlowFast (50%)'], ['#f76707', 'P2 MediaPipe (30%)'], ['#f59f00', 'P3 MLP (20%)']].map(([c, l]) => (
              <span key={l} style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                <span style={{ width: 10, height: 10, background: c, borderRadius: 2, display: 'inline-block' }} />{l}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Recorded incidents with evidence (screenshot + clip) */}
      <div className="card" style={{ overflow: 'hidden', marginBottom: 20 }}>
        <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--col-border)', fontWeight: 600, fontSize: 13 }}>
          {incidents.length} recorded incidents
        </div>
        {incidents.length === 0 ? (
          <div style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)' }}>No incidents recorded yet</div>
        ) : (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))', gap: 12, padding: 16 }}>
            {incidents.map((inc) => {
              const confidence = inc.confidence_score ?? inc.confidence ?? 0
              const videoPath = inc.video_clip_path ?? inc.evidence?.video_clip_path
              return (
                <div key={inc.incident_id} style={{ border: '1px solid var(--col-border)', borderRadius: 8, overflow: 'hidden' }}>
                  <img
                    src={incidentsApi.screenshotUrl(inc.incident_id)}
                    alt={`Incident ${inc.incident_id}`}
                    style={{ width: '100%', height: 120, objectFit: 'cover', background: '#f1f5f9' }}
                    onError={(e) => { (e.target as HTMLImageElement).style.display = 'none' }}
                  />
                  <div style={{ padding: 10 }}>
                    <div style={{ fontSize: 12, fontWeight: 600 }}>{inc.camera_id}</div>
                    <div style={{ fontSize: 11, color: 'var(--col-text-muted)' }}>
                      {new Date(inc.timestamp * 1000).toLocaleString()}
                    </div>
                    <div style={{ fontSize: 12, marginTop: 4 }}>
                      <strong style={{ color: '#e03131' }}>{(confidence * 100).toFixed(1)}%</strong> confidence
                    </div>
                    {videoPath && (
                      <a
                        href={incidentsApi.videoUrl(inc.incident_id)}
                        target="_blank"
                        rel="noreferrer"
                        style={{ color: 'var(--col-primary)', fontSize: 12, display: 'inline-block', marginTop: 6 }}
                      >
                        View clip →
                      </a>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>

      <div className="card" style={{ overflow: 'hidden' }}>
        <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--col-border)', fontWeight: 600, fontSize: 13 }}>
          {events.length} detected events
        </div>
        {events.length === 0 ? (
          <div style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)' }}>No violence events recorded</div>
        ) : events.map((e, i) => (
          <div key={i} style={{ padding: '12px 16px', borderBottom: '1px solid var(--col-border)' }}>
            <div style={{ display: 'flex', gap: 16, alignItems: 'center', fontSize: 13 }}>
              <span style={{ fontFamily: 'monospace', fontSize: 11, color: 'var(--col-text-muted)' }}>{new Date(e.timestamp).toLocaleString()}</span>
              <span>{e.cam_id}</span>
              <span style={{ fontFamily: 'monospace', fontSize: 12 }}>
                P1: <strong style={{ color: '#e03131' }}>{(e.p1_score ?? 0).toFixed(3)}</strong>
                {' '}P2: <strong style={{ color: '#f76707' }}>{e.p2_indicators ?? 0}/7</strong>
                {' '}P3: <strong style={{ color: '#f59f00' }}>{(e.p3_score ?? 0).toFixed(3)}</strong>
              </span>
            </div>
            {e.fpss_checks_passed && Array.isArray(e.fpss_checks_passed) && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 3, marginTop: 6 }}>
                {(typeof e.fpss_checks_passed === 'string' ? JSON.parse(e.fpss_checks_passed) : e.fpss_checks_passed).map((c: string) => (
                  <span key={c} style={{ fontSize: 10, background: '#f1f5f9', borderRadius: 3, padding: '2px 5px', fontFamily: 'monospace' }}>{c}</span>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}
