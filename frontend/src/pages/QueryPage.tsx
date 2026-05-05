// QueryPage.tsx — NL text + voice search
import React, { useState, useRef } from 'react'
import { queryApi } from '../lib/api'
import { Search, Mic, MicOff, Clock, AlertTriangle } from 'lucide-react'

interface EventResult {
  id: number
  timestamp: string
  cam_id: string
  event_type: string
  severity: string
  risk_score: number
  zone_name?: string
  entity_label?: string
  clip_url?: string
}

export default function QueryPage() {
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<{ events: EventResult[]; total: number; keyword_hits?: number } | null>(null)
  const [loading, setLoading] = useState(false)
  const [recording, setRecording] = useState(false)
  const [voiceText, setVoiceText] = useState('')
  const mediaRecorder = useRef<MediaRecorder | null>(null)
  const chunks = useRef<Blob[]>([])

  const search = async (q?: string) => {
    const searchTerm = q ?? query
    if (!searchTerm.trim()) return
    setLoading(true)
    try {
      const resp = await queryApi.search({ q: searchTerm, limit: 20 })
      setResults(resp.data)
    } catch (e) {
      console.error('Search failed:', e)
    } finally {
      setLoading(false)
    }
  }

  const toggleVoice = async () => {
    if (recording) {
      mediaRecorder.current?.stop()
      setRecording(false)
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const mr = new MediaRecorder(stream)
      mediaRecorder.current = mr
      chunks.current = []
      mr.ondataavailable = (e) => chunks.current.push(e.data)
      mr.onstop = async () => {
        const blob = new Blob(chunks.current, { type: 'audio/wav' })
        const form = new FormData()
        form.append('audio', blob, 'query.wav')
        setLoading(true)
        try {
          const resp = await fetch('/api/query/voice', { method: 'POST', body: form })
          const data = await resp.json()
          if (data.text) {
            setVoiceText(data.text)
            setQuery(data.text)
            search(data.text)
          }
          if (data.results) setResults({ events: data.results, total: data.total })
        } finally {
          setLoading(false)
          stream.getTracks().forEach((t) => t.stop())
        }
      }
      mr.start()
      setRecording(true)
    } catch {
      alert('Microphone access required for voice search')
    }
  }

  const severityColor: Record<string, string> = {
    CRITICAL: '#e03131', HIGH: '#f76707', MEDIUM: '#f59f00', LOW: '#1971c2'
  }

  return (
    <div>
      <h1 style={{ fontSize: 22, marginBottom: 4 }}>Query & Retrieve</h1>
      <p style={{ fontSize: 13, color: 'var(--col-text-muted)', marginBottom: 20 }}>
        Search events using natural language or voice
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
              placeholder="e.g. suspicious activity last hour, unauthorized zone entry..."
              style={{ width: '100%', padding: '9px 12px 9px 34px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13, boxSizing: 'border-box' }}
            />
          </div>
          <button onClick={() => search()} disabled={loading || !query.trim()} className="btn-primary" style={{ display: 'flex', alignItems: 'center', gap: 6, whiteSpace: 'nowrap' }}>
            <Search size={14} /> {loading ? 'Searching…' : 'Search'}
          </button>
          <button
            onClick={toggleVoice}
            style={{ padding: '9px 14px', border: `1px solid ${recording ? '#e03131' : 'var(--col-border)'}`, borderRadius: 8, background: recording ? '#fff5f5' : 'white', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 6, fontSize: 13 }}
          >
            {recording ? <><MicOff size={14} color="#e03131" /> Stop</> : <><Mic size={14} /> Voice</>}
          </button>
        </div>
        {voiceText && <div style={{ marginTop: 8, fontSize: 12, color: 'var(--col-text-muted)' }}>🎤 Heard: "{voiceText}"</div>}
      </div>

      {/* Results */}
      {results && (
        <div className="card" style={{ overflow: 'hidden' }}>
          <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--col-border)', fontWeight: 600, fontSize: 14, display: 'flex', justifyContent: 'space-between' }}>
            <span>Results ({results.total})</span>
            {results.keyword_hits !== undefined && (
              <span style={{ fontSize: 12, color: 'var(--col-text-muted)', fontWeight: 400 }}>
                {results.keyword_hits} keyword · {results.total - (results.keyword_hits ?? 0)} semantic
              </span>
            )}
          </div>
          {results.events.length === 0 ? (
            <div style={{ padding: 40, textAlign: 'center', color: 'var(--col-text-muted)', fontSize: 13 }}>
              No events found for "{query}"
            </div>
          ) : results.events.map((ev) => (
            <div key={ev.id} style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '11px 16px', borderBottom: '1px solid var(--col-border)', fontSize: 13 }}>
              <span style={{ background: (severityColor[ev.severity] ?? '#94a3b8') + '18', color: severityColor[ev.severity] ?? '#94a3b8', border: `1px solid ${(severityColor[ev.severity] ?? '#94a3b8')}40`, borderRadius: 4, padding: '2px 7px', fontSize: 11, fontWeight: 600, whiteSpace: 'nowrap' }}>
                {ev.severity}
              </span>
              <span style={{ fontWeight: 500, flex: 1 }}>{ev.event_type.replace(/_/g, ' ')}</span>
              {ev.zone_name && <span style={{ color: 'var(--col-text-muted)' }}>{ev.zone_name}</span>}
              {ev.entity_label && <span style={{ fontWeight: 500 }}>👤 {ev.entity_label}</span>}
              <span style={{ color: 'var(--col-text-muted)' }}>{ev.cam_id}</span>
              <span style={{ fontWeight: 600, color: severityColor[ev.severity] ?? '#94a3b8' }}>{ev.risk_score?.toFixed(0)}</span>
              <span style={{ color: 'var(--col-text-muted)', fontFamily: 'monospace', fontSize: 11 }}>
                {new Date(ev.timestamp).toLocaleTimeString()}
              </span>
              {ev.clip_url && (
                <a href={ev.clip_url} target="_blank" rel="noreferrer" style={{ fontSize: 11, color: 'var(--col-primary)' }}>▶ Clip</a>
              )}
            </div>
          ))}
        </div>
      )}

      {!results && !loading && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 8 }}>
          {['suspicious activity today', 'unauthorized zone entry', 'motion detected last hour'].map((s) => (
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