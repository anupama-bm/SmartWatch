// Heatmaps.tsx — D3 canvas heatmap from real movement data
import React, { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { eventsApi, camerasApi } from '../lib/api'

export default function Heatmaps() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [selectedCam, setSelectedCam] = useState('')
  const [hourBin, setHourBin] = useState<number | undefined>(undefined)

  // Use camerasApi.list() — the correct API from the managed camera registry
  const { data: camsData } = useQuery({
    queryKey: ['managed-cameras'],
    queryFn: () => camerasApi.list(),
  })
  const cameras: { id: string; name: string }[] = camsData?.data?.cameras ?? []

  // Auto-select first camera
  const camId = selectedCam || cameras[0]?.id || ''

  const { data: heatData, isLoading } = useQuery({
    queryKey: ['heatmap', camId, hourBin],
    queryFn: () => eventsApi.heatmap(camId, hourBin),
    enabled: !!camId,
    refetchInterval: 30_000,
  })

  const gridData: { x: number; y: number; count: number }[] = heatData?.data?.data ?? []

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')!
    const W = canvas.width, H = canvas.height
    ctx.clearRect(0, 0, W, H)

    // Background
    ctx.fillStyle = '#0f172a'
    ctx.fillRect(0, 0, W, H)

    if (gridData.length === 0) {
      ctx.fillStyle = '#475569'
      ctx.font = '14px DM Sans, sans-serif'
      ctx.textAlign = 'center'
      ctx.fillText('No movement data yet for this camera', W / 2, H / 2)
      ctx.font = '12px DM Sans, sans-serif'
      ctx.fillText('Data appears as video is analyzed', W / 2, H / 2 + 22)
      return
    }

    const GRID = 50
    const maxCount = Math.max(...gridData.map((d) => d.count), 1)

    gridData.forEach(({ x, y, count }) => {
      const intensity = count / maxCount
      const r = Math.round(255 * Math.min(intensity * 2.5, 1))
      const g = Math.round(180 * Math.max(0, 1 - intensity * 2))
      const b = Math.round(255 * Math.max(0, 0.8 - intensity * 3))
      const alpha = 0.2 + intensity * 0.75
      ctx.fillStyle = `rgba(${r},${g},${b},${alpha})`
      const px = (x / GRID) * W
      const py = (y / GRID) * H
      const pw = W / GRID + 1
      const ph = H / GRID + 1
      ctx.fillRect(px, py, pw, ph)
    })

    // Draw grid overlay (subtle)
    ctx.strokeStyle = 'rgba(255,255,255,0.03)'
    ctx.lineWidth = 0.5
    for (let i = 0; i <= GRID; i += 5) {
      ctx.beginPath(); ctx.moveTo((i / GRID) * W, 0); ctx.lineTo((i / GRID) * W, H); ctx.stroke()
      ctx.beginPath(); ctx.moveTo(0, (i / GRID) * H); ctx.lineTo(W, (i / GRID) * H); ctx.stroke()
    }
  }, [gridData])

  const exportPng = () => {
    const canvas = canvasRef.current
    if (!canvas) return
    const a = document.createElement('a')
    a.href = canvas.toDataURL('image/png')
    a.download = `heatmap-${camId}-${Date.now()}.png`
    a.click()
  }

  const currentCamName = cameras.find((c) => c.id === (camId))?.name ?? camId

  return (
    <div>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 }}>
        <div>
          <h1 style={{ fontSize: 22, marginBottom: 2 }}>Heatmaps</h1>
          <p style={{ fontSize: 13, color: 'var(--col-text-muted)' }}>
            Movement density — populated as uploaded videos are analyzed
          </p>
        </div>
        <button onClick={exportPng} style={{ padding: '7px 14px', border: '1px solid var(--col-border)', borderRadius: 8, background: 'white', cursor: 'pointer', fontSize: 13 }}>
          Export PNG
        </button>
      </div>

      {/* Controls */}
      <div style={{ display: 'flex', gap: 10, marginBottom: 16 }}>
        <select
          value={camId}
          onChange={(e) => setSelectedCam(e.target.value)}
          style={{ padding: '8px 12px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13 }}
        >
          {cameras.length === 0
            ? <option value="">No cameras — add in Camera Manager</option>
            : cameras.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)
          }
        </select>
        <select
          value={hourBin ?? ''}
          onChange={(e) => setHourBin(e.target.value ? +e.target.value : undefined)}
          style={{ padding: '8px 12px', border: '1px solid var(--col-border)', borderRadius: 8, fontSize: 13 }}
        >
          <option value="">All Hours</option>
          {Array.from({ length: 24 }, (_, i) => (
            <option key={i} value={i}>{i.toString().padStart(2, '0')}:00–{(i + 1).toString().padStart(2, '0')}:00</option>
          ))}
        </select>
        {isLoading && <span style={{ fontSize: 13, color: 'var(--col-text-muted)', alignSelf: 'center' }}>Loading…</span>}
      </div>

      {/* Canvas */}
      <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
        <div style={{ padding: '10px 16px', borderBottom: '1px solid var(--col-border)', fontSize: 13, fontWeight: 600 }}>
          {currentCamName || 'No camera selected'} — {hourBin !== undefined ? `Hour ${hourBin}:00` : 'All Hours'}
          <span style={{ fontWeight: 400, color: 'var(--col-text-muted)', marginLeft: 8 }}>({gridData.length} cells)</span>
        </div>
        <canvas
          ref={canvasRef}
          width={800}
          height={450}
          style={{ display: 'block', width: '100%', maxHeight: 450 }}
        />
      </div>

      <div style={{ marginTop: 12, fontSize: 12, color: 'var(--col-text-muted)' }}>
        🔵 Cold → 🟡 Warm → 🔴 Hot &nbsp;·&nbsp; Grid cell = 2% of frame &nbsp;·&nbsp; Updates every 30s
      </div>
    </div>
  )
}