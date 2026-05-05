// CameraGrid.tsx — Multi-camera grid with uploaded video playback + live MJPEG fallback
// For cameras with uploaded footage: plays video from /api/cameras/{id}/videos/{vid}/stream
// For live cameras: MJPEG-over-WebSocket fallback
import React, { useEffect, useRef, useState, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import { camerasApi } from '../lib/api'
import { Maximize2, Wifi, WifiOff, Activity, Video } from 'lucide-react'
import type { CameraInfo } from '../store'

export interface DetectionOverlay {
  track_id: number
  bbox: [number, number, number, number]
  label: string
  severity?: string
}

export interface ZonePolygon {
  name: string
  type: string
  points: [number, number][]
  normalized_points: [number, number][]
}

interface CameraTileProps {
  camera: CameraInfo
  detections?: DetectionOverlay[]
  zonePolygons?: ZonePolygon[]
  alertActive?: boolean
}

function useFpsCounter() {
  const [fps, setFps] = useState(0)
  const frameCount = useRef(0)
  const lastTime = useRef(Date.now())
  const tick = useCallback(() => {
    frameCount.current++
    const now = Date.now()
    if (now - lastTime.current >= 1000) {
      setFps(frameCount.current)
      frameCount.current = 0
      lastTime.current = now
    }
  }, [])
  return { fps, tick }
}

export function CameraTile({ camera, detections = [], zonePolygons = [], alertActive }: CameraTileProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const imgRef = useRef<HTMLImageElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [mode, setMode] = useState<'video' | 'mjpeg' | 'offline'>('video')
  const [isFullscreen, setIsFullscreen] = useState(false)
  const { fps, tick } = useFpsCounter()

  // Fetch this camera's uploaded videos to get the latest one to play
  const { data: videosResp } = useQuery({
    queryKey: ['cam-videos', camera.id],
    queryFn: () => camerasApi.listVideos(camera.id),
    refetchInterval: 15_000,
  })
  const videos: Array<{ id: number; status: string; original_name: string }> = videosResp?.data?.videos ?? []
  // Pick latest ready video
  const latestVideo = [...videos].reverse().find((v) => ['ready', 'analyzed', 'processing'].includes(v.status))
  const videoUrl = latestVideo ? `/api/cameras/${camera.id}/videos/${latestVideo.id}/stream` : null

  // Set up video element when we have a URL
  useEffect(() => {
    const vid = videoRef.current
    if (!vid) return

    if (videoUrl) {
      setMode('video')
      vid.src = videoUrl
      vid.load()
      vid.play().catch(() => {
        // Autoplay blocked — user must click
      })
    } else if (camera.source && camera.source !== camera.id) {
      // Live camera source — try MJPEG WS
      setMode('mjpeg')
    } else {
      setMode('offline')
    }
  }, [videoUrl, camera.id, camera.source])

  // MJPEG-over-WebSocket for live cameras (no uploaded video)
  useEffect(() => {
    if (mode !== 'mjpeg') return
    const wsUrl = `ws://${window.location.host}/ws/frames/${camera.id}`
    const ws = new WebSocket(wsUrl)
    ws.binaryType = 'arraybuffer'
    ws.onmessage = (e) => {
      const blob = new Blob([e.data], { type: 'image/jpeg' })
      const url = URL.createObjectURL(blob)
      if (imgRef.current) {
        const prev = imgRef.current.src
        imgRef.current.src = url
        if (prev?.startsWith('blob:')) URL.revokeObjectURL(prev)
        tick()
      }
    }
    ws.onerror = () => setMode('offline')
    return () => ws.close()
  }, [mode, camera.id, tick])

  // Draw detection + zone overlays on canvas
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    const W = canvas.width, H = canvas.height
    const severityColor: Record<string, string> = {
      CRITICAL: '#e03131', HIGH: '#f76707', MEDIUM: '#f59f00', LOW: '#3b5bdb'
    }
    zonePolygons.forEach((zone) => {
      if (zone.normalized_points.length < 3) return
      ctx.beginPath()
      zone.normalized_points.forEach(([x, y], i) => {
        if (i === 0) ctx.moveTo(x * W, y * H)
        else ctx.lineTo(x * W, y * H)
      })
      ctx.closePath()
      ctx.strokeStyle = zone.type === 'restricted' ? '#e03131' : '#3b5bdb'
      ctx.lineWidth = 2
      ctx.setLineDash([6, 3])
      ctx.stroke()
      ctx.fillStyle = zone.type === 'restricted' ? 'rgba(224,49,49,0.08)' : 'rgba(59,91,219,0.08)'
      ctx.fill()
      ctx.setLineDash([])
      ctx.fillStyle = zone.type === 'restricted' ? '#e03131' : '#3b5bdb'
      ctx.font = '11px DM Sans'
      ctx.fillText(zone.name, zone.normalized_points[0][0] * W + 4, zone.normalized_points[0][1] * H + 14)
    })
    detections.forEach((det) => {
      const [x1, y1, x2, y2] = det.bbox
      const color = severityColor[det.severity ?? 'LOW'] ?? '#22c55e'
      ctx.strokeStyle = color
      ctx.lineWidth = 2
      ctx.strokeRect(x1 * W, y1 * H, (x2 - x1) * W, (y2 - y1) * H)
      ctx.fillStyle = color
      ctx.font = 'bold 11px DM Sans'
      ctx.fillText(det.label, x1 * W + 3, y1 * H - 4)
    })
  }, [detections, zonePolygons])

  const containerStyle: React.CSSProperties = {
    position: isFullscreen ? 'fixed' : 'relative',
    inset: isFullscreen ? 0 : undefined,
    zIndex: isFullscreen ? 999 : undefined,
    background: '#0a0a0a',
    borderRadius: isFullscreen ? 0 : 12,
    overflow: 'hidden',
    border: alertActive ? '2px solid #e03131' : '1px solid #1e293b',
    boxShadow: alertActive ? '0 0 0 3px rgba(224,49,49,0.25)' : 'none',
    aspectRatio: isFullscreen ? undefined : '16/9',
    transition: 'border-color 0.2s, box-shadow 0.2s',
  }

  return (
    <div style={containerStyle}>
      {/* Video element — loop=true ensures instant restart when video ends */}
      <video
        ref={videoRef}
        loop
        muted
        playsInline
        autoPlay
        controls={false}
        onTimeUpdate={tick}
        style={{
          width: '100%', height: '100%',
          objectFit: 'cover',
          display: mode === 'video' ? 'block' : 'none',
        }}
      />

      {/* MJPEG fallback image */}
      <img
        ref={imgRef}
        alt=""
        style={{
          width: '100%', height: '100%',
          objectFit: 'cover',
          display: mode === 'mjpeg' ? 'block' : 'none',
        }}
      />

      {/* Offline / no footage placeholder */}
      {mode === 'offline' && (
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '100%', color: '#475569', gap: 8 }}>
          <Video size={28} />
          <div style={{ fontSize: 12 }}>No footage uploaded</div>
          <div style={{ fontSize: 11, color: '#334155' }}>Go to Camera Manager → upload a video</div>
        </div>
      )}

      {/* Detection + zone canvas overlay */}
      <canvas
        ref={canvasRef}
        width={640} height={360}
        style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}
      />

      {/* Alert pulse overlay */}
      {alertActive && (
        <div style={{ position: 'absolute', inset: 0, border: '3px solid #e03131', borderRadius: 12, animation: 'pulse-ring 1s ease-in-out infinite', pointerEvents: 'none' }} />
      )}

      {/* Bottom info bar */}
      <div style={{ position: 'absolute', bottom: 0, left: 0, right: 0, padding: '8px 10px', background: 'linear-gradient(transparent, rgba(0,0,0,0.75))', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div>
          <div style={{ color: 'white', fontSize: 13, fontWeight: 600 }}>{camera.name}</div>
          <div style={{ color: '#94a3b8', fontSize: 11, display: 'flex', alignItems: 'center', gap: 4 }}>
            {mode === 'video' && latestVideo && <><Video size={10} /> {latestVideo.original_name}</>}
            {mode === 'mjpeg' && <><Wifi size={10} color="#22c55e" /> Live</>}
            {mode === 'offline' && <><WifiOff size={10} /> Offline</>}
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 3, color: fps > 0 ? '#22c55e' : '#475569', fontSize: 11 }}>
            <Activity size={10} /> {fps} fps
          </div>
          <button
            onClick={() => setIsFullscreen(!isFullscreen)}
            style={{ background: 'none', border: 'none', cursor: 'pointer', color: '#94a3b8', padding: 2 }}
          >
            <Maximize2 size={14} />
          </button>
        </div>
      </div>

      {/* Camera ID badge top-left */}
      <div style={{ position: 'absolute', top: 8, left: 8, background: 'rgba(0,0,0,0.5)', color: '#94a3b8', fontSize: 10, padding: '2px 6px', borderRadius: 4, fontFamily: 'monospace' }}>
        {camera.id}
      </div>
    </div>
  )
}

export default function CameraGrid({ cameras, alertCameras }: {
  cameras: CameraInfo[]
  alertCameras?: Set<string>
}) {
  if (cameras.length === 0) return null

  const gridStyle: React.CSSProperties =
    cameras.length === 1
      ? { display: 'grid', gridTemplateColumns: '1fr', gap: 12 }
      : cameras.length <= 4
        ? { display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 12 }
        : cameras.length <= 9
          ? { display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12 }
          : { display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12, maxHeight: '80vh', overflowY: 'auto' }

  return (
    <div style={gridStyle}>
      {cameras.map((cam) => (
        <CameraTile
          key={cam.id}
          camera={cam}
          alertActive={alertCameras?.has(cam.id)}
        />
      ))}
    </div>
  )
}