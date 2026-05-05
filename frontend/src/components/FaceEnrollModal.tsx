// FaceEnrollModal.tsx — iPhone Face ID–style guided enrollment
import React, { useRef, useEffect, useState, useCallback } from 'react'
import { enrollApi } from '../lib/api'
import { useEnrollStore } from '../store'
import { CheckCircle, XCircle, Camera } from 'lucide-react'

const ANGLES = ['Front', 'Left', 'Right', 'Up', 'Down', 'Front ②', 'Left ②', 'Right ②']
const RING_RADIUS = 110
const SEGMENT_GAP = 4

type SegState = 'pending' | 'capturing' | 'captured' | 'retry'

function playChime() {
  try {
    const ctx = new AudioContext()
    const osc = ctx.createOscillator()
    const gain = ctx.createGain()
    osc.connect(gain)
    gain.connect(ctx.destination)
    osc.frequency.value = 880
    osc.type = 'sine'
    gain.gain.setValueAtTime(0.25, ctx.currentTime)
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.08)
    osc.start(ctx.currentTime)
    osc.stop(ctx.currentTime + 0.08)
  } catch (_) {}
}

interface Props {
  onClose: () => void
  onComplete: (sessionId: string) => void
}

export default function FaceEnrollModal({ onClose, onComplete }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const captureInterval = useRef<ReturnType<typeof setInterval> | null>(null)

  const { sessionId, anglesCaptured, instruction, segmentStates, completed } = useEnrollStore()
  const { setSession, updateProgress, reset } = useEnrollStore()

  const [localInstruction, setLocalInstruction] = useState('Starting camera…')
  const [localSegs, setLocalSegs] = useState<SegState[]>(Array(8).fill('pending'))
  const [localAngles, setLocalAngles] = useState<string[]>([])
  const [localCompleted, setLocalCompleted] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const [sessionStarted, setSessionStarted] = useState(false)

  // Start camera
  useEffect(() => {
    let active = true
    navigator.mediaDevices
      .getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } })
      .then((stream) => {
        if (!active) { stream.getTracks().forEach((t) => t.stop()); return }
        streamRef.current = stream
        if (videoRef.current) videoRef.current.srcObject = stream
        startSession()
      })
      .catch((e) => setCameraError(`Camera access denied: ${e.message}`))

    return () => {
      active = false
      streamRef.current?.getTracks().forEach((t) => t.stop())
      if (captureInterval.current) clearInterval(captureInterval.current)
    }
  }, [])

  const startSession = useCallback(async () => {
    try {
      const resp = await enrollApi.start()
      const sid = resp.data.session_id
      setSession(sid)
      setSessionStarted(true)
      setLocalInstruction('Position your face in the oval')
    } catch (e) {
      setCameraError('Failed to start enrollment session')
    }
  }, [setSession])

  // Capture loop — sends frame to backend every 200ms
  useEffect(() => {
    if (!sessionStarted) return
    const sid = useEnrollStore.getState().sessionId
    if (!sid) return

    captureInterval.current = setInterval(async () => {
      if (localCompleted) return
      const video = videoRef.current
      const canvas = canvasRef.current
      if (!video || !canvas) return

      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
      const jpeg_b64 = canvas.toDataURL('image/jpeg', 0.8).split(',')[1]

      try {
        const resp = await enrollApi.frame(sid, jpeg_b64)
        const result = resp.data

        setLocalInstruction(result.instruction || 'Follow the guidance')

        if (result.angles_captured) {
          const count = result.angles_captured.length
          const newSegs: SegState[] = Array(8).fill('pending').map((_, i) => {
            if (i < count) return 'captured'
            if (i === count) {
              return result.segment_state === 'retry' ? 'retry' : 'capturing'
            }
            return 'pending'
          })
          setLocalSegs(newSegs)
          setLocalAngles(result.angles_captured)

          if (result.audio_cue) playChime()
        }

        if (result.completion || result.status === 'ready_to_confirm') {
          setLocalCompleted(true)
          if (captureInterval.current) clearInterval(captureInterval.current)
          onComplete(sid)
        }
      } catch (_) {
        // Ignore transient errors
      }
    }, 200)

    return () => {
      if (captureInterval.current) clearInterval(captureInterval.current)
    }
  }, [sessionStarted, localCompleted, onComplete])

  const capturedCount = localAngles.length

  if (cameraError) {
    return (
      <ModalWrapper onClose={onClose}>
        <div style={{ textAlign: 'center', padding: 40 }}>
          <XCircle size={48} color="var(--col-critical)" />
          <p style={{ marginTop: 12, color: 'var(--col-critical)' }}>{cameraError}</p>
          <button onClick={onClose} className="btn-primary" style={{ marginTop: 16 }}>Close</button>
        </div>
      </ModalWrapper>
    )
  }

  return (
    <ModalWrapper onClose={onClose}>
      <h2 style={{ textAlign: 'center', marginBottom: 4 }}>Face Enrollment</h2>
      <p style={{ textAlign: 'center', fontSize: 13, color: 'var(--col-text-muted)', marginBottom: 20 }}>
        Follow the guide — capture all 8 angles
      </p>

      {/* Camera + ring overlay */}
      <div style={{ position: 'relative', width: 280, height: 280, margin: '0 auto 20px' }}>
        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          style={{ width: 280, height: 280, borderRadius: '50%', objectFit: 'cover', transform: 'scaleX(-1)' }}
        />
        <canvas ref={canvasRef} width={640} height={480} style={{ display: 'none' }} />

        {/* Oval guide */}
        <svg
          style={{ position: 'absolute', top: 0, left: 0, width: 280, height: 280, pointerEvents: 'none' }}
          viewBox="0 0 280 280"
        >
          {/* Oval face guide */}
          <ellipse cx="140" cy="140" rx="85" ry="105" fill="none" stroke="rgba(255,255,255,0.3)" strokeWidth="2" strokeDasharray="6 4" />

          {/* 8-segment ring */}
          {Array.from({ length: 8 }, (_, i) => {
            const state = localSegs[i]
            const startAngle = (i * 45 - 90) * (Math.PI / 180)
            const endAngle = ((i + 1) * 45 - 90 - (SEGMENT_GAP / RING_RADIUS * (180 / Math.PI))) * (Math.PI / 180)
            const r = RING_RADIUS

            const x1 = 140 + r * Math.cos(startAngle)
            const y1 = 140 + r * Math.sin(startAngle)
            const x2 = 140 + r * Math.cos(endAngle)
            const y2 = 140 + r * Math.sin(endAngle)
            const largeArc = endAngle - startAngle > Math.PI ? 1 : 0

            const color =
              state === 'captured' ? '#22c55e' :
              state === 'capturing' ? '#f59f00' :
              state === 'retry' ? '#e03131' :
              'rgba(255,255,255,0.2)'

            return (
              <path
                key={i}
                d={`M ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2}`}
                fill="none"
                stroke={color}
                strokeWidth="5"
                strokeLinecap="round"
                style={state === 'capturing' ? { animation: 'pulse-ring 0.8s ease-in-out infinite' } : undefined}
              />
            )
          })}
        </svg>

        {/* Completion checkmark */}
        {localCompleted && (
          <div style={{
            position: 'absolute', inset: 0, borderRadius: '50%',
            background: 'rgba(34,197,94,0.8)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            animation: 'fade-in 0.3s ease-out',
          }}>
            <CheckCircle size={64} color="white" />
          </div>
        )}
      </div>

      {/* Instruction */}
      <div
        aria-live="polite"
        style={{
          textAlign: 'center', fontSize: 15, fontWeight: 500, marginBottom: 8,
          color: localCompleted ? 'var(--col-success)' : 'var(--col-text)',
        }}
      >
        {localCompleted ? '✓ Enrollment complete!' : localInstruction}
      </div>

      {/* Progress */}
      <div style={{ textAlign: 'center', fontSize: 13, color: 'var(--col-text-muted)', marginBottom: 16 }}>
        {capturedCount} / 8 angles captured
      </div>

      {/* Angle chips */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, justifyContent: 'center', marginBottom: 20 }}>
        {ANGLES.map((angle, i) => {
          const st = localSegs[i]
          return (
            <span key={i} style={{
              fontSize: 11, padding: '3px 8px', borderRadius: 99,
              background: st === 'captured' ? '#dcfce7' : st === 'capturing' ? '#fef9c3' : st === 'retry' ? '#fee2e2' : '#f1f5f9',
              color: st === 'captured' ? '#16a34a' : st === 'retry' ? '#dc2626' : '#64748b',
              border: `1px solid ${st === 'captured' ? '#bbf7d0' : st === 'retry' ? '#fca5a5' : '#e2e8f0'}`,
              fontWeight: st === 'capturing' ? 700 : 400,
            }}>
              {st === 'captured' ? '✓ ' : st === 'retry' ? '↺ ' : ''}{angle}
            </span>
          )
        })}
      </div>

      <button onClick={onClose} style={{
        width: '100%', padding: '10px', border: '1px solid var(--col-border)',
        borderRadius: 8, background: 'white', cursor: 'pointer', fontSize: 14,
      }}>
        Cancel
      </button>
    </ModalWrapper>
  )
}

function ModalWrapper({ children, onClose }: { children: React.ReactNode; onClose: () => void }) {
  return (
    <div
      style={{
        position: 'fixed', inset: 0, zIndex: 1000,
        background: 'rgba(15,23,42,0.7)', backdropFilter: 'blur(4px)',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        padding: 16,
      }}
      onClick={(e) => { if (e.target === e.currentTarget) onClose() }}
    >
      <div className="card" style={{ width: 360, maxHeight: '90vh', overflowY: 'auto', padding: 24 }}>
        {children}
      </div>
    </div>
  )
}
