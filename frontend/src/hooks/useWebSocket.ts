// useWebSocket.ts — Manages WS connection with auto-reconnect
import { useEffect, useRef, useCallback } from 'react'
import { useEventStore, useAlertStore, useCameraStore, type SWEvent } from '../store'

const WS_URL = import.meta.env.VITE_WS_URL || `ws://${window.location.host}/ws/events`
const RECONNECT_BASE_MS = 500
const RECONNECT_MAX_MS = 8000

export function useWebSocket() {
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectDelay = useRef(RECONNECT_BASE_MS)
  const reconnectTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const unmounted = useRef(false)

  const addEvent = useEventStore((s) => s.addEvent)
  const addAlert = useAlertStore((s) => s.addAlert)
  const updateCameraStats = useCameraStore((s) => s.updateCameraStats)

  const playAlertSound = useCallback((severity: string) => {
    try {
      const ctx = new AudioContext()
      const osc = ctx.createOscillator()
      const gain = ctx.createGain()
      osc.connect(gain)
      gain.connect(ctx.destination)
      
      if (severity === 'CRITICAL') {
        // 3-tone alert
        osc.frequency.setValueAtTime(880, ctx.currentTime)
        osc.frequency.setValueAtTime(1100, ctx.currentTime + 0.15)
        osc.frequency.setValueAtTime(880, ctx.currentTime + 0.30)
        gain.gain.setValueAtTime(0.3, ctx.currentTime)
        gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.5)
        osc.start(ctx.currentTime)
        osc.stop(ctx.currentTime + 0.5)
      } else {
        // Single chime
        osc.frequency.value = 660
        gain.gain.setValueAtTime(0.15, ctx.currentTime)
        gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.3)
        osc.start(ctx.currentTime)
        osc.stop(ctx.currentTime + 0.3)
      }
    } catch (_) {
      // Audio context may be blocked before user interaction
    }
  }, [])

  const handleMessage = useCallback((raw: string) => {
    try {
      const msg = JSON.parse(raw)
      const { type, data } = msg

      if (type === 'heartbeat' || type === 'pong') return

      if (type === 'event' || type === 'replay') {
        const event: SWEvent = data
        addEvent(event)
        
        // Only fire alerts for non-replay significant events
        if (type === 'event' && ['CRITICAL', 'HIGH'].includes(event.severity)) {
          addAlert(event)
          playAlertSound(event.severity)
        }
      }

      if (type === 'alert') {
        const event: SWEvent = data
        addEvent(event)
        addAlert(event)
        playAlertSound(event.severity)
      }

      if (type === 'camera_stats') {
        updateCameraStats(data.cam_id, data)
      }
    } catch (e) {
      console.warn('WS parse error', e)
    }
  }, [addEvent, addAlert, updateCameraStats, playAlertSound])

  const connect = useCallback(() => {
    if (unmounted.current) return
    
    try {
      const ws = new WebSocket(WS_URL)
      wsRef.current = ws

      ws.onopen = () => {
        console.log('[WS] Connected')
        reconnectDelay.current = RECONNECT_BASE_MS
      }

      ws.onmessage = (e) => handleMessage(e.data)

      ws.onclose = () => {
        if (unmounted.current) return
        console.log(`[WS] Disconnected, retry in ${reconnectDelay.current}ms`)
        reconnectTimer.current = setTimeout(() => {
          reconnectDelay.current = Math.min(reconnectDelay.current * 2, RECONNECT_MAX_MS)
          connect()
        }, reconnectDelay.current)
      }

      ws.onerror = (e) => console.warn('[WS] Error', e)

      // Ping every 25s to keep alive
      const ping = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) ws.send('ping')
      }, 25000)

      ws.addEventListener('close', () => clearInterval(ping))
    } catch (e) {
      console.error('[WS] Connect failed', e)
    }
  }, [handleMessage])

  useEffect(() => {
    unmounted.current = false
    connect()
    return () => {
      unmounted.current = true
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current)
      wsRef.current?.close()
    }
  }, [connect])

  return { ws: wsRef.current }
}

// Hook for MJPEG frame stream per camera
export function useCameraFrameStream(camId: string) {
  const wsRef = useRef<WebSocket | null>(null)
  const imgRef = useRef<HTMLImageElement | null>(null)

  useEffect(() => {
    const wsUrl = `ws://${window.location.host}/ws/frames/${camId}`
    const ws = new WebSocket(wsUrl)
    wsRef.current = ws
    ws.binaryType = 'arraybuffer'

    ws.onmessage = (e) => {
      const blob = new Blob([e.data], { type: 'image/jpeg' })
      const url = URL.createObjectURL(blob)
      if (imgRef.current) {
        const prev = imgRef.current.src
        imgRef.current.src = url
        if (prev.startsWith('blob:')) URL.revokeObjectURL(prev)
      }
    }

    return () => ws.close()
  }, [camId])

  return { imgRef }
}
