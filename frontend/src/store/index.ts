// SmartWatch Zustand Stores src/store/index.ts
import { create } from 'zustand'

// ─── Types ───────────────────────────────────────────────────────────

export interface SWEvent {
  id?: number
  timestamp: string
  cam_id: string
  event_type: string
  object_class?: string
  zone_name?: string
  severity: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW'
  risk_score?: number
  risk_reason?: string
  authorised?: boolean
  track_id?: number
  entity_label?: string
  clip_url?: string
  p1_score?: number
  p2_indicators?: number
  p3_score?: number
  fpss_checks_passed?: string[]
}

export interface Alert extends SWEvent {
  id: string
  dismissed: boolean
  received_at: number
}

export interface CameraInfo {
  id: string
  name: string
  source: string | number
  enabled: boolean
  is_connected?: boolean
  fps?: number
  drop_rate?: number
}

// ─── Alert Store ─────────────────────────────────────────────────────

interface AlertState {
  alerts: Alert[]
  addAlert: (event: SWEvent) => void
  dismissAlert: (id: string) => void
  clearAlerts: () => void
}

export const useAlertStore = create<AlertState>((set) => ({
  alerts: [],
  addAlert: (event) =>
    set((state) => {
      const alert: Alert = {
        ...event,
        id: `${event.cam_id}_${event.timestamp}_${Math.random()}`,
        dismissed: false,
        received_at: Date.now(),
      }
      // Keep only last 50 alerts
      const alerts = [alert, ...state.alerts].slice(0, 50)
      return { alerts }
    }),
  dismissAlert: (id) =>
    set((state) => ({
      alerts: state.alerts.map((a) =>
        a.id === id ? { ...a, dismissed: true } : a
      ),
    })),
  clearAlerts: () => set({ alerts: [] }),
}))

// ─── Event Store ─────────────────────────────────────────────────────

interface EventState {
  liveEvents: SWEvent[]
  totalCount: number
  addEvent: (event: SWEvent) => void
  clearEvents: () => void
}

export const useEventStore = create<EventState>((set) => ({
  liveEvents: [],
  totalCount: 0,
  addEvent: (event) =>
    set((state) => ({
      liveEvents: [event, ...state.liveEvents].slice(0, 500),
      totalCount: state.totalCount + 1,
    })),
  clearEvents: () => set({ liveEvents: [], totalCount: 0 }),
}))

// ─── Camera Store ────────────────────────────────────────────────────

interface CameraState {
  cameras: CameraInfo[]
  setCameras: (cameras: CameraInfo[]) => void
  updateCameraStats: (camId: string, stats: Partial<CameraInfo>) => void
}

export const useCameraStore = create<CameraState>((set) => ({
  cameras: [],
  setCameras: (cameras) => set({ cameras }),
  updateCameraStats: (camId, stats) =>
    set((state) => ({
      cameras: state.cameras.map((c) =>
        c.id === camId ? { ...c, ...stats } : c
      ),
    })),
}))

// ─── Enroll Store ────────────────────────────────────────────────────

interface EnrollState {
  sessionId: string | null
  stage: number
  anglesCaptured: string[]
  livenessPass: boolean
  completed: boolean
  instruction: string
  segmentStates: ('pending' | 'capturing' | 'captured' | 'retry')[]
  setSession: (id: string) => void
  updateProgress: (data: Partial<EnrollState>) => void
  reset: () => void
}

export const useEnrollStore = create<EnrollState>((set) => ({
  sessionId: null,
  stage: 0,
  anglesCaptured: [],
  livenessPass: false,
  completed: false,
  instruction: 'Position your face in the oval',
  segmentStates: Array(8).fill('pending'),
  setSession: (id) => set({ sessionId: id }),
  updateProgress: (data) => set((state) => ({ ...state, ...data })),
  reset: () =>
    set({
      sessionId: null,
      stage: 0,
      anglesCaptured: [],
      livenessPass: false,
      completed: false,
      instruction: 'Position your face in the oval',
      segmentStates: Array(8).fill('pending'),
    }),
}))
