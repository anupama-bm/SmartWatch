// lib/api.ts — Axios client with interceptors
//
// PHASE 2 change (marked below): incidentsApi gained camerasList(), a
// single new method for the Evidence Viewer's camera filter dropdown.
// Everything else in this file is unchanged from what you gave me.

import axios from 'axios'

const BASE = import.meta.env.VITE_API_URL || '/api'

export const api = axios.create({
  baseURL: BASE,
  timeout: 30_000,
  headers: { 'Content-Type': 'application/json' },
})

api.interceptors.response.use(
  (r) => r,
  (err) => {
    const msg = err.response?.data?.detail || err.message || 'Request failed'
    console.error(`[API] ${err.config?.method?.toUpperCase()} ${err.config?.url} → ${msg}`)
    return Promise.reject(new Error(msg))
  }
)

// ─── Events ─────────────────────────────────────────────────────────
export const eventsApi = {
  list: (params?: Record<string, unknown>) => api.get('/events', { params }),
  get: (id: number) => api.get(`/events/${id}`),
  summary: () => api.get('/events/summary'),
  violations: (params?: Record<string, unknown>) => api.get('/violations', { params }),
  violence: (params?: Record<string, unknown>) => api.get('/violence-events', { params }),
  heatmap: (camId: string, hourBin?: number) =>
    api.get(`/heatmap/${camId}`, { params: { hour_bin: hourBin } }),
  vpdLog: (limit?: number) => api.get('/vpd-tuning-log', { params: { limit } }),
}

// ─── Allowlist ───────────────────────────────────────────────────────
export const allowlistApi = {
  list: () => api.get('/allowlist'),
  delete: (id: number) => api.delete(`/allowlist/${id}`),
  getPermissions: (id: number) => api.get(`/allowlist/${id}/permissions`),
  setPermission: (id: number, zone_name: string, permitted: boolean) =>
    api.post(`/allowlist/${id}/permissions`, { zone_name, permitted }),
  enrollVehicle: (plate_number: string, label: string, role: string) =>
    api.post('/allowlist/vehicle', null, { params: { plate_number, label, role } }),
}

// ─── Enrollment ──────────────────────────────────────────────────────
export const enrollApi = {
  start: () => api.post('/enroll/face/start'),
  frame: (sessionId: string, jpeg_b64: string) =>
    api.post('/enroll/face/frame', { session_id: sessionId, jpeg_b64 }),
  session: (sessionId: string) => api.get(`/enroll/face/session/${sessionId}`),
  finalize: (session_id: string, label: string, role: string) =>
    api.post('/enroll/face/finalize', { session_id, label, role }),
  cancel: (sessionId: string) => api.delete(`/enroll/face/session/${sessionId}`),
}

// ─── Zones ───────────────────────────────────────────────────────────
export const zonesApi = {
  list: () => api.get('/zones'),
  create: (zone: Record<string, unknown>) => api.post('/zones', zone),
  update: (name: string, zone: Record<string, unknown>) => api.put(`/zones/${name}`, zone),
  delete: (name: string) => api.delete(`/zones/${name}`),
  overlay: (camId: string, w?: number, h?: number) =>
    api.get(`/zones/overlay/${camId}`, { params: { width: w, height: h } }),
}

// ─── Query ───────────────────────────────────────────────────────────
export const queryApi = {
  search: (params: Record<string, unknown>) => api.get('/query', { params }),
  rules: {
    list: () => api.get('/rules'),
    create: (raw_text: string) => api.post('/rules', { raw_text }),
    preview: (raw_text: string) => api.post('/rules/parse-preview', { raw_text }),
    toggle: (id: number, enabled: boolean) =>
      api.patch(`/rules/${id}/toggle`, null, { params: { enabled } }),
    delete: (id: number) => api.delete(`/rules/${id}`),
  },
}

// ─── Config / System ─────────────────────────────────────────────────
export const systemApi = {
  config: () => api.get('/config'),
  cameras: () => api.get('/config/cameras'),
  stats: () => api.get('/stats'),
  dryRunStatus: () => api.get('/system/dry-run-status'),
  goLive: (pin: string) => api.post('/system/go-live', null, { params: { pin } }),
}

// ─── Notifications ────────────────────────────────────────────────────
export const notificationsApi = {
  queue: () => api.get('/notifications/queue'),
  test: () => api.post('/notifications/test'),
  log: (limit?: number) => api.get('/notifications/log', { params: { limit } }),
}

// ─── Auth ─────────────────────────────────────────────────────────────
export const authApi = {
  createUser: (username: string) =>
    api.post('/auth/users', { username }),
  login: (username: string, pin: string) =>
    api.post('/auth/login', { username, pin }),
  logout: () => api.post('/auth/logout'),
  me: () => api.get('/auth/me'),
  listUsers: () => api.get('/auth/users'),
  resetPin: (username: string) =>
    api.post('/auth/reset-pin', { username }),
  deactivate: (username: string) =>
    api.post(`/auth/users/${username}/deactivate`),
}

// ─── Cameras (managed) ───────────────────────────────────────────────
export const camerasApi = {
  list: () => api.get('/cameras'),
  create: (body: { name: string; source_type?: string; source_uri?: string; camera_id?: string }) =>
    api.post('/cameras', body),
  get: (id: string) => api.get(`/cameras/${id}`),
  update: (id: string, body: { name?: string; enabled?: boolean }) =>
    api.patch(`/cameras/${id}`, body),
  delete: (id: string) => api.delete(`/cameras/${id}`),
  uploadVideo: (camId: string, file: File, onProgress?: (pct: number) => void) => {
    const form = new FormData()
    form.append('file', file)
    return api.post(`/cameras/${camId}/videos`, form, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: e => {
        if (onProgress && e.total) onProgress(Math.round(e.loaded * 100 / e.total))
      },
    })
  },
  listVideos: (camId: string) => api.get(`/cameras/${camId}/videos`),
  deleteVideo: (camId: string, videoId: number) =>
    api.delete(`/cameras/${camId}/videos/${videoId}`),
  analyzeVideo: (camId: string, videoId: number) =>
    api.post(`/cameras/${camId}/videos/${videoId}/analyze`),
  videoStreamUrl: (camId: string, videoId: number) =>
    `${BASE}/cameras/${camId}/videos/${videoId}/stream`,
}

// ─── Analysis ────────────────────────────────────────────────────────
export const analysisApi = {
  jobs: (camId?: string) =>
    api.get('/analysis/jobs', { params: camId ? { cam_id: camId } : {} }),
  job: (jobId: number) => api.get(`/analysis/jobs/${jobId}`),
  results: (jobId: number, limit?: number) =>
    api.get(`/analysis/jobs/${jobId}/results`, { params: { limit } }),
}

// ─── Incidents (evidence-backed violence detections) ─────────────────
export const incidentsApi = {
  list: (params?: Record<string, unknown>) => api.get('/incidents', { params }),
  get: (id: string) => api.get(`/incidents/${id}`),
  delete: (id: string, deleteFiles?: boolean) =>
    api.delete(`/incidents/${id}`, { params: { delete_files: deleteFiles } }),
  screenshotUrl: (id: string) => `${BASE}/incidents/${id}/evidence/screenshot`,
  videoUrl: (id: string) => `${BASE}/incidents/${id}/evidence/video`,
  exportUrl: (format: 'json' | 'csv' = 'json') => `${BASE}/incidents/export?format=${format}`,
  camerasList: () => api.get('/incidents/cameras/list'), // PHASE 2
}