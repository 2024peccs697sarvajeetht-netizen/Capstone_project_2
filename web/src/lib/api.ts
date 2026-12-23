// Typed client for the FastAPI backend. In dev, Vite forwards /api/* to http://127.0.0.1:8000.
const BASE = import.meta.env.VITE_API_URL ?? "/api"

export type Mode = "air" | "sea" | "road" | "rail"

export interface Hub {
  hub: string
  city: string
  country: string
  role: string
  lat: number
  lon: number
  port: string | null
}
export interface Segment {
  from: string
  to: string
  mode: Mode
  shipments: number
}
export interface Kpis {
  freight_usd: number
  on_time_pct: number
  late_days: number
  co2_tonnes: number
  air_share_pct: number
}

export interface Meta {
  hubs: Hub[]
  closable_ports: string[]
  destination_countries: string[]
  origin_countries: string[]
  defaults: {
    window_days: number
    late_penalty_usd_per_kg_day: number
    co2_price_usd_per_tonne: number
    closure_days: number
  }
  scenario: { from: string; to: string }
  facts: { shipments: number; late_pct: number; air_share_pct: number; usd_per_kg_by_mode: Record<string, number> }
}

export interface Lane {
  from_hub: string
  to_hub: string
  mode: Mode
  distance_km: number
  base_days: number
  usd_per_kg: number
}

export interface RiskRequest {
  country: string
  origin_country: string
  fulfill_via: string
  weight_kg?: number
  line_item_value?: number
  scheduled_delivery_date: string
  days_pq_to_scheduled?: number
  explain_mode: string
}
export interface RiskAnswer {
  late_chance_by_mode: Record<string, number>
  why: { feature: string; contribution: number; effect: string }[]
  note: string
}

export interface ScenarioSettings {
  window_days: number
  late_penalty_usd_per_kg_day: number
  co2_price_usd_per_tonne: number
}
export interface PlanRow {
  shipment_id: number
  origin_hub: string
  dest_hub: string
  country: string
  weight_kg: number
  deadline: string
  today_route: string
  today_main_mode: Mode
  today_late_days: number
  today_freight_usd: number
  route: string
  main_mode: Mode
  late_days: number
  freight_usd: number
  co2_kg: number
}
export interface PlanAnswer {
  shipments: number
  today: Kpis
  optimized: Kpis
  legs: Segment[]
  today_legs: Segment[]
  rows: PlanRow[]
}

export interface SensitivityRow {
  window_days: number
  plan: string
  freight_usd: number
  on_time_pct: number
  co2_tonnes: number
}

export interface DisruptionRequest extends ScenarioSettings {
  hub: string
  start: string
  days: number
}
export interface ReplanRow {
  shipment_id: number
  at_hub: string
  old_route: string
  new_route: string
  old_late_days: number
  new_late_days: number
  old_cost_usd: number
  new_cost_usd: number
  days_saved: number
  rerouted: boolean
}
export interface DisruptionAnswer {
  affected: number
  rows: ReplanRow[]
  old_legs: Segment[]
  new_legs: Segment[]
  summary: { late_days_avoided: number; extra_cost_usd: number; rerouted: number }
}

export interface ModelRun {
  model: string
  pr_auc: number
  roc_auc: number
  "recall_at_p0.5": number
  threshold: number
  f1_at_threshold: number
}
export interface Slice {
  slice: string
  n: number
  late_rate: number
  pr_auc: number
  lift: number
}
export interface ModelStatus {
  runs: ModelRun[]
  history: { run_at: string; model: string; pr_auc: number }[]
  validation: Record<
    string,
    {
      accuracy: number
      accuracy_if_always_on_time: number
      recall: number
      precision: number
      flagged: number
      caught_late: number
      false_alarms: number
      missed_late: number
    }
  >
  slices: Slice[]
  air: { validation_mae_min: Record<string, number>; p90_abs_error_min: number }
  selected: string
  final_test: { done: boolean; results: unknown }
}
export interface RetrainStatus {
  state: "idle" | "running" | "done" | "failed"
  lines: string[]
  next: number
  returncode: number | null
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  })
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    const detail = body?.detail
    throw new Error(typeof detail === "string" ? detail : `Request failed (${res.status})`)
  }
  return res.json() as Promise<T>
}

const post = <T>(path: string, body: unknown) => request<T>(path, { method: "POST", body: JSON.stringify(body) })

export const api = {
  meta: () => request<Meta>("/meta"),
  network: () => request<{ lanes: Lane[]; by_mode: Record<Mode, number> }>("/network"),
  geometry: () => request<Record<string, [number, number][]>>("/network/geometry"),
  risk: (b: RiskRequest) => post<RiskAnswer>("/predict-delay", b),
  plan: (s: ScenarioSettings) => post<PlanAnswer>("/scenario/plan", s),
  sensitivity: () => request<SensitivityRow[]>("/scenario/sensitivity"),
  disruption: (b: DisruptionRequest) => post<DisruptionAnswer>("/scenario/disruption", b),
  model: () => request<ModelStatus>("/model"),
  retrain: () => post<{ state: string }>("/retrain", {}),
  retrainStatus: (since: number) => request<RetrainStatus>(`/retrain/status?since=${since}`),
}
