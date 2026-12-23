import { useEffect, useMemo, useState } from "react"
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { AlertCircleIcon, LoaderCircleIcon } from "lucide-react"
import { CartesianGrid, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts"

import { KpiCard } from "@/components/kpi-card"
import { ModeBadge } from "@/components/mode-badge"
import { NetworkMap } from "@/components/network-map"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import {
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart"
import { Label } from "@/components/ui/label"
import { Skeleton } from "@/components/ui/skeleton"
import { Slider } from "@/components/ui/slider"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { useDebounced } from "@/hooks/use-debounced"
import { api, type ScenarioSettings } from "@/lib/api"
import { section } from "@/lib/site"
import { fmt } from "@/lib/format"

const sensitivityConfig = {
  actual: { label: "Today's plan", color: "var(--muted-foreground)" },
  optimized_ml: { label: "Optimized with ML risk", color: "var(--mode-sea)" },
} satisfies ChartConfig

function SliderField({
  id,
  label,
  value,
  display,
  min,
  max,
  step,
  onChange,
}: {
  id: string
  label: string
  value: number
  display: string
  min: number
  max: number
  step: number
  onChange: (v: number) => void
}) {
  return (
    <div className="grid gap-3">
      <div className="flex items-center justify-between gap-2">
        <Label htmlFor={id}>{label}</Label>
        <span className="text-sm font-medium tabular-nums">{display}</span>
      </div>
      <Slider
        id={id}
        min={min}
        max={max}
        step={step}
        value={[value]}
        onValueChange={(v) => onChange((v as number[])[0])}
      />
    </div>
  )
}

export function PlannerDemo() {
  const meta = useQuery({ queryKey: ["meta"], queryFn: api.meta })
  const [s, setS] = useState<ScenarioSettings | null>(null)
  useEffect(() => {
    if (meta.data && !s) setS(meta.data.defaults)
  }, [meta.data, s])
  const settings = useDebounced(s, 250)
  const plan = useQuery({
    queryKey: ["plan", settings?.window_days, settings?.late_penalty_usd_per_kg_day, settings?.co2_price_usd_per_tonne],
    queryFn: () => api.plan(settings!),
    enabled: !!settings,
    placeholderData: keepPreviousData,
  })
  const sensitivity = useQuery({ queryKey: ["sensitivity"], queryFn: api.sensitivity })
  const [view, setView] = useState<"optimized" | "today">("optimized")

  const p = plan.data
  const rows = useMemo(
    () =>
      (p?.rows ?? [])
        .map((r) => ({ ...r, saving: r.today_freight_usd - r.freight_usd }))
        .sort((a, b) => b.saving - a.saving)
        .slice(0, 12),
    [p],
  )
  const chart = useMemo(() => {
    const by: Record<number, Record<string, number>> = {}
    for (const r of sensitivity.data ?? [])
      (by[r.window_days] ??= { window_days: r.window_days })[r.plan] = r.freight_usd / 1e6
    return Object.values(by)
  }, [sensitivity.data])

  const delta = (k: "freight_usd" | "on_time_pct" | "co2_tonnes" | "air_share_pct") =>
    p ? p.optimized[k] - p.today[k] : 0

  return (
    <section id="planner" className={section.wrap}>
      <div className={section.inner}>
        <div className="flex flex-col gap-3">
          <p className={section.eyebrow}>Live demo 2 · Optimize</p>
          <h2 className={section.title}>Re-plan a whole year of shipments</h2>
          <p className={section.lead}>
            170 real direct shipments from 2013. Drag a slider and the solver re-plans all of them, against the modes
            that were really used.
          </p>
        </div>
        {(plan.error || meta.error) && (
          <Alert variant="destructive">
            <AlertCircleIcon />
            <AlertTitle>Could not plan the shipments</AlertTitle>
            <AlertDescription>{(plan.error ?? meta.error)?.message}</AlertDescription>
          </Alert>
        )}
        <div className="flex flex-col gap-4">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                Planning settings
                {plan.isFetching && <LoaderCircleIcon className="size-4 animate-spin text-muted-foreground" />}
              </CardTitle>
              <CardDescription>
                Drag a slider and the year is re-planned. These are business choices the data cannot make for you.
              </CardDescription>
            </CardHeader>
            <CardContent className="grid grid-cols-1 gap-6 md:grid-cols-3">
              {s ? (
                <>
                  <SliderField
                    id="window"
                    label="Days of slack before the deadline"
                    value={s.window_days}
                    display={`${s.window_days} days`}
                    min={7}
                    max={60}
                    step={1}
                    onChange={(v) => setS({ ...s, window_days: v })}
                  />
                  <SliderField
                    id="penalty"
                    label="Cost of one day late, per kg"
                    value={s.late_penalty_usd_per_kg_day}
                    display={`$${s.late_penalty_usd_per_kg_day.toFixed(2)}`}
                    min={0}
                    max={5}
                    step={0.1}
                    onChange={(v) => setS({ ...s, late_penalty_usd_per_kg_day: +v.toFixed(1) })}
                  />
                  <SliderField
                    id="co2"
                    label="CO₂ price, per tonne"
                    value={s.co2_price_usd_per_tonne}
                    display={fmt.usd(s.co2_price_usd_per_tonne)}
                    min={0}
                    max={200}
                    step={10}
                    onChange={(v) => setS({ ...s, co2_price_usd_per_tonne: v })}
                  />
                </>
              ) : (
                <Skeleton className="h-12 w-full md:col-span-3" />
              )}
            </CardContent>
          </Card>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard
              label="Freight cost"
              loading={!p}
              value={p && fmt.usdCompact(p.optimized.freight_usd)}
              delta={fmt.signed(delta("freight_usd"), fmt.usdCompact)}
              good={delta("freight_usd") <= 0}
            />
            <KpiCard
              label="Delivered on time"
              loading={!p}
              value={p && fmt.pct(p.optimized.on_time_pct)}
              delta={fmt.signed(delta("on_time_pct"), (v) => `${v.toFixed(1)} pts`)}
              good={delta("on_time_pct") >= 0}
            />
            <KpiCard
              label="CO₂"
              loading={!p}
              value={p && `${fmt.num(p.optimized.co2_tonnes)} t`}
              delta={fmt.signed(delta("co2_tonnes"), (v) => `${fmt.num(v)} t`)}
              good={delta("co2_tonnes") <= 0}
            />
            <KpiCard
              label="Sent by air"
              loading={!p}
              value={p && fmt.pct(p.optimized.air_share_pct, 0)}
              delta={fmt.signed(delta("air_share_pct"), (v) => `${v.toFixed(0)} pts`)}
              good={delta("air_share_pct") <= 0}
              hint={p && `${p.shipments} direct shipments in ${meta.data?.scenario.from.slice(0, 4)}`}
            />
          </div>

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-[1.4fr_1fr]">
            <Card>
              <CardHeader>
                <CardTitle>Routes</CardTitle>
                <CardDescription>Line width = shipments on that leg. Dashed = sea.</CardDescription>
                <Tabs value={view} onValueChange={(v) => setView(v as "optimized" | "today")} className="pt-2">
                  <TabsList>
                    <TabsTrigger value="optimized">Optimized</TabsTrigger>
                    <TabsTrigger value="today">Today</TabsTrigger>
                  </TabsList>
                </Tabs>
              </CardHeader>
              <CardContent>
                {meta.data && p ? (
                  <NetworkMap
                    hubs={meta.data.hubs}
                    layers={[{ segments: view === "optimized" ? p.legs : p.today_legs, style: "plan", key: view }]}
                    animate
                  />
                ) : (
                  <Skeleton className="h-[420px] w-full rounded-lg" />
                )}
              </CardContent>
            </Card>
            <Card>
              <CardHeader>
                <CardTitle>Cost against days of slack</CardTitle>
                <CardDescription>
                  Freight cost (USD million) for each amount of slack, at the default settings
                </CardDescription>
              </CardHeader>
              <CardContent>
                {chart.length ? (
                  <ChartContainer config={sensitivityConfig} className="h-[360px] w-full">
                    <LineChart data={chart} margin={{ left: 4, right: 12, top: 8 }}>
                      <CartesianGrid vertical={false} />
                      <XAxis dataKey="window_days" tickLine={false} axisLine={false} tickFormatter={(v) => `${v}d`} />
                      <YAxis tickLine={false} axisLine={false} width={40} tickFormatter={(v) => `$${v}M`} />
                      <ChartTooltip
                        content={
                          <ChartTooltipContent
                            labelFormatter={(v) => `${v} days of slack`}
                            formatter={(v, n) =>
                              `${sensitivityConfig[n as keyof typeof sensitivityConfig]?.label}: $${Number(v).toFixed(2)}M`
                            }
                          />
                        }
                      />
                      <ChartLegend content={<ChartLegendContent />} />
                      {s && <ReferenceLine x={s.window_days} stroke="var(--foreground)" strokeDasharray="3 3" />}
                      <Line dataKey="actual" stroke="var(--color-actual)" strokeWidth={2} dot={false} />
                      <Line dataKey="optimized_ml" stroke="var(--color-optimized_ml)" strokeWidth={2} />
                    </LineChart>
                  </ChartContainer>
                ) : (
                  <Skeleton className="h-[360px] w-full" />
                )}
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Biggest changes</CardTitle>
              <CardDescription>The 12 shipments whose plan changes save the most</CardDescription>
            </CardHeader>
            <CardContent>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Shipment</TableHead>
                    <TableHead>Lane</TableHead>
                    <TableHead>Today</TableHead>
                    <TableHead>Optimized route</TableHead>
                    <TableHead className="text-right">Days late</TableHead>
                    <TableHead className="text-right">Saving</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {rows.map((r) => (
                    <TableRow key={r.shipment_id}>
                      <TableCell className="tabular-nums">#{r.shipment_id}</TableCell>
                      <TableCell>
                        {r.origin_hub} → {r.country}
                      </TableCell>
                      <TableCell>
                        <ModeBadge mode={r.today_main_mode} />
                      </TableCell>
                      <TableCell className="flex items-center gap-2">
                        <ModeBadge mode={r.main_mode} />
                        <span className="truncate text-xs text-muted-foreground">{r.route}</span>
                      </TableCell>
                      <TableCell className="text-right tabular-nums">{r.late_days.toFixed(1)}</TableCell>
                      <TableCell className="text-right tabular-nums">{fmt.usd(r.saving)}</TableCell>
                    </TableRow>
                  ))}
                  {!rows.length && (
                    <TableRow>
                      <TableCell colSpan={6}>
                        <Skeleton className="h-24 w-full" />
                      </TableCell>
                    </TableRow>
                  )}
                </TableBody>
              </Table>
            </CardContent>
          </Card>
        </div>
      </div>
    </section>
  )
}
