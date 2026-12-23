import { useEffect, useMemo, useState } from "react"
import { useMutation, useQuery } from "@tanstack/react-query"
import { format } from "date-fns"
import { AlertCircleIcon, CalendarIcon, LoaderCircleIcon, SirenIcon } from "lucide-react"
import { toast } from "sonner"

import { KpiCard } from "@/components/kpi-card"
import { ModeBadge } from "@/components/mode-badge"
import { NetworkMap } from "@/components/network-map"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Calendar } from "@/components/ui/calendar"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Label } from "@/components/ui/label"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Slider } from "@/components/ui/slider"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { api, type Mode } from "@/lib/api"
import { section } from "@/lib/site"
import { fmt, routeParts } from "@/lib/format"

function mainMode(route: string): Mode {
  const modes = routeParts(route).flatMap((p) => (p.mode ? [p.mode] : []))
  return (["air", "sea", "rail", "road"].find((m) => modes.includes(m)) ?? "road") as Mode
}

export function DisruptionDemo() {
  const meta = useQuery({ queryKey: ["meta"], queryFn: api.meta })
  const defaults = meta.data?.defaults
  const plan = useQuery({
    queryKey: ["plan", defaults?.window_days, defaults?.late_penalty_usd_per_kg_day, defaults?.co2_price_usd_per_tonne],
    queryFn: () => api.plan(defaults!),
    enabled: !!defaults,
  })
  // the busiest sea gateway in the current plan is the default port to close
  const busiest = useMemo(() => {
    const sea = (plan.data?.legs ?? []).filter((l) => l.mode === "sea")
    const by: Record<string, number> = {}
    for (const l of sea) by[l.to] = (by[l.to] ?? 0) + l.shipments
    return Object.entries(by).sort((a, b) => b[1] - a[1])[0]?.[0]
  }, [plan.data])

  const [hub, setHub] = useState<string>()
  const [days, setDays] = useState(10)
  const [start, setStart] = useState("2013-06-11")
  useEffect(() => {
    if (!hub && busiest) setHub(busiest)
  }, [busiest, hub])
  useEffect(() => {
    if (defaults) setDays(defaults.closure_days)
  }, [defaults])

  const sim = useMutation({
    mutationFn: () => api.disruption({ ...defaults!, hub: hub!, start, days }),
    onSuccess: (r) =>
      r.affected
        ? toast.success(`${r.summary.rerouted} shipments re-routed around ${hub}`, {
            description: `${r.summary.late_days_avoided.toFixed(0)} late days avoided for ${fmt.usd(r.summary.extra_cost_usd)}`,
          })
        : toast.info(`No planned shipment uses ${hub} during the closure`, {
            description: "Try another port or start date.",
          }),
    onError: (e) => toast.error("Simulation failed", { description: e.message }),
  })
  const r = sim.data
  const hubName = meta.data?.hubs.find((h) => h.hub === hub)

  return (
    <section id="disruption" className={section.wrap}>
      <div className={section.inner}>
        <div className="flex flex-col gap-3">
          <p className={section.eyebrow}>Live demo 3 · Re-route</p>
          <h2 className={section.title}>Close a port and watch the plan adapt</h2>
          <p className={section.lead}>
            Pick a port and a closure. Shipments already past it carry on; the rest are re-planned from wherever they
            are.
          </p>
        </div>
        <div className="flex flex-col gap-4">
          <Card>
            <CardHeader>
              <CardTitle>Scenario</CardTitle>
              <CardDescription>
                Modelled on Cyclone Idai, which shut Beira port for about a week in 2019.
              </CardDescription>
            </CardHeader>
            <CardContent className="grid grid-cols-1 items-end gap-4 md:grid-cols-[1fr_1fr_1fr_auto]">
              <div className="grid gap-2">
                <Label htmlFor="port">Port</Label>
                <Select value={hub ?? ""} onValueChange={(v) => setHub(v as string)}>
                  <SelectTrigger id="port" className="w-full">
                    <SelectValue placeholder="Choose a port" />
                  </SelectTrigger>
                  <SelectContent>
                    {(meta.data?.closable_ports ?? []).map((p) => {
                      const h = meta.data?.hubs.find((x) => x.hub === p)
                      return (
                        <SelectItem key={p} value={p}>
                          {p} · {h?.city}
                        </SelectItem>
                      )
                    })}
                  </SelectContent>
                </Select>
              </div>
              <div className="grid gap-3">
                <div className="flex items-center justify-between">
                  <Label htmlFor="days">Closed for</Label>
                  <span className="text-sm tabular-nums">{days} days</span>
                </div>
                <Slider
                  id="days"
                  min={1}
                  max={30}
                  step={1}
                  value={[days]}
                  onValueChange={(v) => setDays((v as number[])[0])}
                />
              </div>
              <div className="grid gap-2">
                <Label>Closure starts</Label>
                <Popover>
                  <PopoverTrigger render={<Button variant="outline" className="justify-start font-normal" />}>
                    <CalendarIcon data-icon="inline-start" />
                    {format(new Date(start), "d MMM yyyy")}
                  </PopoverTrigger>
                  <PopoverContent className="w-auto p-0" align="start">
                    <Calendar
                      mode="single"
                      defaultMonth={new Date(start)}
                      selected={new Date(start)}
                      startMonth={new Date(2013, 0)}
                      endMonth={new Date(2013, 11)}
                      onSelect={(d) => d && setStart(format(d, "yyyy-MM-dd"))}
                    />
                  </PopoverContent>
                </Popover>
              </div>
              <Button onClick={() => sim.mutate()} disabled={!hub || !defaults || sim.isPending}>
                {sim.isPending ? (
                  <LoaderCircleIcon data-icon="inline-start" className="animate-spin" />
                ) : (
                  <SirenIcon data-icon="inline-start" />
                )}
                Simulate closure
              </Button>
            </CardContent>
          </Card>

          {sim.error && (
            <Alert variant="destructive">
              <AlertCircleIcon />
              <AlertTitle>Simulation failed</AlertTitle>
              <AlertDescription>{sim.error.message}</AlertDescription>
            </Alert>
          )}

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard label="Shipments affected" loading={sim.isPending} value={r ? fmt.num(r.affected) : "–"} />
            <KpiCard label="Re-routed" loading={sim.isPending} value={r ? fmt.num(r.summary.rerouted) : "–"} />
            <KpiCard
              label="Late days avoided"
              loading={sim.isPending}
              value={r ? r.summary.late_days_avoided.toFixed(0) : "–"}
              hint="compared with waiting for the port to reopen"
            />
            <KpiCard
              label="Extra cost"
              loading={sim.isPending}
              value={r ? fmt.usd(r.summary.extra_cost_usd) : "–"}
              hint="usually a switch from sea to air"
            />
          </div>

          <Card>
            <CardHeader>
              <CardTitle>{r?.affected ? `Re-routing around ${hub}` : "Current plan"}</CardTitle>
              <CardDescription>
                {r?.affected
                  ? "Grey dashed = the old plan · coloured = the new routes · pulsing red = the closed port"
                  : `The year's optimized routes. ${hubName ? `${hubName.city} is selected.` : ""}`}
              </CardDescription>
            </CardHeader>
            <CardContent>
              {meta.data && plan.data ? (
                <NetworkMap
                  hubs={meta.data.hubs}
                  closedHub={r?.affected ? hub : undefined}
                  animate
                  layers={
                    r?.affected
                      ? [
                          { segments: r.old_legs, style: "old" },
                          { segments: r.new_legs, style: "new", key: `${hub}-${start}-${days}` },
                        ]
                      : [{ segments: plan.data.legs, style: "plan" }]
                  }
                />
              ) : (
                <Skeleton className="h-[420px] w-full rounded-lg" />
              )}
            </CardContent>
          </Card>

          {r && r.affected > 0 && (
            <Card>
              <CardHeader>
                <CardTitle>Affected shipments</CardTitle>
                <CardDescription>Each one is re-planned from the hub it has reached</CardDescription>
              </CardHeader>
              <CardContent>
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Shipment</TableHead>
                      <TableHead>At</TableHead>
                      <TableHead>Old route</TableHead>
                      <TableHead>New route</TableHead>
                      <TableHead className="text-right">Days late</TableHead>
                      <TableHead className="text-right">Cost</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {r.rows.map((x) => (
                      <TableRow key={x.shipment_id}>
                        <TableCell className="tabular-nums">#{x.shipment_id}</TableCell>
                        <TableCell>{x.at_hub}</TableCell>
                        <TableCell className="text-xs text-muted-foreground">{x.old_route}</TableCell>
                        <TableCell className="flex items-center gap-2">
                          <ModeBadge mode={mainMode(x.new_route)} />
                          <span className="text-xs">{x.new_route}</span>
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {x.old_late_days} → {x.new_late_days}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {fmt.usd(x.old_cost_usd)} → {fmt.usd(x.new_cost_usd)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </section>
  )
}
