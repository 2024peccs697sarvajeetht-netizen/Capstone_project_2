import { useState } from "react"
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { format } from "date-fns"
import { AlertCircleIcon, CalendarIcon, LoaderCircleIcon } from "lucide-react"

import { RiskBars } from "@/components/risk-bars"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Calendar } from "@/components/ui/calendar"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Slider } from "@/components/ui/slider"
import { useDebounced } from "@/hooks/use-debounced"
import { api, type RiskRequest } from "@/lib/api"
import { section } from "@/lib/site"
import { fmt } from "@/lib/format"

const DATA_MODES = ["Air", "Ocean", "Truck", "Air Charter"]

export function RiskDemo() {
  const meta = useQuery({ queryKey: ["meta"], queryFn: api.meta })
  const [form, setForm] = useState<RiskRequest>({
    country: "Nigeria",
    origin_country: "India",
    fulfill_via: "Direct Drop",
    weight_kg: 1200,
    line_item_value: 45000,
    scheduled_delivery_date: "2013-06-15",
    days_pq_to_scheduled: 120,
    explain_mode: "Ocean",
  })
  const set = <K extends keyof RiskRequest>(k: K, v: RiskRequest[K]) => setForm((f) => ({ ...f, [k]: v }))
  const query = useDebounced(form, 250)
  const risk = useQuery({
    queryKey: ["risk", query],
    queryFn: () => api.risk(query),
    placeholderData: keepPreviousData,
  })

  const chances = risk.data?.late_chance_by_mode
  const safest = chances && Object.entries(chances).sort((a, b) => a[1] - b[1])[0]
  const maxAbs = Math.max(...(risk.data?.why.map((w) => Math.abs(w.contribution)) ?? [1]))

  return (
    <section id="risk" className={section.wrap}>
      <div className={section.inner}>
        <div className="flex flex-col gap-3">
          <p className={section.eyebrow}>Live demo 1 · Predict</p>
          <h2 className={section.title}>How likely is this shipment to be late?</h2>
          <p className={section.lead}>
            Change any detail and the model re-scores the shipment for every mode, then shows what drove the answer.
          </p>
        </div>
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,380px)_1fr]">
          <Card>
            <CardHeader>
              <CardTitle>Shipment</CardTitle>
              <CardDescription>Change anything — the risk updates as you type.</CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-4">
              <div className="grid gap-2">
                <Label htmlFor="country">Destination country</Label>
                <Select value={form.country} onValueChange={(v) => set("country", v as string)}>
                  <SelectTrigger id="country" className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {(meta.data?.destination_countries ?? [form.country]).map((c) => (
                      <SelectItem key={c} value={c}>
                        {c}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div className="grid gap-2">
                  <Label htmlFor="origin">Made in</Label>
                  <Select value={form.origin_country} onValueChange={(v) => set("origin_country", v as string)}>
                    <SelectTrigger id="origin" className="w-full">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {(meta.data?.origin_countries ?? [form.origin_country]).map((c) => (
                        <SelectItem key={c} value={c}>
                          {c}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                <div className="grid gap-2">
                  <Label htmlFor="via">Ships from</Label>
                  <Select value={form.fulfill_via} onValueChange={(v) => set("fulfill_via", v as string)}>
                    <SelectTrigger id="via" className="w-full">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="Direct Drop">Direct Drop</SelectItem>
                      <SelectItem value="From RDC">From RDC</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div className="grid gap-2">
                  <Label htmlFor="weight">Weight (kg)</Label>
                  <Input
                    id="weight"
                    type="number"
                    min={1}
                    value={form.weight_kg ?? ""}
                    onChange={(e) => set("weight_kg", e.target.value ? Number(e.target.value) : undefined)}
                  />
                </div>
                <div className="grid gap-2">
                  <Label htmlFor="value">Order value (USD)</Label>
                  <Input
                    id="value"
                    type="number"
                    min={0}
                    value={form.line_item_value ?? ""}
                    onChange={(e) => set("line_item_value", e.target.value ? Number(e.target.value) : undefined)}
                  />
                </div>
              </div>
              <div className="grid gap-2">
                <Label>Promised delivery date</Label>
                <Popover>
                  <PopoverTrigger render={<Button variant="outline" className="justify-start font-normal" />}>
                    <CalendarIcon data-icon="inline-start" />
                    {format(new Date(form.scheduled_delivery_date), "d MMM yyyy")}
                  </PopoverTrigger>
                  <PopoverContent className="w-auto p-0" align="start">
                    <Calendar
                      mode="single"
                      captionLayout="dropdown"
                      startMonth={new Date(2006, 0)}
                      endMonth={new Date(2016, 11)}
                      defaultMonth={new Date(form.scheduled_delivery_date)}
                      selected={new Date(form.scheduled_delivery_date)}
                      onSelect={(d) => d && set("scheduled_delivery_date", format(d, "yyyy-MM-dd"))}
                    />
                  </PopoverContent>
                </Popover>
              </div>
              <div className="grid gap-3">
                <div className="flex items-center justify-between">
                  <Label htmlFor="lead">Days between quote and promised date</Label>
                  <span className="text-sm tabular-nums text-muted-foreground">{form.days_pq_to_scheduled}</span>
                </div>
                <Slider
                  id="lead"
                  min={0}
                  max={365}
                  step={5}
                  value={[form.days_pq_to_scheduled ?? 120]}
                  onValueChange={(v) => set("days_pq_to_scheduled", (v as number[])[0])}
                />
              </div>
            </CardContent>
          </Card>

          <div className="flex flex-col gap-4">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  Chance of arriving late
                  {risk.isFetching && <LoaderCircleIcon className="size-4 animate-spin text-muted-foreground" />}
                </CardTitle>
                <CardDescription>
                  {safest ? (
                    <>
                      Safest choice: <strong>{safest[0]}</strong> at {fmt.share(safest[1])}
                    </>
                  ) : (
                    "Same shipment, sent by each mode."
                  )}
                </CardDescription>
              </CardHeader>
              <CardContent>
                {risk.error ? (
                  <Alert variant="destructive">
                    <AlertCircleIcon />
                    <AlertTitle>Could not score this shipment</AlertTitle>
                    <AlertDescription>{risk.error.message}</AlertDescription>
                  </Alert>
                ) : chances ? (
                  <RiskBars chances={chances} />
                ) : (
                  <Skeleton className="h-56 w-full" />
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Why</CardTitle>
                <CardDescription className="flex flex-wrap items-center gap-2">
                  What pushes the risk up or down for
                  <Select value={form.explain_mode} onValueChange={(v) => set("explain_mode", v as string)}>
                    <SelectTrigger size="sm" aria-label="Mode to explain">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {DATA_MODES.map((m) => (
                        <SelectItem key={m} value={m}>
                          {m}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-col gap-3">
                {risk.data ? (
                  risk.data.why.map((w) => (
                    <div key={w.feature} className="grid grid-cols-[1fr_auto] items-center gap-x-3 gap-y-1">
                      <span className="truncate text-sm">{w.feature}</span>
                      <Badge variant={w.effect === "raises risk" ? "destructive" : "secondary"}>{w.effect}</Badge>
                      <div className="col-span-2 h-1.5 overflow-hidden rounded-full bg-muted">
                        <div
                          className={`h-full rounded-full transition-all ${w.effect === "raises risk" ? "bg-destructive" : "bg-mode-road"}`}
                          style={{ width: `${(100 * Math.abs(w.contribution)) / maxAbs}%` }}
                        />
                      </div>
                    </div>
                  ))
                ) : (
                  <Skeleton className="h-40 w-full" />
                )}
                <p className="text-xs text-muted-foreground">
                  Contributions are exact SHAP values of the logistic-regression model, compared with an average
                  training shipment.
                </p>
              </CardContent>
            </Card>
          </div>
        </div>
      </div>
    </section>
  )
}
