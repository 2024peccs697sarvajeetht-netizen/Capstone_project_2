import { useEffect, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { ArrowRightIcon, LoaderCircleIcon } from "lucide-react"

import { NetworkMap } from "@/components/network-map"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { useCountUp } from "@/hooks/use-count-up"
import { api } from "@/lib/api"
import { fmt } from "@/lib/format"

function Stat({ value, label }: { value: string; label: string }) {
  return (
    <div className="flex flex-col gap-1">
      <span className="font-heading text-3xl font-semibold tabular-nums md:text-4xl">{value}</span>
      <span className="text-sm text-muted-foreground">{label}</span>
    </div>
  )
}

export function Hero() {
  const meta = useQuery({ queryKey: ["meta"], queryFn: api.meta })
  const d = meta.data?.defaults
  const plan = useQuery({
    queryKey: ["plan", d?.window_days, d?.late_penalty_usd_per_kg_day, d?.co2_price_usd_per_tonne],
    queryFn: () => api.plan(d!),
    enabled: !!d,
  })
  const f = meta.data?.facts
  const ratio = f ? f.usd_per_kg_by_mode.Air / f.usd_per_kg_by_mode.Ocean : undefined
  const shipments = useCountUp(f?.shipments)
  const air = useCountUp(f?.air_share_pct)
  const times = useCountUp(ratio)
  const late = useCountUp(f?.late_pct)
  // the free API host sleeps when idle; say so instead of showing an empty page while it wakes
  const [slow, setSlow] = useState(false)
  useEffect(() => {
    if (!meta.isLoading) return setSlow(false)
    const timer = setTimeout(() => setSlow(true), 4000)
    return () => clearTimeout(timer)
  }, [meta.isLoading])

  return (
    <section id="top" className="border-b">
      <div className="mx-auto grid max-w-6xl gap-10 px-4 py-16 md:px-6 md:py-24 lg:grid-cols-[1fr_1.1fr] lg:items-center">
        <div className="flex flex-col gap-6">
          <Badge variant="secondary" className="w-fit">
            Dynamic Route Optimization · road · rail · air · sea
          </Badge>
          <h1 className="font-heading text-4xl font-semibold tracking-tight text-balance md:text-5xl">
            Optimise routes for every landscape.
          </h1>
          <p className="max-w-xl text-lg text-pretty text-muted-foreground">
            A platform that predicts which shipments will arrive late, picks the cheapest mix of truck, train, ship and
            plane that still meets the deadline, and re-plans the moment a port closes.
          </p>
          <div className="flex flex-wrap gap-3">
            <Button size="lg" render={<a href="#planner" />} nativeButton={false}>
              Try the planner <ArrowRightIcon data-icon="inline-end" />
            </Button>
            <Button size="lg" variant="outline" render={<a href="#results" />} nativeButton={false}>
              See the results
            </Button>
          </div>
          {slow && (
            <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
              <LoaderCircleIcon className="size-4 animate-spin" />
              Waking up the server — free hosting sleeps when idle, so the first visit takes about a minute.
            </p>
          )}
          <div className="grid grid-cols-2 gap-6 pt-4 sm:grid-cols-4">
            <Stat value={f ? fmt.num(shipments) : "–"} label="real shipments analysed" />
            <Stat value={f ? fmt.pct(air, 0) : "–"} label="sent by air" />
            <Stat value={ratio ? `${times.toFixed(1)}×` : "–"} label="air cost vs ocean, per kg" />
            <Stat value={f ? fmt.pct(late) : "–"} label="arrived late" />
          </div>
        </div>
        <div className="overflow-hidden rounded-xl border shadow-sm">
          {meta.data && plan.data ? (
            <NetworkMap
              hubs={meta.data.hubs}
              layers={[{ segments: plan.data.legs, style: "plan", key: "hero" }]}
              animate
              className="h-[380px] rounded-none md:h-[460px]"
            />
          ) : (
            <Skeleton className="h-[380px] w-full md:h-[460px]" />
          )}
        </div>
      </div>
    </section>
  )
}
