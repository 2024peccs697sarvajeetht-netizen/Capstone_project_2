import type { ReactNode } from "react"
import { ArrowDownRightIcon, ArrowUpRightIcon } from "lucide-react"

import { Card, CardDescription, CardHeader } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { cn } from "cn"

interface KpiCardProps {
  label: string
  value?: string
  /** change vs the comparison, already formatted, e.g. "−$2.4M" */
  delta?: string
  /** whether the change is good news — colours the delta */
  good?: boolean
  hint?: ReactNode
  loading?: boolean
}

/** One headline number with its change against today's plan. */
export function KpiCard({ label, value, delta, good, hint, loading }: KpiCardProps) {
  const Arrow = delta?.startsWith("−") ? ArrowDownRightIcon : ArrowUpRightIcon
  return (
    <Card size="sm">
      <CardHeader>
        <CardDescription>{label}</CardDescription>
        {loading ? (
          <Skeleton className="h-8 w-28" />
        ) : (
          <p className="font-heading text-2xl font-semibold tabular-nums transition-all">{value}</p>
        )}
        {!loading && delta && (
          <p
            className={cn("flex items-center gap-1 text-sm tabular-nums", good ? "text-mode-road" : "text-destructive")}
          >
            <Arrow className="size-4" />
            {delta} <span className="text-muted-foreground">vs today</span>
          </p>
        )}
        {hint && <p className="text-xs text-muted-foreground">{hint}</p>}
      </CardHeader>
    </Card>
  )
}
