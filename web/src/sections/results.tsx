import { useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { AlertCircleIcon, LoaderCircleIcon, RefreshCwIcon } from "lucide-react"
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts"
import { toast } from "sonner"

import { KpiCard } from "@/components/kpi-card"
import { LiveLog } from "@/components/live-log"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { Progress } from "@/components/ui/progress"
import { Skeleton } from "@/components/ui/skeleton"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { api } from "@/lib/api"
import { section } from "@/lib/site"
import { fmt } from "@/lib/format"

const RETRAIN_STEPS = 4 // train_delay_model, train_air_model, error_analysis, plan_routes
const historyConfig = { pr_auc: { label: "Best PR-AUC", color: "var(--mode-sea)" } } satisfies ChartConfig
const sliceConfig = { lift: { label: "Better than guessing (×)" } } satisfies ChartConfig

export function Results() {
  const qc = useQueryClient()
  const model = useQuery({ queryKey: ["model"], queryFn: api.model })
  const [lines, setLines] = useState<string[]>([])
  const [running, setRunning] = useState(false)

  useQuery({
    queryKey: ["retrain-status", running],
    enabled: running,
    refetchInterval: 1000,
    queryFn: async () => {
      const st = await api.retrainStatus(lines.length)
      if (st.lines.length) setLines((l) => [...l, ...st.lines])
      if (st.state === "done" || st.state === "failed") {
        setRunning(false)
        if (st.state === "done") {
          toast.success("Model retrained", { description: "Every page now uses the new model." })
          qc.invalidateQueries()
        } else toast.error("Retraining failed", { description: "See the log for details." })
      }
      return st
    },
  })
  const start = useMutation({
    mutationFn: api.retrain,
    onSuccess: () => {
      setLines([])
      setRunning(true)
      toast.info("Retraining started", { description: "About two minutes." })
    },
    onError: (e) => toast.error("Could not start retraining", { description: e.message }),
  })
  const stepsDone = lines.filter((l) => / done in /.test(l)).length

  const m = model.data
  const best = m?.runs.find((r) => r.model === m.selected)
  const dummy = m?.runs.find((r) => r.model.startsWith("B0"))
  const catchMost = m?.validation["balanced (raw score 0.5)"]
  const air = m?.air.validation_mae_min
  const slices = (m?.slices ?? [])
    .slice()
    .sort((a, b) => a.lift - b.lift)
    .map((s) => ({ ...s, name: s.slice.replace(/^[a-z_]+=/, "") }))

  return (
    <section id="results" className={section.wrap}>
      <div className={section.inner}>
        <div className="flex flex-col gap-3">
          <p className={section.eyebrow}>Results</p>
          <h2 className={section.title}>How good is it — honestly</h2>
          <p className={section.lead}>
            Every number below comes from 2013 shipments the models never saw while training. The 2014–2015 test set
            stays locked until the final test.
          </p>
        </div>
        {model.error && (
          <Alert variant="destructive">
            <AlertCircleIcon />
            <AlertTitle>Could not load the model status</AlertTitle>
            <AlertDescription>{model.error.message}</AlertDescription>
          </Alert>
        )}
        <div className="flex flex-col gap-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard
              label="Late-risk model (PR-AUC)"
              loading={!best}
              value={best && best.pr_auc.toFixed(2)}
              hint={dummy && `"never late" scores ${dummy.pr_auc.toFixed(2)} · ${m?.selected.replace(/^B\d /, "")}`}
            />
            <KpiCard
              label="Late shipments caught"
              loading={!catchMost}
              value={catchMost && fmt.share(catchMost.recall, 0)}
              hint={catchMost && `${catchMost.caught_late} caught, ${catchMost.false_alarms} false alarms (2013)`}
            />
            <KpiCard
              label="Accuracy"
              loading={!catchMost}
              value={catchMost && fmt.share(catchMost.accuracy, 0)}
              hint={
                catchMost &&
                `guessing "on time" scores ${fmt.share(catchMost.accuracy_if_always_on_time, 0)} — so accuracy alone misleads`
              }
            />
            <KpiCard
              label="Flight-time error"
              loading={!air}
              value={air && `${air["gradient boosting"].toFixed(1)} min`}
              hint={air && `airline schedule: ${air["airline schedule (baseline)"].toFixed(1)} min`}
            />
          </div>

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Models compared</CardTitle>
                <CardDescription>All trained on 2006–2012, scored on 2013 shipments they never saw</CardDescription>
              </CardHeader>
              <CardContent>
                {m ? (
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Model</TableHead>
                        <TableHead className="text-right">PR-AUC</TableHead>
                        <TableHead className="text-right">ROC-AUC</TableHead>
                        <TableHead className="text-right">Recall (precision ≥ 0.5)</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {m.runs.map((r) => (
                        <TableRow key={r.model}>
                          <TableCell className="flex items-center gap-2">
                            {r.model}
                            {r.model === m.selected && <Badge>selected</Badge>}
                          </TableCell>
                          <TableCell className="text-right tabular-nums">{r.pr_auc.toFixed(3)}</TableCell>
                          <TableCell className="text-right tabular-nums">{r.roc_auc.toFixed(3)}</TableCell>
                          <TableCell className="text-right tabular-nums">{fmt.share(r["recall_at_p0.5"])}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                ) : (
                  <Skeleton className="h-48 w-full" />
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Where it works, and where it does not</CardTitle>
                <CardDescription>1× = no better than guessing for that group (2013 validation)</CardDescription>
              </CardHeader>
              <CardContent>
                {slices.length ? (
                  <ChartContainer config={sliceConfig} className="h-[300px] w-full">
                    <BarChart data={slices} layout="vertical" margin={{ left: 8, right: 16 }}>
                      <XAxis type="number" hide />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={110}
                        tickLine={false}
                        axisLine={false}
                        interval={0}
                        fontSize={11}
                      />
                      <ChartTooltip
                        content={
                          <ChartTooltipContent
                            formatter={(v, _n, item) =>
                              `${Number(v).toFixed(1)}× better than guessing · ${item.payload.n} shipments`
                            }
                          />
                        }
                      />
                      <ReferenceLine x={1} stroke="var(--foreground)" />
                      <Bar dataKey="lift" radius={4}>
                        {slices.map((s) => (
                          <Cell key={s.slice} fill={s.lift < 1.5 ? "var(--destructive)" : "var(--mode-road)"} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ChartContainer>
                ) : (
                  <Skeleton className="h-[300px] w-full" />
                )}
              </CardContent>
            </Card>
          </div>

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  Retrain
                  {m && (
                    <Badge variant={m.final_test.done ? "default" : "secondary"}>
                      {m.final_test.done ? "final test done" : "final test not run yet"}
                    </Badge>
                  )}
                </CardTitle>
                <CardDescription>
                  Re-runs training, the flight model, error analysis and route planning on the current data. Retrain as
                  often as you like — the 2014–2015 test set stays locked until the one final test.
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-col gap-4">
                <div className="flex items-center gap-3">
                  <Button onClick={() => start.mutate()} disabled={running || start.isPending}>
                    {running ? (
                      <LoaderCircleIcon data-icon="inline-start" className="animate-spin" />
                    ) : (
                      <RefreshCwIcon data-icon="inline-start" />
                    )}
                    {running ? "Retraining…" : "Retrain now"}
                  </Button>
                  {(running || lines.length > 0) && (
                    <div className="flex flex-1 items-center gap-3">
                      <Progress value={(100 * stepsDone) / RETRAIN_STEPS} className="flex-1" />
                      <span className="text-sm tabular-nums text-muted-foreground">
                        {stepsDone}/{RETRAIN_STEPS}
                      </span>
                    </div>
                  )}
                </div>
                <LiveLog lines={lines} empty="The training log appears here while retraining runs." />
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Training history</CardTitle>
                <CardDescription>Best validation PR-AUC of every training run</CardDescription>
              </CardHeader>
              <CardContent>
                {m?.history.length ? (
                  <ChartContainer config={historyConfig} className="h-[300px] w-full">
                    <LineChart data={m.history} margin={{ left: 4, right: 12, top: 8 }}>
                      <CartesianGrid vertical={false} />
                      <XAxis dataKey="run_at" tickLine={false} axisLine={false} fontSize={11} />
                      <YAxis domain={[0, 0.5]} tickLine={false} axisLine={false} width={36} />
                      <ChartTooltip content={<ChartTooltipContent />} />
                      {dummy && (
                        <ReferenceLine
                          y={dummy.pr_auc}
                          stroke="var(--muted-foreground)"
                          strokeDasharray="4 4"
                          label={{ value: "never late", fontSize: 11, fill: "var(--muted-foreground)" }}
                        />
                      )}
                      <Line dataKey="pr_auc" stroke="var(--color-pr_auc)" strokeWidth={2} />
                    </LineChart>
                  </ChartContainer>
                ) : (
                  <Skeleton className="h-[300px] w-full" />
                )}
              </CardContent>
            </Card>
          </div>
        </div>
      </div>
    </section>
  )
}
