import { Bar, BarChart, Cell, LabelList, XAxis, YAxis } from "recharts"

import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"

const DATA_MODE_COLOR: Record<string, string> = {
  Air: "var(--mode-air)",
  "Air Charter": "var(--mode-air)",
  Ocean: "var(--mode-sea)",
  Truck: "var(--mode-road)",
}
const config = { chance: { label: "Chance of arriving late" } } satisfies ChartConfig

/** Late chance per transport mode, as horizontal bars that animate when the inputs change. */
export function RiskBars({ chances }: { chances: Record<string, number> }) {
  const data = Object.entries(chances).map(([mode, p]) => ({ mode, chance: +(p * 100).toFixed(1) }))
  return (
    <ChartContainer config={config} className="h-56 w-full">
      <BarChart data={data} layout="vertical" margin={{ left: 8, right: 48 }}>
        <XAxis type="number" domain={[0, (max: number) => Math.max(10, Math.ceil(max / 5) * 5)]} hide />
        <YAxis type="category" dataKey="mode" tickLine={false} axisLine={false} width={88} />
        <ChartTooltip
          cursor={false}
          content={<ChartTooltipContent formatter={(v) => `${v}% chance of arriving late`} />}
        />
        <Bar dataKey="chance" radius={6} animationDuration={500}>
          {data.map((d) => (
            <Cell key={d.mode} fill={DATA_MODE_COLOR[d.mode] ?? "var(--chart-2)"} />
          ))}
          <LabelList
            dataKey="chance"
            position="right"
            formatter={(v) => `${v}%`}
            className="fill-foreground text-sm tabular-nums"
          />
        </Bar>
      </BarChart>
    </ChartContainer>
  )
}
