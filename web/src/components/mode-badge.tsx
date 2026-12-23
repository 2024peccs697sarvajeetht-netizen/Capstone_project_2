import { PlaneIcon, ShipIcon, TrainFrontIcon, TruckIcon } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import type { Mode } from "@/lib/api"

const ICON = { air: PlaneIcon, sea: ShipIcon, road: TruckIcon, rail: TrainFrontIcon }
const TEXT = { air: "text-mode-air", sea: "text-mode-sea", road: "text-mode-road", rail: "text-mode-rail" }

/** Transport-mode tag: the mode's colour token + icon, used everywhere a mode is shown. */
export function ModeBadge({ mode }: { mode: Mode }) {
  const Icon = ICON[mode] ?? TruckIcon
  return (
    <Badge variant="outline" className={TEXT[mode]}>
      <Icon data-icon="inline-start" />
      {mode}
    </Badge>
  )
}

export const MODE_COLOR: Record<Mode, string> = {
  air: "var(--mode-air)",
  sea: "var(--mode-sea)",
  road: "var(--mode-road)",
  rail: "var(--mode-rail)",
}
