import { CircleDollarSignIcon, ClockAlertIcon, SirenIcon } from "lucide-react"

import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { section } from "@/lib/site"

const PROBLEMS = [
  {
    icon: CircleDollarSignIcon,
    title: "Flying out of habit",
    text: "59% of shipments go by air, though air freight costs about six times as much per kg as ocean. Many deadlines would allow a cheaper mode.",
  },
  {
    icon: ClockAlertIcon,
    title: "Late means a stock-out",
    text: "11.5% of shipments arrived after their promised date. For HIV medicines and test kits, late means a clinic runs out.",
  },
  {
    icon: SirenIcon,
    title: "Plans break",
    text: "Cyclones, strikes and port closures hit while goods are moving. A fixed plan just waits; the shipments arrive late.",
  },
]

export function Problem() {
  return (
    <section id="problem" className={section.wrap}>
      <div className={section.inner}>
        <div className="flex flex-col gap-3">
          <p className={section.eyebrow}>The problem</p>
          <h2 className={section.title}>Expensive when it's on time, late when it's cheap</h2>
          <p className={section.lead}>
            Logistics teams choose between fast-but-costly and cheap-but-slow for every shipment, usually by habit. We
            measured what that costs on 10,324 real international shipments.
          </p>
        </div>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {PROBLEMS.map(({ icon: Icon, title, text }) => (
            <Card key={title}>
              <CardHeader>
                <Icon className="size-6 text-muted-foreground" />
                <CardTitle className="pt-2">{title}</CardTitle>
                <CardDescription className="text-pretty">{text}</CardDescription>
              </CardHeader>
            </Card>
          ))}
        </div>
      </div>
    </section>
  )
}
