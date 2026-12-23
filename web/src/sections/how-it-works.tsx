import { BrainCircuitIcon, RouteIcon, SirenIcon } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { section } from "@/lib/site"

const STEPS = [
  {
    icon: BrainCircuitIcon,
    step: "1",
    title: "Predict",
    text: "A model trained on 2006–2012 shipments estimates each shipment's chance of arriving late by every mode. A second model predicts flight times.",
    tags: ["logistic regression", "gradient boosting"],
    href: "#risk",
  },
  {
    icon: RouteIcon,
    step: "2",
    title: "Optimize",
    text: "A solver picks one route per shipment across 409 road, rail, sea and air lanes: cheapest overall, within each lane's weekly capacity, with the predicted delay added to every option.",
    tags: ["mixed-integer programming", "HiGHS"],
    href: "#planner",
  },
  {
    icon: SirenIcon,
    step: "3",
    title: "Re-route",
    text: "When a port closes, only the shipments heading for it are re-planned, from the hub each one has reached.",
    tags: ["IMF PortWatch events"],
    href: "#disruption",
  },
]

export function HowItWorks() {
  return (
    <section id="how" className={section.wrap}>
      <div className={section.inner}>
        <div className="flex flex-col gap-3">
          <p className={section.eyebrow}>How it works</p>
          <h2 className={section.title}>Predict, optimize, re-route</h2>
          <p className={section.lead}>
            The optimizer is only as good as the travel times it is given, so the model's delay estimates feed straight
            into it. Each step has a live demo below.
          </p>
        </div>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {STEPS.map(({ icon: Icon, step, title, text, tags, href }) => (
            <a
              key={title}
              href={href}
              className="group rounded-xl focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:outline-none"
            >
              <Card className="h-full transition-colors group-hover:bg-muted/50">
                <CardHeader>
                  <div className="flex items-center gap-3">
                    <span className="flex size-8 items-center justify-center rounded-full bg-primary text-sm font-semibold text-primary-foreground">
                      {step}
                    </span>
                    <Icon className="size-5 text-muted-foreground" />
                  </div>
                  <CardTitle className="pt-2">{title}</CardTitle>
                  <CardDescription className="text-pretty">{text}</CardDescription>
                </CardHeader>
                <CardContent className="flex flex-wrap gap-2">
                  {tags.map((t) => (
                    <Badge key={t} variant="outline">
                      {t}
                    </Badge>
                  ))}
                </CardContent>
              </Card>
            </a>
          ))}
        </div>
      </div>
    </section>
  )
}
