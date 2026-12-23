import { SiteFooter } from "@/components/site-footer"
import { SiteHeader } from "@/components/site-header"
import { DataTeam } from "@/sections/data-team"
import { DisruptionDemo } from "@/sections/disruption-demo"
import { Hero } from "@/sections/hero"
import { HowItWorks } from "@/sections/how-it-works"
import { PlannerDemo } from "@/sections/planner-demo"
import { Problem } from "@/sections/problem"
import { Results } from "@/sections/results"
import { RiskDemo } from "@/sections/risk-demo"

export default function App() {
  return (
    <>
      <SiteHeader />
      <main>
        <Hero />
        <Problem />
        <HowItWorks />
        <RiskDemo />
        <PlannerDemo />
        <DisruptionDemo />
        <Results />
        <DataTeam />
      </main>
      <SiteFooter />
    </>
  )
}
