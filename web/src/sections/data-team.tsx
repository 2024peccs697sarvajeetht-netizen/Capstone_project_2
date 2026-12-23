import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { section } from "@/lib/site"

const SOURCES = [
  ["USAID Supply Chain Shipment Pricing Data", "CC BY-ND 4.0", "10,324 shipments: modes, dates, weights, costs"],
  ["US BTS Airline On-Time Performance", "Public domain", "1.66 million flights (Jan–Mar 2024)"],
  ["IMF PortWatch", "Reuse with attribution", "Port locations and disruption events"],
  ["OurAirports", "Public domain", "Airport locations"],
  ["OpenStreetMap via OSRM", "ODbL", "Road distances"],
  ["searoute", "Apache-2.0", "Sea distances along real shipping lanes"],
]

const TEAM = [
  { role: "Data & ML", owns: "Data pipeline, cleaning, the late-risk and flight-time models, explanations" },
  { role: "Network & optimization", owns: "Hubs and lanes, the route solver, baselines and re-routing" },
  { role: "Product & MLOps", owns: "API, this website, tests, documentation and retraining" },
]

export function DataTeam() {
  return (
    <section id="data" className={section.wrap}>
      <div className={section.inner}>
        <div className="flex flex-col gap-3">
          <p className={section.eyebrow}>Data & team</p>
          <h2 className={section.title}>Built on free, open data</h2>
          <p className={section.lead}>Every source is credited with its licence. Nothing here needs a paid account.</p>
        </div>
        <Card>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Source</TableHead>
                <TableHead>Licence</TableHead>
                <TableHead>Used for</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {SOURCES.map(([name, licence, use]) => (
                <TableRow key={name}>
                  <TableCell className="font-medium">{name}</TableCell>
                  <TableCell>{licence}</TableCell>
                  <TableCell className="text-muted-foreground">{use}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </Card>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {TEAM.map((t) => (
            <Card key={t.role}>
              <CardHeader>
                <CardTitle>{t.role}</CardTitle>
                <CardDescription>{t.owns}</CardDescription>
              </CardHeader>
            </Card>
          ))}
        </div>
      </div>
    </section>
  )
}
