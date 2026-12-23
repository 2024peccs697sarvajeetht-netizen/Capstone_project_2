import { MoonIcon, RouteIcon, SunIcon } from "lucide-react"
import { useTheme } from "next-themes"

import { Button } from "@/components/ui/button"
import { useActiveSection } from "@/hooks/use-active-section"
import { NAV } from "@/lib/site"
import { cn } from "cn"

// "top" (the hero) is watched too, so no menu item is highlighted while the hero is on screen
const IDS = ["top", ...NAV.map((n) => n.id)]

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme()
  const dark = resolvedTheme === "dark"
  return (
    <Button
      variant="ghost"
      size="icon"
      aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
      onClick={() => setTheme(dark ? "light" : "dark")}
    >
      {dark ? <SunIcon /> : <MoonIcon />}
    </Button>
  )
}

/** Sticky top menu of the one-page site; the link of the section on screen is highlighted. */
export function SiteHeader() {
  const active = useActiveSection(IDS)
  return (
    <header className="sticky top-0 z-50 border-b bg-background/80 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-6xl items-center gap-4 px-4 md:px-6">
        <a href="#top" className="flex items-center gap-2 font-semibold">
          <span className="flex size-7 items-center justify-center rounded-md bg-primary text-primary-foreground">
            <RouteIcon className="size-4" />
          </span>
          Dynamic Route Optimization
        </a>
        <nav aria-label="Sections" className="ml-auto hidden items-center gap-1 lg:flex">
          {NAV.map((n) => (
            <a
              key={n.id}
              href={`#${n.id}`}
              aria-current={active === n.id ? "true" : undefined}
              className={cn(
                "rounded-md px-3 py-1.5 text-sm text-muted-foreground transition-colors hover:text-foreground",
                active === n.id && "bg-muted text-foreground",
              )}
            >
              {n.label}
            </a>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-1 lg:ml-2">
          <Button size="sm" render={<a href="#planner" />} nativeButton={false}>
            Try the planner
          </Button>
          <ThemeToggle />
        </div>
      </div>
    </header>
  )
}
