import { useEffect, useMemo, useRef, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import DeckGL from "@deck.gl/react"
import { WebMercatorViewport, type PickingInfo } from "@deck.gl/core"
import { PathLayer, ScatterplotLayer, TextLayer } from "@deck.gl/layers"
import { TripsLayer } from "@deck.gl/geo-layers"
import { PathStyleExtension, type PathStyleExtensionProps } from "@deck.gl/extensions"
import { MinusIcon, PlusIcon } from "lucide-react"
import { useTheme } from "next-themes"
import { setWorkerUrl } from "maplibre-gl"
import maplibreWorker from "maplibre-gl/dist/maplibre-gl-worker.mjs?url"
import { Map } from "react-map-gl/maplibre"
import "maplibre-gl/dist/maplibre-gl.css"

import { ModeBadge } from "@/components/mode-badge"
import { Button } from "@/components/ui/button"
import { api, type Hub, type Mode, type Segment } from "@/lib/api"
import { cn } from "cn"

export type SegmentStyle = "plan" | "old" | "new" | "lane"
type RGB = [number, number, number]

interface NetworkMapProps {
  hubs: Hub[]
  layers: { segments: Segment[]; style: SegmentStyle; key?: string }[]
  /** a hub drawn as closed (pulsing), e.g. a port shut by a disruption */
  closedHub?: string
  highlightMode?: Mode | null
  /** animated shipment flows along the plan / new routes */
  animate?: boolean
  className?: string
}

// MapLibre finds its worker next to its own file, which Vite's dependency pre-bundling moves; point at it explicitly
setWorkerUrl(maplibreWorker)

// Free vector basemaps from OpenFreeMap (OpenStreetMap data): no API key, no usage limits
const STYLE = {
  light: "https://tiles.openfreemap.org/styles/positron",
  dark: "https://tiles.openfreemap.org/styles/dark",
}
const MODES: Mode[] = ["air", "sea", "road", "rail"]
const LOOP = 120 // animation clock length; each route runs 0..100 along its path
const dashes = new PathStyleExtension({ dash: true })

/** Resolve theme tokens (oklch CSS variables) to RGB for the WebGL layers. */
function readColors(): Record<string, RGB> {
  const canvas = document.createElement("canvas")
  canvas.width = canvas.height = 1
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!
  const css = getComputedStyle(document.documentElement)
  const rgb = (name: string): RGB => {
    ctx.clearRect(0, 0, 1, 1)
    ctx.fillStyle = css.getPropertyValue(name).trim() || "#888"
    ctx.fillRect(0, 0, 1, 1)
    const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data
    return [r, g, b]
  }
  return {
    air: rgb("--mode-air"),
    sea: rgb("--mode-sea"),
    road: rgb("--mode-road"),
    rail: rgb("--mode-rail"),
    fg: rgb("--foreground"),
    bg: rgb("--background"),
    muted: rgb("--muted-foreground"),
    primary: rgb("--primary"),
    destructive: rgb("--destructive"),
  }
}

function useAnimationClock(on: boolean): number {
  const [t, setT] = useState(0)
  useEffect(() => {
    if (!on || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return
    let raf = 0
    const tick = () => {
      setT((v) => (v + 0.6) % LOOP)
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [on])
  return t
}

/** Element size, plus whether it is on screen (animation pauses for maps scrolled out of view). */
function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  const [visible, setVisible] = useState(false)
  useEffect(() => {
    if (!ref.current) return
    const ro = new ResizeObserver(([e]) => setSize({ width: e.contentRect.width, height: e.contentRect.height }))
    const io = new IntersectionObserver(([e]) => setVisible(e.isIntersecting))
    ro.observe(ref.current)
    io.observe(ref.current)
    return () => {
      ro.disconnect()
      io.disconnect()
    }
  }, [])
  return [ref, size, visible] as const
}

interface Drawn extends Segment {
  path: [number, number][]
  style: SegmentStyle
  timestamps: number[]
}

/** World map of hubs and routes on their real paths. One map component for every section that shows the network. */
export function NetworkMap({ hubs, layers, closedHub, highlightMode, animate, className }: NetworkMapProps) {
  const { resolvedTheme } = useTheme()
  const dark = resolvedTheme === "dark"
  const colors = useMemo(readColors, [resolvedTheme])
  const geometry = useQuery({ queryKey: ["geometry"], queryFn: api.geometry, staleTime: Infinity })
  const [box, size, visible] = useSize<HTMLDivElement>()
  const [view, setView] = useState<{ longitude: number; latitude: number; zoom: number } | null>(null)
  const t = useAnimationClock(visible && (!!animate || !!closedHub))

  // fit every hub on screen once the container has a size
  useEffect(() => {
    if (!size.width || view || !hubs.length) return
    const lons = hubs.map((h) => h.lon),
      lats = hubs.map((h) => h.lat)
    const fit = new WebMercatorViewport({ width: size.width, height: size.height }).fitBounds(
      [
        [Math.min(...lons), Math.min(...lats)],
        [Math.max(...lons), Math.max(...lats)],
      ],
      { padding: 36 },
    )
    setView({ longitude: fit.longitude, latitude: fit.latitude, zoom: Math.max(0.4, fit.zoom) })
  }, [size, hubs, view])

  const at = useMemo(() => Object.fromEntries(hubs.map((h) => [h.hub, [h.lon, h.lat] as [number, number]])), [hubs])
  const drawn: Drawn[] = useMemo(
    () =>
      layers.flatMap(({ segments, style }) =>
        segments
          .filter((s) => at[s.from] && at[s.to])
          .map((s) => {
            const path = (geometry.data?.[`${s.from}|${s.to}|${s.mode}`] ?? [at[s.from], at[s.to]]) as [
              number,
              number,
            ][]
            return { ...s, style, path, timestamps: path.map((_, i) => (100 * i) / Math.max(1, path.length - 1)) }
          }),
      ),
    [layers, at, geometry.data],
  )

  const alpha = (s: Drawn) =>
    highlightMode && s.mode !== highlightMode ? 25 : s.style === "old" ? 150 : s.style === "lane" ? 110 : 220
  const deckLayers = [
    new PathLayer<Drawn, PathStyleExtensionProps<Drawn>>({
      id: "routes",
      data: drawn,
      getPath: (d) => d.path,
      widthUnits: "pixels",
      jointRounded: true,
      capRounded: true,
      wrapLongitude: true,
      pickable: true,
      autoHighlight: true,
      highlightColor: [...colors.fg, 90],
      getColor: (d) => [...(d.style === "old" ? colors.muted : colors[d.mode]), alpha(d)],
      getWidth: (d) => (d.style === "lane" ? 1.2 : 1.5 + Math.min(d.shipments, 25) / 3.5),
      getDashArray: (d) => (d.style === "old" ? [4, 3] : d.mode === "sea" ? [6, 2] : [0, 0]),
      dashJustified: true,
      extensions: [dashes],
      updateTriggers: { getColor: [highlightMode, resolvedTheme] },
    }),
    !!animate &&
      new TripsLayer<Drawn>({
        id: "flows",
        data: drawn.filter((d) => d.style !== "old" && d.style !== "lane"),
        getPath: (d) => d.path,
        getTimestamps: (d) => d.timestamps,
        getColor: (d) => colors[d.mode],
        currentTime: t,
        trailLength: 28,
        widthMinPixels: 3.5,
        capRounded: true,
        jointRounded: true,
        fadeTrail: true,
        wrapLongitude: true,
        updateTriggers: { getColor: [resolvedTheme] },
      }),
    !!closedHub &&
      !!at[closedHub] &&
      new ScatterplotLayer<[number, number]>({
        id: "closed-pulse",
        data: [at[closedHub]],
        getPosition: (d) => d,
        radiusUnits: "pixels",
        getRadius: 10 + 14 * Math.abs(Math.sin((t / LOOP) * Math.PI * 4)),
        getFillColor: [...colors.destructive, 70],
        stroked: true,
        getLineColor: colors.destructive,
        lineWidthMinPixels: 2,
        updateTriggers: { getRadius: t },
      }),
    new ScatterplotLayer<Hub>({
      id: "hubs",
      data: hubs,
      getPosition: (h) => [h.lon, h.lat],
      radiusUnits: "pixels",
      pickable: true,
      getRadius: (h) => (h.hub === closedHub ? 7 : h.role === "origin" ? 5.5 : h.role === "destination" ? 4.5 : 3.5),
      getFillColor: (h) =>
        h.hub === closedHub ? colors.destructive : h.role === "origin" ? colors.primary : colors.bg,
      stroked: true,
      getLineColor: colors.fg,
      lineWidthMinPixels: 1.5,
      updateTriggers: { getFillColor: [closedHub, resolvedTheme], getRadius: [closedHub] },
    }),
    (view?.zoom ?? 0) >= 2.2 &&
      new TextLayer<Hub>({
        id: "hub-labels",
        data: hubs,
        getPosition: (h) => [h.lon, h.lat],
        getText: (h) => h.hub,
        getSize: 11,
        getColor: colors.fg,
        getPixelOffset: [0, -14],
        fontWeight: 600,
        outlineWidth: 3,
        outlineColor: [...colors.bg, 230],
        fontSettings: { sdf: true },
        updateTriggers: { getColor: [resolvedTheme] },
      }),
  ].filter(Boolean)

  const tooltip = ({ object, layer }: PickingInfo) => {
    if (!object) return null
    if (layer?.id === "hubs") {
      const h = object as Hub
      return {
        text: `${h.hub} · ${h.city}, ${h.country}${h.port ? `\nPort: ${h.port}` : ""}${h.hub === closedHub ? "\nClosed" : ""}`,
      }
    }
    const s = object as Drawn
    const count = s.style === "lane" ? "" : ` · ${s.shipments} shipment${s.shipments === 1 ? "" : "s"}`
    return {
      text: `${s.from} → ${s.to} by ${s.mode}${count}${s.style === "old" ? " (old plan)" : ""}${s.mode === "road" ? "\nroad leg drawn straight" : ""}`,
    }
  }

  const zoom = (d: number) => view && setView({ ...view, zoom: Math.min(8, Math.max(0.4, view.zoom + d)) })

  return (
    <div ref={box} className={cn("relative h-[420px] w-full overflow-hidden rounded-lg bg-muted", className)}>
      {view && (
        <DeckGL
          viewState={view}
          onViewStateChange={({ viewState }) => setView(viewState as typeof view)}
          controller={{ scrollZoom: false, dragRotate: false, touchRotate: false }}
          layers={deckLayers}
          getTooltip={tooltip}
        >
          <Map mapStyle={dark ? STYLE.dark : STYLE.light} attributionControl={{ compact: true }} />
        </DeckGL>
      )}
      <div className="absolute top-3 right-3 flex flex-col gap-1">
        <Button size="icon-sm" variant="secondary" aria-label="Zoom in" onClick={() => zoom(0.75)}>
          <PlusIcon />
        </Button>
        <Button size="icon-sm" variant="secondary" aria-label="Zoom out" onClick={() => zoom(-0.75)}>
          <MinusIcon />
        </Button>
      </div>
      <div className="absolute top-3 left-3 flex flex-wrap gap-1 rounded-lg bg-background/85 p-1.5 backdrop-blur">
        {MODES.map((m) => (
          <ModeBadge key={m} mode={m} />
        ))}
      </div>
    </div>
  )
}
