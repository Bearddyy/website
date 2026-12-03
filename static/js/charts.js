/* DOS text-mode textures for the benchmark bar charts.
 *
 * plotly.js has no pattern fills, so the bars are painted after the fact:
 * each chart's own SVG gets a <defs> holding two patterns and every bar path
 * is switched over to one of them with an inline style (inline styles win
 * over the fill attribute plotly sets).
 *
 *   filled    -- the value bar in --fg white, cut into blocks by background
 *                coloured gutters, i.e. the █ run of a memory check bar
 *   unfilled  -- the track behind it, the 25% dot grid of ░ LIGHT SHADE
 *
 * The block tile is measured off the value axis instead of being a fixed
 * number of pixels: one tile per axis tick, split into whole blocks. Bars
 * start at the axis origin, so the gutters then land on the gridlines and
 * every notch boundary stands for a number the axis actually shows, at any
 * chart width.
 *
 * Colours come from the CSS custom properties in main.css so there is still
 * one source of truth for the palette. Trace order is fixed by
 * make_bench_fig() in website.py: the track trace is named TRACK_NAME and is
 * drawn first, so the value bar sits on top of it.
 */
(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const TRACK_NAME = "dos-track";

  /* One tick is cut into the number of blocks nearest to TARGET_BLOCK, but
     never into slivers, and never below MIN_BLOCK per block. */
  const TARGET_BLOCK = 26;
  const MIN_BLOCK = 6;
  const GAP = 1.6; /* gutter between two blocks */
  const FALLBACK_BLOCK = 10; /* before the first gridline exists to measure */

  /* ░ LIGHT SHADE: one dot per 2x2 cells of a 4px grid, dotty enough to read
     as texture rather than as a pale fill. */
  const SHADE_TILE = 4;
  const SHADE_DOT = 1.2;
  const SHADE_ALPHA = "55%";

  const rootStyle = getComputedStyle(document.documentElement);
  const cssVar = (name, fallback) =>
    (rootStyle.getPropertyValue(name) || fallback).trim();

  const FILL_INK = cssVar("--fg", "#ffffff");
  const SHADE_INK = `color-mix(in srgb, ${cssVar("--fg", "#ffffff")} ${SHADE_ALPHA}, transparent)`;

  let lastId = 0;

  function svgEl(name, attrs) {
    const node = document.createElementNS(SVG_NS, name);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    return node;
  }

  /** Pixel width of one value-axis tick, read off the drawn gridlines. Their
      position lives in a transform, so measure the boxes rather than the
      path data. */
  function tickPixels(gd) {
    const lines = Array.from(gd.querySelectorAll("path.xgrid"));
    if (lines.length < 2) {
      return 0;
    }
    const first = lines[0].getBoundingClientRect().left;
    for (const line of lines.slice(1)) {
      const gap = Math.abs(line.getBoundingClientRect().left - first);
      if (gap > 1) {
        return gap;
      }
    }
    return 0;
  }

  /** Block width for this chart: a whole number of blocks per tick. */
  function blockWidth(gd) {
    const tick = tickPixels(gd);
    if (tick <= 0) {
      return FALLBACK_BLOCK;
    }
    const parts = Math.min(
      Math.max(Math.round(tick / TARGET_BLOCK), 1),
      Math.max(Math.floor(tick / MIN_BLOCK), 1),
    );
    return tick / parts;
  }

  /** Build (once) the pattern defs for one plotly SVG. */
  function dosPatterns(gd) {
    /* the bars live in the plot's main svg, nested inside .plot-container */
    const svg = gd.querySelector("svg.main-svg");
    if (!svg) {
      return null;
    }
    let defs = svg.querySelector("defs[data-dos]");
    if (!defs) {
      /* one set of ids per chart: they have to be unique in the document */
      lastId += 1;
      defs = svgEl("defs", { "data-dos": String(lastId) });

      const blocks = svgEl("pattern", {
        id: `dos-block-${lastId}`,
        "data-dos-block": "",
        patternUnits: "userSpaceOnUse",
        width: FALLBACK_BLOCK,
        height: SHADE_TILE,
      });
      blocks.appendChild(
        svgEl("rect", {
          x: 0,
          y: 0,
          width: FALLBACK_BLOCK - GAP,
          height: SHADE_TILE,
          fill: FILL_INK,
        }),
      );

      const shade = svgEl("pattern", {
        id: `dos-shade-${lastId}`,
        patternUnits: "userSpaceOnUse",
        width: SHADE_TILE,
        height: SHADE_TILE,
      });
      [[0, 0], [2, 0], [0, 2], [2, 2]].forEach(([x, y]) =>
        shade.appendChild(
          svgEl("rect", {
            x,
            y,
            width: SHADE_DOT,
            height: SHADE_DOT,
            fill: SHADE_INK,
          }),
        ),
      );

      defs.append(blocks, shade);
      svg.appendChild(defs);
    }
    const key = defs.getAttribute("data-dos");
    return {
      fill: `url(#dos-block-${key})`,
      track: `url(#dos-shade-${key})`,
      blocks: defs.querySelector("pattern[data-dos-block]"),
      block: defs.querySelector("pattern[data-dos-block] rect"),
    };
  }

  /** Paint every bar of a chart with its texture. Idempotent, and cheap
      enough to run again after each plotly redraw (resize, restyle). */
  function paint(gd) {
    const dos = dosPatterns(gd);
    if (!dos) {
      return;
    }
    const width = blockWidth(gd);
    dos.blocks.setAttribute("width", width);
    dos.block.setAttribute("width", Math.max(width - Math.min(GAP, width * 0.25), 0.5));
    /* plotly 4 nests bars as g.trace.bars > g.points > g.point > path and
       puts the fill in an inline style, which this overwrites; older builds
       used g.tracebars.traceN and carry the trace index in the class name. */
    gd.querySelectorAll("g.tracebars, g.trace.bars").forEach((group, position) => {
      const numbered = /trace(\d+)/.exec(group.getAttribute("class") || "");
      const index = numbered ? Number(numbered[1]) : position;
      const trace = gd.data && index < gd.data.length ? gd.data[index] : null;
      const isTrack = Boolean(trace) && trace.name === TRACK_NAME;
      group.querySelectorAll("path").forEach((bar) => {
        bar.style.fill = isTrack ? dos.track : dos.fill;
      });
    });
  }

  /* plotly's own embed script renders on DOMContentLoaded, which fires after
     this deferred script runs, so the hook is installed both by delegation
     and per plot as soon as one has actually rendered. */
  function hook(gd) {
    if (gd.dataset.dosHooked || typeof gd.on !== "function") {
      return;
    }
    gd.dataset.dosHooked = "1";
    gd.on("plotly_afterplot", () => paint(gd));
  }

  function paintAll() {
    document.querySelectorAll(".js-plotly-plot").forEach((gd) => {
      hook(gd);
      paint(gd);
    });
  }

  document.addEventListener("plotly_afterplot", (event) => {
    const gd = event.target;
    if (gd.classList && gd.classList.contains("js-plotly-plot")) {
      hook(gd);
      paint(gd);
    }
  });

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", paintAll);
  } else {
    paintAll();
  }
})();
