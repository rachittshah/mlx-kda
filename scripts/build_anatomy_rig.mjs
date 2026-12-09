#!/usr/bin/env node
// Build Linear-style isometric Apple Silicon DRAM-cold metrology rig SVGs (dark & light)
// using the vendored anatomy iso-kit (scripts/_iso_kit.mjs).

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import * as k from "./_iso_kit.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const ASSETS = join(HERE, "..", "assets");
mkdirSync(ASSETS, { recursive: true });
const checkOnly = process.argv.includes("--check");

const WIDTH = 1120;
const HEIGHT = 560;

const PLATE = { x: -144, y: -96, w: 288, d: 192, r: 9 };
const PLATE_H = 12;
const FOOT_H = 5;

const RING_R = 66;
const N_SLOTS = 24;
const ACTIVE_SLOT = 5; // front-right slot under probe arm

// Probe post & dial gauge sitting inside the rear-left corner of the surface plate
const MAG = { x: -118, y: -72, w: 36, d: 34, r: 3 };
const MAG_H = 20;
const POST = [-100, -55];
const POST_TOP = 92;
const CLAMP_Z = 72;

const activeAngle = (2 * Math.PI * ACTIVE_SLOT) / N_SLOTS;
const TARGET = [Math.cos(activeAngle) * RING_R, Math.sin(activeAngle) * RING_R];
const DIAL_R = 16;
const DIAL_Z = 56;
const DIAL_H = 9;
const DIAL_TOP = DIAL_Z + DIAL_H;

const P = k.fitProjection(
  [
    ...k.boxCorners(PLATE, -PLATE_H - FOOT_H, 4),
    [POST[0], POST[1], POST_TOP + 6],
    [TARGET[0] + DIAL_R, TARGET[1] + DIAL_R, DIAL_TOP + 6],
  ],
  WIDTH,
  HEIGHT - 56,
  { pad: 44, azimuth: 41 },
);
P.origin[1] += 22;

const at = (pt) => k.iso(pt, P);
const S = (paths, style) => k.solidSvg(paths, style);
const L = (d, style) => k.lineSvg(d, style);
const D = (pts, style) => k.dotsSvg(pts, style);
const byDepth = (items, keyFn) =>
  [...items].sort((a, b) => k.depthOf(keyFn(a), P) - k.depthOf(keyFn(b), P));

function buildPlate() {
  const out = [`<path class="iso-halo" d="${k.haloOf(PLATE, -PLATE_H - FOOT_H, PLATE_H, P)}"/>`];
  for (const [x, y] of byDepth(k.corners(PLATE, 24), ([cx, cy]) => [cx, cy, 0])) {
    out.push(S(k.cylinder(x, y, 7.5, -PLATE_H - FOOT_H, 1.8, P, 28), { tone: "lo" }));
    out.push(S(k.cylinder(x, y, 5.6, -PLATE_H - FOOT_H + 1.8, FOOT_H - 1.8, P, 28), { tone: "mid" }));
  }
  out.push(S(k.slabOf(PLATE, -PLATE_H, PLATE_H, P, 8, 1.6), { tone: "mid" }));
  out.push(L(k.planOutline(k.insetPlan(PLATE, 5.5), 0, P), { tone: "lo" }));

  const screws = k.corners(PLATE, 11);
  out.push(L(screws.map(([x, y]) => k.ring(x, y, 2.3, 0, P, 16)).join(""), { tone: "lo" }));
  out.push(D(screws.map(([x, y]) => at([x, y, 0])), { size: 0.55 }));

  // Precision ruler strip along front edge (+y)
  const strip = { x: -124, y: PLATE.y + PLATE.d - 16, w: 154, d: 7.5, r: 1.2 };
  out.push(S(k.slabOf(strip, 0, 0.7, P, 3), { tone: "lo", crease: "none" }));
  const ticks = k.topTicks(strip.x + 4, strip.x + strip.w - 4, 4, 5, strip.y + 0.9, 0.7, [2.2, 4.0], P);
  out.push(L(ticks.minor, { tone: "lo" }), L(ticks.major, { tone: "mid" }));

  // Machined circular DRAM carousel track rings & radial index ticks on plate floor
  out.push(L(k.ring(0, 0, RING_R - 8, 0.1, P, 72), { tone: "lo" }));
  out.push(L(k.ring(0, 0, RING_R + 8, 0.1, P, 72), { tone: "lo" }));
  const rTicks = k.radialTicks(0, 0, RING_R - 8.5, 48, 4, 0.1, [1.8, 3.4], P);
  out.push(L(rTicks.minor, { tone: "faint" }), L(rTicks.major, { tone: "lo" }));
  return out.join("");
}

function buildSocPackage() {
  const items = [];
  // ZIF carrier frame & substrate
  const carrier = { x: -41, y: -41, w: 82, d: 82, r: 4 };
  const substrate = { x: -35, y: -35, w: 70, d: 70, r: 2.5 };
  const out = [];
  out.push(S(k.slabOf(carrier, 0, 3.2, P, 5, 0.6), { tone: "mid" }));
  out.push(L(k.planOutline(k.insetPlan(carrier, 2.5), 3.2, P), { tone: "faint" }));
  out.push(S(k.slabOf(substrate, 3.2, 2.8, P, 4, 0.5), { tone: "mid" }));
  const pins = k.corners(carrier, 5);
  out.push(D(pins.map(([x, y]) => at([x, y, 3.2])), { size: 0.5, tone: "hi" }));

  // 32 GPU compute cores (4 x 8 grid on left 2/3 of die) + 36 MB SLC slab + 2 Unified LPDDR5X stacks
  for (let ix = 0; ix < 4; ix++) {
    for (let iy = 0; iy < 8; iy++) {
      const plan = { x: -31 + ix * 10.2, y: -30.5 + iy * 7.7, w: 8.6, d: 6.2, r: 0.8 };
      items.push({
        pos: [plan.x + plan.w / 2, plan.y + plan.d / 2, 6.0],
        svg:
          S(k.slabOf(plan, 6.0, 2.4, P, 3, 0.35), { tone: "hi", crease: "lo" }) +
          L(k.planOutline(k.insetPlan(plan, 1.3), 8.4, P, 2), { tone: "faint" }),
      });
    }
  }

  // 36 MB System Level Cache block (raised distinct height + engraved label)
  const slc = { x: 12.5, y: -30.5, w: 18.5, d: 35.0, r: 1.4 };
  items.push({
    pos: [slc.x + slc.w / 2, slc.y + slc.d / 2, 6.0],
    svg:
      S(k.slabOf(slc, 6.0, 4.8, P, 4, 0.55), { tone: "hi", crease: "mid" }) +
      L(k.planOutline(k.insetPlan(slc, 2.0), 10.8, P, 3), { tone: "lo" }) +
      k.faceTextSvg(k.topMatrix([slc.x + slc.w / 2, slc.y + slc.d / 2], 10.85, P, "y"), "36MB SLC", {
        size: 3.1,
        tone: "hi",
        anchor: "middle",
      }),
  });

  // Two Unified Memory packages beside SLC
  for (const [idx, y0] of [[0, 7.0], [1, 19.5]]) {
    const dram = { x: 12.5, y: y0, w: 18.5, d: 10.8, r: 1.2 };
    items.push({
      pos: [dram.x + dram.w / 2, dram.y + dram.d / 2, 6.0],
      svg:
        S(k.slabOf(dram, 6.0, 3.4, P, 3, 0.45), { tone: "mid", crease: "lo" }) +
        L(k.planOutline(k.insetPlan(dram, 1.8), 9.4, P, 2), { tone: "faint" }) +
        k.faceTextSvg(k.topMatrix([dram.x + dram.w / 2, dram.y + dram.d / 2], 9.45, P, "x"), idx === 0 ? "DRAM A" : "DRAM B", {
          size: 2.5,
          tone: "lo",
          anchor: "middle",
        }),
    });
  }

  for (const it of byDepth(items, (x) => x.pos)) {
    out.push(it.svg);
  }
  return out.join("");
}

function buildGateManifold() {
  // Front-right 5-gate status manifold block with 5 precision turrets
  const box = { x: 46, y: 74, w: 82, d: 15, r: 2.2 };
  const out = [];
  out.push(S(k.slabOf(box, 0, 5.2, P, 4, 0.6), { tone: "mid" }));
  out.push(L(k.planOutline(k.insetPlan(box, 2.0), 5.2, P), { tone: "faint" }));
  for (let g = 0; g < 5; g++) {
    const gx = box.x + 11 + g * 15;
    const gy = box.y + 7.5;
    out.push(S(k.cylinder(gx, gy, 3.2, 5.2, 2.2, P, 22), { tone: "hi" }));
    out.push(L(k.ring(gx, gy, 2.0, 7.45, P, 18), { tone: "green" }));
    out.push(D([at([gx, gy, 7.45])], { size: 0.7, tone: "hi" }));
  }
  return out.join("");
}

function buildRingAndFixture() {
  // Assemble all 24 carousel cartridges + magnetic post + gantry arm + plunger + dial in true depth order
  const scene = [];

  for (let i = 0; i < N_SLOTS; i++) {
    const ang = (2 * Math.PI * i) / N_SLOTS;
    const cx = Math.cos(ang) * RING_R;
    const cy = Math.sin(ang) * RING_R;
    const isLit = i === ACTIVE_SLOT;
    const block = { x: cx - 4.8, y: cy - 4.8, w: 9.6, d: 9.6, r: 1.4 };
    const h = isLit ? 6.2 : 4.4;
    let svg = S(k.slabOf(block, 0.2, h, P, 3, 0.5), {
      tone: isLit ? "hi" : "mid",
      lit: isLit,
      crease: isLit ? "hi" : "lo",
    });
    svg += L(k.planOutline(k.insetPlan(block, 1.8), 0.2 + h, P, 2), { tone: isLit ? "hi" : "faint" });
    scene.push({ pos: [cx, cy, h / 2], svg });
  }

  // Magnetic base & knurled lock knob at rear-left
  const knob = [MAG.x + 25, MAG.y + 23];
  const magSvg = [
    S(k.slabOf(MAG, 0, 10, P, 5, 0.8), { tone: "mid" }),
    S(k.slabOf(k.insetPlan(MAG, 0.8), 10, MAG_H - 10, P, 5, 0.8), { tone: "mid" }),
    L(k.planOutline(k.insetPlan(MAG, 2.8), MAG_H, P), { tone: "faint" }),
    S(k.cylinder(knob[0], knob[1], 5.2, MAG_H, 3.8, P, 28), { tone: "mid" }),
    L(k.knurl(knob[0], knob[1], 5.2, MAG_H, MAG_H + 3.8, 30, P), { tone: "lo" }),
    D([at([knob[0], knob[1], MAG_H + 3.8])], { size: 0.5, tone: "hi" }),
    S(k.cylinder(POST[0], POST[1], 4.8, MAG_H, 3.6, P, 24), { tone: "mid" }),
    S(k.cylinder(POST[0], POST[1], 3.1, MAG_H + 3.6, CLAMP_Z - 4 - (MAG_H + 3.6), P, 24), {
      tone: "mid",
      crease: "none",
    }),
    L([40, 56].map((z) => k.sideArc(POST[0], POST[1], 3.1, z, P, 14)).join(""), { tone: "faint" }),
    S(k.slabOf({ x: POST[0] - 6.5, y: POST[1] - 6.5, w: 13, d: 13, r: 2.2 }, CLAMP_Z - 4, 11, P, 4, 0.6), {
      tone: "mid",
    }),
    S(k.cylinder(POST[0], POST[1], 3.1, CLAMP_Z + 7, POST_TOP - (CLAMP_Z + 7), P, 24), {
      tone: "mid",
      crease: "none",
    }),
    S(k.cylinder(POST[0], POST[1], 3.7, POST_TOP, 2.0, P, 24), { tone: "mid" }),
  ].join("");
  scene.push({ pos: [POST[0], POST[1], 30], svg: magSvg });

  const sorted = byDepth(scene, (x) => x.pos).map((x) => x.svg);

  // Overhead horizontal boom arm from POST clamp to TARGET (drawn above lower solids)
  // Two orthogonal machined rails (along X then along Y) so every solid is axis-aligned & crisp
  const armX = {
    x: POST[0] + 6.5,
    y: POST[1] - 2.8,
    w: TARGET[0] - (POST[0] + 6.5) + 2.8,
    d: 5.6,
    r: 1.5,
  };
  const armY = {
    x: TARGET[0] - 2.8,
    y: POST[1] + 2.8,
    w: 5.6,
    d: TARGET[1] - DIAL_R - (POST[1] + 2.8) + 2,
    r: 1.5,
  };
  sorted.push(S(k.slabOf(armX, CLAMP_Z, 4.2, P, 4, 0.5), { tone: "mid" }));
  sorted.push(S(k.slabOf(armY, CLAMP_Z, 4.2, P, 4, 0.5), { tone: "mid" }));
  sorted.push(D([at([armX.x + 5, POST[1], CLAMP_Z + 4.2]), at([TARGET[0], POST[1], CLAMP_Z + 4.2])], { size: 0.45 }));

  // Vertical lit plunger tip touching active DRAM ring slot + dial indicator head
  const [tx, ty] = TARGET;
  sorted.push(S(k.cylinder(tx, ty, 2.5, 6.4, 2.6, P, 20), { tone: "hi", lit: true }));
  sorted.push(S(k.cylinder(tx, ty, 1.35, 9.0, DIAL_Z - 9.0, P, 16), { tone: "hi", crease: "none", lit: true }));
  sorted.push(S(k.slabOf({ x: tx - 3.5, y: ty - DIAL_R - 4, w: 7, d: 7, r: 1.4 }, DIAL_Z + 2, CLAMP_Z - DIAL_Z - 2, P, 3, 0.4), { tone: "mid" }));
  sorted.push(S(k.cylinder(tx, ty, DIAL_R, DIAL_Z, DIAL_H, P, 56, 0.8), { tone: "hi", crease: "lo" }));
  sorted.push(L(k.knurl(tx, ty, DIAL_R, DIAL_TOP - 3.0, DIAL_TOP, 72, P, 0.3), { tone: "lo" }));
  sorted.push(L(k.ring(tx, ty, DIAL_R - 2.0, DIAL_TOP, P, 56), { tone: "lo" }));
  const dTicks = k.radialTicks(tx, ty, DIAL_R - 2.6, 40, 5, DIAL_TOP, [1.2, 2.6], P);
  sorted.push(L(dTicks.minor, { tone: "lo" }), L(dTicks.major, { tone: "mid" }));
  sorted.push(L(k.ring(tx, ty, 1.5, DIAL_TOP, P, 16), { tone: "mid" }));
  const needleAng = 0.68 * Math.PI * 2;
  const needleD = k.lineOnTop(
    [tx - Math.sin(needleAng) * 3.0, ty + Math.cos(needleAng) * 3.0],
    [tx + Math.sin(needleAng) * (DIAL_R - 3.6), ty - Math.cos(needleAng) * (DIAL_R - 3.6)],
    DIAL_TOP + 0.2,
    P,
  );
  sorted.push(`<path class="iso-line" data-tone="lit" d="${needleD}" style="stroke-width:1.25"/>`);

  return sorted.join("");
}

function buildFramedRig(theme) {
  const dark = theme === "dark";
  const cardBg = dark ? "#0d1117" : "#ffffff";
  const plateBg = dark ? "#11151c" : "#fbfbfa";
  const border = dark ? "#262c36" : "#d0d7de";
  const fg = dark ? "#e6edf3" : "#1f2328";
  const muted = dark ? "#7d8590" : "#656d76";
  const green = dark ? "#3fb950" : "#1a7f37";

  const chrome = [
    `<rect x="0" y="0" width="${WIDTH}" height="${HEIGHT}" fill="${cardBg}"/>`,
    `<rect x="1" y="1" width="${WIDTH - 2}" height="${HEIGHT - 2}" rx="10" fill="${plateBg}" stroke="${border}" stroke-width="1"/>`,
    `<text x="26" y="32" fill="${fg}" font-family="ui-monospace,'SF Mono',Menlo,Consolas,monospace" font-size="11" letter-spacing="0.06em">FIG 1  ·  APPLE M4 MAX DRAM-COLD METROLOGY RIG</text>`,
    `<text x="${WIDTH - 26}" y="32" fill="${muted}" font-family="ui-monospace,'SF Mono',Menlo,Consolas,monospace" font-size="11" letter-spacing="0.08em" text-anchor="end">32 GPU CORES  ·  36 MB SLC  ·  24 x 8 MIB RING</text>`,
    `<text x="26" y="${HEIGHT - 22}" fill="${muted}" font-family="ui-monospace,'SF Mono',Menlo,Consolas,monospace" font-size="11" letter-spacing="0.08em">ROTATING 192 MIB BUFFER CAROUSEL BYPASSES WARM SLC CACHE</text>`,
    `<circle cx="${WIDTH - 278}" cy="${HEIGHT - 26}" r="3.5" fill="${green}"/>`,
    `<text x="${WIDTH - 26}" y="${HEIGHT - 22}" fill="${fg}" font-family="ui-monospace,'SF Mono',Menlo,Consolas,monospace" font-size="11" letter-spacing="0.04em" text-anchor="end">5/5 GATES PASS  ·  2.50 US GPU FLOOR</text>`,
  ];

  const body = [...chrome, buildPlate(), buildSocPackage(), buildRingAndFixture(), buildGateManifold()];
  return (
    k.figureSvg({
      width: WIDTH,
      height: HEIGHT,
      standalone: theme,
      label:
        "Precision isometric metrology rig showing a decapped 32-core Apple M4 Max package with its 36 MB SLC slab surrounded by a 24-slot 192 MiB rotating DRAM buffer carousel, overhead dial indicator probe landing on the active DRAM buffer slot, and five green verification gate turrets.",
      body,
    }) + "\n"
  );
}

let stale = false;
for (const theme of ["dark", "light"]) {
  const name = `rig-anatomy-${theme}.svg`;
  const target = join(ASSETS, name);
  const svg = buildFramedRig(theme);
  if (checkOnly) {
    let cur = "";
    try {
      cur = (await import("node:fs")).readFileSync(target, "utf8");
    } catch (_) {}
    if (cur !== svg) {
      console.error(`stale: assets/${name}`);
      stale = true;
    }
  } else {
    writeFileSync(target, svg, "utf8");
    console.log(`wrote assets/${name} (${svg.length.toLocaleString()} bytes)`);
  }
}
if (stale) process.exit(1);
