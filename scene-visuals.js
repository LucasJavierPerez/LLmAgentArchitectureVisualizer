/* ============================================================================
   scene-visuals.js
   3D visuals, shaders, post-processing and neural-graph rendering for the
   immersive dark-blue "AI Architecture" space explorer.

   Public API:
     createSpaceVisuals({ canvas, labelsLayer, nodes, edges, flowColors, onSelectNode })
       -> { renderer, scene, camera, composer, bubbleEntries, flowEdgeEntries,
            pickTargets, mcpZoneGroup, setStepVisuals, updateVisuals,
            updateLabels, renderFrame, resize, ...extras }

   Visual language:
     - Solar-system scale: Core at the origin, 5 layers + user on planetary orbits,
       external MCP "frontier station" far out; 5 luminous orbit rings (r = 9.1 .. 20).
     - Protocol edges are volumetric GPU Bezier tubes (see TUBE_VERTEX / TUBE_FRAGMENT):
       active (r 0.16 + halo) > visited (0.085) > idle (0.05), with bands and 3D arrowheads
       flowing strictly from -> to, plus floating IDA / VUELTA tags on active edges.
     - flowEdgeEntries.get(id) = { edge, curve (live QuadraticBezierCurve3), line (Group), ... }

   Physics integration contract (physics-flight.js):
     bubbleEntries.get(id) = { node, group, shell, shellUniforms, innerObj,
                               anchor, seed, tag, targetOpacity, targetActive }
     - Physics owns `group.position` for dynamic nodes.
     - Physics may set `shellUniforms.uPulse.value = 1` (decays in updateVisuals).
   ============================================================================ */
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

/* ----------------------------------------------------------------------------
   Palette + math helpers
   ---------------------------------------------------------------------------- */
const COLORS = {
  void: 0x040814,
  midnight: 0x0b1836,
  ocean: 0x102a5c,
  cyan: 0x38bdf8,
  cobalt: 0x3b82f6,
  emerald: 0x34d399,
  amber: 0xf59e0b,
  violet: 0xa78bfa,
  ice: 0xe0f2fe,
  sky: 0x7dd3fc,
  indigo: 0x818cf8,
};

const TAU = Math.PI * 2;
const { clamp, lerp, smoothstep } = THREE.MathUtils;
const damp = (cur, target, rate, dt) => cur + (target - cur) * (1 - Math.exp(-rate * dt));

/** HDR-capable color: values > 1 feed the bloom pass. */
const hdr = (hex, k = 1) => new THREE.Color(hex).multiplyScalar(k);

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function escapeHtml(s) {
  return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/* ----------------------------------------------------------------------------
   GLSL
   `toOut` compensates for the HDR composer path: ShaderMaterials write raw
   "sRGB-looking" values, but the OutputPass applies sRGB encoding afterwards,
   so in composer mode they are linearised first (uLinearOut = 1). In direct
   render fallback uLinearOut = 0 and the raw values go straight to the canvas.
   ---------------------------------------------------------------------------- */
const GLSL_OUT = /* glsl */ `
  uniform float uLinearOut;
  vec3 toOut(vec3 c) { return mix(c, pow(max(c, vec3(0.0)), vec3(2.2)), uLinearOut); }
`;

const SKY_VERTEX = /* glsl */ `
  varying vec3 vDir;
  void main() {
    vDir = normalize(position);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const SKY_FRAGMENT = /* glsl */ `
  uniform float uTime;
  varying vec3 vDir;
  ${GLSL_OUT}

  float hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
  }
  float noise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(mix(hash(i + vec3(0.0, 0.0, 0.0)), hash(i + vec3(1.0, 0.0, 0.0)), f.x),
          mix(hash(i + vec3(0.0, 1.0, 0.0)), hash(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
      mix(mix(hash(i + vec3(0.0, 0.0, 1.0)), hash(i + vec3(1.0, 0.0, 1.0)), f.x),
          mix(hash(i + vec3(0.0, 1.0, 1.0)), hash(i + vec3(1.0, 1.0, 1.0)), f.x), f.y),
      f.z);
  }
  float fbm(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 5; i++) {
      v += a * noise(p);
      p = p * 2.03 + vec3(0.035 * uTime, -0.022 * uTime, 0.018 * uTime);
      a *= 0.5;
    }
    return v;
  }

  void main() {
    vec3 d = normalize(vDir);

    // Domain-warped volumetric cloud density (slowly drifting)
    vec3 warp = vec3(fbm(d * 1.5 + vec3(3.1, 0.0, 0.0)), fbm(d * 1.5 + vec3(0.0, 7.7, 0.0)), fbm(d * 1.5 + vec3(0.0, 0.0, 1.3)));
    vec3 q = d * 2.2 + (warp - 0.5) * 1.15;
    float n1 = fbm(q);
    float n2 = fbm(q * 2.1 + vec3(4.0, -2.0, 1.0));

    float band = exp(-pow(d.y * 1.7 + (n1 - 0.5) * 0.95, 2.0));
    float lane = exp(-pow(d.y * 3.0 + (n2 - 0.5) * 0.9 + 0.12, 2.0));

    vec3 deepVoid = vec3(0.016, 0.031, 0.078);   // #040814
    vec3 midnight = vec3(0.043, 0.094, 0.212);   // #0b1836
    vec3 ocean    = vec3(0.063, 0.165, 0.361);   // #102a5c
    vec3 cobalt   = vec3(0.080, 0.200, 0.520);
    vec3 cyan     = vec3(0.060, 0.330, 0.540);
    vec3 violet   = vec3(0.150, 0.100, 0.380);

    vec3 col = deepVoid;
    col = mix(col, midnight, smoothstep(0.20, 0.80, n1));
    col = mix(col, ocean, band * smoothstep(0.32, 0.85, n2) * 0.85);
    col += cobalt * pow(max(n2 - 0.50, 0.0), 1.8) * band * 1.0;
    col += cyan * pow(max(n1 - 0.58, 0.0), 2.0) * band * 1.15;
    col += violet * pow(max(n1 - 0.62, 0.0), 2.0) * 0.55;
    col *= 1.0 - lane * 0.38 * smoothstep(0.40, 0.72, n1);

    gl_FragColor = vec4(toOut(col), 1.0);
  }
`;

const STAR_VERTEX = /* glsl */ `
  uniform float uTime;
  uniform float uPx;
  attribute float aSize;
  attribute float aPhase;
  attribute vec3 aColor;
  varying vec3 vCol;
  varying float vTw;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float tw = 0.78 + 0.22 * sin(uTime * (0.8 + aPhase * 1.7) + aPhase * 40.0);
    vTw = tw;
    vCol = aColor;
    gl_PointSize = aSize * uPx * (0.85 + 0.3 * tw);
  }
`;

const STAR_FRAGMENT = /* glsl */ `
  varying vec3 vCol;
  varying float vTw;
  ${GLSL_OUT}
  void main() {
    float d = length(gl_PointCoord - 0.5) * 2.0;
    if (d > 1.0) discard;
    float a = 1.0 - smoothstep(0.0, 1.0, d);
    a *= a;
    float core = 1.0 - smoothstep(0.0, 0.38, d);
    vec3 col = vCol * (0.55 + core * 1.5) * vTw;
    gl_FragColor = vec4(toOut(col), a);
  }
`;

const DUST_VERTEX = /* glsl */ `
  uniform float uViewScale;
  attribute float aSize;
  attribute float aPhase;
  attribute vec3 aColor;
  uniform float uTime;
  varying vec3 vCol;
  varying float vA;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = clamp(aSize * uViewScale / max(-mv.z, 1.0), 2.0, 96.0);
    vA = 0.55 + 0.45 * sin(uTime * 0.25 + aPhase * 12.0);
    vCol = aColor;
  }
`;

const DUST_FRAGMENT = /* glsl */ `
  varying vec3 vCol;
  varying float vA;
  ${GLSL_OUT}
  void main() {
    float d = length(gl_PointCoord - 0.5) * 2.0;
    float a = pow(clamp(1.0 - d, 0.0, 1.0), 2.4) * 0.07 * vA;
    gl_FragColor = vec4(toOut(vCol), a);
  }
`;

const BUBBLE_VERTEX = /* glsl */ `
  uniform float uTime;
  uniform float uSeed;
  uniform float uPulse;
  varying vec3 vNormal;
  varying vec3 vViewDir;
  varying float vWave;
  varying float vRipple;

  void main() {
    vec3 n = normalize(position);

    // Organic membrane wobble
    float w = sin(n.x * 3.2 + uTime * 1.1 + uSeed) * cos(n.y * 3.1 - uTime * 0.9 + uSeed) * 0.034
            + sin(n.z * 4.6 + n.x * 2.3 + uTime * 0.7 + uSeed * 1.7) * 0.016;

    // Shockwave: a ring sweeps pole-to-pole as uPulse decays from 1 to 0
    float front = -1.25 + 2.5 * uPulse;
    float dy = n.y - front;
    float amp = min(1.0, uPulse * 1.5);
    float ripple = sin(dy * 15.0) * exp(-dy * dy * 9.0) * amp;
    float swell = uPulse * uPulse * 0.03;

    vec3 displaced = position + n * (w + ripple * 0.075 + swell);
    vec4 mv = modelViewMatrix * vec4(displaced, 1.0);
    vNormal = normalize(normalMatrix * n);
    vViewDir = normalize(-mv.xyz);
    vWave = w;
    vRipple = ripple;
    gl_Position = projectionMatrix * mv;
  }
`;

const BUBBLE_FRAGMENT = /* glsl */ `
  uniform float uTime;
  uniform float uSeed;
  uniform float uOpacity;
  uniform float uActive;
  uniform float uCore;
  uniform float uPulse;
  uniform vec3 uTint;
  varying vec3 vNormal;
  varying vec3 vViewDir;
  varying float vWave;
  varying float vRipple;
  ${GLSL_OUT}

  void main() {
    vec3 n = normalize(vNormal);
    vec3 v = normalize(vViewDir);
    float facing = clamp(dot(n, v), 0.0, 1.0);
    float fresnel = pow(1.0 - facing, 2.15);

    // Iridescent thin-film rim: cyan <-> cobalt <-> indigo <-> mint drift
    vec3 cCyan = vec3(0.22, 0.74, 0.97);
    vec3 cCobalt = vec3(0.23, 0.51, 0.96);
    vec3 cIndigo = vec3(0.50, 0.52, 0.98);
    vec3 cMint = vec3(0.20, 0.83, 0.60);
    float s1 = 0.5 + 0.5 * sin(fresnel * 5.0 + vWave * 18.0 + uTime * 0.65 + uSeed);
    float s2 = 0.5 + 0.5 * sin(fresnel * 3.0 - uTime * 0.4 + uSeed * 1.9 + vRipple * 4.0);
    vec3 iri = mix(mix(cCyan, cCobalt, s1), mix(cIndigo, cMint, s2), 0.38);
    vec3 rimCol = mix(iri, uTint, 0.58 + uActive * 0.25);

    // Dual glossy specular highlights
    vec3 l1 = normalize(vec3(-0.5, 0.68, 0.62));
    vec3 l2 = normalize(vec3(0.55, -0.35, 0.55));
    float spec1 = pow(max(dot(reflect(-l1, n), v), 0.0), 42.0);
    float spec2 = pow(max(dot(reflect(-l2, n), v), 0.0), 22.0) * 0.35;

    vec3 coreFill = mix(vec3(0.03, 0.07, 0.19), uTint * 0.34, 0.30 + uActive * 0.3);
    vec3 col = mix(coreFill, rimCol, smoothstep(0.06, 0.88, fresnel));

    float film = 0.5 + 0.5 * sin(fresnel * 18.0 + uTime * 0.8 + uSeed);
    col += iri * film * fresnel * 0.22;
    col += vec3(0.88, 0.96, 1.0) * (spec1 * 0.95 + spec2);
    col += uTint * uActive * fresnel * 0.6;
    col += uTint * abs(vRipple) * 0.55 * uPulse;

    float baseAlpha = mix(0.11, 0.035, uCore);
    float alpha = (baseAlpha + fresnel * (0.72 + uActive * 0.22) + spec1 * 0.75 + abs(vRipple) * 0.4) * uOpacity;
    gl_FragColor = vec4(toOut(col), clamp(alpha, 0.0, 0.96));
  }
`;

const GLOW_POINTS_VERTEX = /* glsl */ `
  uniform float uViewScale;
  attribute float aSize;
  attribute float aAlpha;
  attribute vec3 aColor;
  varying vec3 vCol;
  varying float vA;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = clamp(aSize * uViewScale / max(-mv.z, 0.1), 1.0, 128.0);
    vA = aAlpha;
    vCol = aColor;
  }
`;

const GLOW_POINTS_FRAGMENT = /* glsl */ `
  varying vec3 vCol;
  varying float vA;
  ${GLSL_OUT}
  void main() {
    float d = length(gl_PointCoord - 0.5) * 2.0;
    float g = exp(-d * d * 3.2) * (1.0 - smoothstep(0.82, 1.0, d));
    gl_FragColor = vec4(toOut(vCol), g * vA);
  }
`;

/* ----------------------------------------------------------------------------
   Volumetric conduits ("tubes"): ONE shared parameterised cylinder mesh
   (position.x = t along the curve, position.y = radial angle theta). The vertex
   shader evaluates the live quadratic Bezier (uP0, uP1, uP2), its tangent frame
   and uRadius on the GPU every frame, so Rapier-driven bubbles move the tubes
   with zero per-frame geometry allocation.
   uType: 0 input (smooth forward stream) | 1 output (crisp return pulses)
          2 mcp (segmented JSON-RPC bands) | 3 telemetry (dotted pulses)
          4 structural synapse (travelling shimmer)
   Bands always travel from -> to (t increasing) so IDA / VUELTA reads at a glance.
   ---------------------------------------------------------------------------- */
const TUBE_VERTEX = /* glsl */ `
  uniform vec3 uP0;
  uniform vec3 uP1;
  uniform vec3 uP2;
  uniform float uRadius;
  varying float vT;
  varying float vTheta;
  varying vec3 vN;
  varying vec3 vWP;

  void main() {
    float t = position.x;
    float th = position.y;
    float u = 1.0 - t;
    vec3 c = u * u * uP0 + 2.0 * u * t * uP1 + t * t * uP2;
    vec3 tang = normalize(2.0 * u * (uP1 - uP0) + 2.0 * t * (uP2 - uP1) + vec3(1e-5));
    vec3 ref = abs(tang.y) > 0.95 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
    vec3 nrm = normalize(cross(tang, ref));
    vec3 bin = cross(tang, nrm);
    vec3 dir = cos(th) * nrm + sin(th) * bin;
    float taper = 0.22 + 0.78 * pow(max(sin(3.14159265 * t), 0.0), 0.45);
    vec3 world = c + dir * uRadius * taper;
    vT = t;
    vTheta = th;
    vN = dir;
    vWP = world;
    gl_Position = projectionMatrix * viewMatrix * vec4(world, 1.0);
  }
`;

const TUBE_FRAGMENT = /* glsl */ `
  uniform vec3 uColor;
  uniform vec3 uColor2;
  uniform float uOpacity;
  uniform float uActive;
  uniform float uFlowT;
  uniform float uLen;
  uniform float uType;
  uniform float uHalo;
  uniform float uPhase;
  varying float vT;
  varying float vTheta;
  varying vec3 vN;
  varying vec3 vWP;
  ${GLSL_OUT}

  void main() {
    vec3 n = normalize(vN);
    vec3 v = normalize(cameraPosition - vWP);
    float facing = clamp(abs(dot(n, v)), 0.0, 1.0);
    float fres = pow(1.0 - facing, 2.0);
    float s = vT * uLen;
    float skew = abs(vTheta - 3.14159265) / 3.14159265;
    float ends = smoothstep(0.0, 0.05, vT) * (1.0 - smoothstep(0.95, 1.0, vT));

    float band = 0.0;
    if (uType < 0.5) {
      // input: smooth forward energy stream with chevron-shaped fronts
      float p = fract(s * 0.9 - uFlowT * 3.0 - skew * 0.30 + uPhase);
      band = pow(p, 3.0) * (1.0 - smoothstep(0.90, 1.0, p));
    } else if (uType < 1.5) {
      // output: crisp return pulses with a faint trail
      float p = fract(s * 0.8 - uFlowT * 3.4 - skew * 0.22 + uPhase);
      band = smoothstep(0.74, 0.90, p) * (1.0 - smoothstep(0.90, 0.99, p)) + 0.18 * pow(p, 6.0);
    } else if (uType < 2.5) {
      // mcp: bold segmented JSON-RPC bands
      float p = fract(s * 1.3 - uFlowT * 4.7 - skew * 0.12 + uPhase);
      band = smoothstep(0.0, 0.05, p) * (1.0 - smoothstep(0.52, 0.58, p));
    } else if (uType < 3.5) {
      // telemetry: dotted rhythmic observability pulses
      float p = fract(s * 2.0 - uFlowT * 5.2 + uPhase);
      float dotMask = 1.0 - smoothstep(0.10, 0.22, abs(p - 0.5));
      band = dotMask * (0.65 + 0.35 * sin(uFlowT * 6.0 + s));
    } else {
      // structural synapse: travelling shimmer outward from the core
      float d = fract(vT - uFlowT * 0.28 + uPhase) - 0.5;
      band = exp(-d * d * 36.0);
    }

    vec3 base = mix(uColor, uColor2, vT);

    if (uHalo > 0.5) {
      float g = pow(facing, 1.8);
      float a = g * uOpacity * (0.55 + 0.45 * band) * ends;
      gl_FragColor = vec4(toOut(base * 1.15), clamp(a, 0.0, 1.0));
      return;
    }

    float bandAmt = mix(0.22, 1.0, uActive);
    vec3 col = base * (0.62 + fres * 0.7 + uActive * 0.35 + band * bandAmt * 0.95);
    col = mix(col, vec3(1.0), clamp(band * uActive * 0.28, 0.0, 0.5));
    float a = uOpacity * (0.62 + 0.38 * clamp(fres * 1.5 + band, 0.0, 1.0)) * ends;
    gl_FragColor = vec4(toOut(col), clamp(a, 0.0, 1.0));
  }
`;

/** Shared tube geometry: position = (t, theta, 0); the vertex shader does the rest. */
function buildTubeGeometry(lenSegs = 56, radSegs = 10) {
  const cols = radSegs + 1;
  const pos = new Float32Array((lenSegs + 1) * cols * 3);
  let p = 0;
  for (let j = 0; j <= lenSegs; j++) {
    for (let i = 0; i <= radSegs; i++) {
      pos[p++] = j / lenSegs;
      pos[p++] = (i / radSegs) * TAU;
      pos[p++] = 0;
    }
  }
  const idx = [];
  for (let j = 0; j < lenSegs; j++) {
    for (let i = 0; i < radSegs; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      idx.push(a, b, c, b, d, c);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e5);
  return geo;
}

/** "sRGB-looking" colour for ShaderMaterials (toOut() linearises it in composer mode). */
const rawColor = (input) => new THREE.Color(input).convertLinearToSRGB();

/* ----------------------------------------------------------------------------
   Small mesh / texture helpers
   ---------------------------------------------------------------------------- */
function makeGlowTexture(size = 128) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grd.addColorStop(0, 'rgba(255,255,255,1)');
  grd.addColorStop(0.25, 'rgba(255,255,255,0.55)');
  grd.addColorStop(0.6, 'rgba(255,255,255,0.12)');
  grd.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grd;
  g.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeTextTexture(text, { font, color = '#ffffff', w = 512, h = 96, bg = null, border = null }) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const g = c.getContext('2d');
  if (bg) {
    g.fillStyle = bg;
    g.fillRect(0, 0, w, h);
  }
  if (border) {
    g.strokeStyle = border;
    g.lineWidth = 3;
    g.strokeRect(2, 2, w - 4, h - 4);
  }
  g.font = font;
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillStyle = color;
  g.fillText(text, w / 2, h / 2 + 2);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeTerminalTexture(cursorOn) {
  const w = 320;
  const h = 200;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const g = c.getContext('2d');
  g.fillStyle = 'rgba(4,16,38,0.9)';
  g.fillRect(0, 0, w, h);
  g.strokeStyle = '#38bdf8';
  g.lineWidth = 4;
  g.strokeRect(3, 3, w - 6, h - 6);
  g.fillStyle = 'rgba(56,189,248,0.22)';
  g.fillRect(4, 4, w - 8, 30);
  ['#f59e0b', '#34d399', '#38bdf8'].forEach((col, i) => {
    g.fillStyle = col;
    g.beginPath();
    g.arc(22 + i * 20, 19, 6, 0, TAU);
    g.fill();
  });
  g.font = '600 22px "JetBrains Mono", ui-monospace, Menlo, monospace';
  g.textAlign = 'left';
  g.textBaseline = 'middle';
  g.fillStyle = '#7dd3fc';
  g.fillText('usuario@prompt', 18, 62);
  g.fillStyle = '#e0f2fe';
  g.fillText('> ventas Q3?', 18, 100);
  g.fillStyle = '#34d399';
  g.fillText('> resumen…', 18, 138);
  if (cursorOn) {
    g.fillStyle = '#38bdf8';
    g.fillRect(160, 124, 14, 26);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const addGlowSprite = (parent, tex, hex, k, scale, opacity = 1) => {
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: tex,
      color: hdr(hex, k),
      transparent: true,
      opacity,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    }),
  );
  sprite.scale.setScalar(scale);
  parent.add(sprite);
  return sprite;
};

const basicMat = (hex, k = 1, opacity = 1, additive = false) =>
  new THREE.MeshBasicMaterial({
    color: hdr(hex, k),
    transparent: opacity < 1 || additive,
    opacity,
    blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
    depthWrite: !additive && opacity >= 1,
    side: additive ? THREE.DoubleSide : THREE.FrontSide,
  });

const metalMat = (hex, emissiveHex, emissiveIntensity = 0.5) =>
  new THREE.MeshStandardMaterial({
    color: hex,
    metalness: 0.5,
    roughness: 0.4,
    emissive: emissiveHex,
    emissiveIntensity,
  });

const edgeLines = (geometry, hex, k = 1, opacity = 0.85) =>
  new THREE.LineSegments(
    new THREE.EdgesGeometry(geometry),
    new THREE.LineBasicMaterial({ color: hdr(hex, k), transparent: true, opacity, depthWrite: false }),
  );

const ringLine = (radius, hex, k = 1, opacity = 0.8, segs = 96) => {
  const pts = [];
  for (let i = 0; i < segs; i++) {
    const a = (i / segs) * TAU;
    pts.push(new THREE.Vector3(Math.cos(a) * radius, 0, Math.sin(a) * radius));
  }
  return new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({ color: hdr(hex, k), transparent: true, opacity, depthWrite: false }),
  );
};

const dashedRing = (radius, hex, opacity, dash = 0.5, gap = 0.4, segs = 160) => {
  const pts = [];
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * TAU;
    pts.push(new THREE.Vector3(Math.cos(a) * radius, 0, Math.sin(a) * radius));
  }
  const line = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineDashedMaterial({ color: new THREE.Color(hex), transparent: true, opacity, dashSize: dash, gapSize: gap, depthWrite: false }),
  );
  line.computeLineDistances();
  return line;
};

/** Thin glowing torus lying in the XZ plane (rotate the parent to tilt it). */
const thinTorus = (radius, tube, hex, k = 1, opacity = 0.9, additive = false) => {
  const mesh = new THREE.Mesh(new THREE.TorusGeometry(radius, tube, 8, Math.max(48, Math.round(radius * 36))), basicMat(hex, k, opacity, additive));
  mesh.rotation.x = Math.PI / 2;
  return mesh;
};

/** Instanced tick marks around a circle in the XZ plane. */
function tickRing(radius, count, size, hex, k = 1, opacity = 0.9) {
  const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(size[0], size[1], size[2]), basicMat(hex, k, opacity), count);
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const p = new THREE.Vector3();
  const s = new THREE.Vector3(1, 1, 1);
  const up = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i < count; i++) {
    const a = (i / count) * TAU;
    p.set(Math.cos(a) * radius, 0, Math.sin(a) * radius);
    q.setFromAxisAngle(up, -a);
    m.compose(p, q, s);
    mesh.setMatrixAt(i, m);
  }
  mesh.instanceMatrix.needsUpdate = true;
  return mesh;
}

/* ============================================================================
   LIVING 3D NEURAL CLOUD (Core)
   64 Fibonacci-ellipsoid neurons, ~120 curved dendritic synapses with
   vertex-color cascades, 36 travelling pulses, equatorial ports and dual
   tilted holographic "frozen weights theta" rings.
   ============================================================================ */
function buildNeuralCloud(parent, node, glowTex) {
  const rnd = mulberry32(2048);
  const root = new THREE.Group();
  root.name = 'core-neural-root';
  parent.add(root);
  const cloud = new THREE.Group();
  root.add(cloud);

  const N = 64;
  const SHELL = 44;
  const TARGET_SYN = 120;
  const SEG = 6;
  const MAX_PULSES = 36;
  const RADII = new THREE.Vector3(1.72, 1.32, 1.58);
  const golden = Math.PI * (3 - Math.sqrt(5));

  // ---- neurons (Fibonacci ellipsoid shell + inner cluster)
  const neurons = [];
  for (let i = 0; i < SHELL; i++) {
    const y = 1 - ((i + 0.5) / SHELL) * 2;
    const r = Math.sqrt(1 - y * y);
    const th = golden * i + (rnd() - 0.5) * 0.4;
    const dir = new THREE.Vector3(Math.cos(th) * r, y, Math.sin(th) * r);
    const pos = dir.clone().multiply(RADII).multiplyScalar(0.88 + rnd() * 0.12);
    neurons.push({ pos, shell: true, size: 0.085 + rnd() * 0.045, port: false });
  }
  for (let i = SHELL; i < N; i++) {
    const dir = new THREE.Vector3(rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1);
    if (dir.lengthSq() < 1e-4) dir.set(1, 0, 0);
    dir.normalize().multiplyScalar(0.22 + rnd() * 0.5).multiply(RADII);
    neurons.push({ pos: dir, shell: false, size: 0.06 + rnd() * 0.02, port: false });
  }

  // ---- equatorial ports: outermost shell neuron per azimuth sector near the equator
  const PORT_SECTORS = 12;
  const bestPort = new Array(PORT_SECTORS).fill(-1);
  neurons.forEach((n, i) => {
    if (!n.shell || Math.abs(n.pos.y) > 0.4) return;
    const ang = Math.atan2(n.pos.z, n.pos.x) + Math.PI;
    const sec = Math.min(PORT_SECTORS - 1, Math.floor((ang / TAU) * PORT_SECTORS));
    const rad = Math.hypot(n.pos.x, n.pos.z);
    const cur = bestPort[sec];
    if (cur < 0 || rad > Math.hypot(neurons[cur].pos.x, neurons[cur].pos.z)) bestPort[sec] = i;
  });
  const ports = [];
  bestPort.forEach((i) => {
    if (i < 0) return;
    neurons[i].port = true;
    neurons[i].size = 0.15;
    const anchor = new THREE.Object3D();
    anchor.name = `core-port:${i}`;
    anchor.position.copy(neurons[i].pos);
    cloud.add(anchor);
    ports.push(anchor);
  });

  // ---- synapses: k nearest neighbours, deduplicated, trimmed/padded to ~120
  const seen = new Set();
  const candidates = [];
  const addLink = (i, j) => {
    const key = i < j ? `${i}-${j}` : `${j}-${i}`;
    if (seen.has(key)) return false;
    seen.add(key);
    candidates.push({ a: i, b: j, d: neurons[i].pos.distanceTo(neurons[j].pos) });
    return true;
  };
  const sortedNeighbors = neurons.map((a, i) =>
    neurons
      .map((b, j) => ({ j, d: i === j ? Infinity : a.pos.distanceToSquared(b.pos) }))
      .sort((u, v) => u.d - v.d)
      .slice(0, 6)
      .map((o) => o.j),
  );
  for (let k = 0; k < 3; k++) sortedNeighbors.forEach((list, i) => addLink(i, list[k]));
  for (let k = 3; k < 6 && candidates.length < TARGET_SYN; k++) {
    sortedNeighbors.forEach((list, i) => {
      if (candidates.length < TARGET_SYN) addLink(i, list[k]);
    });
  }
  candidates.sort((u, v) => u.d - v.d);
  const synapses = candidates.slice(0, TARGET_SYN).map((c) => {
    const a = neurons[c.a].pos;
    const b = neurons[c.b].pos;
    const ctrl = a.clone().add(b).multiplyScalar(0.5);
    ctrl.add(new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).multiplyScalar(c.d * 0.8));
    return { a: c.a, b: c.b, ctrl, activity: 0 };
  });
  const adjacency = neurons.map(() => []);
  synapses.forEach((s, k) => {
    adjacency[s.a].push(k);
    adjacency[s.b].push(k);
  });

  const bez = (a, c, b, t, out) => {
    const u = 1 - t;
    return out.copy(a).multiplyScalar(u * u).addScaledVector(c, 2 * u * t).addScaledVector(b, t * t);
  };

  // ---- instanced neurons
  const neuronMesh = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 1), new THREE.MeshBasicMaterial({ color: 0xffffff }), N);
  neuronMesh.frustumCulled = false;
  cloud.add(neuronMesh);
  const neuronPalette = [COLORS.cyan, COLORS.cobalt, COLORS.emerald, COLORS.sky, COLORS.indigo].map((c) => new THREE.Color(c));
  const portColor = new THREE.Color(COLORS.emerald);
  neurons.forEach((n, i) => {
    n.base = n.port ? portColor : neuronPalette[i % neuronPalette.length];
    n.glow = 0;
  });

  // ---- synapse line segments with per-vertex colors
  const vertCount = synapses.length * SEG * 2;
  const sPos = new Float32Array(vertCount * 3);
  const sCol = new Float32Array(vertCount * 3);
  const p0 = new THREE.Vector3();
  const p1 = new THREE.Vector3();
  let ptr = 0;
  for (const s of synapses) {
    for (let k = 0; k < SEG; k++) {
      bez(neurons[s.a].pos, s.ctrl, neurons[s.b].pos, k / SEG, p0).toArray(sPos, ptr * 3);
      bez(neurons[s.a].pos, s.ctrl, neurons[s.b].pos, (k + 1) / SEG, p1).toArray(sPos, (ptr + 1) * 3);
      ptr += 2;
    }
  }
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute('position', new THREE.BufferAttribute(sPos, 3));
  const lineColAttr = new THREE.BufferAttribute(sCol, 3);
  lineColAttr.setUsage(THREE.DynamicDrawUsage);
  lineGeo.setAttribute('color', lineColAttr);
  const synLines = new THREE.LineSegments(
    lineGeo,
    new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9, depthWrite: false }),
  );
  synLines.frustumCulled = false;
  cloud.add(synLines);

  // ---- pulses
  const pulseMesh = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 1), new THREE.MeshBasicMaterial({ color: 0xffffff }), MAX_PULSES);
  pulseMesh.frustumCulled = false;
  cloud.add(pulseMesh);
  const pulses = Array.from({ length: MAX_PULSES }, () => ({ active: false, syn: 0, fwd: true, t: 0, depth: 0 }));

  // ---- translucent core mass + weights lattice
  const coreMassMat = new THREE.MeshBasicMaterial({
    color: hdr(COLORS.cyan, 0.9),
    transparent: true,
    opacity: 0.1,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const coreMass = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 2), coreMassMat);
  coreMass.scale.copy(RADII).multiplyScalar(0.58);
  cloud.add(coreMass);
  const coreGlow = addGlowSprite(cloud, glowTex, COLORS.cyan, 0.9, 3.4, 0.28);

  const lattice = edgeLines(new THREE.IcosahedronGeometry(2.05, 1), COLORS.emerald, 0.9, 0.16);
  root.add(lattice);

  // ---- dual tilted holographic "frozen weights theta" rings
  const thetaTex = makeTextTexture('θ', { font: '600 88px "JetBrains Mono", ui-monospace, Menlo, monospace', color: '#ffffff', w: 128, h: 128 });
  function weightsRing(radius, tiltX, tiltZ, hex, tickCount) {
    const holder = new THREE.Group();
    holder.rotation.set(tiltX, 0, tiltZ);
    const spin = new THREE.Group();
    holder.add(spin);
    spin.add(thinTorus(radius, 0.022, hex, 1.6, 0.55));
    spin.add(tickRing(radius, tickCount, [0.03, 0.03, 0.14], hex, 1.5, 0.75));
    const dash = dashedRing(radius + 0.12, hex, 0.45, 0.35, 0.3);
    spin.add(dash);
    for (let i = 0; i < 4; i++) {
      const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: thetaTex, color: hdr(hex, 1.5), transparent: true, opacity: 0.75, depthWrite: false, blending: THREE.AdditiveBlending }));
      const a = (i / 4) * TAU + 0.4;
      s.position.set(Math.cos(a) * (radius + 0.3), 0, Math.sin(a) * (radius + 0.3));
      s.scale.setScalar(0.34);
      spin.add(s);
    }
    root.add(holder);
    return { holder, spin };
  }
  const ringA = weightsRing(node.radius + 0.42, 1.2, 0.28, COLORS.emerald, 48);
  const ringB = weightsRing(node.radius + 0.82, 0.38, -0.95, COLORS.cyan, 64);

  // ---- firing simulation (seeded + deterministic)
  const glowState = neurons;
  let nextFire = 0;
  let fireLevel = 0;
  let rotY = 0;

  const launch = (syn, from, depth) => {
    const slot = pulses.find((p) => !p.active);
    if (!slot) return;
    slot.active = true;
    slot.syn = syn;
    slot.fwd = synapses[syn].a === from;
    slot.t = 0;
    slot.depth = depth;
  };
  const fire = (idx, depth) => {
    glowState[idx].glow = 1;
    adjacency[idx].forEach((k, n) => {
      if (n === 0 || rnd() < 0.45) launch(k, idx, depth);
    });
  };
  const simulate = (dt) => {
    const nDecay = Math.exp(-dt * 2.8);
    const sDecay = Math.exp(-dt * 2.2);
    for (const n of neurons) n.glow *= nDecay;
    for (const s of synapses) s.activity *= sDecay;
    nextFire -= dt;
    if (nextFire <= 0) {
      fire(Math.floor(rnd() * N), 0);
      nextFire = (0.16 + rnd() * 0.26) / (1 + fireLevel * 2.4);
    }
    const dur = 0.62 / (1 + fireLevel * 1.1);
    const cascade = 0.6 + fireLevel * 0.14;
    for (const p of pulses) {
      if (!p.active) continue;
      p.t += dt / dur;
      synapses[p.syn].activity = Math.max(synapses[p.syn].activity, 1);
      if (p.t >= 1) {
        p.active = false;
        const s = synapses[p.syn];
        const target = p.fwd ? s.b : s.a;
        neurons[target].glow = 1;
        if (p.depth < 3 && rnd() < cascade) fire(target, p.depth + 1);
      }
    }
  };

  // ---- paint scratch objects
  const mat4 = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const scl = new THREE.Vector3();
  const tmp = new THREE.Color();
  const hidden = new THREE.Matrix4().makeScale(0, 0, 0);
  const flash = new THREE.Color(0xf0f9ff);
  const synDim = new THREE.Color(COLORS.cobalt).multiplyScalar(0.55);
  const synLitIdle = new THREE.Color(COLORS.cyan).multiplyScalar(1.35);
  const synLitFire = new THREE.Color(COLORS.emerald).multiplyScalar(1.6);
  const synPeak = new THREE.Color(0xe8fff6).multiplyScalar(2.0);
  const pulseIdle = new THREE.Color(COLORS.sky).multiplyScalar(1.4);
  const pulseFire = new THREE.Color(0xb6ffe0).multiplyScalar(1.7);
  const coreCyan = new THREE.Color(COLORS.cyan);
  const coreEmerald = new THREE.Color(COLORS.emerald);

  function paint() {
    neurons.forEach((n, i) => {
      mat4.compose(n.pos, quat, scl.setScalar(n.size * (1 + n.glow * 0.7)));
      neuronMesh.setMatrixAt(i, mat4);
      tmp.copy(n.base).multiplyScalar(n.port ? 1.15 : 0.85).lerp(flash, n.glow * 0.55).multiplyScalar(1 + n.glow * 0.8 + fireLevel * 0.05);
      neuronMesh.setColorAt(i, tmp);
    });
    neuronMesh.instanceMatrix.needsUpdate = true;
    if (neuronMesh.instanceColor) neuronMesh.instanceColor.needsUpdate = true;

    const lit = tmp.copy(synLitIdle).lerp(synLitFire, fireLevel);
    const litR = lit.r;
    const litG = lit.g;
    const litB = lit.b;
    synapses.forEach((s, k) => {
      const a = s.activity;
      tmp.copy(synDim);
      tmp.r = lerp(tmp.r, litR, Math.min(a * 1.3, 1));
      tmp.g = lerp(tmp.g, litG, Math.min(a * 1.3, 1));
      tmp.b = lerp(tmp.b, litB, Math.min(a * 1.3, 1));
      if (a > 0.72) tmp.lerp(synPeak, (a - 0.72) / 0.28);
      const first = k * SEG * 2;
      for (let j = 0; j < SEG * 2; j++) tmp.toArray(sCol, (first + j) * 3);
    });
    lineColAttr.needsUpdate = true;

    pulses.forEach((p, i) => {
      if (!p.active) {
        pulseMesh.setMatrixAt(i, hidden);
        return;
      }
      const s = synapses[p.syn];
      const t = clamp(p.fwd ? p.t : 1 - p.t, 0, 1);
      bez(neurons[s.a].pos, s.ctrl, neurons[s.b].pos, t, p0);
      mat4.compose(p0, quat, scl.setScalar(0.04 + fireLevel * 0.015));
      pulseMesh.setMatrixAt(i, mat4);
      pulseMesh.setColorAt(i, tmp.copy(pulseIdle).lerp(pulseFire, fireLevel));
    });
    pulseMesh.instanceMatrix.needsUpdate = true;
    if (pulseMesh.instanceColor) pulseMesh.instanceColor.needsUpdate = true;
  }

  // warm up so even the first frame shows activity
  for (let i = 0; i < 90; i++) simulate(1 / 60);
  pulses.forEach((_, i) => pulseMesh.setColorAt(i, pulseIdle));
  paint();

  return {
    root,
    ports,
    neuronCount: N,
    synapseCount: synapses.length,
    get fireLevel() {
      return fireLevel;
    },
    update(dt, t, firing) {
      fireLevel = damp(fireLevel, firing ? 1 : 0, 3.2, dt);
      simulate(dt);
      rotY += dt * (0.07 + fireLevel * 0.17);
      cloud.rotation.y = rotY;
      cloud.rotation.x = Math.sin(t * 0.25) * 0.1;
      lattice.rotation.y = -t * 0.05;
      lattice.rotation.x = t * 0.03;
      ringA.spin.rotation.y = t * (0.22 + fireLevel * 0.35);
      ringB.spin.rotation.y = -t * (0.17 + fireLevel * 0.3);
      ringA.holder.rotation.z = 0.28 + Math.sin(t * 0.3) * 0.06;
      ringB.holder.rotation.x = 0.38 + Math.cos(t * 0.27) * 0.06;
      coreMassMat.opacity = 0.05 + fireLevel * 0.06 + Math.sin(t * 2.2) * 0.008;
      coreMassMat.color.copy(coreCyan).lerp(coreEmerald, fireLevel).multiplyScalar(0.8 + fireLevel * 0.2);
      coreGlow.material.color.copy(coreCyan).lerp(coreEmerald, fireLevel).multiplyScalar(0.8 + fireLevel * 0.25);
      coreGlow.material.opacity = 0.12 + fireLevel * 0.1;
      paint();
    },
  };
}

/* ============================================================================
   INTERNAL HOLOGRAPHIC ARTIFACTS (one per layer)
   Each builder returns { group, update(dt, t, s) } with
   s = { active: 0..1, kv: 0..1, speed, fire, fade: 0.2..1 }.
   ============================================================================ */

// ---- Layer 1 · Runtime: GPU die + KV-Cache VRAM pillars
function buildRuntimeArtifact(tint, ctx) {
  const g = new THREE.Group();
  const cyan = new THREE.Color(COLORS.cyan);
  const amber = new THREE.Color(COLORS.amber);

  const plate = new THREE.Mesh(new THREE.BoxGeometry(2.0, 0.07, 1.5), metalMat(0x0a1c40, 0x0b2a5e, 0.6));
  plate.position.y = -0.58;
  g.add(plate);
  const plateEdges = edgeLines(plate.geometry, COLORS.cyan, 1.2, 0.7);
  plateEdges.position.copy(plate.position);
  g.add(plateEdges);

  // PCB traces from the die to the board edge
  const tracePts = [];
  for (let i = -3; i <= 3; i++) {
    const z = i * 0.16;
    tracePts.push(-0.34, -0.538, z, -0.62 - Math.abs(i) * 0.05, -0.538, z);
    tracePts.push(-0.62 - Math.abs(i) * 0.05, -0.538, z, -0.95, -0.538, z * 1.5);
    tracePts.push(0.34, -0.538, z, 0.62 + Math.abs(i) * 0.05, -0.538, z);
    tracePts.push(0.62 + Math.abs(i) * 0.05, -0.538, z, 0.95, -0.538, z * 1.5);
  }
  const traceGeo = new THREE.BufferGeometry();
  traceGeo.setAttribute('position', new THREE.Float32BufferAttribute(tracePts, 3));
  g.add(new THREE.LineSegments(traceGeo, new THREE.LineBasicMaterial({ color: hdr(COLORS.cyan, 1.1), transparent: true, opacity: 0.35, depthWrite: false })));

  // GPU die + glowing compute grid
  const dieMat = metalMat(0x10305c, tint, 0.9);
  const die = new THREE.Mesh(new THREE.BoxGeometry(0.64, 0.1, 0.64), dieMat);
  die.position.y = -0.49;
  g.add(die);
  const dieEdges = edgeLines(die.geometry, COLORS.ice, 1.4, 0.9);
  dieEdges.position.copy(die.position);
  g.add(dieEdges);
  const dieGrid = new THREE.Mesh(new THREE.PlaneGeometry(0.5, 0.5, 6, 6), new THREE.MeshBasicMaterial({ color: hdr(COLORS.cyan, 1.5), wireframe: true, transparent: true, opacity: 0.6, depthWrite: false }));
  dieGrid.rotation.x = -Math.PI / 2;
  dieGrid.position.y = -0.435;
  g.add(dieGrid);
  const dieGlow = addGlowSprite(g, ctx.glowTex, COLORS.cyan, 1.0, 1.2, 0.35);
  dieGlow.position.y = -0.4;
  dieGlow.material.userData.selfFade = true;
  dieGrid.material.userData.selfFade = true;

  // KV-Cache VRAM pillars (height tracks kvFillRatio)
  const PILLARS = 8;
  const PH = 1.05;
  const frameGeo = new THREE.BoxGeometry(0.2, PH, 0.2);
  frameGeo.translate(0, PH / 2, 0);
  const fillGeo = new THREE.BoxGeometry(0.15, 1, 0.15);
  fillGeo.translate(0, 0.5, 0);
  const capGeo = new THREE.BoxGeometry(0.19, 0.025, 0.19);
  const pillars = [];
  for (let i = 0; i < PILLARS; i++) {
    const a = (i / PILLARS) * TAU + 0.2;
    const holder = new THREE.Group();
    holder.position.set(Math.cos(a) * 0.82, -0.54, Math.sin(a) * 0.62);
    const frame = edgeLines(frameGeo, COLORS.cyan, 1.0, 0.4);
    const fill = new THREE.Mesh(fillGeo, new THREE.MeshBasicMaterial({ color: hdr(COLORS.cyan, 1.2), transparent: true, opacity: 0.82, depthWrite: false }));
    const cap = new THREE.Mesh(capGeo, new THREE.MeshBasicMaterial({ color: hdr(COLORS.ice, 2.0) }));
    holder.add(frame, fill, cap);
    g.add(holder);
    pillars.push({ fill, cap, cur: 0, variance: (i * 0.618) % 1 });
  }

  // orbiting dashed "memory bus" ring
  const bus = dashedRing(1.22, COLORS.cyan, 0.5, 0.3, 0.22);
  bus.position.y = -0.55;
  g.add(bus);

  const tmpCol = new THREE.Color();
  let kvSmooth = 0;
  return {
    group: g,
    update(dt, t, s) {
      g.rotation.y = 0.5 + Math.sin(t * 0.33) * 0.45;
      bus.rotation.y = t * 0.4;
      kvSmooth = damp(kvSmooth, clamp(s.kv, 0, 1), 3.2, dt);
      dieMat.emissiveIntensity = 0.7 + s.active * 0.9 + Math.sin(t * 5) * 0.12 * s.active;
      dieGlow.material.opacity = (0.2 + s.active * 0.35 + Math.sin(t * 4) * 0.05) * s.fade;
      dieGrid.material.opacity = (0.35 + s.active * 0.4) * s.fade;
      for (let i = 0; i < PILLARS; i++) {
        const p = pillars[i];
        const shimmer = kvSmooth > 0.01 ? 0.018 * Math.sin(t * 3.1 + i * 1.7) : 0;
        const target = clamp(kvSmooth * (0.64 + 0.36 * p.variance) + shimmer, 0, 1);
        p.cur = damp(p.cur, target, 5, dt);
        const h = Math.max(0.025, p.cur);
        p.fill.scale.y = h * PH;
        p.cap.position.y = h * PH;
        tmpCol.copy(cyan).lerp(amber, smoothstep(p.cur, 0.7, 1.0));
        p.fill.material.color.copy(tmpCol).multiplyScalar(1.2);
      }
    },
  };
}

// ---- Layer 2 · Interfaz: BPE token cubes orbiting a constrained-decoding grammar torus
function buildInterfaceArtifact(tint, ctx) {
  const g = new THREE.Group();
  const torusGeo = new THREE.TorusGeometry(0.46, 0.075, 16, 56);
  const grammar = new THREE.Mesh(torusGeo, metalMat(0x10305c, COLORS.cobalt, 1.0));
  const grammarWire = new THREE.Mesh(new THREE.TorusGeometry(0.5, 0.09, 8, 36), new THREE.MeshBasicMaterial({ color: hdr(COLORS.cyan, 1.2), wireframe: true, transparent: true, opacity: 0.35, depthWrite: false }));
  const fsm = new THREE.Mesh(new THREE.TorusKnotGeometry(0.17, 0.035, 72, 8, 2, 3), basicMat(COLORS.emerald, 1.8));
  g.add(grammar, grammarWire, fsm);
  addGlowSprite(g, ctx.glowTex, COLORS.cobalt, 1.0, 1.5, 0.3);

  const orbit = new THREE.Group();
  orbit.rotation.set(0.45, 0, 0.35);
  g.add(orbit);
  const orbitRing = ringLine(0.95, COLORS.cyan, 1.0, 0.25);
  orbit.add(orbitRing);
  const cubeGeo = new THREE.BoxGeometry(0.22, 0.22, 0.22);
  const palette = [COLORS.cyan, COLORS.cobalt, COLORS.emerald, COLORS.sky, COLORS.indigo, COLORS.cyan];
  const cubes = [];
  for (let i = 0; i < 6; i++) {
    const cube = new THREE.Mesh(cubeGeo, metalMat(0x0f2a52, palette[i], 1.1));
    cube.add(edgeLines(cubeGeo, COLORS.ice, 1.6, 0.9));
    orbit.add(cube);
    cubes.push({ cube, phase: (i / 6) * TAU });
  }

  return {
    group: g,
    update(dt, t, s) {
      const w = 0.5 + s.active * 0.9;
      grammar.rotation.x = t * 0.5 * w;
      grammar.rotation.y = t * 0.3 * w;
      grammarWire.rotation.copy(grammar.rotation);
      fsm.rotation.x = -t * 0.9;
      fsm.rotation.y = t * 0.7;
      fsm.material.color.copy(hdr(COLORS.emerald, 1.4 + s.active * 1.2));
      orbit.rotation.y = t * 0.25;
      cubes.forEach((c, i) => {
        const a = c.phase + t * w * 1.1;
        c.cube.position.set(Math.cos(a) * 0.95, 0, Math.sin(a) * 0.95);
        c.cube.rotation.x = t * 0.8 + i;
        c.cube.rotation.y = t * 0.6 + i * 0.5;
        c.cube.scale.setScalar(1 + 0.22 * Math.max(0, Math.sin(a * 1)) * (0.5 + s.active));
      });
    },
  };
}

// ---- Layer 3 · Memoria / RAG: Vector-DB strata + orbiting search vectors
function buildMemoryArtifact(tint, ctx) {
  const g = new THREE.Group();
  const rnd = mulberry32(303);
  const STRATA = 4;
  const strata = [];
  const dotTexture = ctx.glowTex;
  for (let i = 0; i < STRATA; i++) {
    const holder = new THREE.Group();
    holder.position.y = -0.62 + i * 0.42;
    const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.78, 0.78, 0.04, 44), basicMat(i % 2 ? COLORS.cyan : COLORS.cobalt, 1.2, 0.16, true));
    holder.add(disc);
    holder.add(thinTorus(0.78, 0.012, COLORS.cyan, 1.8, 0.8));
    const pts = [];
    const count = 46;
    for (let k = 0; k < count; k++) {
      const a = rnd() * TAU;
      const r = Math.sqrt(rnd()) * 0.72;
      pts.push(Math.cos(a) * r, (rnd() - 0.5) * 0.12, Math.sin(a) * r);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    const points = new THREE.Points(geo, new THREE.PointsMaterial({ map: dotTexture, color: hdr(i % 2 ? COLORS.sky : COLORS.emerald, 1.8), size: 0.11, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
    holder.add(points);
    g.add(holder);
    strata.push({ holder, points, dir: i % 2 ? -1 : 1, baseY: holder.position.y, phase: i * 1.3 });
  }
  const axis = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, -0.85, 0), new THREE.Vector3(0, 1.0, 0)]),
    new THREE.LineBasicMaterial({ color: hdr(COLORS.cyan, 1.2), transparent: true, opacity: 0.3, depthWrite: false }),
  );
  axis.material.userData.selfFade = true;
  g.add(axis);

  // orbiting search vectors with fading tails
  const TAIL = 14;
  const searchers = [];
  for (let i = 0; i < 3; i++) {
    const head = new THREE.Mesh(new THREE.OctahedronGeometry(0.075, 0), basicMat(i === 1 ? COLORS.emerald : COLORS.ice, 2.2));
    const tailPos = new Float32Array(TAIL * 3);
    const tailCol = new Float32Array(TAIL * 3);
    const base = new THREE.Color(i === 1 ? COLORS.emerald : COLORS.cyan);
    for (let k = 0; k < TAIL; k++) {
      const f = Math.pow(1 - k / (TAIL - 1), 1.6);
      tailCol[k * 3] = base.r * f * 1.6;
      tailCol[k * 3 + 1] = base.g * f * 1.6;
      tailCol[k * 3 + 2] = base.b * f * 1.6;
    }
    const tg = new THREE.BufferGeometry();
    tg.setAttribute('position', new THREE.BufferAttribute(tailPos, 3));
    tg.setAttribute('color', new THREE.BufferAttribute(tailCol, 3));
    const tail = new THREE.Line(tg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9, depthWrite: false }));
    tail.frustumCulled = false;
    g.add(head, tail);
    searchers.push({ head, tail, tailPos, phase: (i / 3) * TAU, rx: 1.0 + i * 0.08, tilt: 0.5 + i * 0.35, history: [], speed: 0.9 + i * 0.25 });
  }

  const posOf = (sr, a, t, out) => {
    const x = Math.cos(a) * sr.rx;
    const z = Math.sin(a) * sr.rx * 0.75;
    const y = Math.sin(a * 2 + sr.tilt + t * 0.3) * 0.7;
    return out.set(x, y, z);
  };
  const tmp = new THREE.Vector3();
  return {
    group: g,
    update(dt, t, s) {
      strata.forEach((st) => {
        st.holder.position.y = st.baseY + Math.sin(t * 0.8 + st.phase) * 0.05;
        st.points.rotation.y += dt * 0.25 * st.dir * (1 + s.active * 1.5);
      });
      axis.material.opacity = (0.2 + s.active * 0.45) * s.fade;
      searchers.forEach((sr) => {
        const a = sr.phase + t * sr.speed * (0.6 + s.active * 0.9);
        posOf(sr, a, t, tmp);
        sr.head.position.copy(tmp);
        sr.head.rotation.y = t * 3;
        for (let k = 0; k < TAIL; k++) {
          posOf(sr, a - k * 0.05 * (1 + s.active), t, tmp);
          sr.tailPos[k * 3] = tmp.x;
          sr.tailPos[k * 3 + 1] = tmp.y;
          sr.tailPos[k * 3 + 2] = tmp.z;
        }
        sr.tail.geometry.attributes.position.needsUpdate = true;
      });
    },
  };
}

// ---- Layer 4 · Orquestación: twin counter-rotating amber/cyan agent-loop gyroscopes
function buildOrchestratorArtifact(tint, ctx) {
  const g = new THREE.Group();
  const core = new THREE.Mesh(new THREE.IcosahedronGeometry(0.24, 1), basicMat(COLORS.amber, 2.0));
  const coreInner = new THREE.Mesh(new THREE.OctahedronGeometry(0.13, 0), basicMat(0xffffff, 2.0));
  const coreHalo = addGlowSprite(g, ctx.glowTex, COLORS.amber, 1.4, 1.7, 0.55);
  coreHalo.material.userData.selfFade = true;
  g.add(core, coreInner);

  const ringMesh = (r, tube, hex, k) => new THREE.Mesh(new THREE.TorusGeometry(r, tube, 12, 64), metalMat(0x241503, hex, k));
  const amber1 = new THREE.Group();
  const amber2 = new THREE.Group();
  const cyan1 = new THREE.Group();
  const cyan2 = new THREE.Group();
  amber1.add(ringMesh(0.94, 0.04, COLORS.amber, 1.4));
  amber2.add(ringMesh(0.78, 0.035, COLORS.amber, 1.2));
  cyan1.add(ringMesh(0.6, 0.032, COLORS.cyan, 1.4));
  cyan2.add(ringMesh(0.46, 0.028, COLORS.cyan, 1.2));
  amber2.rotation.x = Math.PI / 2;
  cyan2.rotation.x = Math.PI / 2;
  const satA = new THREE.Mesh(new THREE.SphereGeometry(0.075, 12, 10), basicMat(COLORS.amber, 3.0));
  satA.position.set(0.94, 0, 0);
  amber1.add(satA);
  const satC = new THREE.Mesh(new THREE.SphereGeometry(0.06, 12, 10), basicMat(COLORS.cyan, 3.0));
  satC.position.set(0.6, 0, 0);
  cyan1.add(satC);
  const gyroAmber = new THREE.Group();
  gyroAmber.add(amber1, amber2);
  const gyroCyan = new THREE.Group();
  gyroCyan.add(cyan1, cyan2);
  g.add(gyroAmber, gyroCyan);

  return {
    group: g,
    update(dt, t, s) {
      const w = 0.7 + s.active * 1.6;
      gyroAmber.rotation.y = t * 0.55 * w;
      gyroAmber.rotation.z = Math.sin(t * 0.4) * 0.4;
      amber1.rotation.x = t * 0.9 * w;
      amber2.rotation.z = t * 0.7 * w;
      gyroCyan.rotation.y = -t * 0.8 * w;
      gyroCyan.rotation.x = Math.cos(t * 0.35) * 0.5;
      cyan1.rotation.z = -t * 1.1 * w;
      cyan2.rotation.y = t * 0.9 * w;
      const pulse = 1 + Math.sin(t * 3.2) * 0.1 + s.active * 0.15;
      core.scale.setScalar(pulse);
      core.rotation.y = t;
      coreInner.rotation.x = -t * 1.6;
      coreInner.rotation.z = t * 1.2;
      coreHalo.material.opacity = (0.4 + s.active * 0.4 + Math.sin(t * 3.2) * 0.06) * s.fade;
    },
  };
}

// ---- Layer 5 · Seguridad: guardrail octahedral shield + telemetry pulse ring
function buildSecurityArtifact(tint, ctx) {
  const g = new THREE.Group();
  const shell = new THREE.Group();
  const octGeo = new THREE.OctahedronGeometry(0.88, 0);
  const shieldFaces = new THREE.Mesh(octGeo, basicMat(COLORS.violet, 1.3, 0.12, true));
  shell.add(shieldFaces, edgeLines(octGeo, COLORS.violet, 2.0, 0.95));
  const innerGeo = new THREE.OctahedronGeometry(0.6, 0);
  const innerOct = edgeLines(innerGeo, COLORS.cyan, 1.4, 0.45);
  const core = new THREE.Mesh(new THREE.IcosahedronGeometry(0.28, 0), metalMat(0x1a1244, COLORS.violet, 1.6));
  const coreGlow = addGlowSprite(g, ctx.glowTex, COLORS.violet, 1.3, 1.5, 0.4);
  coreGlow.material.userData.selfFade = true;
  g.add(shell, innerOct, core);

  // telemetry pulse rings (expanding + fading)
  const pulseRings = [0, 0.5].map((off) => {
    const m = thinTorus(0.9, 0.014, COLORS.violet, 2.2, 0.9, true);
    m.material.userData.selfFade = true;
    const holder = new THREE.Group();
    holder.rotation.x = 0.35;
    holder.add(m);
    g.add(holder);
    return { holder, m, off };
  });

  // telemetry sparkline
  const SPARK = 28;
  const sparkPos = new Float32Array(SPARK * 3);
  const sparkGeo = new THREE.BufferGeometry();
  sparkGeo.setAttribute('position', new THREE.BufferAttribute(sparkPos, 3));
  const spark = new THREE.Line(sparkGeo, new THREE.LineBasicMaterial({ color: hdr(COLORS.violet, 2.0), transparent: true, opacity: 0.85, depthWrite: false }));
  spark.position.y = -0.98;
  g.add(spark);

  return {
    group: g,
    update(dt, t, s) {
      const w = 0.6 + s.active * 1.2;
      shell.rotation.y = t * 0.35 * w;
      shell.rotation.x = Math.sin(t * 0.3) * 0.25;
      innerOct.rotation.y = -t * 0.6 * w;
      innerOct.rotation.z = t * 0.4;
      core.rotation.y = t * 1.1;
      core.rotation.x = t * 0.7;
      core.scale.setScalar(1 + Math.sin(t * 2.4) * 0.08 + s.active * 0.12);
      coreGlow.material.opacity = (0.3 + s.active * 0.4) * s.fade;
      pulseRings.forEach((p) => {
        const f = (t * (0.45 + s.active * 0.4) + p.off) % 1;
        p.holder.scale.setScalar(0.5 + f * 1.15);
        p.m.material.opacity = (1 - f) * (1 - f) * (0.35 + s.active * 0.6) * s.fade;
      });
      for (let i = 0; i < SPARK; i++) {
        const u = i / (SPARK - 1);
        const spike = Math.max(0, Math.sin(u * 22 - t * 6)) ** 6 * (0.16 + s.active * 0.18);
        sparkPos[i * 3] = (u - 0.5) * 1.5;
        sparkPos[i * 3 + 1] = Math.sin(u * 9 + t * 2) * 0.03 + spike;
        sparkPos[i * 3 + 2] = 0;
      }
      spark.geometry.attributes.position.needsUpdate = true;
    },
  };
}

// ---- External MCP Server: hex DB cylinder stack + mechanical JSON-RPC antenna rings + status diodes
function buildMcpArtifact(tint, ctx) {
  const g = new THREE.Group();
  const HEX_R = 0.62;
  const stack = new THREE.Group();
  g.add(stack);
  const diodes = [];
  const cylGeo = new THREE.CylinderGeometry(HEX_R, HEX_R, 0.22, 6);
  for (let i = 0; i < 4; i++) {
    const y = (i - 1.5) * 0.3;
    const cyl = new THREE.Mesh(cylGeo, metalMat(0x24160a, COLORS.amber, 0.35));
    cyl.position.y = y;
    cyl.add(edgeLines(cylGeo, COLORS.amber, 2.0, 0.95));
    stack.add(cyl);
    // drive slot + status diodes on a front-ish hex face
    const faceAngle = (Math.PI / 6) * 1 + (Math.PI / 3) * (i % 2 ? 0 : 1);
    const ap = HEX_R * Math.cos(Math.PI / 6);
    const fx = Math.sin(faceAngle) * ap;
    const fz = Math.cos(faceAngle) * ap;
    const slot = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.045, 0.012), basicMat(COLORS.amber, 1.6));
    slot.position.set(fx * 1.01, y, fz * 1.01);
    slot.rotation.y = faceAngle;
    stack.add(slot);
    for (let k = 0; k < 2; k++) {
      const d = new THREE.Mesh(new THREE.SphereGeometry(0.03, 10, 8), new THREE.MeshBasicMaterial({ color: hdr(k ? COLORS.emerald : COLORS.amber, 1) }));
      const off = (k ? 0.1 : -0.1) + 0.0;
      d.position.set(fx * 1.02 + Math.cos(faceAngle) * off, y + 0.065, fz * 1.02 - Math.sin(faceAngle) * off);
      stack.add(d);
      diodes.push({ mesh: d, hex: k ? COLORS.emerald : COLORS.amber, rate: 1.4 + i * 0.37 + k * 0.6, phase: i * 1.9 + k * 0.8 });
    }
  }

  // antenna mast + tip
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.026, 0.55, 8), metalMat(0x3a2408, COLORS.amber, 0.8));
  mast.position.y = 0.95;
  g.add(mast);
  const tip = new THREE.Mesh(new THREE.SphereGeometry(0.055, 12, 10), new THREE.MeshBasicMaterial({ color: hdr(COLORS.amber, 2.4) }));
  tip.position.y = 1.25;
  g.add(tip);
  const tipGlow = addGlowSprite(g, ctx.glowTex, COLORS.amber, 1.6, 0.8, 0.6);
  tipGlow.position.y = 1.25;
  tipGlow.material.userData.selfFade = true;

  // counter-rotating mechanical JSON-RPC rings
  const rings = [];
  const ringSpecs = [
    { r: 0.98, tilt: [0, 0, 0], y: 0.0, w: 0.7, ticks: 24 },
    { r: 1.18, tilt: [0.9, 0, 0.2], y: 0.0, w: -0.55, ticks: 30 },
    { r: 1.38, tilt: [-0.7, 0, -0.5], y: 0.0, w: 0.4, ticks: 36 },
  ];
  ringSpecs.forEach((spec, i) => {
    const holder = new THREE.Group();
    holder.rotation.set(...spec.tilt);
    const spin = new THREE.Group();
    spin.add(thinTorus(spec.r, 0.03, COLORS.amber, 1.5, 0.85));
    spin.add(tickRing(spec.r, spec.ticks, [0.035, 0.035, 0.12], COLORS.amber, 1.4, 0.9));
    if (i === 1) {
      const sat = new THREE.Mesh(new THREE.SphereGeometry(0.065, 12, 10), new THREE.MeshBasicMaterial({ color: hdr(COLORS.emerald, 3.0) }));
      sat.position.set(spec.r, 0, 0);
      spin.add(sat);
    }
    holder.add(spin);
    g.add(holder);
    rings.push({ spin, holder, w: spec.w });
  });

  const tmp = new THREE.Color();
  return {
    group: g,
    update(dt, t, s) {
      const m = 1 + s.active * 1.4;
      stack.rotation.y = Math.sin(t * 0.3) * 0.5;
      rings.forEach((r, i) => {
        r.spin.rotation.y += dt * r.w * m;
        r.holder.rotation.z += dt * 0.05 * (i % 2 ? -1 : 1);
      });
      diodes.forEach((d) => {
        const on = Math.sin(t * d.rate + d.phase) > (s.active > 0.5 ? -0.35 : 0.35);
        tmp.set(d.hex).multiplyScalar(on ? 2.6 : 0.18);
        d.mesh.material.color.copy(tmp);
      });
      const blink = Math.sin(t * 5) > 0.2 ? 2.6 : 0.5;
      tip.material.color.copy(hdr(COLORS.amber, blink));
      tipGlow.material.opacity = ((blink > 1 ? 0.65 : 0.2) + s.active * 0.2) * s.fade;
    },
  };
}

// ---- User: glowing cyan terminal prism
function buildUserArtifact(tint, ctx) {
  const g = new THREE.Group();
  const prismGeo = new THREE.CylinderGeometry(0.46, 0.46, 0.8, 3);
  const prism = new THREE.Group();
  prism.add(new THREE.Mesh(prismGeo, basicMat(COLORS.cyan, 1.4, 0.16, true)), edgeLines(prismGeo, COLORS.sky, 2.0, 0.95));
  g.add(prism);
  addGlowSprite(g, ctx.glowTex, COLORS.cyan, 1.0, 1.4, 0.3);

  const texOn = makeTerminalTexture(true);
  const texOff = makeTerminalTexture(false);
  const screen = new THREE.Sprite(new THREE.SpriteMaterial({ map: texOn, transparent: true, depthWrite: false, color: hdr(0xffffff, 1.15) }));
  screen.scale.set(1.0, 0.625, 1);
  screen.position.y = 0.02;
  g.add(screen);

  const keys = [];
  const keyGeo = new THREE.OctahedronGeometry(0.05, 0);
  for (let i = 0; i < 5; i++) {
    const k = new THREE.Mesh(keyGeo, basicMat(i % 2 ? COLORS.sky : COLORS.emerald, 2.0));
    g.add(k);
    keys.push({ k, phase: (i / 5) * TAU });
  }
  let lastBlink = true;
  return {
    group: g,
    update(dt, t, s) {
      prism.rotation.y = t * (0.35 + s.active * 0.8);
      const blink = Math.floor(t * 2) % 2 === 0;
      if (blink !== lastBlink) {
        lastBlink = blink;
        screen.material.map = blink ? texOn : texOff;
      }
      keys.forEach((o, i) => {
        const a = o.phase + t * (0.9 + s.active);
        o.k.position.set(Math.cos(a) * 0.78, Math.sin(t * 1.3 + i) * 0.28, Math.sin(a) * 0.78);
        o.k.rotation.y = t * 2 + i;
        o.k.rotation.x = t * 1.3;
      });
    },
  };
}

function buildGenericArtifact(tint) {
  const g = new THREE.Group();
  const geo = new THREE.IcosahedronGeometry(0.5, 1);
  g.add(new THREE.Mesh(geo, metalMat(0x10305c, tint, 0.9)), edgeLines(geo, tint, 1.6, 0.8));
  return { group: g, update(dt, t) { g.rotation.y = t * 0.5; } };
}

const ARTIFACT_BUILDERS = {
  layer1: buildRuntimeArtifact,
  layer2: buildInterfaceArtifact,
  layer3: buildMemoryArtifact,
  layer4: buildOrchestratorArtifact,
  layer5: buildSecurityArtifact,
  mcp: buildMcpArtifact,
  user: buildUserArtifact,
};

/** Make every artifact material transparent-capable and remember its base opacity (for dimming). */
function collectFadeables(root) {
  const seenMats = new Set();
  const list = [];
  root.traverse((o) => {
    const mats = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
    mats.forEach((m) => {
      if (seenMats.has(m)) return;
      seenMats.add(m);
      m.transparent = true;
      if (m.userData.selfFade) return;
      list.push({ m, base: m.opacity });
    });
  });
  return list;
}

/* ============================================================================
   MAIN FACTORY
   ============================================================================ */
export function createSpaceVisuals({ canvas, labelsLayer, nodes, edges, flowColors, onSelectNode } = {}) {
  const nodeList = Array.isArray(nodes) ? nodes : Object.values(nodes || {});
  const edgeList = Array.isArray(edges) ? edges : Object.values(edges || {});
  const FLOW = { input: COLORS.cyan, output: COLORS.emerald, mcp: COLORS.amber, telemetry: COLORS.violet, ...(flowColors || {}) };
  const nodeById = new Map(nodeList.map((n) => [n.id, n]));
  const coreNode = nodeById.get('core') || { id: 'core', pos: [0, 0, 0], radius: 2.8, tint: COLORS.emerald };
  const mcpNode = nodeById.get('mcp');

  const view = { w: canvas.clientWidth || window.innerWidth, h: canvas.clientHeight || window.innerHeight };
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);

  // shared uniforms (same {value} objects are referenced by every ShaderMaterial)
  const shared = {
    uLinearOut: { value: 1 },
    uPx: { value: pixelRatio },
    uViewScale: { value: 800 },
  };
  const FOV = 48;
  const updateViewScale = () => {
    shared.uViewScale.value = (view.h * pixelRatio) / (2 * Math.tan((FOV * Math.PI) / 360));
  };

  /* ---------------------------------------------------------------- renderer / scene / camera */
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(view.w, view.h, false);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  renderer.setClearColor(COLORS.void, 1);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(COLORS.void);
  const camera = new THREE.PerspectiveCamera(FOV, view.w / view.h, 0.1, 420);
  camera.position.set(30, 30, 66);
  updateViewScale();

  const glowTex = makeGlowTexture();
  const ctx = { glowTex, camera };

  /* ---------------------------------------------------------------- composer + bloom */
  let composer = null;
  let bloomPass = null;
  let composerOk = false;
  try {
    const rt = new THREE.WebGLRenderTarget(view.w * pixelRatio, view.h * pixelRatio, { type: THREE.HalfFloatType, samples: 4 });
    composer = new EffectComposer(renderer, rt);
    composer.setPixelRatio(pixelRatio);
    composer.setSize(view.w, view.h);
    composer.addPass(new RenderPass(scene, camera));
    bloomPass = new UnrealBloomPass(new THREE.Vector2(view.w, view.h), 0.55, 0.45, 0.35);
    composer.addPass(bloomPass);
    composer.addPass(new OutputPass());
    composerOk = true;
  } catch (err) {
    console.warn('[scene-visuals] Post-processing unavailable, using direct render:', err);
    composer = null;
    composerOk = false;
    shared.uLinearOut.value = 0;
  }

  /* ---------------------------------------------------------------- lights */
  scene.add(new THREE.AmbientLight(0x3b68c4, 1.25));
  const keyLight = new THREE.DirectionalLight(0xcce7ff, 2.0);
  keyLight.position.set(-12, 16, 14);
  scene.add(keyLight);
  const fillLight = new THREE.DirectionalLight(0x3b82f6, 0.8);
  fillLight.position.set(14, -8, -10);
  scene.add(fillLight);
  const coreLight = new THREE.PointLight(COLORS.cyan, 12, 64, 1.4);
  scene.add(coreLight);
  const mcpLight = new THREE.PointLight(COLORS.amber, 8, 28, 1.6);
  scene.add(mcpLight);
  if (mcpNode) mcpLight.position.set(...mcpNode.pos);

  /* ---------------------------------------------------------------- deep-space environment */
  const skyUniforms = { uTime: { value: 0 } };
  const sky = new THREE.Mesh(
    new THREE.SphereGeometry(220, 40, 28),
    new THREE.ShaderMaterial({
      vertexShader: SKY_VERTEX,
      fragmentShader: SKY_FRAGMENT,
      uniforms: { ...shared, ...skyUniforms },
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: false,
    }),
  );
  sky.renderOrder = -100;
  sky.frustumCulled = false;
  scene.add(sky);

  // multi-layer starfield: 2 layers, 2,600 stars total
  const starRand = mulberry32(4096);
  const starPalette = [0xe0f2fe, 0x93c5fd, 0x38bdf8, 0xa5b4fc, 0xfde68a, 0xbfdbfe].map((c) => new THREE.Color(c));
  const starUniforms = { uTime: skyUniforms.uTime };
  function makeStarLayer(count, rMin, rMax, sizeMin, sizeMax, bright) {
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);
    const size = new Float32Array(count);
    const phase = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const r = rMin + starRand() * (rMax - rMin);
      const th = starRand() * TAU;
      const ph = Math.acos(2 * starRand() - 1);
      pos[i * 3] = r * Math.sin(ph) * Math.cos(th);
      pos[i * 3 + 1] = r * Math.cos(ph);
      pos[i * 3 + 2] = r * Math.sin(ph) * Math.sin(th);
      const c = starPalette[Math.floor(starRand() * starPalette.length)];
      const b = (0.5 + starRand() * 0.5) * bright;
      col[i * 3] = c.r * b;
      col[i * 3 + 1] = c.g * b;
      col[i * 3 + 2] = c.b * b;
      size[i] = sizeMin + Math.pow(starRand(), 3) * (sizeMax - sizeMin);
      phase[i] = starRand();
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('aColor', new THREE.BufferAttribute(col, 3));
    geo.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
    geo.setAttribute('aPhase', new THREE.BufferAttribute(phase, 1));
    const pts = new THREE.Points(
      geo,
      new THREE.ShaderMaterial({
        vertexShader: STAR_VERTEX,
        fragmentShader: STAR_FRAGMENT,
        uniforms: { ...shared, ...starUniforms },
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    );
    pts.frustumCulled = false;
    pts.renderOrder = -90;
    scene.add(pts);
    return pts;
  }
  const starsFar = makeStarLayer(1800, 125, 185, 1.3, 3.0, 1.0);
  const starsNear = makeStarLayer(1100, 45, 125, 1.8, 5.2, 1.15);

  // cosmic dust wisps: soft filaments of tiny additive sprites
  const dustRand = mulberry32(777);
  const dustCount = 480;
  const dPos = new Float32Array(dustCount * 3);
  const dCol = new Float32Array(dustCount * 3);
  const dSize = new Float32Array(dustCount);
  const dPhase = new Float32Array(dustCount);
  const dustPalette = [new THREE.Color(0.05, 0.16, 0.42), new THREE.Color(0.04, 0.28, 0.5), new THREE.Color(0.14, 0.1, 0.36)];
  const FILAMENTS = 6;
  for (let f = 0; f < FILAMENTS; f++) {
    const c0 = new THREE.Vector3(dustRand() - 0.5, (dustRand() - 0.5) * 0.7, dustRand() - 0.5).normalize().multiplyScalar(80 + dustRand() * 64);
    const c1 = new THREE.Vector3(dustRand() - 0.5, (dustRand() - 0.5) * 0.7, dustRand() - 0.5).normalize().multiplyScalar(80 + dustRand() * 64);
    const cm = c0.clone().add(c1).multiplyScalar(0.5).multiplyScalar(1.15).add(new THREE.Vector3(0, (dustRand() - 0.5) * 52, 0));
    const per = Math.floor(dustCount / FILAMENTS);
    for (let k = 0; k < per; k++) {
      const i = f * per + k;
      const t = k / per;
      const u = 1 - t;
      const x = u * u * c0.x + 2 * u * t * cm.x + t * t * c1.x + (dustRand() - 0.5) * 16;
      const y = u * u * c0.y + 2 * u * t * cm.y + t * t * c1.y + (dustRand() - 0.5) * 10;
      const z = u * u * c0.z + 2 * u * t * cm.z + t * t * c1.z + (dustRand() - 0.5) * 16;
      dPos[i * 3] = x;
      dPos[i * 3 + 1] = y;
      dPos[i * 3 + 2] = z;
      const c = dustPalette[Math.floor(dustRand() * dustPalette.length)];
      dCol[i * 3] = c.r;
      dCol[i * 3 + 1] = c.g;
      dCol[i * 3 + 2] = c.b;
      dSize[i] = 9 + dustRand() * 16;
      dPhase[i] = dustRand();
    }
  }
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute('position', new THREE.BufferAttribute(dPos, 3));
  dustGeo.setAttribute('aColor', new THREE.BufferAttribute(dCol, 3));
  dustGeo.setAttribute('aSize', new THREE.BufferAttribute(dSize, 1));
  dustGeo.setAttribute('aPhase', new THREE.BufferAttribute(dPhase, 1));
  const dust = new THREE.Points(
    dustGeo,
    new THREE.ShaderMaterial({
      vertexShader: DUST_VERTEX,
      fragmentShader: DUST_FRAGMENT,
      uniforms: { ...shared, uTime: skyUniforms.uTime },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    }),
  );
  dust.frustumCulled = false;
  dust.renderOrder = -80;
  scene.add(dust);

  // Solar system of AI layers: 5 concentric planetary orbits around the Core,
  // each passing near one engineering layer's orbital radius (9.1 / 13.8 / 17.5 / 18.3 / 20.0),
  // gently tilted along the ecliptic.
  const orbitalRings = [];
  function makeOrbitalRing(radius, hex, opacity, tilt, satSpeed, spinRate) {
    const holder = new THREE.Group();
    holder.rotation.set(tilt[0], 0, tilt[1]);
    const spin = new THREE.Group();
    holder.add(spin);
    spin.add(thinTorus(radius, 0.03, hex, 1.0, opacity, true));
    spin.add(dashedRing(radius, hex, opacity * 1.7, 0.9, 0.7, 320));
    spin.add(tickRing(radius, Math.round(radius * 3.2), [0.05, 0.05, 0.32], hex, 1.2, opacity * 2.4));
    const band = new THREE.Mesh(new THREE.RingGeometry(radius - 0.14, radius + 0.14, 256, 1), basicMat(hex, 0.8, opacity * 0.2, true));
    band.rotation.x = -Math.PI / 2;
    spin.add(band);
    const sat = new THREE.Mesh(new THREE.SphereGeometry(0.17, 14, 12), basicMat(hex, 3.0));
    spin.add(sat);
    const satGlow = addGlowSprite(spin, glowTex, hex, 1.5, 1.7, 0.7);
    scene.add(holder);
    orbitalRings.push({ holder, spin, sat, satGlow, radius, satSpeed, spinRate });
    return holder;
  }
  [
    { r: 9.1, hex: COLORS.cyan, op: 0.26, tilt: [0.06, -0.03], sat: 0.3, spin: 0.05 },
    { r: 13.8, hex: COLORS.cobalt, op: 0.22, tilt: [-0.04, 0.05], sat: -0.22, spin: -0.035 },
    { r: 17.5, hex: COLORS.sky, op: 0.2, tilt: [0.05, 0.03], sat: 0.17, spin: 0.028 },
    { r: 18.3, hex: COLORS.indigo, op: 0.18, tilt: [-0.07, -0.02], sat: -0.14, spin: -0.024 },
    { r: 20.0, hex: COLORS.violet, op: 0.18, tilt: [0.03, -0.06], sat: 0.11, spin: 0.02 },
  ].forEach((o) => makeOrbitalRing(o.r, o.hex, o.op, o.tilt, o.sat, o.spin));

  /* ---------------------------------------------------------------- external MCP zone (orbital station cage) */
  const mcpZoneGroup = new THREE.Group();
  mcpZoneGroup.name = 'mcp-zone';
  scene.add(mcpZoneGroup);
  const zoneFade = []; // { m, base }
  const zoneReg = (m) => {
    m.transparent = true;
    zoneFade.push({ m, base: m.opacity });
    return m;
  };
  const zoneSpin = [];
  let zoneLabel = null;
  let zoneVisTarget = 1;
  let zoneVis = 0;
  const ZONE_R = 4.2; // outer cage radius, framing mcp.radius = 2.05
  const ZONE_H = 4.4;
  {
    const R = ZONE_R;
    const H = ZONE_H;
    const cageGeo = new THREE.CylinderGeometry(R * 0.96, R * 0.96, H, 6, 1, true);
    const cage = edgeLines(cageGeo, COLORS.amber, 1.5, 0.5);
    zoneReg(cage.material);
    mcpZoneGroup.add(cage);
    const faces = new THREE.Mesh(cageGeo, basicMat(COLORS.amber, 1.0, 0.035, true));
    zoneReg(faces.material);
    mcpZoneGroup.add(faces);

    // hex rings top/bottom + mid + scanning ring
    const hexRing = (y, k, opacity) => {
      const pts = [];
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * TAU;
        pts.push(new THREE.Vector3(Math.sin(a) * R * 0.96, 0, Math.cos(a) * R * 0.96));
      }
      const l = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: hdr(COLORS.amber, k), transparent: true, opacity, depthWrite: false }));
      l.position.y = y;
      zoneReg(l.material);
      mcpZoneGroup.add(l);
      return l;
    };
    hexRing(H / 2, 2.0, 0.85);
    hexRing(-H / 2, 2.0, 0.85);
    hexRing(0, 1.2, 0.3);
    const scan = hexRing(0, 3.0, 0.9);
    zoneSpin.push({ obj: scan, scan: true });

    // vertex pylons with glowing nodes
    const nodeGeo = new THREE.OctahedronGeometry(0.14, 0);
    for (let i = 0; i < 6; i++) {
      const a = (i / 6) * TAU;
      for (const y of [H / 2, -H / 2]) {
        const n = new THREE.Mesh(nodeGeo, zoneReg(basicMat(COLORS.amber, 3.0)));
        n.position.set(Math.sin(a) * R * 0.96, y, Math.cos(a) * R * 0.96);
        mcpZoneGroup.add(n);
      }
    }

    // boundary rings: dashed horizontal + two tilted counter-rotating
    const boundary = dashedRing(R, COLORS.amber, 0.6, 0.55, 0.28, 200);
    zoneReg(boundary.material);
    mcpZoneGroup.add(boundary);
    zoneSpin.push({ obj: boundary, rate: 0.12 });
    const tilted = [
      { r: R + 0.5, tilt: [Math.PI / 2.35, 0, 0.15], rate: -0.2 },
      { r: R + 1.0, tilt: [-Math.PI / 3.2, 0, 0.3], rate: 0.14 },
    ];
    tilted.forEach((t) => {
      const holder = new THREE.Group();
      holder.rotation.set(...t.tilt);
      const spin = new THREE.Group();
      const torus = thinTorus(t.r, 0.028, COLORS.amber, 2.0, 0.7);
      zoneReg(torus.material);
      spin.add(torus);
      const ticks = tickRing(t.r, 52, [0.042, 0.042, 0.22], COLORS.amber, 1.6, 0.8);
      zoneReg(ticks.material);
      spin.add(ticks);
      holder.add(spin);
      mcpZoneGroup.add(holder);
      zoneSpin.push({ obj: spin, rate: t.rate });
    });

    // holographic base disc
    const base = new THREE.Mesh(new THREE.RingGeometry(R * 0.5, R * 0.95, 6, 1), zoneReg(basicMat(COLORS.amber, 1.0, 0.05, true)));
    base.rotation.x = -Math.PI / 2;
    base.position.y = -H / 2 + 0.01;
    mcpZoneGroup.add(base);

    // floating zone label
    const labelTex = makeTextTexture('MUNDO EXTERNO · MCP', {
      font: '700 46px "JetBrains Mono", ui-monospace, Menlo, monospace',
      color: '#fcd34d',
      w: 768,
      h: 96,
      bg: 'rgba(40,22,2,0.55)',
      border: 'rgba(245,158,11,0.9)',
    });
    zoneLabel = new THREE.Sprite(new THREE.SpriteMaterial({ map: labelTex, transparent: true, depthWrite: false, color: hdr(0xffffff, 1.1) }));
    zoneReg(zoneLabel.material);
    zoneLabel.scale.set(5.8, 0.73, 1);
    zoneLabel.position.set(0, H / 2 + 1.1, 0);
    mcpZoneGroup.add(zoneLabel);
  }
  if (mcpNode) mcpZoneGroup.position.set(...mcpNode.pos);
  else mcpZoneGroup.visible = false;
  const zoneFollow = new THREE.Vector3(...(mcpNode ? mcpNode.pos : [0, 0, 0]));

  /* ---------------------------------------------------------------- bubbles (shells + internal artifacts) */
  const bubbleEntries = new Map();
  const pickTargets = [];
  let neuralCloud = null;
  const artifactUpdaters = new Map(); // id -> { update, fadeables }

  nodeList.forEach((n, idx) => {
    const group = new THREE.Group();
    group.name = `bubble:${n.id}`;
    group.position.set(...n.pos);
    scene.add(group);

    const shellUniforms = {
      uTime: { value: 0 },
      uSeed: { value: idx * 1.73 },
      uPulse: { value: 0 },
      uOpacity: { value: 1 },
      uActive: { value: 0 },
      uCore: { value: n.id === 'core' ? 1 : 0 },
      uTint: { value: new THREE.Color(n.tint) },
    };
    const shell = new THREE.Mesh(
      new THREE.SphereGeometry(n.radius, 56, 40),
      new THREE.ShaderMaterial({
        vertexShader: BUBBLE_VERTEX,
        fragmentShader: BUBBLE_FRAGMENT,
        uniforms: { ...shared, ...shellUniforms },
        transparent: true,
        depthWrite: false,
      }),
    );
    shell.userData.nodeId = n.id;
    shell.renderOrder = 5;
    group.add(shell);
    pickTargets.push(shell);

    let innerObj = null;
    if (n.id === 'core') {
      neuralCloud = buildNeuralCloud(group, n, glowTex);
      innerObj = neuralCloud.root;
    } else {
      const builder = ARTIFACT_BUILDERS[n.id] || buildGenericArtifact;
      const art = builder(n.tint, ctx);
      innerObj = art.group;
      innerObj.name = `artifact:${n.id}`;
      group.add(innerObj);
      artifactUpdaters.set(n.id, { update: art.update, fadeables: collectFadeables(innerObj), lastF: 1 });
    }

    // projected HTML pill label
    const tag = document.createElement('button');
    tag.type = 'button';
    tag.className = `bubble-tag tag-${n.id}`;
    tag.innerHTML = `<span class="bubble-tag-title">${escapeHtml(n.shortTitle || n.title || n.id)}</span><span class="bubble-tag-sub">${escapeHtml(n.shortSub || '')}</span>`;
    tag.addEventListener('click', () => {
      if (typeof onSelectNode === 'function') onSelectNode(n.id);
    });
    if (labelsLayer) labelsLayer.appendChild(tag);

    bubbleEntries.set(n.id, {
      node: n,
      group,
      shell,
      shellUniforms,
      innerObj,
      anchor: new THREE.Vector3(...n.pos),
      seed: idx * 1.37,
      tag,
      targetOpacity: 1,
      targetActive: 0,
    });
  });
  if (neuralCloud && bubbleEntries.has('core')) {
    const coreEntry = bubbleEntries.get('core');
    coreEntry.ports = neuralCloud.ports;
    coreEntry.neuralCloud = neuralCloud;
  }
  if (bubbleEntries.has('core')) coreLight.position.copy(bubbleEntries.get('core').group.position);

  /* ---------------------------------------------------------------- volumetric conduit factory (GPU Bezier tubes) */
  const tubeGeo = buildTubeGeometry(56, 10);
  const TUBE_TYPE = { input: 0, output: 1, mcp: 2, telemetry: 3 };

  /** One logical conduit = a core tube + (optionally) a soft additive halo tube sharing the same curve uniforms. */
  function makeTubeSet(typeId, colA, colB, { halo = true } = {}) {
    const u = {
      uP0: { value: new THREE.Vector3() },
      uP1: { value: new THREE.Vector3() },
      uP2: { value: new THREE.Vector3() },
      uLen: { value: 1 },
      uType: { value: typeId },
      uFlowT: { value: 0 },
      uPhase: { value: 0 },
      uColor: { value: colA },
      uColor2: { value: colB },
    };
    const make = (isHalo) => {
      const mat = new THREE.ShaderMaterial({
        vertexShader: TUBE_VERTEX,
        fragmentShader: TUBE_FRAGMENT,
        uniforms: { ...shared, ...u, uRadius: { value: 0.05 }, uOpacity: { value: 0.2 }, uActive: { value: 0 }, uHalo: { value: isHalo ? 1 : 0 } },
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(tubeGeo, mat);
      mesh.frustumCulled = false;
      mesh.renderOrder = isHalo ? 6 : 7;
      return mesh;
    };
    const group = new THREE.Group();
    const tube = make(false);
    group.add(tube);
    let haloMesh = null;
    if (halo) {
      haloMesh = make(true);
      haloMesh.visible = false;
      group.add(haloMesh);
    }
    scene.add(group);
    return { group, tube, halo: haloMesh, u, tubeU: tube.material.uniforms, haloU: haloMesh ? haloMesh.material.uniforms : null };
  }

  /** Push a live quadratic Bezier into a tube's uniforms; returns the approximate arc length. */
  const setTubeCurve = (u, a, c, b) => {
    u.uP0.value.copy(a);
    u.uP1.value.copy(c);
    u.uP2.value.copy(b);
    const len = (2 * a.distanceTo(b) + a.distanceTo(c) + c.distanceTo(b)) / 3;
    u.uLen.value = len;
    return len;
  };

  /* ---------------------------------------------------------------- conduits: structural synapses core -> 5 layers */
  const structural = [];
  const coreEntry0 = bubbleEntries.get('core');
  const emeraldRaw = rawColor(COLORS.emerald);
  ['layer1', 'layer2', 'layer3', 'layer4', 'layer5'].forEach((targetId, idx) => {
    if (!bubbleEntries.has(targetId) || !coreEntry0) return;
    const tintRaw = rawColor(bubbleEntries.get(targetId).node.tint);
    for (let strand = 0; strand < 2; strand++) {
      const set = makeTubeSet(4, emeraldRaw.clone(), tintRaw.clone(), { halo: false });
      set.u.uPhase.value = idx * 0.21 + strand * 0.5;
      structural.push({
        targetId,
        set,
        baseRadius: strand === 0 ? 0.045 : 0.026,
        lift: (idx % 2 === 0 ? 1 : -1) * (strand === 0 ? 1.15 : 0.55),
        side: strand === 0 ? 0.5 : -0.9,
        radius: strand === 0 ? 0.045 : 0.026,
        opacity: 0.5,
        targetOpacity: 0.5,
        active: 0,
        act: 0,
      });
    }
  });

  /* ---------------------------------------------------------------- conduits: protocol flow edges */
  const FLOW_RADIUS = { active: 0.16, visited: 0.085, idle: 0.05 };
  const FLOW_OPACITY = { active: 1.0, visited: 0.42, idle: 0.2 };
  const FLOW_LABEL = {
    input: { text: 'IDA', color: '#7dd3fc', bg: 'rgba(4,22,48,0.72)', border: 'rgba(56,189,248,0.95)' },
    output: { text: 'VUELTA', color: '#6ee7b7', bg: 'rgba(3,32,24,0.72)', border: 'rgba(52,211,153,0.95)' },
    mcp: { text: 'JSON-RPC', color: '#fcd34d', bg: 'rgba(40,22,2,0.72)', border: 'rgba(245,158,11,0.95)' },
    telemetry: { text: 'TELEMETRÍA', color: '#c4b5fd', bg: 'rgba(20,12,44,0.72)', border: 'rgba(167,139,250,0.95)' },
  };
  const flowLabelTex = new Map();
  const getFlowLabelTex = (type) => {
    let tex = flowLabelTex.get(type);
    if (!tex) {
      const spec = FLOW_LABEL[type];
      tex = makeTextTexture(spec.text, {
        font: '700 54px "JetBrains Mono", ui-monospace, Menlo, monospace',
        color: spec.color,
        w: 384,
        h: 96,
        bg: spec.bg,
        border: spec.border,
      });
      flowLabelTex.set(type, tex);
    }
    return tex;
  };

  const flowEdgeEntries = new Map();
  edgeList.forEach((edge) => {
    const color = FLOW[edge.type] ?? COLORS.cyan;
    const raw = rawColor(color);
    const set = makeTubeSet(TUBE_TYPE[edge.type] ?? 0, raw.clone(), raw.clone(), { halo: true });
    let label = null;
    if (FLOW_LABEL[edge.type]) {
      label = new THREE.Sprite(
        new THREE.SpriteMaterial({ map: getFlowLabelTex(edge.type), transparent: true, opacity: 0, depthWrite: false, depthTest: false, color: hdr(0xffffff, 1.15) }),
      );
      label.renderOrder = 12;
      label.visible = false;
      set.group.add(label);
    }
    flowEdgeEntries.set(edge.id, {
      edge,
      line: set.group, // Group holding the core tube + halo (+ IDA/VUELTA label); `.visible` toggles the whole conduit
      tube: set.tube,
      halo: set.halo,
      set,
      label,
      curve: new THREE.QuadraticBezierCurve3(),
      len: 1,
      clock: 0,
      color: new THREE.Color(color),
      baseColor: new THREE.Color(color),
      radius: FLOW_RADIUS.idle,
      targetRadius: FLOW_RADIUS.idle,
      opacity: FLOW_OPACITY.idle,
      targetOpacity: FLOW_OPACITY.idle,
      isActive: false,
      active: 0,
    });
  });

  /* ---------------------------------------------------------------- energy packets: 3D arrowheads + halos + comet trails */
  const MAX_PACKETS = 64;
  const TRAIL = 6;
  const PTS_PER = TRAIL + 1;
  // Cone axis = +Y (tip leads); oriented along the curve tangent so IDA / VUELTA is readable in a still frame.
  const packetCores = new THREE.InstancedMesh(new THREE.ConeGeometry(0.5, 1.4, 16, 1), new THREE.MeshBasicMaterial({ color: 0xffffff }), MAX_PACKETS);
  packetCores.frustumCulled = false;
  packetCores.renderOrder = 8;
  packetCores.count = 0;
  for (let i = 0; i < MAX_PACKETS; i++) packetCores.setColorAt(i, new THREE.Color(1, 1, 1));
  scene.add(packetCores);

  const pgPos = new Float32Array(MAX_PACKETS * PTS_PER * 3);
  const pgCol = new Float32Array(MAX_PACKETS * PTS_PER * 3);
  const pgSize = new Float32Array(MAX_PACKETS * PTS_PER);
  const pgAlpha = new Float32Array(MAX_PACKETS * PTS_PER);
  const pgGeo = new THREE.BufferGeometry();
  const pgPosAttr = new THREE.BufferAttribute(pgPos, 3);
  const pgColAttr = new THREE.BufferAttribute(pgCol, 3);
  const pgSizeAttr = new THREE.BufferAttribute(pgSize, 1);
  const pgAlphaAttr = new THREE.BufferAttribute(pgAlpha, 1);
  [pgPosAttr, pgColAttr, pgSizeAttr, pgAlphaAttr].forEach((a) => a.setUsage(THREE.DynamicDrawUsage));
  pgGeo.setAttribute('position', pgPosAttr);
  pgGeo.setAttribute('aColor', pgColAttr);
  pgGeo.setAttribute('aSize', pgSizeAttr);
  pgGeo.setAttribute('aAlpha', pgAlphaAttr);
  pgGeo.setDrawRange(0, 0);
  const packetGlow = new THREE.Points(
    pgGeo,
    new THREE.ShaderMaterial({
      vertexShader: GLOW_POINTS_VERTEX,
      fragmentShader: GLOW_POINTS_FRAGMENT,
      uniforms: { ...shared },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    }),
  );
  packetGlow.frustumCulled = false;
  packetGlow.renderOrder = 9;
  scene.add(packetGlow);

  // world-space speeds (units/s) matched to each tube band's scroll speed, so arrows ride the bands
  const PACKET_SPEED = { input: 3.33, output: 4.25, mcp: 3.6, telemetry: 2.6 };
  const ARROW_SIZE = { input: 0.42, output: 0.42, mcp: 0.46, telemetry: 0.28 };

  let packets = [];
  function rebuildPackets(activeEdgeIds) {
    packets = [];
    activeEdgeIds.forEach((eid) => {
      const entry = flowEdgeEntries.get(eid);
      if (!entry) return;
      const type = entry.edge.type;
      const count = clamp(Math.round(entry.len / 6), 2, type === 'telemetry' ? 4 : 6);
      for (let i = 0; i < count && packets.length < MAX_PACKETS; i++) {
        packets.push({ entry, phase: i / count, speed: PACKET_SPEED[type] ?? 3.3, size: ARROW_SIZE[type] ?? 0.4 });
      }
    });
    packetCores.count = packets.length;
    pgGeo.setDrawRange(0, packets.length * PTS_PER);
  }

  /* ---------------------------------------------------------------- per-step visual state */
  const kv = { target: 0 };
  let coreFiringLast = false;

  function setStepVisuals({ scenario, step, stepIndex = 0, kvFillRatio } = {}) {
    const scSet = scenario && scenario.activeNodes ? new Set(scenario.activeNodes) : null;
    const stSet = new Set((step && step.activeNodes) || []);
    const visEdges = scenario && scenario.visibleEdges ? new Set(scenario.visibleEdges) : null;
    const actEdges = new Set((step && step.activeEdges) || []);
    const visited = new Set();
    if (scenario && scenario.steps) {
      for (let i = 0; i < stepIndex && i < scenario.steps.length; i++) {
        ((scenario.steps[i] && scenario.steps[i].activeEdges) || []).forEach((eid) => visited.add(eid));
      }
    }

    bubbleEntries.forEach((b, id) => {
      const inSc = scSet ? scSet.has(id) : true;
      const act = stSet.has(id);
      b.targetOpacity = inSc ? 1.0 : 0.22;
      b.targetActive = act ? 1.0 : 0.0;
      b.tag.classList.toggle('is-dimmed', !inSc);
      b.tag.classList.toggle('is-active', act);
    });

    flowEdgeEntries.forEach((entry, eid) => {
      const isVis = visEdges ? visEdges.has(eid) : true;
      const isAct = actEdges.has(eid);
      const lvl = isAct ? 'active' : visited.has(eid) ? 'visited' : 'idle';
      entry.line.visible = isVis;
      entry.isActive = isAct;
      entry.targetOpacity = FLOW_OPACITY[lvl];
      entry.targetRadius = FLOW_RADIUS[lvl];
    });

    structural.forEach((s) => {
      const inSc = scSet ? scSet.has(s.targetId) : true;
      const act = stSet.has(s.targetId);
      s.act = act ? 1 : 0;
      s.targetOpacity = act ? 1.0 : inSc ? 0.5 : 0.08;
    });

    zoneVisTarget = scSet ? (scSet.has('mcp') ? 1 : 0) : 1;
    rebuildPackets(actEdges);
    if (typeof kvFillRatio === 'number') kv.target = clamp(kvFillRatio, 0, 1);
  }

  /* ---------------------------------------------------------------- frame update */
  const tmpStart = new THREE.Vector3();
  const tmpEnd = new THREE.Vector3();
  const tmpDir = new THREE.Vector3();
  const tmpCtrl = new THREE.Vector3();
  const tmpPt = new THREE.Vector3();
  const tmpTan = new THREE.Vector3();
  const tmpSeg = new THREE.Vector3();
  const zeroVec = new THREE.Vector3();
  const yAxis = new THREE.Vector3(0, 1, 0);
  const qTmp = new THREE.Quaternion();
  const tmpCol = new THREE.Color();
  const white = new THREE.Color(1, 1, 1);
  const m4 = new THREE.Matrix4();
  const sVec = new THREE.Vector3();
  const cyanC = new THREE.Color(COLORS.cyan);
  const emeraldC = new THREE.Color(COLORS.emerald);
  const lightCol = new THREE.Color();

  function updateCurves(elapsed) {
    const corePos = coreEntry0 ? coreEntry0.group.position : zeroVec;
    const coreR = coreNode.radius;

    // structural radial synapses: GPU tubes with a travelling shimmer
    for (const s of structural) {
      const b = bubbleEntries.get(s.targetId);
      const bPos = b.group.position;
      tmpDir.copy(bPos).sub(corePos).normalize();
      tmpStart.copy(corePos).addScaledVector(tmpDir, coreR * 0.94);
      tmpEnd.copy(bPos).addScaledVector(tmpDir, -b.node.radius * 0.96);
      const spread = clamp(tmpStart.distanceTo(tmpEnd) / 8, 1, 2.2);
      tmpCtrl.copy(tmpStart).add(tmpEnd).multiplyScalar(0.5);
      tmpCtrl.y += s.lift * spread;
      tmpCtrl.x += s.side * spread * tmpDir.z;
      tmpCtrl.z -= s.side * spread * tmpDir.x;
      setTubeCurve(s.set.u, tmpStart, tmpCtrl, tmpEnd);
      s.set.u.uFlowT.value = elapsed;
    }

    // protocol edges (curve is ALWAYS refreshed: physics-flight 'ride' camera reads entry.curve)
    flowEdgeEntries.forEach((entry) => {
      const a = bubbleEntries.get(entry.edge.from);
      const b = bubbleEntries.get(entry.edge.to);
      if (!a || !b) return;
      tmpDir.copy(b.group.position).sub(a.group.position).normalize();
      tmpStart.copy(a.group.position).addScaledVector(tmpDir, a.node.radius * 1.02);
      tmpEnd.copy(b.group.position).addScaledVector(tmpDir, -b.node.radius * 1.02);
      const lift = (entry.edge.lift || 0) * clamp(tmpStart.distanceTo(tmpEnd) / 8, 1, 2.6);
      tmpCtrl.copy(tmpStart).add(tmpEnd).multiplyScalar(0.5);
      tmpCtrl.y += lift;
      tmpCtrl.z += lift * 0.28;
      entry.curve.v0.copy(tmpStart);
      entry.curve.v1.copy(tmpCtrl);
      entry.curve.v2.copy(tmpEnd);
      entry.len = setTubeCurve(entry.set.u, tmpStart, tmpCtrl, tmpEnd);
    });
  }

  function updateVisuals({ dt = 0.016, elapsed = 0, coreFiring = false, speed = 1, kvFillRatio } = {}) {
    dt = clamp(dt, 0, 0.1);
    coreFiringLast = !!coreFiring;
    if (typeof kvFillRatio === 'number') kv.target = clamp(kvFillRatio, 0, 1);
    skyUniforms.uTime.value = elapsed;

    // environment follows the camera (infinite-distance feel) with parallax on the near star layer
    sky.position.copy(camera.position);
    starsFar.position.copy(camera.position);
    starsNear.position.copy(camera.position).multiplyScalar(0.55);
    dust.position.copy(camera.position).multiplyScalar(0.75);
    starsFar.rotation.y = elapsed * 0.006;
    starsNear.rotation.y = elapsed * 0.011;
    dust.rotation.y = elapsed * 0.004;

    orbitalRings.forEach((r, i) => {
      r.spin.rotation.y = elapsed * r.spinRate;
      const a = elapsed * r.satSpeed;
      r.sat.position.set(Math.cos(a) * r.radius, 0, Math.sin(a) * r.radius);
      r.satGlow.position.copy(r.sat.position);
    });

    // core cloud + light
    if (neuralCloud) neuralCloud.update(dt, elapsed, coreFiring);
    const fl = neuralCloud ? neuralCloud.fireLevel : coreFiring ? 1 : 0;
    coreLight.intensity = lerp(11, 22, fl);
    lightCol.copy(cyanC).lerp(emeraldC, fl);
    coreLight.color.copy(lightCol);
    if (coreEntry0) coreLight.position.copy(coreEntry0.group.position);

    // bubbles: shader uniforms + internal artifacts
    const sArt = { active: 0, kv: kv.target, speed, fire: fl, fade: 1 };
    bubbleEntries.forEach((b, id) => {
      const u = b.shellUniforms;
      u.uTime.value = elapsed;
      u.uOpacity.value = damp(u.uOpacity.value, b.targetOpacity, 5, dt);
      u.uActive.value = damp(u.uActive.value, b.targetActive, 5, dt);
      u.uPulse.value = Math.max(0, u.uPulse.value - dt * 1.6);
      const art = artifactUpdaters.get(id);
      if (art) {
        const f = lerp(0.2, 1, clamp((u.uOpacity.value - 0.22) / 0.78, 0, 1));
        sArt.active = u.uActive.value;
        sArt.fade = f;
        art.update(dt, elapsed, sArt);
        if (Math.abs(f - art.lastF) > 0.003) {
          art.lastF = f;
          for (const it of art.fadeables) it.m.opacity = it.base * f;
        }
      }
    });

    // conduits + packets
    const speedFactor = 0.75 + speed * 0.45;
    updateCurves(elapsed);
    structural.forEach((s) => {
      s.opacity = damp(s.opacity, s.targetOpacity, 5, dt);
      s.active = damp(s.active, s.act, 5, dt);
      s.radius = damp(s.radius, s.baseRadius * (1 + 0.7 * s.act), 6, dt);
      const tu = s.set.tubeU;
      tu.uOpacity.value = s.opacity;
      tu.uActive.value = s.active;
      tu.uRadius.value = s.radius;
    });
    flowEdgeEntries.forEach((entry) => {
      entry.opacity = damp(entry.opacity, entry.targetOpacity, 6, dt);
      entry.radius = damp(entry.radius, entry.targetRadius, 6, dt);
      entry.active = damp(entry.active, entry.isActive ? 1 : 0, 6, dt);
      entry.clock += dt * speedFactor;
      if (!entry.line.visible) return;
      entry.set.u.uFlowT.value = entry.clock;
      const tu = entry.set.tubeU;
      tu.uRadius.value = entry.radius;
      tu.uOpacity.value = entry.opacity;
      tu.uActive.value = entry.active;
      // soft additive halo only while the conduit carries the current step
      const showHalo = entry.active > 0.02;
      entry.halo.visible = showHalo;
      if (showHalo) {
        const hu = entry.set.haloU;
        hu.uRadius.value = entry.radius * 2.7;
        hu.uOpacity.value = 0.34 * entry.active;
        hu.uActive.value = entry.active;
      }
      // IDA / VUELTA tag floating at the middle of the active conduit
      if (entry.label) {
        const on = entry.active > 0.03;
        entry.label.visible = on;
        if (on) {
          entry.curve.getPoint(0.5, tmpPt);
          tmpPt.y += entry.edge.type === 'output' ? -0.95 : 0.95;
          entry.label.position.copy(tmpPt);
          const k = clamp(camera.position.distanceTo(tmpPt) * 0.07, 2.4, 7.5);
          entry.label.scale.set(k, k * 0.25, 1);
          entry.label.material.opacity = entry.active * 0.95;
        }
      }
    });

    for (let i = 0; i < packets.length; i++) {
      const p = packets[i];
      const curve = p.entry.curve;
      const len = Math.max(p.entry.len, 1);
      p.phase = (p.phase + (dt * p.speed * speedFactor) / len) % 1;
      const t = p.phase;
      const env = smoothstep(t, 0, 0.07) * smoothstep(1 - t, 0, 0.07);
      curve.getPoint(t, tmpPt);
      const typeColor = p.entry.baseColor;

      // arrowhead: cone axis (+Y) aligned with the analytic curve tangent (from -> to)
      tmpTan.copy(curve.v1).sub(curve.v0).multiplyScalar(2 * (1 - t));
      tmpTan.addScaledVector(tmpSeg.copy(curve.v2).sub(curve.v1), 2 * t);
      if (tmpTan.lengthSq() < 1e-8) tmpTan.set(0, 1, 0);
      tmpTan.normalize();
      qTmp.setFromUnitVectors(yAxis, tmpTan);
      sVec.setScalar(p.size * (0.4 + 0.6 * env));
      m4.compose(tmpPt, qTmp, sVec);
      packetCores.setMatrixAt(i, m4);
      tmpCol.copy(typeColor).lerp(white, 0.45).multiplyScalar(2.2);
      packetCores.setColorAt(i, tmpCol);

      const base = i * PTS_PER;
      // halo
      pgPos[base * 3] = tmpPt.x;
      pgPos[base * 3 + 1] = tmpPt.y;
      pgPos[base * 3 + 2] = tmpPt.z;
      tmpCol.copy(typeColor).multiplyScalar(1.5);
      pgCol[base * 3] = tmpCol.r;
      pgCol[base * 3 + 1] = tmpCol.g;
      pgCol[base * 3 + 2] = tmpCol.b;
      pgSize[base] = 1.0;
      pgAlpha[base] = 0.6 * env;
      // comet tail behind the arrowhead (constant ~0.28 world units between samples)
      const tailStep = 0.28 / len;
      for (let k = 1; k <= TRAIL; k++) {
        const idx = base + k;
        const tt = t - k * tailStep;
        const fade = 1 - k / (TRAIL + 1);
        if (tt < 0) {
          pgAlpha[idx] = 0;
          pgSize[idx] = 0.01;
        } else {
          curve.getPoint(tt, tmpPt);
          pgPos[idx * 3] = tmpPt.x;
          pgPos[idx * 3 + 1] = tmpPt.y;
          pgPos[idx * 3 + 2] = tmpPt.z;
          pgSize[idx] = 0.5 * fade + 0.08;
          pgAlpha[idx] = 0.6 * Math.pow(fade, 1.4) * env;
        }
        tmpCol.copy(typeColor).lerp(white, 0.25 * fade).multiplyScalar(1.6);
        pgCol[idx * 3] = tmpCol.r;
        pgCol[idx * 3 + 1] = tmpCol.g;
        pgCol[idx * 3 + 2] = tmpCol.b;
      }
    }
    packetCores.instanceMatrix.needsUpdate = true;
    if (packetCores.instanceColor) packetCores.instanceColor.needsUpdate = true;
    pgPosAttr.needsUpdate = true;
    pgColAttr.needsUpdate = true;
    pgSizeAttr.needsUpdate = true;
    pgAlphaAttr.needsUpdate = true;

    // MCP zone: follows the external server bubble, scales/fades with scenario membership
    if (mcpNode) {
      const mcpEntry = bubbleEntries.get('mcp');
      if (mcpEntry) zoneFollow.lerp(mcpEntry.group.position, 1 - Math.exp(-dt * 6));
      mcpZoneGroup.position.copy(zoneFollow);
      mcpLight.position.copy(zoneFollow);
      zoneVis = damp(zoneVis, zoneVisTarget, 4, dt);
      mcpZoneGroup.visible = zoneVis > 0.01;
      if (mcpZoneGroup.visible) {
        mcpZoneGroup.scale.setScalar(0.88 + 0.12 * zoneVis);
        for (const z of zoneFade) z.m.opacity = z.base * zoneVis;
        zoneSpin.forEach((s) => {
          if (s.scan) {
            s.obj.position.y = Math.sin(elapsed * 0.7) * (ZONE_H / 2 - 0.15);
          } else {
            s.obj.rotation.y = elapsed * s.rate;
          }
        });
        if (zoneLabel) zoneLabel.position.y = ZONE_H / 2 + 1.1 + Math.sin(elapsed * 0.9) * 0.08;
        mcpLight.intensity = 8 * zoneVis * (1 + 0.15 * Math.sin(elapsed * 2.1));
      }
    }
  }

  /* ---------------------------------------------------------------- labels / render / resize */
  const projVec = new THREE.Vector3();
  function updateLabels() {
    const w = view.w;
    const h = view.h;
    bubbleEntries.forEach((b) => {
      projVec.copy(b.group.position);
      projVec.y -= b.node.radius + 0.58;
      projVec.project(camera);
      const visible = projVec.z < 1 && projVec.z > -1;
      if (!visible) {
        b.tag.style.display = 'none';
        return;
      }
      b.tag.style.display = 'flex';
      const sx = (projVec.x * 0.5 + 0.5) * w;
      const sy = (-projVec.y * 0.5 + 0.5) * h;
      b.tag.style.transform = `translate3d(${sx.toFixed(1)}px, ${sy.toFixed(1)}px, 0) translate(-50%, -50%)`;
    });
  }

  function renderFrame() {
    if (composerOk && composer) {
      try {
        composer.render();
        return;
      } catch (err) {
        console.warn('[scene-visuals] Composer failed, falling back to direct render:', err);
        composerOk = false;
        shared.uLinearOut.value = 0;
      }
    }
    renderer.render(scene, camera);
  }

  function resize(width = window.innerWidth, height = window.innerHeight) {
    view.w = Math.max(1, Math.floor(width));
    view.h = Math.max(1, Math.floor(height));
    camera.aspect = view.w / view.h;
    camera.updateProjectionMatrix();
    renderer.setSize(view.w, view.h, false);
    if (composer) {
      try {
        composer.setSize(view.w, view.h);
        if (bloomPass) bloomPass.resolution.set(view.w, view.h);
      } catch (err) {
        console.warn('[scene-visuals] Composer resize failed:', err);
      }
    }
    updateViewScale();
  }

  function dispose() {
    bubbleEntries.forEach((b) => b.tag.remove());
    scene.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      const mats = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
      mats.forEach((m) => m.dispose());
    });
    glowTex.dispose();
    if (composer) composer.dispose();
    renderer.dispose();
  }

  // initial state: everything visible, packets idle until the coordinator sets a step
  updateCurves(0);

  return {
    renderer,
    scene,
    camera,
    composer,
    bloomPass,
    bubbleEntries,
    flowEdgeEntries,
    pickTargets,
    mcpZoneGroup,
    neuralCloud,
    skyMesh: sky,
    lights: { coreLight, mcpLight, keyLight },
    setStepVisuals,
    updateVisuals,
    updateLabels,
    renderFrame,
    resize,
    dispose,
    get composerActive() {
      return composerOk;
    },
    get coreFiring() {
      return coreFiringLast;
    },
  };
}
