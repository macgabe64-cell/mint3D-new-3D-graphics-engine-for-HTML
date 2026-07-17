// Mint3D — particles.js
// Particle system (emitters, presets, sprite painters) and image billboards.

import { Vec3 } from "./math.js";
import { Object3D } from "./scenegraph.js";

const PARTICLE_VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aCorner;      // -0.5..0.5 quad corner
layout(location = 1) in vec3 iPos;         // world position
layout(location = 2) in float iSize;       // world-space size
layout(location = 3) in vec4 iColor;       // rgb + alpha
layout(location = 4) in float iRot;        // billboard rotation, radians
layout(location = 5) in vec2 iStretch;     // per-particle extra x/y stretch multiplier
uniform mat4 uView;
uniform mat4 uProjection;
uniform vec2 uStretch;   // base x/y stretch from preset (used for rain streaks, sparks)
out vec2 vUV;
out vec4 vColor;
void main() {
  vUV = aCorner + 0.5;
  vColor = iColor;
  float c = cos(iRot), s = sin(iRot);
  vec2 corner = vec2(aCorner.x * uStretch.x * iStretch.x, aCorner.y * uStretch.y * iStretch.y);
  vec2 rotated = vec2(corner.x * c - corner.y * s, corner.x * s + corner.y * c);
  vec3 right = vec3(uView[0][0], uView[1][0], uView[2][0]);
  vec3 up    = vec3(uView[0][1], uView[1][1], uView[2][1]);
  vec3 worldPos = iPos + (right * rotated.x + up * rotated.y) * iSize;
  gl_Position = uProjection * uView * vec4(worldPos, 1.0);
}
`;

const PARTICLE_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
in vec4 vColor;
uniform sampler2D uSprite;
out vec4 outColor;
void main() {
  vec4 tex = texture(uSprite, vUV);
  float a = tex.a * vColor.a;
  if (a < 0.003) discard;
  outColor = vec4(tex.rgb * vColor.rgb, a);
}
`;

// Generates a small canvas-based sprite texture and uploads it as a GL
// texture. `draw(ctx, size)` does the actual procedural painting.
function _makeParticleSprite(gl, size, draw) {
  const cnv = document.createElement("canvas");
  cnv.width = cnv.height = size;
  const ctx = cnv.getContext("2d");
  draw(ctx, size);
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, cnv);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return tex;
}

// Small seeded PRNG helper shared by the procedural sprite painters below,
// so each sprite gets organic irregularity that's still deterministic
// (same sprite every reload, no visible "popping" between sessions).
function _makeRnd(seed) {
  let s = seed;
  return () => { s = (s * 9301 + 49297) % 233280; return s / 233280; };
}

// Soft radial dot — base for sparks, dust, snow.
function _spriteSoftDot(ctx, size) {
  const r = size / 2;
  const g = ctx.createRadialGradient(r, r, 0, r, r, r);
  g.addColorStop(0.0, "rgba(255,255,255,1)");
  g.addColorStop(0.4, "rgba(255,255,255,0.85)");
  g.addColorStop(1.0, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
}

// Layered fire-flame sprite: a tight hot core plus a taller, narrower,
// slightly irregular flame body tapering upward — reads as an actual
// flame silhouette rather than a plain glowing circle. Drawn in
// grayscale/alpha only; the emitter's per-particle color/tint is what
// actually colors it (additive blend), this sprite just shapes the glow.
function _spriteFlame(ctx, size) {
  ctx.clearRect(0, 0, size, size);
  const cx = size / 2;
  const rnd = _makeRnd(918273.4);

  // Tapering flame body: a soft vertical teardrop built from stacked,
  // horizontally-jittered radial blobs that narrow toward the top.
  const baseY = size * 0.86;
  const tipY = size * 0.06;
  const steps = 14;
  for (let i = 0; i < steps; i++) {
    const t = i / (steps - 1);            // 0 at base, 1 at tip
    const y = baseY + (tipY - baseY) * t;
    const widthAt = size * 0.34 * (1 - t * t * 0.92); // narrows fast near tip
    const jitterX = (rnd() - 0.5) * size * 0.06 * (1 - t * 0.6);
    const x = cx + jitterX;
    const rad = Math.max(1.2, widthAt);
    const alpha = (0.5 + 0.5 * (1 - t)) * (0.55 - t * 0.15);
    const g = ctx.createRadialGradient(x, y, 0, x, y, rad);
    g.addColorStop(0.0, `rgba(255,255,255,${Math.min(1, alpha * 1.6)})`);
    g.addColorStop(0.5, `rgba(255,255,255,${alpha * 0.9})`);
    g.addColorStop(1.0, "rgba(255,255,255,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.ellipse(x, y, rad, rad * 1.25, 0, 0, Math.PI * 2);
    ctx.fill();
  }
  // Bright hot core near the base, brightest point of the flame.
  const coreG = ctx.createRadialGradient(cx, baseY * 0.92, 0, cx, baseY * 0.92, size * 0.22);
  coreG.addColorStop(0.0, "rgba(255,255,255,1)");
  coreG.addColorStop(0.5, "rgba(255,255,255,0.75)");
  coreG.addColorStop(1.0, "rgba(255,255,255,0)");
  ctx.fillStyle = coreG;
  ctx.beginPath();
  ctx.ellipse(cx, baseY * 0.92, size * 0.22, size * 0.26, 0, 0, Math.PI * 2);
  ctx.fill();
}

// Small hot spark/ember core — tighter and brighter-centered than the
// generic soft dot, gives sparks a hard glinting point instead of a fuzzy
// blob.
function _spriteEmberCore(ctx, size) {
  ctx.clearRect(0, 0, size, size);
  const r = size / 2;
  const g = ctx.createRadialGradient(r, r, 0, r, r, r);
  g.addColorStop(0.0, "rgba(255,255,255,1)");
  g.addColorStop(0.25, "rgba(255,255,255,0.95)");
  g.addColorStop(0.6, "rgba(255,255,255,0.4)");
  g.addColorStop(1.0, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
}

// Wispy irregular blob — used for smoke/fog so puffs don't look like
// perfect circles stacked on top of each other. Multiple overlapping
// lumps at varied radii/alpha give it a rolling, cauliflower-like edge.
function _spriteSmoke(ctx, size) {
  ctx.clearRect(0, 0, size, size);
  const r = size / 2;
  const rnd = _makeRnd(12345.6789);
  // Base soft puff so the silhouette isn't just disconnected blobs.
  const baseG = ctx.createRadialGradient(r, r, 0, r, r, r * 0.85);
  baseG.addColorStop(0.0, "rgba(255,255,255,0.32)");
  baseG.addColorStop(0.6, "rgba(255,255,255,0.16)");
  baseG.addColorStop(1.0, "rgba(255,255,255,0)");
  ctx.fillStyle = baseG;
  ctx.fillRect(0, 0, size, size);
  for (let i = 0; i < 9; i++) {
    const ang = rnd() * Math.PI * 2;
    const dist = rnd() * r * 0.45;
    const cx = r + Math.cos(ang) * dist;
    const cy = r + Math.sin(ang) * dist * 0.85;
    const rad = r * (0.35 + rnd() * 0.45);
    const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, rad);
    const alpha = 0.22 + rnd() * 0.2;
    g.addColorStop(0.0, `rgba(255,255,255,${alpha})`);
    g.addColorStop(0.55, `rgba(255,255,255,${alpha * 0.45})`);
    g.addColorStop(1.0, "rgba(255,255,255,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.fill();
  }
}

// Elongated vertical streak — sparks / falling embers.
function _spriteStreak(ctx, size) {
  ctx.clearRect(0, 0, size, size);
  const g = ctx.createLinearGradient(0, 0, 0, size);
  g.addColorStop(0.0, "rgba(255,255,255,0)");
  g.addColorStop(0.15, "rgba(255,255,255,0.9)");
  g.addColorStop(0.85, "rgba(255,255,255,0.9)");
  g.addColorStop(1.0, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  const w = size * 0.14;
  ctx.fillRect((size - w) / 2, 0, w, size);
}

// Soft round sparkle — snowflakes, with a faint hint of 6-point structure
// so flakes read as more than plain dots without costing extra geometry.
function _spriteSnow(ctx, size) {
  ctx.clearRect(0, 0, size, size);
  const r = size / 2;
  const g = ctx.createRadialGradient(r, r, 0, r, r, r);
  g.addColorStop(0.0, "rgba(255,255,255,1)");
  g.addColorStop(0.5, "rgba(255,255,255,0.7)");
  g.addColorStop(1.0, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  ctx.strokeStyle = "rgba(255,255,255,0.35)";
  ctx.lineWidth = Math.max(1, size * 0.02);
  ctx.save();
  ctx.translate(r, r);
  for (let i = 0; i < 3; i++) {
    ctx.rotate(Math.PI / 3);
    ctx.beginPath();
    ctx.moveTo(-r * 0.55, 0);
    ctx.lineTo(r * 0.55, 0);
    ctx.stroke();
  }
  ctx.restore();
}

export const PARTICLE_SPRITE_PAINTERS = {
  dot: _spriteSoftDot,
  flame: _spriteFlame,
  ember: _spriteEmberCore,
  smoke: _spriteSmoke,
  streak: _spriteStreak,
  snow: _spriteSnow,
};

// Particle behavior presets. Each preset defines spawn/physics/appearance
// rules consumed by ParticleEmitter's per-frame simulation step below.
// sizeStart/sizeEnd define how a particle's size interpolates over its
// lifetime (t=0 -> t=1), letting fire shrink to nothing while smoke puffs
// expand as they rise and disperse, etc.
export const PARTICLE_PRESETS = {
  fire: {
    sprite: "flame", blend: "additive",
    rateBase: 70, lifeMin: 0.45, lifeMax: 0.95,
    sizeStart: 0.26, sizeEnd: 0.05, sizeVar: 0.35,
    speedMin: 0.7, speedMax: 1.6, spread: 0.3,
    gravity: 2.1,           // buoyancy (upward accel, positive = up)
    drag: 0.5,
    turbulence: 2.6, turbFreq: 2.4, noiseOctaves: 3,
    colorStart: [1.0, 0.97, 0.75], colorMid: [1.0, 0.45, 0.06], colorEnd: [0.22, 0.04, 0.02],
    alphaCurve: "fire",
    rotationSpeed: 0.5,
    stretch: [1, 1.3],
    stretchWithVelocity: 0.35,  // extra elongation along motion direction (flame licks)
    flicker: 0.35, flickerSpeed: 14,   // per-particle brightness flicker amount/speed
    emitShape: "disc", emitRadius: 0.16,
  },
  smoke: {
    sprite: "smoke", blend: "normal",
    rateBase: 8, lifeMin: 2.5, lifeMax: 4.5,
    sizeStart: 0.35, sizeEnd: 1.8, sizeVar: 0.3,
    speedMin: 0.25, speedMax: 0.55, spread: 0.25,
    gravity: 0.55,
    drag: 0.15,
    turbulence: 1.1, turbFreq: 0.7, noiseOctaves: 3,
    colorStart: [0.62, 0.6, 0.58], colorMid: [0.4, 0.39, 0.38], colorEnd: [0.25, 0.25, 0.26],
    alphaCurve: "smoke",
    rotationSpeed: 0.15,
    stretch: [1, 1],
    flicker: 0, flickerSpeed: 0,
    emitShape: "disc", emitRadius: 0.15,
  },
  snow: {
    sprite: "snow", blend: "normal",
    rateBase: 40, lifeMin: 4.0, lifeMax: 7.0,
    sizeStart: 0.05, sizeEnd: 0.09, sizeVar: 0.5,
    speedMin: 0.4, speedMax: 0.9, spread: 1.0,
    gravity: -0.5,
    drag: 0.05,
    turbulence: 1.4, turbFreq: 0.6, noiseOctaves: 2,
    colorStart: [1, 1, 1], colorMid: [1, 1, 1], colorEnd: [1, 1, 1],
    alphaCurve: "snow",
    rotationSpeed: 0.4,
    stretch: [1, 1],
    flicker: 0, flickerSpeed: 0,
    emitShape: "box", emitRadius: 4.0, emitHeight: 5.0,
    isPrecip: true, windFactor: 0.5,
  },
  sparks: {
    sprite: "ember", blend: "additive",
    rateBase: 45, lifeMin: 0.35, lifeMax: 0.75,
    sizeStart: 0.05, sizeEnd: 0.02, sizeVar: 0.4,
    speedMin: 1.8, speedMax: 4.2, spread: 0.9,
    gravity: -6.0,
    drag: 0.5,
    turbulence: 0.3, turbFreq: 3.0, noiseOctaves: 1,
    colorStart: [1.0, 0.95, 0.7], colorMid: [1.0, 0.6, 0.15], colorEnd: [0.5, 0.1, 0.02],
    alphaCurve: "spark",
    rotationSpeed: 0,
    stretch: [0.3, 2.6],
    stretchWithVelocity: 0.5,
    flicker: 0.5, flickerSpeed: 30,
    velocityAligned: true,
    emitShape: "disc", emitRadius: 0.08,
  },
  dust: {
    sprite: "dot", blend: "normal",
    rateBase: 10, lifeMin: 3.0, lifeMax: 6.0,
    sizeStart: 0.06, sizeEnd: 0.16, sizeVar: 0.5,
    speedMin: 0.05, speedMax: 0.25, spread: 1.0,
    gravity: 0.02,
    drag: 0.1,
    turbulence: 0.6, turbFreq: 0.35, noiseOctaves: 2,
    colorStart: [0.75, 0.68, 0.55], colorMid: [0.7, 0.63, 0.5], colorEnd: [0.6, 0.55, 0.45],
    alphaCurve: "dust",
    rotationSpeed: 0.1,
    stretch: [1, 1],
    flicker: 0, flickerSpeed: 0,
    emitShape: "box", emitRadius: 1.2, emitHeight: 1.0,
  },
  fog: {
    sprite: "smoke", blend: "normal",
    rateBase: 3, lifeMin: 6.0, lifeMax: 10.0,
    sizeStart: 1.2, sizeEnd: 3.0, sizeVar: 0.3,
    speedMin: 0.05, speedMax: 0.15, spread: 1.0,
    gravity: 0.0,
    drag: 0.05,
    turbulence: 0.25, turbFreq: 0.15, noiseOctaves: 2,
    colorStart: [0.75, 0.78, 0.8], colorMid: [0.75, 0.78, 0.8], colorEnd: [0.75, 0.78, 0.8],
    alphaCurve: "fog",
    rotationSpeed: 0.05,
    stretch: [1, 1],
    flicker: 0, flickerSpeed: 0,
    emitShape: "box", emitRadius: 2.5, emitHeight: 0.4,
  },
  embers: {
    sprite: "ember", blend: "additive",
    rateBase: 14, lifeMin: 2.0, lifeMax: 3.5,
    sizeStart: 0.035, sizeEnd: 0.015, sizeVar: 0.5,
    speedMin: 0.3, speedMax: 0.9, spread: 0.5,
    gravity: 0.9,
    drag: 0.3,
    turbulence: 1.6, turbFreq: 1.6, noiseOctaves: 2,
    colorStart: [1.0, 0.8, 0.3], colorMid: [1.0, 0.4, 0.1], colorEnd: [0.3, 0.05, 0.0],
    alphaCurve: "spark",
    rotationSpeed: 0.2,
    stretch: [1, 1],
    flicker: 0.6, flickerSpeed: 10,
    emitShape: "disc", emitRadius: 0.2,
  },
};

// Shared instanced-quad geometry + shader program, reused by every emitter
// instance so we compile the sprite shader once regardless of how many
// fire/smoke/rain emitters the user adds.
export class ParticleRendererShared {
  constructor(gl) {
    this.gl = gl;
    this.program = Material.compile(gl, PARTICLE_VERT_SRC, PARTICLE_FRAG_SRC);
    this.uniforms = Material.cacheUniforms(gl, this.program, [
      "uView", "uProjection", "uSprite", "uStretch"
    ]);
    this.quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
      -0.5, -0.5,  0.5, -0.5,  0.5, 0.5,
      -0.5, -0.5,  0.5, 0.5,  -0.5, 0.5
    ]), gl.STATIC_DRAW);
    this.sprites = {};
    for (const key in PARTICLE_SPRITE_PAINTERS) {
      this.sprites[key] = _makeParticleSprite(gl, 64, PARTICLE_SPRITE_PAINTERS[key]);
    }
  }
  getSprite(name) { return this.sprites[name] || this.sprites.dot; }
}

// Cheap deterministic 3D "turbulence" field: three offset sine lattices
// summed together. Not true Perlin noise, but gives fire/smoke/dust a
// convincing non-repeating organic drift at a fraction of the cost.
function _turbulence3(x, y, z, t) {
  const n1 = Math.sin(x * 1.7 + t * 1.3) * Math.cos(y * 1.3 - t * 0.7) * Math.sin(z * 1.9 + t);
  const n2 = Math.sin(x * 3.1 - t * 0.9 + 4.0) * Math.cos(z * 2.7 + t * 1.1);
  const n3 = Math.cos(y * 2.3 + t * 0.5 + 1.7) * Math.sin(x * 1.1 - z * 1.3 + t * 0.8);
  return (n1 * 0.5 + n2 * 0.3 + n3 * 0.2);
}

// Fractal ("turbulent") version of the field above: sums several octaves
// of _turbulence3 at increasing frequency/decreasing amplitude, the same
// trick real fractal-noise fire shaders use to get both large lazy licks
// of flame AND small fast flicker instead of one uniform wobble frequency.
// Falls back gracefully to a single octave when 0 <= gain is small so
// cheap presets (fog, dust) can skip the extra cost via fewer octaves.
function _turbulenceFractal3(x, y, z, t, octaves) {
  let sum = 0, amp = 1, freq = 1, norm = 0;
  for (let o = 0; o < octaves; o++) {
    sum += _turbulence3(x * freq, y * freq, z * freq, t * (1 + o * 0.35)) * amp;
    norm += amp;
    amp *= 0.55;
    freq *= 2.05;
  }
  return sum / norm;
}

// Fast hash-based flicker value in [0,1), stable per-particle (via seed)
// but changing every frame — used to drive fire/ember/spark brightness
// flicker without needing a stored RNG state per particle.
function _flicker01(seed, t) {
  const x = Math.sin(seed * 12.9898 + t * 37.719) * 43758.5453;
  return x - Math.floor(x);
}

// One emitter: a scene object (selectable, movable with the gizmo like
// everything else) that spawns/simulates/draws its own pool of particles.
export class ParticleEmitter extends Object3D {
  constructor(gl, shared, type = "fire") {
    super();
    this.gl = gl;
    this.shared = shared;
    this.type = type;
    this.preset = { ...PARTICLE_PRESETS[type] };
    this.isParticleEmitter = true;
    this._name = type.charAt(0).toUpperCase() + type.slice(1);

    this.enabled = true;
    this.rateMultiplier = 1.0;   // user "Amount" slider
    this.sizeMultiplier = 1.0;
    this.speedMultiplier = 1.0;
    this.colorTint = [1, 1, 1];
    this.windDir = new Vec3(1, 0, 0.3); // used by rain/snow for slant
    this.windStrength = 0.6;
    this.areaScale = new Vec3(1, 1, 1); // multiplies emitShape size, lets user resize coverage (e.g. rain over whole scene)
    this.bounds = null; // optional {minY,maxY} recycle plane for precip, world-space

    // ---- Full behavior/look customization overrides ----
    // Each of these mirrors a PARTICLE_PRESETS field but lives on the
    // instance so the user can freely tweak an emitter's behavior and
    // appearance without editing the shared preset table. `setType()`
    // resets these back to the chosen preset's defaults; any of them can
    // then be independently overridden via the UI or by other code.
    this.turbulenceMultiplier = 1.0;   // extra multiplier on top of preset turbulence
    this.gravityMultiplier = 1.0;      // extra multiplier on top of preset buoyancy/gravity
    this.flickerMultiplier = 1.0;      // extra multiplier on top of preset flicker amount
    this.lifeMultiplier = 1.0;         // scales lifeMin/lifeMax together
    this.spreadOverride = null;        // null = use preset.spread; else 0..1 replaces it
    this.customColorStart = null;      // null = use preset color; else [r,g,b] override
    this.customColorMid = null;
    this.customColorEnd = null;

    this.maxParticles = type === "snow" ? 1200 : 500;
    this._alive = 0;
    this._spawnAccum = 0;
    this.instanceStride = 11; // pos(3) + size(1) + color(4) + rot(1) + stretch(2)
    this.instanceBuf = gl.createBuffer();
    this.vao = gl.createVertexArray();
    this._allocatePools(this.maxParticles);
  }

  // (Re)allocates the CPU struct-of-arrays pool and the GPU instance buffer
  // for a given capacity. Called once from the constructor, and again from
  // setMaxParticles() whenever the user changes an emitter's particle cap —
  // WebGL buffers can't be resized in place, so this rebuilds the VAO's
  // attribute bindings against a freshly-sized buffer each time.
  _allocatePools(n) {
    const gl = this.gl, shared = this.shared;
    this.px = new Float32Array(n);
    this.py = new Float32Array(n);
    this.pz = new Float32Array(n);
    this.vx = new Float32Array(n);
    this.vy = new Float32Array(n);
    this.vz = new Float32Array(n);
    this.age = new Float32Array(n);
    this.life = new Float32Array(n);
    this.size0 = new Float32Array(n);
    this.rot = new Float32Array(n);
    this.rotSpeed = new Float32Array(n);
    this.seed = new Float32Array(n);
    this.stretchExtra = new Float32Array(n);

    this.instanceData = new Float32Array(n * this.instanceStride);

    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, shared.quadBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.instanceData.byteLength, gl.DYNAMIC_DRAW);
    const stride = this.instanceStride * 4;
    gl.enableVertexAttribArray(1); // pos
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2); // size
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, stride, 12);
    gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3); // color
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, stride, 16);
    gl.vertexAttribDivisor(3, 1);
    gl.enableVertexAttribArray(4); // rot
    gl.vertexAttribPointer(4, 1, gl.FLOAT, false, stride, 32);
    gl.vertexAttribDivisor(4, 1);
    gl.enableVertexAttribArray(5); // stretch
    gl.vertexAttribPointer(5, 2, gl.FLOAT, false, stride, 36);
    gl.vertexAttribDivisor(5, 1);
    gl.bindVertexArray(null);
  }

  // Change how many particles this emitter can have alive at once. Live
  // particles are preserved (copied into the new, differently-sized pool)
  // rather than clearing the effect, so dragging the slider doesn't cause
  // a visible pop/restart.
  setMaxParticles(n) {
    n = Math.max(1, Math.floor(n));
    if (n === this.maxParticles) return;
    const keep = Math.min(this._alive, n);
    const old = {
      px: this.px, py: this.py, pz: this.pz, vx: this.vx, vy: this.vy, vz: this.vz,
      age: this.age, life: this.life, size0: this.size0, rot: this.rot,
      rotSpeed: this.rotSpeed, seed: this.seed, stretchExtra: this.stretchExtra,
    };
    this.maxParticles = n;
    this._allocatePools(n);
    for (const key in old) {
      this[key].set(old[key].subarray(0, keep));
    }
    this._alive = keep;
  }

  _spawnOne(i) {
    const p = this.preset;
    const wp = this.getWorldPosition();
    let lx = 0, ly = 0, lz = 0;
    if (p.emitShape === "disc") {
      const r = p.emitRadius * Math.sqrt(Math.random()) * this.areaScale.x;
      const a = Math.random() * Math.PI * 2;
      lx = Math.cos(a) * r; lz = Math.sin(a) * r; ly = 0;
    } else { // box
      lx = (Math.random() - 0.5) * 2 * p.emitRadius * this.areaScale.x;
      lz = (Math.random() - 0.5) * 2 * p.emitRadius * this.areaScale.z;
      ly = (Math.random() - 0.5) * (p.emitHeight || 1) * this.areaScale.y;
    }
    this.px[i] = wp.x + lx; this.py[i] = wp.y + ly; this.pz[i] = wp.z + lz;

    const speed = (p.speedMin + Math.random() * (p.speedMax - p.speedMin)) * this.speedMultiplier;
    const spread = this.spreadOverride != null ? this.spreadOverride : p.spread;
    if (p.isPrecip) {
      // Falls mostly straight down/up with slight wind-driven slant.
      this.vx[i] = this.windDir.x * this.windStrength * p.windFactor;
      this.vy[i] = p.gravity >= 0 ? speed : -speed;
      this.vz[i] = this.windDir.z * this.windStrength * p.windFactor;
    } else {
      const spreadA = (Math.random() - 0.5) * Math.PI * spread;
      const spreadB = Math.random() * Math.PI * 2;
      const upBias = 1.0 - spread * 0.5;
      this.vx[i] = Math.sin(spreadA) * Math.cos(spreadB) * speed;
      this.vz[i] = Math.sin(spreadA) * Math.sin(spreadB) * speed;
      this.vy[i] = Math.cos(spreadA) * speed * Math.max(0.2, upBias);
    }

    this.age[i] = 0;
    const lifeMin = p.lifeMin * this.lifeMultiplier, lifeMax = p.lifeMax * this.lifeMultiplier;
    this.life[i] = lifeMin + Math.random() * (lifeMax - lifeMin);
    this.size0[i] = 1 + (Math.random() - 0.5) * p.sizeVar; // per-particle size variance factor
    this.rot[i] = Math.random() * Math.PI * 2;
    this.rotSpeed[i] = (Math.random() - 0.5) * p.rotationSpeed;
    this.seed[i] = Math.random() * 1000;
    this.stretchExtra[i] = 0;
  }

  setType(type) {
    this.type = type;
    this.preset = { ...PARTICLE_PRESETS[type] };
    this._name = type.charAt(0).toUpperCase() + type.slice(1);
    this._alive = 0; // reset pool so old particles from a different preset don't linger
    // Reset all customization overrides back to this preset's defaults.
    this.turbulenceMultiplier = 1.0;
    this.gravityMultiplier = 1.0;
    this.flickerMultiplier = 1.0;
    this.lifeMultiplier = 1.0;
    this.spreadOverride = null;
    this.customColorStart = null;
    this.customColorMid = null;
    this.customColorEnd = null;
  }

  update(dt, simTime) {
    if (dt <= 0) return;
    const p = this.preset;

    if (this.enabled && !this._hidden) {
      const rate = p.rateBase * this.rateMultiplier;
      this._spawnAccum += rate * dt;
      while (this._spawnAccum >= 1 && this._alive < this.maxParticles) {
        this._spawnAccum -= 1;
        this._spawnOne(this._alive);
        this._alive++;
      }
      // Pool saturated: keep it feeling alive by recycling a random slot
      // rather than freezing spawn entirely once maxParticles is reached.
      if (this._alive >= this.maxParticles && this._spawnAccum >= 1) {
        this._spawnAccum -= 1;
        this._spawnOne(Math.floor(Math.random() * this.maxParticles));
      }
    }

    const turbAmt = p.turbulence * this.turbulenceMultiplier;
    const octaves = p.noiseOctaves || 1;
    const gravAmt = p.gravity * this.gravityMultiplier;

    let write = 0;
    for (let i = 0; i < this._alive; i++) {
      this.age[i] += dt;
      if (this.age[i] >= this.life[i]) continue; // drop (compact below)

      if (turbAmt > 0) {
        const t = simTime * p.turbFreq + this.seed[i];
        const tx = octaves > 1
          ? _turbulenceFractal3(this.px[i] * 0.5, this.py[i] * 0.5, this.pz[i] * 0.5, t, octaves)
          : _turbulence3(this.px[i] * 0.5, this.py[i] * 0.5, this.pz[i] * 0.5, t);
        const tz = octaves > 1
          ? _turbulenceFractal3(this.pz[i] * 0.5 + 5.0, this.py[i] * 0.5, this.px[i] * 0.5, t, octaves)
          : _turbulence3(this.pz[i] * 0.5 + 5.0, this.py[i] * 0.5, this.px[i] * 0.5, t);
        this.vx[i] += tx * turbAmt * dt;
        this.vz[i] += tz * turbAmt * dt;
      }
      // Buoyancy/gravity along Y (positive = rises, e.g. fire/smoke heat;
      // negative = falls, e.g. rain/snow/sparks).
      this.vy[i] += gravAmt * dt;
      if (p.drag > 0) {
        const damp = Math.exp(-p.drag * dt);
        this.vx[i] *= damp; this.vz[i] *= damp;
        if (!p.isPrecip) this.vy[i] *= damp;
      }

      this.px[i] += this.vx[i] * dt;
      this.py[i] += this.vy[i] * dt;
      this.pz[i] += this.vz[i] * dt;
      this.rot[i] += this.rotSpeed[i];

      // Elongate along the direction of travel proportional to speed —
      // gives fast-moving flame licks/sparks a sense of motion/heat-rise
      // instead of every particle looking like a static stamped sprite.
      if (p.stretchWithVelocity) {
        const spd = Math.hypot(this.vx[i], this.vy[i], this.vz[i]);
        this.stretchExtra[i] = Math.min(2.5, spd * p.stretchWithVelocity);
      }

      // Precipitation recycles at a floor/ceiling plane instead of dying
      // outright, so rain/snow looks continuous rather than pulsing.
      if (p.isPrecip && this.bounds) {
        if ((p.gravity < 0 && this.py[i] <= this.bounds.minY) ||
            (p.gravity >= 0 && this.py[i] >= this.bounds.maxY)) {
          this.age[i] = this.life[i];
          continue;
        }
      }

      if (write !== i) {
        this.px[write]=this.px[i]; this.py[write]=this.py[i]; this.pz[write]=this.pz[i];
        this.vx[write]=this.vx[i]; this.vy[write]=this.vy[i]; this.vz[write]=this.vz[i];
        this.age[write]=this.age[i]; this.life[write]=this.life[i];
        this.size0[write]=this.size0[i]; this.rot[write]=this.rot[i];
        this.rotSpeed[write]=this.rotSpeed[i]; this.seed[write]=this.seed[i];
        this.stretchExtra[write]=this.stretchExtra[i];
      }
      write++;
    }
    this._alive = write;

    // Build GPU instance buffer from the (now-compacted) live particle set.
    const d = this.instanceData;
    const flickerAmt = (p.flicker || 0) * this.flickerMultiplier;
    const flickerSpd = p.flickerSpeed || 0;
    for (let i = 0; i < this._alive; i++) {
      const tFrac = Math.min(1, this.age[i] / this.life[i]);
      let size = (p.sizeStart + (p.sizeEnd - p.sizeStart) * tFrac) * this.size0[i] * this.sizeMultiplier;
      const [r, g, b] = this._colorAtT(tFrac);
      let alpha = this._alphaAtT(tFrac);

      // Flicker: fast per-particle brightness/alpha wobble driven by a
      // cheap hash noise, the thing that makes fire/embers/sparks read as
      // "alive" instead of smoothly fading like a generic sprite.
      let brightness = 1;
      if (flickerAmt > 0) {
        const fl = _flicker01(this.seed[i], simTime * flickerSpd);
        brightness = 1 - flickerAmt * 0.5 + fl * flickerAmt;
        alpha *= (1 - flickerAmt * 0.3) + fl * (flickerAmt * 0.3);
      }

      const o = i * this.instanceStride;
      d[o] = this.px[i]; d[o+1] = this.py[i]; d[o+2] = this.pz[i];
      d[o+3] = size;
      d[o+4] = r * this.colorTint[0] * brightness;
      d[o+5] = g * this.colorTint[1] * brightness;
      d[o+6] = b * this.colorTint[2] * brightness;
      d[o+7] = Math.max(0, alpha);
      d[o+8] = p.velocityAligned ? Math.atan2(this.vy[i], Math.hypot(this.vx[i], this.vz[i])) : this.rot[i];
      d[o+9] = 1 + this.stretchExtra[i];   // extra x-stretch multiplier (velocity-aligned axis)
      d[o+10] = 1 + this.stretchExtra[i] * 0.6; // extra y-stretch multiplier
    }
  }

  _colorAtT(t) {
    const p = this.preset;
    const cs = this.customColorStart || p.colorStart;
    const cm = this.customColorMid || p.colorMid;
    const ce = this.customColorEnd || p.colorEnd;
    if (t < 0.5) {
      const k = t / 0.5;
      return [
        cs[0] + (cm[0] - cs[0]) * k,
        cs[1] + (cm[1] - cs[1]) * k,
        cs[2] + (cm[2] - cs[2]) * k,
      ];
    } else {
      const k = (t - 0.5) / 0.5;
      return [
        cm[0] + (ce[0] - cm[0]) * k,
        cm[1] + (ce[1] - cm[1]) * k,
        cm[2] + (ce[2] - cm[2]) * k,
      ];
    }
  }

  _alphaAtT(t) {
    switch (this.preset.alphaCurve) {
      case "fire":  return Math.sin(Math.min(1,t*4)*Math.PI*0.5) * (1 - t*t*t);
      case "smoke": return Math.sin(Math.min(1,t*3)*Math.PI*0.5) * (1 - t) * 0.85;
      case "snow":  return 0.8 * (1 - Math.max(0, t - 0.85) / 0.15);
      case "spark": return (1 - t) * (1 - t);
      case "dust":  return Math.sin(Math.min(1,t*2)*Math.PI*0.5) * (1 - t) * 0.35;
      case "fog":   return Math.sin(t * Math.PI) * 0.3;
      default: return 1 - t;
    }
  }

  render(camera) {
    if (this._alive === 0 || this._hidden) return;
    const gl = this.gl, shared = this.shared, u = shared.uniforms;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.instanceData, 0, this._alive * this.instanceStride);

    gl.useProgram(shared.program);
    gl.uniformMatrix4fv(u.uView, false, camera.getViewMatrix().e);
    gl.uniformMatrix4fv(u.uProjection, false, camera.projectionMatrix.e);
    gl.uniform2f(u.uStretch, this.preset.stretch[0], this.preset.stretch[1]);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, shared.getSprite(this.preset.sprite));
    gl.uniform1i(u.uSprite, 0);

    gl.depthMask(false);
    gl.enable(gl.BLEND);
    if (this.preset.blend === "additive") gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    else gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    gl.bindVertexArray(this.vao);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, this._alive);
    gl.bindVertexArray(null);

    gl.disable(gl.BLEND);
    gl.depthMask(true);
  }

  get count() { return this._alive; }

  dispose() {
    const gl = this.gl;
    gl.deleteBuffer(this.instanceBuf);
    gl.deleteVertexArray(this.vao);
  }
}


/* --------------------------- 5c. TRANSPARENT IMAGE BILLBOARDS --------------
   Import any PNG (or other image with an alpha channel) as a flat card in
   the scene whose transparent pixels are genuinely see-through — not just
   faded, actually cut out — regardless of what's behind them. This uses its
   own tiny unlit shader (rather than the main PBR material path) so alpha
   is taken directly from the source image with a cutoff/blend choice, and
   doesn't get tangled up with the PBR shader's opacity/refraction/fresnel
   logic, which treats "opacity" as a uniform slider rather than per-pixel
   texture alpha. Good for leaves, grass cards, decals, cut-out characters,
   UI icons placed in-world, logos, etc. -------------------------------- */

const IMGBB_VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aCorner; // -0.5..0.5 quad corner
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
uniform float uBillboard;  // 1 = always face camera, 0 = use uModel rotation as-is
out vec2 vUV;
void main() {
  vUV = vec2(aCorner.x + 0.5, 0.5 - aCorner.y);
  vec3 worldPos;
  if (uBillboard > 0.5) {
    vec3 right = vec3(uView[0][0], uView[1][0], uView[2][0]);
    vec3 up    = vec3(uView[0][1], uView[1][1], uView[2][1]);
    vec3 center = vec3(uModel[3][0], uModel[3][1], uModel[3][2]);
    float sx = length(vec3(uModel[0][0], uModel[0][1], uModel[0][2]));
    float sy = length(vec3(uModel[1][0], uModel[1][1], uModel[1][2]));
    worldPos = center + (right * aCorner.x * sx + up * aCorner.y * sy);
  } else {
    worldPos = (uModel * vec4(aCorner.x, aCorner.y, 0.0, 1.0)).xyz;
  }
  gl_Position = uProjection * uView * vec4(worldPos, 1.0);
}
`;

const IMGBB_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uImage;
uniform float uOpacity;
uniform float uAlphaCutoff;  // 0 = smooth alpha blend, >0 = hard cutout threshold
uniform float uTint;         // 0..1, blends toward uTintColor
uniform vec3 uTintColor;
out vec4 outColor;
void main() {
  vec4 tex = texture(uImage, vUV);
  float a = tex.a * uOpacity;
  if (uAlphaCutoff > 0.0) {
    if (tex.a < uAlphaCutoff) discard;
    a = uOpacity;
  }
  if (a < 0.004) discard;
  vec3 rgb = mix(tex.rgb, uTintColor, uTint);
  outColor = vec4(rgb, a);
}
`;

export class ImageBillboardRendererShared {
  constructor(gl) {
    this.gl = gl;
    this.program = Material.compile(gl, IMGBB_VERT_SRC, IMGBB_FRAG_SRC);
    this.uniforms = Material.cacheUniforms(gl, this.program, [
      "uModel", "uView", "uProjection", "uImage", "uOpacity",
      "uAlphaCutoff", "uBillboard", "uTint", "uTintColor"
    ]);
    this.quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
      -0.5, -0.5,  0.5, -0.5,  0.5, 0.5,
      -0.5, -0.5,  0.5, 0.5,  -0.5, 0.5
    ]), gl.STATIC_DRAW);
  }
}

// A single imported transparent image, placed in the scene as a flat card.
// Supports two modes: billboard (always faces the camera — good for
// foliage/particles-by-hand/UI-in-world) or fixed-plane (respects its own
// rotation — good for decals/posters/signs stuck to a wall).
export class ImageBillboard extends Object3D {
  constructor(gl, shared, image, name) {
    super();
    this.gl = gl;
    this.shared = shared;
    this.isImageBillboard = true;
    this._name = name || "Image";
    this.scale.set(1, 1, 1);
    this.opacity = 1.0;
    this.alphaCutoff = 0.0;   // 0 = soft alpha blend; e.g. 0.5 = hard cutout at 50% alpha
    this.billboardMode = true; // true = always face camera
    this.tint = 0.0;
    this.tintColor = [1, 1, 1];
    this.doubleSided = true;

    this.aspect = image.width / Math.max(1, image.height);
    // Default scale keeps the card at a reasonable ~1 unit tall, aspect-correct.
    this.scale.set(this.aspect, 1, 1);

    this.texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    // Straight (non-premultiplied) alpha, matching how the source PNG's
    // alpha channel is authored — premultiplying here would darken
    // semi-transparent edge pixels (soft feathered cutouts, antialiased
    // edges) instead of leaving them a clean blend of image-color + alpha.
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);

    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, shared.quadBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    // Picking radius for pickObjectAt's sphere test, roughly matching the card size.
    this._pickRadius = 0.6;
  }

  render(camera) {
    if (this._hidden) return;
    const gl = this.gl, shared = this.shared, u = shared.uniforms;
    gl.useProgram(shared.program);
    this.updateWorldMatrix(this.parent ? this.parent.worldMatrix : null);
    gl.uniformMatrix4fv(u.uModel, false, this.worldMatrix.e);
    gl.uniformMatrix4fv(u.uView, false, camera.getViewMatrix().e);
    gl.uniformMatrix4fv(u.uProjection, false, camera.projectionMatrix.e);
    gl.uniform1f(u.uOpacity, this.opacity);
    gl.uniform1f(u.uAlphaCutoff, this.alphaCutoff);
    gl.uniform1f(u.uBillboard, this.billboardMode ? 1 : 0);
    gl.uniform1f(u.uTint, this.tint);
    gl.uniform3fv(u.uTintColor, this.tintColor);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.uniform1i(u.uImage, 0);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    // Alpha-cutout mode can safely write depth (hard edge = no sorting
    // issues); soft blend mode should not, matching the engine's existing
    // transparent-pass convention.
    const writeDepth = this.alphaCutoff > 0.0;
    gl.depthMask(writeDepth);
    if (this.doubleSided) gl.disable(gl.CULL_FACE);

    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.bindVertexArray(null);

    if (this.doubleSided) gl.enable(gl.CULL_FACE);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  dispose() {
    const gl = this.gl;
    if (!this._sharedTexture) gl.deleteTexture(this.texture);
    gl.deleteVertexArray(this.vao);
  }
}


/* --------------------------- 6b. ANIMATION SYSTEM -------------------------- */

// A single property track: an array of {time, value} keyframes for one
// target property ('position', 'rotation', or 'scale') on an Object3D.
