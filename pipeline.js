// Mint3D — pipeline.js
// Post-processing pipeline: ShadowMap, SSAO, RealtimeGI (voxel GI), PostFX
// (bloom/god-rays/lens-flare/SSR/composite/FXAA), PathTracer (offline BVH path tracer).

import { Vec3, Mat4 } from "./math.js";
import { Camera } from "./scenegraph.js";
import { Geometry } from "./loaders.js";
import { Material, Mesh } from "./mesh.js";

const SHADOW_VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPosition;
uniform mat4 uModel;
uniform mat4 uLightViewProj;
void main() {
  gl_Position = uLightViewProj * uModel * vec4(aPosition, 1.0);
}
`;

// No color output needed — WebGL2 writes depth automatically. An empty
// fragment shader is still required by the pipeline.
const SHADOW_FRAG_SRC = `#version 300 es
precision highp float;
void main() {}
`;

export class ShadowMap {
  constructor(gl, size = 2048) {
    this.gl = gl;
    this.size = size;

    this.program = Material.compile(gl, SHADOW_VERT_SRC, SHADOW_FRAG_SRC);
    this.uniforms = Material.cacheUniforms(gl, this.program, ["uModel", "uLightViewProj"]);

    this.depthTexture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.depthTexture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, size, size, 0,
      gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    // Border color of "far" (1.0) so points sampled outside the frustum are
    // treated as unoccluded rather than wrongly shadowed.
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.NONE);

    this.fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.depthTexture, 0);
    gl.drawBuffers([gl.NONE]); // depth-only, no color attachment
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    this.lightViewProj = new Mat4();
    // World-space half-extent of the shadow frustum. Scene content outside
    // this box (centered on the focus point) won't cast/receive shadows.
    this.frustumSize = 18;
    this.near = 0.5;
    this.far = 60;
  }

  // Rebuilds the light's view-projection matrix, framed around `focus`
  // (typically the camera target / scene center) so the limited-resolution
  // shadow map stays sharp around what the player can actually see.
  updateMatrix(light, focus) {
    const dir = light.getDirection(); // direction light travels (toward scene)
    const eye = Vec3.sub(focus, dir.clone().scale(this.far * 0.5));
    const up = Math.abs(dir.y) > 0.99 ? new Vec3(0, 0, 1) : new Vec3(0, 1, 0);
    const view = Mat4.lookAt(eye, focus, up);
    const proj = Mat4.ortho(-this.frustumSize, this.frustumSize, -this.frustumSize, this.frustumSize, this.near, this.far);
    Mat4.multiply(proj, view, this.lightViewProj);
  }

  // Swaps the depth texture for a new resolution (e.g. when the user changes
  // shadow quality at runtime). Cheap enough to call on demand, not per-frame.
  resize(size) {
    const gl = this.gl;
    this.size = size;
    gl.bindTexture(gl.TEXTURE_2D, this.depthTexture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, size, size, 0,
      gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
  }

  // Renders all opaque scene meshes into the depth texture.
  render(scene) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.viewport(0, 0, this.size, this.size);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(this.program);

    scene.traverse((node) => {
      if (!(node instanceof Mesh) || node.isEmissive || node.castShadow === false) return;
      gl.bindVertexArray(node.vao);
      gl.uniformMatrix4fv(this.uniforms.uModel, false, _skinnedModelMatrix(node).e);
      gl.uniformMatrix4fv(this.uniforms.uLightViewProj, false, this.lightViewProj.e);
      gl.drawElements(gl.TRIANGLES, node.indexCount, node.indexType, 0);
    });

    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }
}


/* ----------------------------- 5e. SSAO ------------------------------------ */

// Screen-space ambient occlusion. Three small passes, all fullscreen-quad:
//   1) Geometry prepass  -> view-space depth + view-space normal, packed
//      into a single float RGBA target: normal.xyz + linear depth in .w.
//   2) AO pass            -> hemisphere-kernel SSAO sampled against that
//      depth/normal buffer, randomly rotated per-pixel via a tiled noise
//      texture so banding turns into fine grain instead of stair-stepping.
//   3) Blur pass           -> small box blur to remove the per-pixel noise
//      while mostly preserving contact edges, since the kernel is tiny (4x4).
// The blurred, single-channel AO result is bound as a texture and sampled by
// the main forward shader, where it multiplies the ambient + diffuse terms.

const GBUFFER_VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
uniform mat3 uNormalMatrix;
out vec3 vViewNormal;
out float vViewDepth;
void main() {
  vec4 worldPos = uModel * vec4(aPosition, 1.0);
  vec4 viewPos = uView * worldPos;
  vViewDepth = -viewPos.z; // positive distance in front of camera
  vec3 worldNormal = normalize(uNormalMatrix * aNormal);
  vViewNormal = normalize(mat3(uView) * worldNormal);
  gl_Position = uProjection * viewPos;
}
`;

// .xy = view-space normal (x,y only — z is reconstructed downstream from
// 1-x^2-y^2, since consumers only need the camera-facing hemisphere).
// .z = effective roughness for reflection purposes: material roughness,
// pulled toward 0 by the material's Reflect slider so a high-Reflect
// surface reads as mirror-smooth for SSR even if its PBR roughness is
// mid-range. .w = linear view-space depth.
const GBUFFER_FRAG_SRC = `#version 300 es
precision highp float;
in vec3 vViewNormal;
in float vViewDepth;
uniform float uRoughness;
uniform float uReflectivity;
out vec4 outGBuffer;
void main() {
  vec3 n = normalize(vViewNormal);
  // Match the main PBR shader's double-sided handling: a thin two-sided
  // surface (water plane, cloth) only has one authored normal, which is
  // only correct for whichever side the triangle winding faces. Without
  // this flip, SSAO/GI read the "wrong side" view of the surface as facing
  // away from the camera and darken/hide it — this is what made the water
  // plane only show up when looked at from one side even though the direct
  // lighting pass (which already flips) looked fine.
  if (!gl_FrontFacing) n = -n;
  float effRoughness = mix(uRoughness, 0.0, uReflectivity);
  outGBuffer = vec4(n.xy, effRoughness, vViewDepth);
}
`;

const FULLSCREEN_VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPosition;
out vec2 vUV;
void main() {
  vUV = aPosition * 0.5 + 0.5;
  gl_Position = vec4(aPosition, 0.0, 1.0);
}
`;

// Hemisphere-kernel SSAO. Reconstructs each pixel's view-space position from
// its stored linear depth + camera FOV/aspect, then samples a small
// hemisphere of points oriented around that pixel's normal, checking whether
// each sample point is behind the depth stored at its own screen location
// (i.e. occluded by *something*, not just by the surface it sits on).
const SSAO_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
out vec4 outAO;

uniform sampler2D uGBuffer;   // .xy = view-space normal XY, .z = roughness, .w = linear depth
uniform sampler2D uNoise;     // 4x4 tiled rotation noise
uniform vec3 uKernel[KERNEL_SIZE];
uniform vec2 uNoiseScale;
uniform float uRadius;
uniform float uBias;
uniform float uIntensity;
uniform float uRange;         // max depth-diff that still counts as occlusion (world units)
uniform mat4 uProjection;
uniform float uTanHalfFov;
uniform float uAspect;

// Reconstruct view-space position from linear depth and NDC uv.
// We use the projection matrix directly: proj[0] = 1/(aspect*tan(fov/2)),
// proj[5] = 1/tan(fov/2).  Inverting: viewX = ndcX * depth / proj[0].
vec3 viewPosFromDepth(vec2 uv, float depth) {
  vec2 ndc = uv * 2.0 - 1.0;
  // uProjection[0][0] = proj[0], uProjection[1][1] = proj[5]  (column-major)
  float invProjX = 1.0 / uProjection[0][0];
  float invProjY = 1.0 / uProjection[1][1];
  return vec3(ndc.x * invProjX * depth,
              ndc.y * invProjY * depth,
              -depth);   // view space: camera looks toward -Z
}

void main() {
  vec4 g = texture(uGBuffer, vUV);
  float depth = g.w;
  if (depth <= 0.0) { outAO = vec4(1.0); return; } // sky / empty

  // Reconstruct view-space normal. GBuffer stores .xy; z from unit-length.
  // Normals point toward camera → z should be positive in view space.
  vec2 nxy = g.xy;
  float nz = sqrt(max(0.0, 1.0 - dot(nxy, nxy)));
  vec3 N = normalize(vec3(nxy, nz));

  vec3 P = viewPosFromDepth(vUV, depth);

  // Per-pixel rotated TBN from noise texture
  vec3 randomVec = normalize(texture(uNoise, vUV * uNoiseScale).xyz * 2.0 - 1.0);
  vec3 tangent   = normalize(randomVec - N * dot(randomVec, N));
  vec3 bitangent = cross(N, tangent);
  mat3 TBN = mat3(tangent, bitangent, N);

  // Bias must scale with the sample radius, not stay a fixed world-space
  // constant — a larger radius reaches farther across a surface, and
  // perspective depth reconstruction alone (with zero real occlusion)
  // produces bigger depth deltas the farther a sample lands from the
  // center pixel. A fixed small bias that looked fine at the default
  // radius was far too tight once radius/range were turned up, so large
  // flat surfaces viewed at a grazing angle (like the ground plane, seen
  // from a normal eye-level camera) read as self-occluded across their
  // ENTIRE area instead of just at real creases and contact points.
  // Additionally scale by the surface's grazing angle: N here is in view
  // space with z = cos(angle to camera), so a surface facing steeply away
  // from the camera (grazing, e.g. a ground plane stretching to the
  // horizon) needs proportionally more slack, since the same world-space
  // kernel radius maps to a much larger apparent depth spread at grazing
  // angles than it does on a surface facing the camera head-on.
  float grazing = clamp(1.0 - N.z, 0.0, 1.0);
  float bias = uBias * uRadius * (1.0 + grazing * 4.0);

  float occlusion = 0.0;
  for (int i = 0; i < KERNEL_SIZE; i++) {
    vec3 samplePos = P + TBN * uKernel[i] * uRadius;

    // Project sample to screen UV
    vec4 offset = uProjection * vec4(samplePos, 1.0);
    offset.xy /= offset.w;
    offset.xy = offset.xy * 0.5 + 0.5;
    if (any(lessThan(offset.xy, vec2(0.0))) || any(greaterThan(offset.xy, vec2(1.0)))) continue;

    float sceneDepth = texture(uGBuffer, offset.xy).w;
    if (sceneDepth <= 0.0) continue; // sky never occludes

    // samplePos.z is negative (view space).  -samplePos.z is positive depth.
    // depthDiff > 0 means scene geometry is CLOSER to camera than the sample
    // → the sample is behind geometry → occluded.
    float sampleDepth = -samplePos.z;
    float depthDiff   = sampleDepth - sceneDepth;

    if (depthDiff < bias)    continue; // in front or same surface — not occluded
    if (depthDiff > uRange)  continue; // too far behind — different surface entirely

    // Smooth falloff toward range boundary
    float atten = 1.0 - smoothstep(0.0, uRange, depthDiff);
    occlusion += atten;
  }

  float ao = occlusion / float(KERNEL_SIZE);
  ao = pow(clamp(ao, 0.0, 1.0), 1.5); // gentle contrast boost
  outAO = vec4(vec3(clamp(1.0 - ao * uIntensity, 0.0, 1.0)), 1.0);
}
`;

// Bilateral depth-aware blur: instead of a plain box blur (which bleeds AO
// across depth discontinuities — causing the dark "cube halos" around crevices
// — this samples the G-buffer's depth at each tap and weights it by how close
// the tap's depth is to the center pixel's depth. Taps across an edge (very
// different depth) contribute near-zero weight, so the AO stays tight at
// object silhouettes and only blurs smoothly within the same surface.
// The result is smooth, contact-precise AO with no blocky artefacts.
const SSAO_BLUR_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
out vec4 outColor;
uniform sampler2D uAO;
uniform sampler2D uGBuffer; // .w = linear view depth for bilateral weight
uniform vec2 uTexelSize;
void main() {
  float centerDepth = texture(uGBuffer, vUV).w;
  float result = 0.0;
  float totalWeight = 0.0;
  // 5x5 bilateral kernel — wider than the old 4x4 box but still fast because
  // edge-taps contribute near zero and don't actually pollute the result.
  for (int x = -2; x <= 2; x++) {
    for (int y = -2; y <= 2; y++) {
      vec2 offset = vec2(float(x), float(y)) * uTexelSize;
      vec2 sampleUV = vUV + offset;
      float sampleDepth = texture(uGBuffer, sampleUV).w;
      float ao = texture(uAO, sampleUV).r;
      // Depth-difference weight: Gaussian in depth space (sigma ~ 0.5 units)
      float depthDiff = abs(centerDepth - sampleDepth);
      float depthWeight = exp(-depthDiff * depthDiff * 4.0);
      // Spatial Gaussian weight (sigma ~ 1.5 px)
      float spatialWeight = exp(-float(x*x + y*y) * 0.22);
      float w = depthWeight * spatialWeight;
      result += ao * w;
      totalWeight += w;
    }
  }
  outColor = vec4(vec3(result / max(totalWeight, 0.0001)), 1.0);
}
`;

const SSAO_KERNEL_SIZE = 32; // More samples = smoother, more baked-looking AO

// ── Real-time screen-space global illumination ──
// A genuine 3D screen-space ray march (not a 2D overlay): for each pixel,
// step a ray through view-space along several cosine-weighted hemisphere
// directions above the surface normal, reconstructing the 3D position at
// every step from the G-buffer depth exactly like the SSAO pass does. When
// a step's depth matches existing geometry, that surface's color (sampled
// from last frame's lit scene-color buffer) is gathered as one bounce of
// indirect light. Each frame uses a different jittered direction set, and
// the result is accumulated over time (temporal integration — the same
// principle a progressive path-traced/denoised renderer like Blender's
// Cycles viewport preview uses) and denoised with an edge-aware blur, so
// instead of staying noisy.
const GI_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
out vec4 outGI;

uniform sampler2D uGBuffer;     // .xyz view-space normal, .w linear depth
uniform sampler2D uSceneColor;  // previous frame's final lit color
uniform sampler2D uNoise;
uniform vec2 uNoiseScale;
uniform mat4 uProjection;
uniform mat4 uView;
uniform mat4 uPrevViewProjection;
uniform float uTanHalfFov;
uniform float uAspect;
uniform float uRadius;
uniform float uFrame;

vec3 viewPosFromDepth(vec2 uv, float depth) {
  vec2 ndc = uv * 2.0 - 1.0;
  float viewY = ndc.y * uTanHalfFov * depth;
  float viewX = ndc.x * uTanHalfFov * uAspect * depth;
  return vec3(viewX, viewY, -depth);
}

#define GI_STEPS 12
#define GI_RAYS 4

void main() {
  vec4 g = texture(uGBuffer, vUV);
  float depth = g.w;
  if (depth <= 0.0) { outGI = vec4(0.0, 0.0, 0.0, 1.0); return; }

  vec3 N = vec3(g.xy, sqrt(max(0.0, 1.0 - dot(g.xy, g.xy))));
  N = normalize(N);
  vec3 P = viewPosFromDepth(vUV, depth);

  // Build the tangent from a fixed helper axis (least-aligned world axis,
  // not a tiny 4x4 random texture) — using the noise texture's near-planar
  // vectors here could go nearly parallel to N on axis-aligned surfaces
  // (e.g. a cube face), normalizing a near-zero vector into NaN/Inf static.
  // The frame-to-frame *rotation* of the sample directions (which is what
  // actually drives temporal convergence) still comes from the noise
  // texture inside the per-ray angle calculation below.
  vec3 helper = abs(N.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 tangent = normalize(cross(helper, N));
  vec3 bitangent = cross(N, tangent);
  mat3 TBN = mat3(tangent, bitangent, N);

  vec3 bounce = vec3(0.0);

  for (int r = 0; r < GI_RAYS; r++) {
    // Cosine-weighted hemisphere direction, rotated per-ray and per-frame
    // (the per-frame rotation is what lets temporal accumulation converge
    // to a smooth result from a cheap handful of rays).
    float fr = float(r) + uFrame;
    float a1 = fract(sin(fr * 12.9898 + vUV.x * 78.233) * 43758.5) * 6.2831853;
    float a2 = fract(cos(fr * 78.233 + vUV.y * 12.9898) * 43758.5);
    float sinT = sqrt(a2), cosT = sqrt(1.0 - a2);
    vec3 dir = TBN * normalize(vec3(cos(a1) * sinT, sin(a1) * sinT, cosT));

    vec3 rayPos = P;
    float stepLen = uRadius / float(GI_STEPS);
    float prevRayDepth = -rayPos.z;
    float prevSceneDepth = depth;

    for (int s = 0; s < GI_STEPS; s++) {
      rayPos += dir * stepLen * (1.0 + float(s) * 0.12);
      vec4 clip = uProjection * vec4(rayPos, 1.0);
      if (clip.w <= 0.0) break;
      vec2 suv = (clip.xy / clip.w) * 0.5 + 0.5;
      if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) break;

      float sceneDepth = texture(uGBuffer, suv).w;
      float rayDepth = -rayPos.z;

      // Sky/background at this screen pixel: nothing to hit here, but the
      // ray keeps marching (don't break) since it may re-enter geometry
      // further along — e.g. a ray that grazes past a foreground edge.
      if (sceneDepth <= 0.0) { prevRayDepth = rayDepth; continue; }

      // The ray "crossed" a surface if it went from being in front of the
      // depth buffer (ray closer to camera than the surface there) to
      // being behind it (ray now further than the surface) between this
      // step and the last — that crossing point is where the ray actually
      // touched real geometry, regardless of how thick that geometry is.
      bool wasInFront = prevRayDepth < prevSceneDepth;
      bool isBehind = rayDepth >= sceneDepth;
      if (wasInFront && isBehind) {
        vec3 hitColor = texture(uSceneColor, suv).rgb;
        float falloff = 1.0 - float(s) / float(GI_STEPS);
        bounce += hitColor * falloff;
        break;
      }
      prevRayDepth = rayDepth;
      prevSceneDepth = sceneDepth;
    }
  }

  bounce /= float(GI_RAYS);
  // Defensive clamp: a single bad ray (degenerate tangent frame, grazing
  // angle, etc.) should never be able to inject NaN/Inf into the
  // accumulation buffer and corrupt every frame after it.
  bounce = clamp(bounce, vec3(0.0), vec3(8.0));
  outGI = vec4(bounce, 1.0);
}
`;

// Temporal accumulation: blends this frame's noisy GI sample with the
// previous frame's denoised result, weighted so static views converge
// toward a clean image over several frames (progressive refinement) while
// motion still updates promptly.
const GI_TEMPORAL_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
out vec4 outColor;
uniform sampler2D uCurrent;
uniform sampler2D uHistory;
uniform float uBlend;
void main() {
  vec3 cur = texture(uCurrent, vUV).rgb;
  vec3 hist = texture(uHistory, vUV).rgb;
  outColor = vec4(mix(cur, hist, uBlend), 1.0);
}
`;

// Edge-aware (depth/normal weighted) spatial denoise — the final "diffusion"
// smoothing pass that removes remaining per-pixel noise from the ray march
// without bleeding light across depth discontinuities.
const GI_DENOISE_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
out vec4 outColor;
uniform sampler2D uGI;
uniform sampler2D uGBuffer;
uniform vec2 uTexelSize;
void main() {
  vec4 centerG = texture(uGBuffer, vUV);
  vec3 centerN = normalize(centerG.xyz);
  float centerD = centerG.w;
  vec3 sum = vec3(0.0);
  float wsum = 0.0;
  for (int x = -2; x <= 2; x++) {
    for (int y = -2; y <= 2; y++) {
      vec2 uv = vUV + vec2(float(x), float(y)) * uTexelSize;
      vec4 g = texture(uGBuffer, uv);
      float depthDiff = abs(g.w - centerD);
      float normalDot = max(dot(normalize(g.xyz), centerN), 0.0);
      float w = (g.w <= 0.0) ? 0.0 : normalDot * exp(-depthDiff * 2.0);
      sum += texture(uGI, uv).rgb * w;
      wsum += w;
    }
  }
  outColor = vec4(wsum > 0.0001 ? sum / wsum : texture(uGI, vUV).rgb, 1.0);
}
`;

export class SSAO {
  constructor(gl) {
    this.gl = gl;
    this.enabled = true;
    this.radius = 0.9;
    // uBias is now a fraction of uRadius (see SSAO_FRAG_SRC), not an
    // absolute world-space distance — it scales automatically as the user
    // turns the AO Radius slider up or down, instead of needing a bigger
    // and bigger fixed bias by hand at large radii.
    this.bias = 0.035;
    this.intensity = 1.6;
    this.range = 1.5;  // max depth-diff that counts as occlusion
    this.width = 1;
    this.height = 1;

    // Fullscreen quad shared by every pass below.
    this.quadVAO = gl.createVertexArray();
    gl.bindVertexArray(this.quadVAO);
    const quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    this.gProgram = Material.compile(gl, GBUFFER_VERT_SRC, GBUFFER_FRAG_SRC);
    this.gUniforms = Material.cacheUniforms(gl, this.gProgram,
      ["uModel", "uView", "uProjection", "uNormalMatrix", "uRoughness", "uReflectivity"]);

    const ssaoSrc = SSAO_FRAG_SRC.replace(/KERNEL_SIZE/g, String(SSAO_KERNEL_SIZE));
    this.ssaoProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, ssaoSrc);
    this.ssaoUniforms = Material.cacheUniforms(gl, this.ssaoProgram,
      ["uGBuffer", "uNoise", "uKernel", "uNoiseScale", "uRadius", "uBias",
       "uIntensity", "uRange", "uProjection", "uTanHalfFov", "uAspect"]);

    this.blurProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, SSAO_BLUR_FRAG_SRC);
    this.blurUniforms = Material.cacheUniforms(gl, this.blurProgram, ["uAO", "uGBuffer", "uTexelSize"]);

    this._buildKernel();
    this._buildNoiseTexture();
    this._buildTargets(1, 1);
  }

  // Cosine-weighted-ish hemisphere kernel: points biased toward the origin
  // (more samples close to the surface than at the rim), which concentrates
  // detail where contact-shadowing actually reads as ambient occlusion.
  _buildKernel() {
    const kernel = new Float32Array(SSAO_KERNEL_SIZE * 3);
    for (let i = 0; i < SSAO_KERNEL_SIZE; i++) {
      let x, y, z, len;
      do {
        x = Math.random() * 2 - 1;
        y = Math.random() * 2 - 1;
        z = Math.random(); // hemisphere: z >= 0
        len = Math.sqrt(x*x + y*y + z*z);
      } while (len < 1e-4);
      x /= len; y /= len; z /= len;
      let scale = i / SSAO_KERNEL_SIZE;
      scale = 0.1 + 0.9 * scale * scale; // bias samples toward the origin
      kernel[i*3] = x * scale;
      kernel[i*3+1] = y * scale;
      kernel[i*3+2] = z * scale;
    }
    this.kernel = kernel;
  }

  // 4x4 tiled texture of random rotation vectors (xy used as a 2D rotation
  // direction in the tangent plane). Tiled across the screen via
  // uNoiseScale, so it stays cheap at any resolution.
  _buildNoiseTexture() {
    const gl = this.gl;
    const size = 4;
    const data = new Float32Array(size * size * 4);
    for (let i = 0; i < size * size; i++) {
      data[i*4]   = Math.random() * 2 - 1;
      data[i*4+1] = Math.random() * 2 - 1;
      data[i*4+2] = 0;
      data[i*4+3] = 1;
    }
    this.noiseTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.noiseTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, size, size, 0, gl.RGBA, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    this.noiseSize = size;
  }

  _makeTarget(gl, w, h, internalFormat, format, type, filter) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, format, type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { tex, fbo };
  }

  // (Re)builds the G-buffer, raw-AO, and blurred-AO render targets at the
  // given resolution. The AO targets render at half the G-buffer's
  // resolution — SSAO is low-frequency by nature, and this roughly quarters
  // the cost of the most expensive pass with no visible quality loss once
  // it's through the blur.
  _buildTargets(w, h) {
    const gl = this.gl;
    this._destroyTargets();
    this.width = Math.max(1, w);
    this.height = Math.max(1, h);
    const aw = Math.max(1, Math.floor(w / 2));
    const ah = Math.max(1, Math.floor(h / 2));
    this.aoWidth = aw;
    this.aoHeight = ah;

    // Needs its own depth buffer so the geometry prepass depth-tests
    // correctly (closer triangles win) — that depth is never read back,
    // only the linear-depth value written into the color channel is used.
    this.gbufferTarget = this._makeTarget(gl, w, h, gl.RGBA16F, gl.RGBA, gl.FLOAT, gl.NEAREST);
    this.gDepthRB = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.gDepthRB);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.gbufferTarget.fbo);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.gDepthRB);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    this.aoTarget = this._makeTarget(gl, aw, ah, gl.R16F, gl.RED, gl.FLOAT, gl.LINEAR);
    this.blurTarget = this._makeTarget(gl, aw, ah, gl.R16F, gl.RED, gl.FLOAT, gl.LINEAR);
  }

  _destroyTargets() {
    const gl = this.gl;
    for (const t of [this.gbufferTarget, this.aoTarget, this.blurTarget]) {
      if (t) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fbo); }
    }
    if (this.gDepthRB) gl.deleteRenderbuffer(this.gDepthRB);
  }

  resize(w, h) {
    if (w === this.width && h === this.height) return;
    this._buildTargets(w, h);
  }

  // Renders the view-space normal+depth prepass for all opaque, non-emissive
  // meshes. Run once per frame before the AO pass.
  renderGBuffer(scene, camera, viewMatrix) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.gbufferTarget.fbo);
    gl.viewport(0, 0, this.width, this.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.useProgram(this.gProgram);

    const u = this.gUniforms;
    gl.uniformMatrix4fv(u.uView, false, viewMatrix.e);
    gl.uniformMatrix4fv(u.uProjection, false, camera.projectionMatrix.e);

    scene.traverse((node) => {
      if (!(node instanceof Mesh) || node.isEmissive) return;
      const op = node.material.opacity != null ? node.material.opacity : 1.0;
      if (op < 0.999) return; // glass/transparent doesn't occlude
      gl.bindVertexArray(node.vao);
      gl.uniformMatrix4fv(u.uModel, false, _skinnedModelMatrix(node).e);
      gl.uniformMatrix3fv(u.uNormalMatrix, false, _skinnedNormalMatrix(node));
      gl.uniform1f(u.uRoughness, node.material.roughness != null ? node.material.roughness : 0.6);
      gl.uniform1f(u.uReflectivity, node.material.reflectivity || 0.0);
      gl.drawElements(gl.TRIANGLES, node.indexCount, node.indexType, 0);
    });

    gl.bindVertexArray(null);
  }

  // Runs the SSAO pass + blur pass. Leaves the final, blurred AO texture in
  // this.blurTarget.tex, ready to be sampled by the main forward pass.
  renderAO(camera) {
    const gl = this.gl;
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.aoTarget.fbo);
    gl.viewport(0, 0, this.aoWidth, this.aoHeight);
    gl.useProgram(this.ssaoProgram);
    gl.bindVertexArray(this.quadVAO);

    const u = this.ssaoUniforms;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.gbufferTarget.tex);
    gl.uniform1i(u.uGBuffer, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.noiseTex);
    gl.uniform1i(u.uNoise, 1);
    gl.uniform3fv(u.uKernel, this.kernel);
    gl.uniform2f(u.uNoiseScale, this.aoWidth / this.noiseSize, this.aoHeight / this.noiseSize);
    gl.uniform1f(u.uRadius, this.radius);
    gl.uniform1f(u.uBias, this.bias);
    gl.uniform1f(u.uIntensity, this.intensity);
    gl.uniform1f(u.uRange, this.range);
    gl.uniformMatrix4fv(u.uProjection, false, camera.projectionMatrix.e);
    gl.uniform1f(u.uTanHalfFov, Math.tan(camera.fov / 2));
    gl.uniform1f(u.uAspect, camera.aspect);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.blurTarget.fbo);
    gl.useProgram(this.blurProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.aoTarget.tex);
    gl.uniform1i(this.blurUniforms.uAO, 0);
    // Bilateral: feed the G-buffer depth so the blur can avoid crossing edges
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.gbufferTarget.tex);
    gl.uniform1i(this.blurUniforms.uGBuffer, 1);
    gl.uniform2f(this.blurUniforms.uTexelSize, 1 / this.aoWidth, 1 / this.aoHeight);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
  }
}

// Real-time progressive global illumination. Rides on SSAO's G-buffer (no
// duplicate geometry pass) and ray-marches actual 3D view-space positions
// each frame, then progressively denoises the result the way an offline
// path-traced renderer's viewport preview converges — genuine indirect
// bounce light computed from the scene's own geometry and last frame's lit
// color, not a stylistic filter laid on top of the image.
export class RealtimeGI {
  constructor(gl, ssao) {
    this.gl = gl;
    this.ssao = ssao; // shares quadVAO, noiseTex, gbufferTarget
    this.enabled = false;
    this.strength = 1.4;
    this.radius = 4.0;
    this.denoise = 0.85; // temporal blend factor
    this.frame = 0;
    this.width = 1; this.height = 1;

    this.giProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, GI_FRAG_SRC);
    this.giUniforms = Material.cacheUniforms(gl, this.giProgram,
      ["uGBuffer", "uSceneColor", "uNoise", "uNoiseScale", "uProjection", "uView",
       "uTanHalfFov", "uAspect", "uRadius", "uFrame"]);

    this.temporalProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, GI_TEMPORAL_FRAG_SRC);
    this.temporalUniforms = Material.cacheUniforms(gl, this.temporalProgram, ["uCurrent", "uHistory", "uBlend"]);

    this.denoiseProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, GI_DENOISE_FRAG_SRC);
    this.denoiseUniforms = Material.cacheUniforms(gl, this.denoiseProgram, ["uGI", "uGBuffer", "uTexelSize"]);

    this._prevCamKey = null; // last frame's camera pos+rot, used to detect movement

    // sceneColorTarget starts as raw, uninitialized GPU memory (texImage2D
    // with null data) — on the very first frame GI ray-marches, there is no
    // prior frame's capture yet, so it would gather "bounce light" from
    // black/garbage and bake that into the temporal accumulation buffer,
    // producing black patches that then persist for dozens of frames (or
    // longer, if the camera keeps moving and resets accumulation). This
    // flag makes the render loop seed sceneColorTarget from the ACTUAL
    // just-drawn frame before GI ever samples it, so there is no
    // uninitialized-texture read on cold start.
    this._primed = false;

    this._buildTargets(1, 1);
  }

  _makeTarget(w, h) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.FLOAT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { tex, fbo };
  }

  _buildTargets(w, h) {
    const gl = this.gl;
    this._destroyTargets();
    this.width = Math.max(1, Math.floor(w / 2));
    this.height = Math.max(1, Math.floor(h / 2));
    this.rawTarget = this._makeTarget(this.width, this.height);
    this.historyTarget = this._makeTarget(this.width, this.height);
    this.giTarget = this._makeTarget(this.width, this.height); // final denoised, sampled by main shader
    // Full-resolution copy of last frame's lit scene color, used as the
    // light source the GI rays gather from (a real previous-frame bounce).
    this.sceneColorTarget = this._makeTarget(w, h);
    this.frame = 0;
    // Rebuilding just reallocated sceneColorTarget with null (uninitialized)
    // data — it must be re-primed with a real captured frame before the
    // next ray-march pass reads it, or we're back to sampling garbage.
    this._primed = false;
  }

  _destroyTargets() {
    const gl = this.gl;
    for (const t of [this.rawTarget, this.historyTarget, this.giTarget, this.sceneColorTarget]) {
      if (t) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fbo); }
    }
  }

  resize(w, h) {
    if (Math.floor(w/2) === this.width && Math.floor(h/2) === this.height) return;
    this._buildTargets(w, h);
  }

  // Captures the just-rendered scene into sceneColorTarget so next frame's
  // GI pass has real lit color to gather as bounce light. Reads from
  // sourceFbo (the framebuffer the scene was actually just drawn into —
  // either the screen's default framebuffer, or the post-processing
  // pipeline's offscreen HDR target when that's active).
  captureSceneColor(canvasW, canvasH, sourceFbo = null) {
    const gl = this.gl;
    // Use separate READ/DRAW framebuffer targets (WebGL2) so we can copy
    // from sourceFbo into the texture without disturbing the DRAW target
    // — the transparent pass immediately following still needs to draw there.
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, sourceFbo); // source
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, sourceFbo); // keep draw target same
    gl.bindTexture(gl.TEXTURE_2D, this.sceneColorTarget.tex);
    gl.copyTexImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 0, 0, canvasW, canvasH, 0);
    // Leave the draw framebuffer bound to sourceFbo so the render loop continues
    gl.bindFramebuffer(gl.FRAMEBUFFER, sourceFbo);
    gl.viewport(0, 0, canvasW, canvasH);
  }

  render(camera) {
    const gl = this.gl;

    // sceneColorTarget hasn't been seeded with a real captured frame yet
    // (just enabled, or targets were just rebuilt by a resize) — ray-
    // marching now would gather bounce light from uninitialized GPU memory
    // and bake black/garbage into the accumulation buffer for many frames.
    // Skip this pass entirely; Renderer.render() primes the target right
    // after this call returns (see the caller), so the very next frame has
    // real data to read and the ray-march resumes normally.
    if (!this._primed) return;

    // Detect camera movement: any change in position/orientation means the
    // accumulated history no longer matches what's on screen (no
    // reprojection is implemented), so restart accumulation from frame 1
    // — exactly like a path-traced viewport going noisy again the moment
    // you orbit, then re-converging once you stop.
    const m = camera.worldMatrix.e;
    const camKey = m[12].toFixed(3)+','+m[13].toFixed(3)+','+m[14].toFixed(3)+','+
                   m[0].toFixed(3)+','+m[1].toFixed(3)+','+m[2].toFixed(3);
    if (this._prevCamKey !== null && this._prevCamKey !== camKey) {
      this.frame = 0;
      const gl2 = this.gl;
      gl2.bindFramebuffer(gl2.FRAMEBUFFER, this.historyTarget.fbo);
      gl2.clearColor(0, 0, 0, 1);
      gl2.clear(gl2.COLOR_BUFFER_BIT);
      gl2.bindFramebuffer(gl2.FRAMEBUFFER, null);
    }
    this._prevCamKey = camKey;

    this.frame++;
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.bindVertexArray(this.ssao.quadVAO);

    // 1) Ray-march pass -> rawTarget
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.rawTarget.fbo);
    gl.viewport(0, 0, this.width, this.height);
    gl.useProgram(this.giProgram);
    const u = this.giUniforms;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.ssao.gbufferTarget.tex);
    gl.uniform1i(u.uGBuffer, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.sceneColorTarget.tex);
    gl.uniform1i(u.uSceneColor, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.ssao.noiseTex);
    gl.uniform1i(u.uNoise, 2);
    gl.uniform2f(u.uNoiseScale, this.width / this.ssao.noiseSize, this.height / this.ssao.noiseSize);
    gl.uniformMatrix4fv(u.uProjection, false, camera.projectionMatrix.e);
    gl.uniformMatrix4fv(u.uView, false, camera.getViewMatrix().e);
    gl.uniform1f(u.uTanHalfFov, Math.tan(camera.fov / 2));
    gl.uniform1f(u.uAspect, camera.aspect);
    gl.uniform1f(u.uRadius, this.radius);
    gl.uniform1f(u.uFrame, this.frame);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // 2) Temporal accumulation -> blend raw with history for progressive convergence
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.giTarget.fbo);
    gl.useProgram(this.temporalProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.rawTarget.tex);
    gl.uniform1i(this.temporalUniforms.uCurrent, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.historyTarget.tex);
    gl.uniform1i(this.temporalUniforms.uHistory, 1);
    const RAMP_FRAMES = 60.0;
    const effectiveBlend = this.frame <= RAMP_FRAMES ? this.denoise * (this.frame - 1) / RAMP_FRAMES : this.denoise;
    gl.uniform1f(this.temporalUniforms.uBlend, Math.max(0, effectiveBlend));
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // 3) Edge-aware spatial denoise -> giTarget becomes the final smoothed
    // result, then copy it into historyTarget for next frame's temporal
    // blend. Skipped for the first several frames so the raw, grainy
    // per-pixel ray-march result is actually visible while sampling — a
    // real progressive renderer looks noisy at frame 1 and only smooths
    // out as more samples accumulate, it doesn't denoise from frame 1.
    if (this.frame > 60) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.historyTarget.fbo);
      gl.useProgram(this.denoiseProgram);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.giTarget.tex);
      gl.uniform1i(this.denoiseUniforms.uGI, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.ssao.gbufferTarget.tex);
      gl.uniform1i(this.denoiseUniforms.uGBuffer, 1);
      gl.uniform2f(this.denoiseUniforms.uTexelSize, 1 / this.width, 1 / this.height);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    } else {
      // Below the denoise threshold: just copy the noisy temporal result
      // straight into history untouched, so the grain stays visible.
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.historyTarget.fbo);
      gl.viewport(0, 0, this.width, this.height);
      gl.useProgram(this.temporalProgram);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.giTarget.tex);
      gl.uniform1i(this.temporalUniforms.uCurrent, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.giTarget.tex);
      gl.uniform1i(this.temporalUniforms.uHistory, 1);
      gl.uniform1f(this.temporalUniforms.uBlend, 0.0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    // historyTarget now holds this frame's clean result; swap it in as the
    // texture the main shader samples and as next frame's temporal history.
    const tmp = this.giTarget;
    this.giTarget = this.historyTarget;
    this.historyTarget = tmp;

    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
  }
}



// ─────────────────────────────────────────────────────────────────────────
// POST-PROCESSING PIPELINE
//
// Everything up to this point renders correct, physically-based *lighting*
// — but lighting alone isn't what makes a real-time image read as
// "high-end." The missing piece is the camera/display side of the
// pipeline: bloom (so bright things actually look like light sources
// instead of clipped white), a filmic composite (vignette, subtle
// chromatic aberration, grain, contrast/saturation shaping), and edge
// antialiasing on the final image. This is the same broad shape used by
// Unreal/Unity/Frostbite-style deferred pipelines: render scene to an HDR
// linear buffer, extract+blur the bright parts, recombine, then tonemap.
//
// Pipeline shape per frame:
//   1. Scene (+ skybox + light glow) renders into an RGBA16F HDR target,
//      with every material's shader outputting *linear, untonemapped*
//      radiance (uPostMode = 1) instead of the old direct-to-screen
//      tonemapped+gamma path.
//   2. Bloom: threshold-extract bright pixels, progressively downsample
//      through 5 halved mip targets (cheap wide blur radius for free),
//      then upsample back up accumulating a blurred sum at each step
//      (the "dual Kawase / Call of Duty" bloom shape) — gives a soft,
//      large-radius glow without ever running an expensive large-kernel
//      blur at full resolution.
//   3. Composite: add bloom on top of the HDR scene, apply ACES filmic
//      tonemap + gamma, then vignette / chromatic aberration / grain /
//      contrast+saturation grading, all in one pass.
//   4. FXAA: cheap edge-detect antialiasing on the final composited image
//      — needed because internal post passes break native MSAA, so
//      without this, internal geometry edges go jagged even though the
//      canvas itself is created with antialias:true.
// ─────────────────────────────────────────────────────────────────────────

const BLOOM_MIPS = 5;

const BLOOM_THRESHOLD_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uScene;
uniform float uThreshold;
uniform float uSoftness;
out vec4 outColor;
void main() {
  vec3 c = texture(uScene, vUV).rgb;
  float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
  // Soft-knee threshold: smoothly ramps in bloom contribution near the
  // threshold instead of a hard cutoff, which avoids a visible ring where
  // bloom suddenly switches on.
  float knee = uThreshold * uSoftness + 1e-5;
  float soft = clamp(lum - uThreshold + knee, 0.0, 2.0 * knee);
  soft = soft * soft / (4.0 * knee + 1e-5);
  float contribution = max(soft, lum - uThreshold) / max(lum, 1e-5);
  outColor = vec4(c * contribution, 1.0);
}
`;

// 13-tap large-radius downsample (Jorge Jimenez "next-gen post processing"
// box pattern) — much smoother falloff than a naive 2x2 box and still only
// one pass per mip level.
const BLOOM_DOWNSAMPLE_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uTex;
uniform vec2 uTexelSize;
out vec4 outColor;
void main() {
  vec2 t = uTexelSize;
  vec3 c = texture(uTex, vUV).rgb * 0.125;
  c += texture(uTex, vUV + vec2(-1.0,-1.0)*t).rgb * 0.0625;
  c += texture(uTex, vUV + vec2( 1.0,-1.0)*t).rgb * 0.0625;
  c += texture(uTex, vUV + vec2(-1.0, 1.0)*t).rgb * 0.0625;
  c += texture(uTex, vUV + vec2( 1.0, 1.0)*t).rgb * 0.0625;
  c += texture(uTex, vUV + vec2(-2.0, 0.0)*t).rgb * 0.125;
  c += texture(uTex, vUV + vec2( 2.0, 0.0)*t).rgb * 0.125;
  c += texture(uTex, vUV + vec2( 0.0,-2.0)*t).rgb * 0.125;
  c += texture(uTex, vUV + vec2( 0.0, 2.0)*t).rgb * 0.125;
  outColor = vec4(c, 1.0);
}
`;

// 3x3 tent upsample, additively combined with the next mip up — this is
// what gives the bloom its soft large-radius falloff cheaply.
const BLOOM_UPSAMPLE_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uTex;     // smaller mip (already blurred)
uniform sampler2D uPrev;    // next-larger target to accumulate onto
uniform vec2 uTexelSize;
uniform float uRadius;
out vec4 outColor;
void main() {
  vec2 t = uTexelSize * uRadius;
  vec3 c = texture(uTex, vUV + vec2(-1.0,-1.0)*t).rgb;
  c += texture(uTex, vUV + vec2( 1.0,-1.0)*t).rgb;
  c += texture(uTex, vUV + vec2(-1.0, 1.0)*t).rgb;
  c += texture(uTex, vUV + vec2( 1.0, 1.0)*t).rgb;
  c += texture(uTex, vUV).rgb * 4.0;
  c /= 8.0;
  vec3 prev = texture(uPrev, vUV).rgb;
  outColor = vec4(prev + c, 1.0);
}
`;

const GOD_RAYS_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uScene;
uniform sampler2D uDepth;         // shadow map depth texture
uniform mat4 uLightViewProj;      // same light-space matrix used by shadow map
uniform mat4 uInvViewProj;        // inverse(proj * view) for world reconstruction
uniform vec2 uSunScreenPos;       // sun disc center in NDC [-1..1], then 0..1 UV
uniform vec3 uSunColor;
uniform vec3 uRayColor;
uniform float uDensity;
uniform float uWeight;
uniform float uDecay;
uniform float uExposure;
uniform float uEnabled;
out vec4 outColor;

#define NUM_SAMPLES 64

// Reconstruct world position from a UV and depth value (unused here but
// kept for reference — we reconstruct from screen-space ray march only).
void main() {
  if (uEnabled < 0.5) { outColor = vec4(0.0); return; }

  vec2 delta = vUV - uSunScreenPos;
  vec2 step = delta / float(NUM_SAMPLES) * uDensity;

  vec2 uv = vUV;
  float illuminationDecay = 1.0;
  vec3 accum = vec3(0.0);

  for (int i = 0; i < NUM_SAMPLES; i++) {
    uv -= step;
    uv = clamp(uv, 0.001, 0.999);

    // Sample scene brightness at this ray step. We use the HDR scene
    // color's luminance as an occlusion proxy — bright sky / sun-facing
    // pixels contribute; dark (shadowed) pixels don't.
    vec3 samp = texture(uScene, uv).rgb;
    float lum = dot(samp, vec3(0.2126, 0.7152, 0.0722));
    // Threshold: slightly lowered for more visible rays, softened knee
    float scatter = smoothstep(0.15, 0.9, lum);

    accum += uSunColor * uRayColor * scatter * illuminationDecay * uWeight;
    illuminationDecay *= uDecay;
  }

  accum *= uExposure / float(NUM_SAMPLES);
  // Radial falloff: fade rays near screen edges so they don't wrap
  float edgeFade = 1.0 - smoothstep(0.3, 0.9, length((vUV - uSunScreenPos) * vec2(1.0, 1.78)));
  accum *= edgeFade;
  outColor = vec4(accum, 1.0);
}
`;

// ── Camera lens flare ────────────────────────────────────────────────────
// A screen-space simulation of what actually happens inside a camera lens
// when a bright light shines into it: the light bounces between internal
// glass elements and the aperture, producing a chain of "ghost" images of
// the aperture shape strung out along the line through screen center, plus
// a halo ring, an anamorphic streak, and (for very bright sources) a
// diffraction starburst. All parameters below are exposed to the FX panel
// so the look can be tuned per-scene rather than hardcoded.
const LENS_FLARE_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uScene;      // full HDR scene, used to find how bright/occluded the source actually is
uniform vec2 uLightScreenPos;  // light position in UV [0,1], may be off-screen
uniform vec3 uLightColor;
uniform float uAspect;
uniform float uIntensity;
uniform float uEnabled;
uniform float uGhostSpacing;    // how far apart ghosts are strung along the axis
uniform int uGhostCount;
uniform float uGhostSize;       // base radius of each ghost
uniform int uApertureBlades;    // 0 = round bokeh, else N-sided polygon (5=pentagon,6=hex,8=octagon...)
uniform float uDispersion;      // chromatic fringing strength on ghosts/starburst (0 = off)
uniform float uHaloSize;
uniform float uHaloStrength;
uniform vec3  uHaloColor;
uniform float uStreakLength;
uniform float uStreakStrength;
uniform vec3  uStreakColor;
uniform float uStarburstStrength;
uniform int uStarburstSpikes;
uniform float uEdgeFade;        // how aggressively the whole flare fades as light nears screen edge
out vec4 outColor;

#define PI 3.14159265359

// Signed distance to a regular N-sided polygon, used as the aperture-blade
// shape for ghosts and the halo ring — this is what makes them read as
// "camera" artifacts rather than generic soft circles. N<3 falls back to a
// plain circle (round bokeh, like a wide-open modern lens).
float polygonSDF(vec2 p, float r, int n) {
  if (n < 3) return length(p) - r;
  float a = atan(p.x, p.y) + PI;
  float seg = 2.0 * PI / float(n);
  float ang = mod(a, seg) - seg * 0.5;
  return length(p) * cos(ang) - r * cos(seg * 0.5);
}

float ghostMask(vec2 uv, vec2 center, float radius, float softness, int blades, float rotation) {
  vec2 p = (uv - center);
  p.x *= uAspect;
  float s = sin(rotation), c = cos(rotation);
  p = mat2(c, -s, s, c) * p;
  float d = polygonSDF(p, radius, blades);
  return 1.0 - smoothstep(0.0, max(softness, 0.0001), d);
}

// Samples a ghost three times with a small radial RGB offset to fake the
// chromatic dispersion real glass elements introduce at their edges —
// without this, ghosts look like flat colored blobs; with it, they get a
// subtle prismatic rim that reads as "real lens" rather than "sticker".
vec3 dispersedGhost(vec2 uv, vec2 center, float radius, float softness, int blades, float rotation, float disp) {
  vec2 dir = normalize(center - vec2(0.5)) * disp * radius;
  float rC = ghostMask(uv, center - dir, radius, softness, blades, rotation);
  float gC = ghostMask(uv, center, radius, softness, blades, rotation);
  float bC = ghostMask(uv, center + dir, radius, softness, blades, rotation);
  return vec3(rC, gC, bC);
}

void main() {
  vec3 result = vec3(0.0);
  if (uEnabled > 0.5) {
    // The flare axis runs from the light, straight through screen center,
    // and out the other side — this is the physical path a stray reflection
    // takes bouncing back and forth between lens elements toward the sensor.
    vec2 screenCenter = vec2(0.5, 0.5);
    vec2 toCenter = screenCenter - uLightScreenPos;

    // How far off-axis/off-screen the light is — fade the whole flare out
    // as the light leaves the visible frame so it doesn't pop or persist
    // unrealistically once the light itself isn't in view.
    float distFromCenter = length((uLightScreenPos - 0.5) * vec2(uAspect, 1.0));
    float edgeStart = 0.95 - uEdgeFade * 0.5;
    float visibility = 1.0 - smoothstep(edgeStart, 0.95, distFromCenter);

    // Sample scene brightness right at the light position as a crude
    // occlusion test: if something opaque is in front of the light, the
    // HDR value there won't be blown out, so the flare fades — mimics a
    // real flare disappearing when the light source is blocked.
    vec3 srcSample = texture(uScene, clamp(uLightScreenPos, 0.001, 0.999)).rgb;
    float srcLum = dot(srcSample, vec3(0.2126, 0.7152, 0.0722));
    float occlusion = smoothstep(0.4, 1.6, srcLum);
    visibility *= occlusion;

    if (visibility > 0.001) {
      vec2 p0 = (vUV - uLightScreenPos);
      p0.x *= uAspect;
      float distToLight = length(p0);

      // Central halo: a soft polygonal ring around the light itself (the
      // classic "bright disc surrounded by a dim ring" look from internal
      // reflections near the light source), with its own tint independent
      // of the ghost chain so warm suns and cool point-lights both read well.
      if (uHaloStrength > 0.0001) {
        float halo = smoothstep(uHaloSize * 1.5, uHaloSize * 0.6, abs(distToLight - uHaloSize));
        result += uHaloColor * halo * uHaloStrength * visibility;
      }

      // Anamorphic horizontal streak through the light — length/strength/
      // color all tunable so it can be pushed toward a subtle stills look
      // or a dramatic anamorphic-cinema look.
      if (uStreakStrength > 0.0001) {
        float falloff = mix(400.0, 40.0, clamp(uStreakLength, 0.0, 1.0));
        float streak = exp(-abs(p0.y) * falloff) * exp(-abs(p0.x) * 1.0) * uStreakStrength;
        result += uStreakColor * streak * visibility;
      }

      // Diffraction starburst: thin bright spikes radiating from the light
      // itself, the signature look of a small/stopped-down aperture. Purely
      // angular falloff around the light position, modulated by distance so
      // it reads as spikes rather than a solid star.
      if (uStarburstStrength > 0.0001 && distToLight < 0.6) {
        float ang = atan(p0.y, p0.x);
        float spikes = float(max(uStarburstSpikes, 2));
        float spikePattern = pow(abs(cos(ang * spikes * 0.5)), 24.0);
        float radial = exp(-distToLight * 6.0);
        float star = spikePattern * radial * uStarburstStrength;
        vec3 starTint = uDispersion > 0.0001
          ? mix(vec3(1.0, 0.6, 0.5), vec3(0.5, 0.7, 1.0), clamp(distToLight * 3.0, 0.0, 1.0))
          : vec3(1.0);
        result += mix(uLightColor, vec3(1.0), 0.6) * starTint * star * visibility;
      }

      // Chain of aperture-shaped ghosts along the light->center->beyond
      // axis, alternating size/rotation and picking up real chromatic
      // dispersion at their edges (real ghosts pick up subtle color
      // fringing from lens coatings + glass dispersion).
      for (int i = 0; i < 12; i++) {
        if (i >= uGhostCount) break;
        float fi = float(i);
        float t = (fi + 1.0) * uGhostSpacing;
        vec2 ghostPos = uLightScreenPos + toCenter * t;
        float sizeVar = uGhostSize * (0.4 + 0.9 * fract(fi * 0.61803398875));
        float alphaVar = 1.0 / (1.0 + fi * 0.85);
        float rotation = fi * 0.35 + t * 1.7;
        vec3 tint = mix(uLightColor, vec3(1.0), 0.35);
        tint = mix(tint, vec3(tint.b, tint.g, tint.r), fract(fi * 0.37)); // per-ghost hue drift

        vec3 mask = uDispersion > 0.0001
          ? dispersedGhost(vUV, ghostPos, sizeVar, sizeVar * 0.55, uApertureBlades, rotation, uDispersion)
          : vec3(ghostMask(vUV, ghostPos, sizeVar, sizeVar * 0.55, uApertureBlades, rotation));
        result += tint * mask * alphaVar * 0.22 * visibility;
      }
    }
  }
  outColor = vec4(result * uIntensity, 1.0);
}
`;

const SSR_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uScene;
uniform sampler2D uGBuffer; // .xy = view-space normal, .z = roughness, .w = linear view depth
uniform mat4 uProjection;
uniform float uStrength;
uniform float uRoughnessCutoff;
uniform float uTanHalfFov;
uniform float uAspect;
uniform vec2 uTexelSize;
out vec4 outColor;

#define SSR_STEPS 48
#define SSR_REFINE 6

// Same convention as the SSAO/GI passes: depth is the linear, positive
// distance in front of the camera (gbuffer .w), reconstructed using the
// camera's FOV/aspect rather than an inverse-projection matrix multiply —
// cheaper, and exact for this engine's always-symmetric frustum.
vec3 viewPosFromDepth(vec2 uv, float depth) {
  vec2 ndc = uv * 2.0 - 1.0;
  float viewY = ndc.y * uTanHalfFov * depth;
  float viewX = ndc.x * uTanHalfFov * uAspect * depth;
  return vec3(viewX, viewY, -depth);
}

vec2 viewToScreen(vec3 viewPos) {
  vec4 clip = uProjection * vec4(viewPos, 1.0);
  vec2 ndc = clip.xy / clip.w;
  return ndc * 0.5 + 0.5;
}

void main() {
  if (uStrength < 0.001) { outColor = vec4(0.0); return; }

  vec4 gb = texture(uGBuffer, vUV);
  float depth = gb.w;
  if (depth <= 0.0001) { outColor = vec4(0.0); return; } // empty / sky

  float roughness = gb.z;
  if (roughness > uRoughnessCutoff) { outColor = vec4(0.0); return; }

  // Decode view-space normal (xy packed, hemisphere z reconstructed)
  vec3 N = vec3(gb.xy, sqrt(max(0.0, 1.0 - dot(gb.xy, gb.xy))));
  N = normalize(N);

  vec3 viewPos = viewPosFromDepth(vUV, depth);
  vec3 V = normalize(-viewPos);
  vec3 R = reflect(-V, N);

  // Bias the ray origin off the surface along the normal to avoid
  // immediately self-intersecting the pixel we started from.
  vec3 rayOrigin = viewPos + N * max(depth * 0.01, 0.01);

  // March in view space with a step size that scales with distance from
  // the camera, so reflections stay accurate up close and don't take
  // forever to reach far-away surfaces.
  float stepSize = max(depth * 0.04, 0.02);
  vec3 prevPos = rayOrigin;
  vec3 rayPos = rayOrigin;
  bool hit = false;
  vec2 hitUV = vUV;

  for (int i = 0; i < SSR_STEPS; i++) {
    prevPos = rayPos;
    rayPos += R * stepSize;
    stepSize *= 1.06;

    vec2 sUV = viewToScreen(rayPos);
    if (sUV.x < 0.0 || sUV.x > 1.0 || sUV.y < 0.0 || sUV.y > 1.0) break;

    float sceneDepth = texture(uGBuffer, sUV).w;
    if (sceneDepth <= 0.0001) continue; // sky/empty never occludes

    float rayDepth = -rayPos.z;
    float diff = rayDepth - sceneDepth;
    // Ray has gone behind a surface: a hit, as long as it's not absurdly
    // far behind it (which would mean it tunnelled through thin geometry
    // onto something unrelated further back).
    if (diff > 0.0 && diff < stepSize * 2.0) {
      // Binary search between prevPos and rayPos to tighten the hit.
      vec3 lo = prevPos;
      vec3 hi = rayPos;
      for (int j = 0; j < SSR_REFINE; j++) {
        vec3 mid = mix(lo, hi, 0.5);
        vec2 midUV = viewToScreen(mid);
        float midSceneDepth = texture(uGBuffer, midUV).w;
        float midRayDepth = -mid.z;
        if (midSceneDepth > 0.0001 && midRayDepth > midSceneDepth) hi = mid;
        else lo = mid;
      }
      hitUV = viewToScreen(hi);
      hit = true;
      break;
    }
  }

  if (!hit) { outColor = vec4(0.0); return; }

  // Fade at screen edges and as roughness approaches the cutoff, so rough
  // surfaces show a softer, fainter reflection rather than popping on/off.
  vec2 edgeFade = smoothstep(0.0, 0.08, hitUV) * (1.0 - smoothstep(0.92, 1.0, hitUV));
  float fade = edgeFade.x * edgeFade.y;
  float roughFade = 1.0 - clamp(roughness / max(uRoughnessCutoff, 0.001), 0.0, 1.0);
  float alpha = uStrength * fade * roughFade;

  vec3 reflColor = texture(uScene, hitUV).rgb;
  outColor = vec4(reflColor, alpha);
}
`;

const COMPOSITE_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform sampler2D uGodRays;
uniform sampler2D uSSR;
uniform sampler2D uFlare;
uniform float uBloomStrength;
uniform float uGodRaysStrength;
uniform float uSSRStrength;
uniform float uFlareStrength;
uniform float uExposureComp;
uniform float uVignette;
uniform float uChromaAmount;
uniform float uGrainAmount;
uniform float uContrast;
uniform float uSaturation;
uniform float uTime;
out vec4 outColor;

vec3 tonemapACES(vec3 x) {
  const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
  return clamp((x*(a*x+b))/(x*(c*x+d)+e), 0.0, 1.0);
}

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

void main() {
  vec2 centered = vUV - 0.5;

  // Chromatic aberration: sample R/G/B at slightly different radial
  // offsets, growing toward the screen edges — a subtle lens-like fringe
  // that's one of the cheapest "this looks like a real camera" cues.
  vec3 scene;
  if (uChromaAmount > 0.0001) {
    float r2 = dot(centered, centered);
    vec2 dir = centered * r2 * uChromaAmount;
    scene.r = texture(uScene, vUV - dir).r;
    scene.g = texture(uScene, vUV).g;
    scene.b = texture(uScene, vUV + dir).b;
  } else {
    scene = texture(uScene, vUV).rgb;
  }

  vec3 bloom = texture(uBloom, vUV).rgb;
  vec3 godRays = texture(uGodRays, vUV).rgb;
  vec3 flare = texture(uFlare, vUV).rgb;
  // SSR: alpha-blended reflection on top of scene
  vec4 ssrSamp = texture(uSSR, vUV);
  vec3 color = mix(scene, ssrSamp.rgb, ssrSamp.a * uSSRStrength) + bloom * uBloomStrength + godRays * uGodRaysStrength + flare * uFlareStrength;

  color *= uExposureComp;
  color = tonemapACES(color);

  // Vignette: gentle multiplicative darkening toward the corners.
  float vig = 1.0 - dot(centered, centered) * uVignette;
  color *= clamp(vig, 0.0, 1.0);

  color = pow(color, vec3(1.0 / 2.2)); // linear -> sRGB

  // Contrast (pivot at mid-gray) + saturation, applied in sRGB space to
  // match how grading is usually felt/tuned.
  color = (color - 0.5) * uContrast + 0.5;
  float g = dot(color, vec3(0.2126, 0.7152, 0.0722));
  color = mix(vec3(g), color, uSaturation);

  // Film grain: cheap per-pixel animated noise, kept subtle.
  if (uGrainAmount > 0.0001) {
    float n = hash(vUV * vec2(1920.0, 1080.0) + uTime);
    color += (n - 0.5) * uGrainAmount;
  }

  outColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
`;

const FXAA_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uTex;
uniform vec2 uTexelSize;
out vec4 outColor;

// Standard fast-approximate antialiasing (NVIDIA FXAA 3 console-quality,
// simplified) — luma-edge-detect then blend along the local edge
// direction. Runs once on the final composited frame.
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

void main() {
  vec2 t = uTexelSize;
  vec3 colorCenter = texture(uTex, vUV).rgb;

  float lumaN  = luma(texture(uTex, vUV + vec2(0.0,  t.y)).rgb);
  float lumaS  = luma(texture(uTex, vUV + vec2(0.0, -t.y)).rgb);
  float lumaE  = luma(texture(uTex, vUV + vec2(t.x,  0.0)).rgb);
  float lumaW  = luma(texture(uTex, vUV + vec2(-t.x, 0.0)).rgb);
  float lumaM  = luma(colorCenter);

  float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaE, lumaW)));
  float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaE, lumaW)));
  float range = lumaMax - lumaMin;

  if (range < max(0.0312, lumaMax * 0.063)) {
    outColor = vec4(colorCenter, 1.0);
    return;
  }

  float lumaNW = luma(texture(uTex, vUV + vec2(-t.x,  t.y)).rgb);
  float lumaNE = luma(texture(uTex, vUV + vec2( t.x,  t.y)).rgb);
  float lumaSW = luma(texture(uTex, vUV + vec2(-t.x, -t.y)).rgb);
  float lumaSE = luma(texture(uTex, vUV + vec2( t.x, -t.y)).rgb);

  vec2 dir;
  dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
  dir.y = ((lumaSW + lumaNW) - (lumaSE + lumaNE));
  float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.03, 1e-4);
  float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
  dir = clamp(dir * rcpDirMin, -8.0, 8.0) * t;

  vec3 blurA = 0.5 * (
    texture(uTex, vUV + dir * (1.0/3.0 - 0.5)).rgb +
    texture(uTex, vUV + dir * (2.0/3.0 - 0.5)).rgb);
  vec3 blurB = blurA * 0.5 + 0.25 * (
    texture(uTex, vUV + dir * (0.0/3.0 - 0.5)).rgb +
    texture(uTex, vUV + dir * (3.0/3.0 - 0.5)).rgb);

  float lumaB = luma(blurB);
  outColor = (lumaB < lumaMin || lumaB > lumaMax) ? vec4(blurA, 1.0) : vec4(blurB, 1.0);
}
`;

export class PostFX {
  constructor(gl) {
    this.gl = gl;
    this.enabled = true;

    // User-facing tunables — defaults chosen to look good out of the box
    // without anyone touching a slider.
    this.bloomEnabled = true;
    this.bloomThreshold = 1.0;
    this.bloomSoftness = 0.5;
    this.bloomStrength = 0.85;
    this.bloomRadius = 1.0;
    this.exposureComp = 1.0;
    this.vignette = 0.35;
    this.chromaAmount = 0.0012;
    this.grainAmount = 0.018;
    this.contrast = 1.05;
    this.saturation = 1.08;
    this.fxaaEnabled = true;

    this.width = 1; this.height = 1;
    this._time = 0;

    this.quadVAO = gl.createVertexArray();
    gl.bindVertexArray(this.quadVAO);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    this.thresholdProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, BLOOM_THRESHOLD_FRAG_SRC);
    this.thresholdUniforms = Material.cacheUniforms(gl, this.thresholdProgram, ["uScene", "uThreshold", "uSoftness"]);

    this.downsampleProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, BLOOM_DOWNSAMPLE_FRAG_SRC);
    this.downsampleUniforms = Material.cacheUniforms(gl, this.downsampleProgram, ["uTex", "uTexelSize"]);

    this.upsampleProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, BLOOM_UPSAMPLE_FRAG_SRC);
    this.upsampleUniforms = Material.cacheUniforms(gl, this.upsampleProgram, ["uTex", "uPrev", "uTexelSize", "uRadius"]);

    this.compositeProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, COMPOSITE_FRAG_SRC);
    this.compositeUniforms = Material.cacheUniforms(gl, this.compositeProgram, [
      "uScene", "uBloom", "uGodRays", "uSSR", "uFlare", "uBloomStrength", "uGodRaysStrength", "uSSRStrength", "uFlareStrength", "uExposureComp", "uVignette",
      "uChromaAmount", "uGrainAmount", "uContrast", "uSaturation", "uTime"
    ]);

    this.ssrProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, SSR_FRAG_SRC);
    this.ssrUniforms = Material.cacheUniforms(gl, this.ssrProgram, [
      "uScene", "uGBuffer", "uProjection", "uTanHalfFov", "uAspect",
      "uStrength", "uRoughnessCutoff", "uTexelSize"
    ]);
    this.ssrStrength = 0.85;
    this.ssrRoughnessCutoff = 0.35;

    this.fxaaProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, FXAA_FRAG_SRC);
    this.fxaaUniforms = Material.cacheUniforms(gl, this.fxaaProgram, ["uTex", "uTexelSize"]);

    this.godRaysProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, GOD_RAYS_FRAG_SRC);
    this.godRaysUniforms = Material.cacheUniforms(gl, this.godRaysProgram, [
      "uScene", "uDepth", "uLightViewProj", "uInvViewProj",
      "uSunScreenPos", "uSunColor", "uRayColor", "uDensity", "uWeight", "uDecay", "uExposure", "uEnabled"
    ]);
    // God rays tunables
    this.godRaysEnabled = true;
    this.godRaysDensity = 0.92;
    this.godRaysWeight = 0.65;
    this.godRaysDecay = 0.95;
    this.godRaysExposure = 0.28;
    this.godRaysColor = [1.0, 0.93, 0.75]; // tint color for god rays
    // Set externally each frame: sun screen-space UV (0..1), sun color, matrices
    this._sunScreenPos = [0.5, 0.7];
    this._sunColor = [1.0, 0.97, 0.9];
    this._lightViewProj = new Float32Array(16);
    this._invViewProj = new Float32Array(16);
    this._shadowDepthTex = null;

    // Real, physically-inspired camera lens flare: configurable-blade
    // aperture ghosts with chromatic dispersion + halo + anamorphic streak
    // + diffraction starburst, computed from the sun's actual screen-space
    // position each frame (see LENS_FLARE_FRAG_SRC above for the full
    // technique). Separate from god rays — flares happen even with no
    // volumetric scattering medium in the scene at all.
    this.flareProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, LENS_FLARE_FRAG_SRC);
    this.flareUniforms = Material.cacheUniforms(gl, this.flareProgram, [
      "uScene", "uLightScreenPos", "uLightColor", "uAspect", "uIntensity", "uEnabled",
      "uGhostSpacing", "uGhostCount", "uGhostSize", "uApertureBlades", "uDispersion",
      "uHaloSize", "uHaloStrength", "uHaloColor",
      "uStreakLength", "uStreakStrength", "uStreakColor",
      "uStarburstStrength", "uStarburstSpikes", "uEdgeFade"
    ]);
    this.flareEnabled = true;
    this.flareIntensity = 0.7;
    this.flareGhostSpacing = 0.32;
    this.flareGhostCount = 6;
    this.flareGhostSize = 0.045;       // base ghost radius
    this.flareApertureBlades = 6;      // 0 = round bokeh, 3-12 = polygon iris blades
    this.flareDispersion = 0.35;       // chromatic fringing on ghosts/starburst
    this.flareHaloSize = 0.16;
    this.flareHaloStrength = 0.5;
    this.flareHaloColor = [1.0, 0.95, 0.85];
    this.flareStreakLength = 0.55;     // 0..1, mapped to falloff internally
    this.flareStreakStrength = 0.35;
    this.flareStreakColor = [0.65, 0.8, 1.0];
    this.flareStarburstStrength = 0.6;
    this.flareStarburstSpikes = 8;
    this.flareEdgeFade = 0.8;

    this._buildTargets(1, 1);
  }

  _makeTarget(gl, w, h, filter = gl.LINEAR) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, Math.max(1,w), Math.max(1,h), 0, gl.RGBA, gl.FLOAT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { tex, fbo };
  }

  _buildTargets(w, h) {
    const gl = this.gl;
    this._destroyTargets();
    this.width = Math.max(1, w);
    this.height = Math.max(1, h);

    // Main HDR scene target — everything (skybox, opaque, transparent,
    // light glow) renders here instead of straight to the screen.
    this.hdrTarget = this._makeTarget(gl, w, h);
    // Needs its own depth buffer for correct depth testing during the
    // scene pass (depth is never sampled afterward, only used while
    // drawing into this target).
    this.hdrDepthRB = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.hdrDepthRB);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, Math.max(1,w), Math.max(1,h));
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.hdrTarget.fbo);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.hdrDepthRB);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    // Bloom mip chain: each level half the size of the previous. A second,
    // identically-sized "scratch" chain is needed for the upsample pass —
    // that pass adds a blurred contribution from a smaller mip on top of
    // a larger target's *existing* contents, which means it must read the
    // larger target's current value and write a new value at the same
    // time. Sampling and rendering to the same texture in one draw call is
    // an undefined-behavior feedback loop (and WebGL flags it), so the
    // upsample writes into the matching scratch target instead, and the
    // two chains swap roles each frame.
    this.bloomMips = [];
    this.bloomScratch = [];
    let mw = w, mh = h;
    for (let i = 0; i < BLOOM_MIPS; i++) {
      mw = Math.max(1, Math.floor(mw / 2));
      mh = Math.max(1, Math.floor(mh / 2));
      this.bloomMips.push({ ...this._makeTarget(gl, mw, mh), w: mw, h: mh });
      this.bloomScratch.push({ ...this._makeTarget(gl, mw, mh), w: mw, h: mh });
    }

    // Composite output (post tonemap/grade, pre-FXAA) at full resolution.
    this.compositeTarget = this._makeTarget(gl, w, h);
    // God rays additive target (half res is fine — it's blurry by nature)
    this.godRaysTarget = this._makeTarget(gl, Math.max(1, Math.floor(w/2)), Math.max(1, Math.floor(h/2)));
    // SSR target (half res)
    this.ssrTarget = this._makeTarget(gl, Math.max(1, Math.floor(w/2)), Math.max(1, Math.floor(h/2)));
    // Lens flare target (half res — ghosts/streaks are soft by design)
    this.flareTarget = this._makeTarget(gl, Math.max(1, Math.floor(w/2)), Math.max(1, Math.floor(h/2)));
  }

  _destroyTargets() {
    const gl = this.gl;
    if (this.hdrTarget) { gl.deleteTexture(this.hdrTarget.tex); gl.deleteFramebuffer(this.hdrTarget.fbo); }
    if (this.hdrDepthRB) gl.deleteRenderbuffer(this.hdrDepthRB);
    if (this.bloomMips) for (const m of this.bloomMips) { gl.deleteTexture(m.tex); gl.deleteFramebuffer(m.fbo); }
    if (this.bloomScratch) for (const m of this.bloomScratch) { gl.deleteTexture(m.tex); gl.deleteFramebuffer(m.fbo); }
    if (this.compositeTarget) { gl.deleteTexture(this.compositeTarget.tex); gl.deleteFramebuffer(this.compositeTarget.fbo); }
    if (this.godRaysTarget) { gl.deleteTexture(this.godRaysTarget.tex); gl.deleteFramebuffer(this.godRaysTarget.fbo); }
    if (this.ssrTarget) { gl.deleteTexture(this.ssrTarget.tex); gl.deleteFramebuffer(this.ssrTarget.fbo); }
    if (this.flareTarget) { gl.deleteTexture(this.flareTarget.tex); gl.deleteFramebuffer(this.flareTarget.fbo); }
  }

  resize(w, h) {
    if (w === this.width && h === this.height) return;
    this._buildTargets(w, h);
  }

  // Bind the HDR target as the active framebuffer — call before drawing
  // the skybox/scene/glow for the frame.
  beginScene() {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.hdrTarget.fbo);
    gl.viewport(0, 0, this.width, this.height);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  }

  // Runs bloom extraction + the full composite + FXAA, leaving the final
  // image in the default framebuffer (the visible canvas).
  resolve(dt) {
    const gl = this.gl;
    this._time += dt;
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.bindVertexArray(this.quadVAO);

    let bloomResultTex = null;

    if (this.bloomEnabled) {
      // 1) Threshold-extract bright pixels from the HDR scene into the
      // largest (mip 0) bloom target.
      const mip0 = this.bloomMips[0];
      gl.bindFramebuffer(gl.FRAMEBUFFER, mip0.fbo);
      gl.viewport(0, 0, mip0.w, mip0.h);
      gl.useProgram(this.thresholdProgram);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.hdrTarget.tex);
      gl.uniform1i(this.thresholdUniforms.uScene, 0);
      gl.uniform1f(this.thresholdUniforms.uThreshold, this.bloomThreshold);
      gl.uniform1f(this.thresholdUniforms.uSoftness, this.bloomSoftness);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // 2) Progressive downsample through the rest of the mip chain.
      for (let i = 1; i < this.bloomMips.length; i++) {
        const src = this.bloomMips[i - 1];
        const dst = this.bloomMips[i];
        gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
        gl.viewport(0, 0, dst.w, dst.h);
        gl.useProgram(this.downsampleProgram);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, src.tex);
        gl.uniform1i(this.downsampleUniforms.uTex, 0);
        gl.uniform2f(this.downsampleUniforms.uTexelSize, 1 / src.w, 1 / src.h);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }

      // 3) Upsample back up the chain, additively accumulating a blurred
      // sum into each next-larger target as we go — this is what gives
      // bloom its big soft radius almost for free. Reads dst's current
      // contents (uPrev) while writing the combined result into the
      // matching scratch target (never the same texture that's bound for
      // sampling), then swaps scratch into dst's slot for the next step
      // and for the final composite read.
      for (let i = this.bloomMips.length - 1; i > 0; i--) {
        const src = this.bloomMips[i];
        const dst = this.bloomMips[i - 1];
        const out = this.bloomScratch[i - 1];
        gl.bindFramebuffer(gl.FRAMEBUFFER, out.fbo);
        gl.viewport(0, 0, out.w, out.h);
        gl.useProgram(this.upsampleProgram);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, src.tex);
        gl.uniform1i(this.upsampleUniforms.uTex, 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, dst.tex);
        gl.uniform1i(this.upsampleUniforms.uPrev, 1);
        gl.uniform2f(this.upsampleUniforms.uTexelSize, 1 / src.w, 1 / src.h);
        gl.uniform1f(this.upsampleUniforms.uRadius, this.bloomRadius);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        // The freshly-written scratch target becomes mip[i-1] going
        // forward (both for the next loop iteration reading it as `dst`,
        // and for the final composite pass below).
        this.bloomMips[i - 1] = out;
        this.bloomScratch[i - 1] = dst;
      }
      bloomResultTex = this.bloomMips[0].tex;
    }

    // 4) God rays pass (half-res, then sampled at full res in composite)
    {
      const grW = Math.max(1, Math.floor(this.width / 2));
      const grH = Math.max(1, Math.floor(this.height / 2));
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.godRaysTarget.fbo);
      gl.viewport(0, 0, grW, grH);
      gl.useProgram(this.godRaysProgram);
      const gru = this.godRaysUniforms;
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.hdrTarget.tex);
      gl.uniform1i(gru.uScene, 0);
      // Shadow depth bound to TEXTURE1 (may be null — shader handles uEnabled=0)
      gl.activeTexture(gl.TEXTURE1);
      if (this._shadowDepthTex) gl.bindTexture(gl.TEXTURE_2D, this._shadowDepthTex);
      else gl.bindTexture(gl.TEXTURE_2D, this.hdrTarget.tex); // dummy
      gl.uniform1i(gru.uDepth, 1);
      gl.uniform2fv(gru.uSunScreenPos, this._sunScreenPos);
      gl.uniform3fv(gru.uSunColor, this._sunColor);
      gl.uniform3fv(gru.uRayColor, this.godRaysColor || [1,1,1]);
      gl.uniform1f(gru.uDensity, this.godRaysDensity);
      gl.uniform1f(gru.uWeight, this.godRaysWeight);
      gl.uniform1f(gru.uDecay, this.godRaysDecay);
      gl.uniform1f(gru.uExposure, this.godRaysExposure);
      gl.uniform1f(gru.uEnabled, (this.godRaysEnabled) ? 1.0 : 0.0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    // 4b) SSR pass (half-res)
    if (this.ssrStrength > 0.001 && this._ssaoGBuffer) {
      const srW = Math.max(1, Math.floor(this.width / 2));
      const srH = Math.max(1, Math.floor(this.height / 2));
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.ssrTarget.fbo);
      gl.viewport(0, 0, srW, srH);
      gl.useProgram(this.ssrProgram);
      const sru = this.ssrUniforms;
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.hdrTarget.tex);
      gl.uniform1i(sru.uScene, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this._ssaoGBuffer);
      gl.uniform1i(sru.uGBuffer, 1);
      gl.uniformMatrix4fv(sru.uProjection, false, this._ssrProjection || new Float32Array(16));
      gl.uniform1f(sru.uTanHalfFov, this._ssrTanHalfFov || 1.0);
      gl.uniform1f(sru.uAspect, this._ssrAspect || 1.0);
      gl.uniform1f(sru.uStrength, this.ssrStrength);
      gl.uniform1f(sru.uRoughnessCutoff, this.ssrRoughnessCutoff);
      gl.uniform2f(sru.uTexelSize, 1 / srW, 1 / srH);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    } else {
      // Clear SSR target so composite gets black/transparent
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.ssrTarget.fbo);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }

    // 4c) Lens flare pass (half-res, additive on top of everything in composite)
    {
      const flW = Math.max(1, Math.floor(this.width / 2));
      const flH = Math.max(1, Math.floor(this.height / 2));
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.flareTarget.fbo);
      gl.viewport(0, 0, flW, flH);
      gl.useProgram(this.flareProgram);
      const flu = this.flareUniforms;
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.hdrTarget.tex);
      gl.uniform1i(flu.uScene, 0);
      gl.uniform2fv(flu.uLightScreenPos, this._sunScreenPos);
      gl.uniform3fv(flu.uLightColor, this._sunColor);
      gl.uniform1f(flu.uAspect, this.width / Math.max(1, this.height));
      gl.uniform1f(flu.uIntensity, this.flareEnabled ? this.flareIntensity : 0.0);
      gl.uniform1f(flu.uEnabled, this.flareEnabled ? 1.0 : 0.0);
      gl.uniform1f(flu.uGhostSpacing, this.flareGhostSpacing);
      gl.uniform1i(flu.uGhostCount, this.flareGhostCount);
      gl.uniform1f(flu.uGhostSize, this.flareGhostSize);
      gl.uniform1i(flu.uApertureBlades, this.flareApertureBlades);
      gl.uniform1f(flu.uDispersion, this.flareDispersion);
      gl.uniform1f(flu.uHaloSize, this.flareHaloSize);
      gl.uniform1f(flu.uHaloStrength, this.flareHaloStrength);
      gl.uniform3fv(flu.uHaloColor, this.flareHaloColor);
      gl.uniform1f(flu.uStreakLength, this.flareStreakLength);
      gl.uniform1f(flu.uStreakStrength, this.flareStreakStrength);
      gl.uniform3fv(flu.uStreakColor, this.flareStreakColor);
      gl.uniform1f(flu.uStarburstStrength, this.flareStarburstStrength);
      gl.uniform1i(flu.uStarburstSpikes, this.flareStarburstSpikes);
      gl.uniform1f(flu.uEdgeFade, this.flareEdgeFade);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    // 5) Composite
    // compositeTarget (or straight to screen if FXAA is off).
    const compositeDest = this.fxaaEnabled ? this.compositeTarget.fbo : null;
    gl.bindFramebuffer(gl.FRAMEBUFFER, compositeDest);
    gl.viewport(0, 0, this.width, this.height);
    gl.useProgram(this.compositeProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.hdrTarget.tex);
    gl.uniform1i(this.compositeUniforms.uScene, 0);
    gl.activeTexture(gl.TEXTURE1);
    // When bloom is off, bind any valid texture but zero its contribution
    // via uBloomStrength so the sampler is never left unbound.
    gl.bindTexture(gl.TEXTURE_2D, bloomResultTex || this.hdrTarget.tex);
    gl.uniform1i(this.compositeUniforms.uBloom, 1);
    gl.uniform1f(this.compositeUniforms.uBloomStrength, this.bloomEnabled ? this.bloomStrength : 0.0);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.godRaysTarget.tex);
    gl.uniform1i(this.compositeUniforms.uGodRays, 2);
    gl.uniform1f(this.compositeUniforms.uGodRaysStrength, 1.0);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, this.ssrTarget.tex);
    gl.uniform1i(this.compositeUniforms.uSSR, 3);
    gl.uniform1f(this.compositeUniforms.uSSRStrength, this.ssrStrength);
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, this.flareTarget.tex);
    gl.uniform1i(this.compositeUniforms.uFlare, 4);
    gl.uniform1f(this.compositeUniforms.uFlareStrength, 1.0);
    gl.uniform1f(this.compositeUniforms.uExposureComp, this.exposureComp);
    gl.uniform1f(this.compositeUniforms.uVignette, this.vignette);
    gl.uniform1f(this.compositeUniforms.uChromaAmount, this.chromaAmount);
    gl.uniform1f(this.compositeUniforms.uGrainAmount, this.grainAmount);
    gl.uniform1f(this.compositeUniforms.uContrast, this.contrast);
    gl.uniform1f(this.compositeUniforms.uSaturation, this.saturation);
    gl.uniform1f(this.compositeUniforms.uTime, this._time);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // 5) FXAA on the final composited image, straight to the screen.
    if (this.fxaaEnabled) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.width, this.height);
      gl.useProgram(this.fxaaProgram);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.compositeTarget.tex);
      gl.uniform1i(this.fxaaUniforms.uTex, 0);
      gl.uniform2f(this.fxaaUniforms.uTexelSize, 1 / this.width, 1 / this.height);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    gl.bindVertexArray(null);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
  }
}


/* =========================================================================
   REAL-TIME PROGRESSIVE PATH TRACER (ported from Lumen)
   ---------------------------------------------------------------------
   A genuine unidirectional Monte Carlo path tracer — Lambertian / GGX
   microfacet conductor+dielectric / glass BSDFs, next-event estimation
   with MIS, progressive float accumulation — running as a second WebGL2
   program on the SAME gl context/canvas the rasterizer already owns.
   It is entirely additive: when off, none of this code runs and the
   normal rasterized Renderer.render() path is untouched. When on, the
   main loop calls PathTracer.renderFrame() instead, which accumulates
   one (or more, in "Render Mode") samples per frame and blits the
   tonemapped result to the screen.

   Every Mesh in the scene graph is converted into Lumen's triangle/BVH
   texture format (built once per geometry, cached, invalidated only when
   geometry actually changes) so arbitrary mint3d meshes — not just
   primitives — are fully path-traced with real shadows, GI, reflections
   and refraction.
   ========================================================================= */

const PT_VERT_SRC = `#version 300 es
in vec2 aPos;
void main(){ gl_Position = vec4(aPos,0.0,1.0); }
`;

const PT_FRAG_SRC = `#version 300 es
precision highp float;
precision highp int;

// ============================================================================
// REAL-TIME MONTE CARLO PATH TRACER
// Physically based: Lambertian / GGX microfacet conductor+dielectric / glass
// Next event estimation with light sampling + BSDF sampling, MIS (power heuristic)
// Progressive accumulation, unbiased (up to float precision + max bounce cutoff)
// ============================================================================

out vec4 fragColor;

uniform vec2  uRes;
uniform float uTime;
uniform int   uFrame;          // accumulation frame index
uniform sampler2D uAccum;      // previous accumulation
uniform sampler2D uEnv;        // equirect environment map (optional)
uniform int   uUseEnv;
uniform float uEnvIntensity;

// Camera
uniform vec3  uCamPos;
uniform vec3  uCamForward;
uniform vec3  uCamRight;
uniform vec3  uCamUp;
uniform float uCamFov;
uniform float uAperture;
uniform float uFocusDist;

// Scene data packed into arrays (uniform-based small scene)
#define MAX_SPHERES 32
#define MAX_BOXES   16
#define MAX_CYLS    12
#define MAX_POINT_LIGHTS 8
#define MAX_RECT_LIGHTS  4
uniform int   uNumSpheres;
uniform vec4  uSphereData[MAX_SPHERES];   // xyz = center, w = radius
uniform vec4  uSphereMat[MAX_SPHERES];    // xyz = albedo, w = material id
uniform vec4  uSphereMat2[MAX_SPHERES];   // x = roughness, y = ior/metallic, z = emissive strength, w = unused

uniform int   uNumBoxes;
uniform vec3  uBoxCenter[MAX_BOXES];
uniform vec3  uBoxHalf[MAX_BOXES];
uniform vec4  uBoxRotQuat[MAX_BOXES];     // rotation quaternion (world->local uses inverse)
uniform vec4  uBoxMat[MAX_BOXES];
uniform vec4  uBoxMat2[MAX_BOXES];

uniform int   uNumCyls;
uniform vec3  uCylCenter[MAX_CYLS];
uniform vec4  uCylData[MAX_CYLS];         // x=radius, y=halfHeight, zw unused
uniform vec4  uCylRotQuat[MAX_CYLS];
uniform vec4  uCylMat[MAX_CYLS];
uniform vec4  uCylMat2[MAX_CYLS];

uniform int   uNumLights;          // indices into spheres that are emissive, for NEE
uniform int   uLightIndices[MAX_SPHERES];

// Analytic (invisible) point lights and rect area lights
uniform int   uNumPointLights;
uniform vec3  uPointLightPos[MAX_POINT_LIGHTS];
uniform vec3  uPointLightColor[MAX_POINT_LIGHTS];   // includes intensity
uniform float uPointLightRadius[MAX_POINT_LIGHTS];  // soft-shadow radius

uniform int   uNumRectLights;
uniform vec3  uRectLightCenter[MAX_RECT_LIGHTS];
uniform vec3  uRectLightU[MAX_RECT_LIGHTS];   // half-extent edge vector 1
uniform vec3  uRectLightV[MAX_RECT_LIGHTS];   // half-extent edge vector 2
uniform vec3  uRectLightColor[MAX_RECT_LIGHTS];
uniform int   uRectLightTwoSided[MAX_RECT_LIGHTS];

// ---------------------------------------------------------------------------
// Imported triangle meshes (glTF/GLB). Data is packed into float textures
// (uniform arrays are far too small for real mesh geometry) and read back
// with texelFetch. Each mesh instance points at a contiguous range of a
// shared BVH-node pool and a shared triangle pool built on the CPU side.
// ---------------------------------------------------------------------------
#define MAX_MESH_INSTANCES 8
uniform sampler2D uTriPosTex;    // per-triangle: 3x vec4 (v0.xyz,pad / v1.xyz,pad / v2.xyz,pad)
uniform sampler2D uTriNrmTex;    // per-triangle: 3x vec4 (n0.xyz,pad / n1.xyz,pad / n2.xyz,pad)
uniform sampler2D uTriUvTex;     // per-triangle: 2x vec4 (u0,v0,u1,v1 / u2,v2,matIdx,pad)
uniform sampler2D uBvhTex;       // per-node: vec4(bmin.xyz) / vec4(bmax.xyz, leftOrFirst) / vec4(count,isLeaf,pad,pad) -> packed as 2 texels below
uniform int   uBvhTexW;          // width of bvh texture (nodes packed 2 texels/node)
uniform int   uTriTexW;          // width of triangle pos/normal/uv textures (packed 3 or 2 texels/tri)

uniform int   uNumMeshInstances;
uniform vec3  uMeshPos[MAX_MESH_INSTANCES];
uniform vec4  uMeshRotQuat[MAX_MESH_INSTANCES];
uniform vec3  uMeshScale[MAX_MESH_INSTANCES];
uniform int   uMeshBvhRoot[MAX_MESH_INSTANCES];    // node index of this mesh's BVH root within uBvhTex
uniform int   uMeshMatType[MAX_MESH_INSTANCES];
uniform vec3  uMeshAlbedo[MAX_MESH_INSTANCES];      // fallback tint if no texture
uniform float uMeshRoughness[MAX_MESH_INSTANCES];
uniform float uMeshMetallic[MAX_MESH_INSTANCES];
uniform float uMeshEmissive[MAX_MESH_INSTANCES];
uniform int   uMeshTexIndex[MAX_MESH_INSTANCES];    // index into uMeshTextures array, -1 = none
precision highp sampler2DArray;
uniform sampler2DArray uMeshTextures;               // base color textures, layered

// quaternion helpers (xyz = imaginary, w = real)
vec3 quatRotate(vec4 q, vec3 v){
    vec3 u = q.xyz;
    float s = q.w;
    return 2.0*dot(u,v)*u + (s*s - dot(u,u))*v + 2.0*s*cross(u,v);
}
vec4 quatConj(vec4 q){ return vec4(-q.xyz, q.w); }

// ---------------------------------------------------------------------------
// RNG: PCG hash based, per-pixel + frame seeded, high quality for MC integration
// ---------------------------------------------------------------------------
uint rngState;

uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand() {
    rngState = pcg_hash(rngState);
    return float(rngState) / 4294967296.0;
}

vec2 rand2() { return vec2(rand(), rand()); }

// ---------------------------------------------------------------------------
// Sampling utilities
// ---------------------------------------------------------------------------
vec3 cosineSampleHemisphere(vec2 u, vec3 n) {
    float r = sqrt(u.x);
    float theta = 6.28318530718 * u.y;
    float x = r * cos(theta);
    float y = r * sin(theta);
    float z = sqrt(max(0.0, 1.0 - u.x));
    vec3 up = abs(n.z) < 0.999 ? vec3(0,0,1) : vec3(1,0,0);
    vec3 t = normalize(cross(up, n));
    vec3 b = cross(n, t);
    return normalize(x * t + y * b + z * n);
}

vec3 uniformSampleSphere(vec2 u) {
    float z = 1.0 - 2.0 * u.x;
    float r = sqrt(max(0.0, 1.0 - z*z));
    float phi = 6.28318530718 * u.y;
    return vec3(r * cos(phi), r * sin(phi), z);
}

// GGX / Trowbridge-Reitz sampling of half-vector in local frame (n = z)
vec3 sampleGGX(vec2 u, float alpha, vec3 n) {
    float phi = 6.28318530718 * u.x;
    float cosTheta = sqrt((1.0 - u.y) / (1.0 + (alpha*alpha - 1.0) * u.y));
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta*cosTheta));
    vec3 h = vec3(sinTheta*cos(phi), sinTheta*sin(phi), cosTheta);
    vec3 up = abs(n.z) < 0.999 ? vec3(0,0,1) : vec3(1,0,0);
    vec3 t = normalize(cross(up, n));
    vec3 b = cross(n, t);
    return normalize(t*h.x + b*h.y + n*h.z);
}

float ggxD(float NdotH, float alpha) {
    float a2 = alpha*alpha;
    float d = NdotH*NdotH*(a2-1.0)+1.0;
    return a2 / (3.14159265359 * d * d + 1e-9);
}
float ggxG1(float NdotV, float alpha) {
    float a2 = alpha*alpha;
    return 2.0*NdotV / (NdotV + sqrt(a2 + (1.0-a2)*NdotV*NdotV) + 1e-9);
}
float ggxG(float NdotV, float NdotL, float alpha) {
    return ggxG1(NdotV, alpha) * ggxG1(NdotL, alpha);
}

float fresnelSchlick(float cosTheta, float f0) {
    float m = clamp(1.0 - cosTheta, 0.0, 1.0);
    float m2 = m*m;
    return f0 + (1.0 - f0) * m2*m2*m;
}
vec3 fresnelSchlickVec(float cosTheta, vec3 f0) {
    float m = clamp(1.0 - cosTheta, 0.0, 1.0);
    float m2 = m*m;
    return f0 + (vec3(1.0) - f0) * m2*m2*m;
}

// Dielectric Fresnel (unpolarized), exact
float fresnelDielectric(float cosThetaI, float eta) {
    float sinThetaTSq = eta*eta*(1.0 - cosThetaI*cosThetaI);
    if (sinThetaTSq >= 1.0) return 1.0; // TIR
    float cosThetaT = sqrt(1.0 - sinThetaTSq);
    float rs = (eta*cosThetaI - cosThetaT) / (eta*cosThetaI + cosThetaT);
    float rp = (cosThetaI - eta*cosThetaT) / (cosThetaI + eta*cosThetaT);
    return 0.5*(rs*rs+rp*rp);
}

// ---------------------------------------------------------------------------
// Ray-scene intersection
// ---------------------------------------------------------------------------
struct Hit {
    float t;
    vec3 p;
    vec3 n;
    int matType;   // 0 diffuse, 1 metal(conductor GGX), 2 dielectric, 3 emissive
    vec3 albedo;
    float roughness;
    float iorOrMetallic;
    float emissive;
    int objIndex; // for light sampling (sphere index) else -1
    bool isSphere;
    int meshTexIndex; // >=0 if this hit should sample uMeshTextures instead of flat albedo
    vec2 uv;
};

bool intersectSphere(vec3 ro, vec3 rd, vec3 c, float r, out float t) {
    vec3 oc = ro - c;
    float b = dot(oc, rd);
    float cc = dot(oc,oc) - r*r;
    float disc = b*b - cc;
    if (disc < 0.0) return false;
    float s = sqrt(disc);
    float t0 = -b - s;
    float t1 = -b + s;
    t = t0 > 1e-4 ? t0 : (t1 > 1e-4 ? t1 : -1.0);
    return t > 1e-4;
}

// Oriented box: transform ray into box local space via inverse quaternion, intersect AABB, transform normal back
bool intersectOBB(vec3 ro, vec3 rd, vec3 center, vec3 half_, vec4 q, out float t, out vec3 n) {
    vec4 qi = quatConj(q);
    vec3 lro = quatRotate(qi, ro - center);
    vec3 lrd = quatRotate(qi, rd);
    vec3 invD = 1.0 / lrd;
    vec3 t0s = (-half_ - lro) * invD;
    vec3 t1s = (half_ - lro) * invD;
    vec3 tsm = min(t0s, t1s);
    vec3 tbg = max(t0s, t1s);
    float tmin = max(max(tsm.x, tsm.y), tsm.z);
    float tmax = min(min(tbg.x, tbg.y), tbg.z);
    if (tmax < tmin || tmax < 1e-4) return false;
    t = tmin > 1e-4 ? tmin : tmax;
    vec3 lp = lro + lrd*t;
    vec3 d = abs(lp)/half_;
    vec3 ln;
    if (d.x > d.y && d.x > d.z) ln = vec3(sign(lp.x),0,0);
    else if (d.y > d.z) ln = vec3(0,sign(lp.y),0);
    else ln = vec3(0,0,sign(lp.z));
    n = quatRotate(q, ln);
    return true;
}

// Finite cylinder aligned to local Y axis, rotated by quaternion, capped
bool intersectCylinder(vec3 ro, vec3 rd, vec3 center, float radius, float halfH, vec4 q, out float t, out vec3 n) {
    vec4 qi = quatConj(q);
    vec3 lro = quatRotate(qi, ro - center);
    vec3 lrd = quatRotate(qi, rd);

    float bestT = 1e30; bool hit = false; vec3 bestN = vec3(0);

    // side surface: x^2+z^2 = r^2
    float a = lrd.x*lrd.x + lrd.z*lrd.z;
    if (a > 1e-8) {
        float b = 2.0*(lro.x*lrd.x + lro.z*lrd.z);
        float c = lro.x*lro.x + lro.z*lro.z - radius*radius;
        float disc = b*b - 4.0*a*c;
        if (disc >= 0.0) {
            float s = sqrt(disc);
            float ta = (-b-s)/(2.0*a);
            float tb = (-b+s)/(2.0*a);
            for (int k=0;k<2;k++){
                float tc = k==0?ta:tb;
                if (tc > 1e-4 && tc < bestT) {
                    float y = lro.y + lrd.y*tc;
                    if (y >= -halfH && y <= halfH) {
                        bestT = tc; hit = true;
                        vec3 lp = lro + lrd*tc;
                        bestN = normalize(vec3(lp.x, 0.0, lp.z));
                    }
                }
            }
        }
    }
    // caps
    if (abs(lrd.y) > 1e-8) {
        for (int k=0;k<2;k++){
            float capY = k==0 ? halfH : -halfH;
            float tc = (capY - lro.y)/lrd.y;
            if (tc > 1e-4 && tc < bestT) {
                vec3 lp = lro + lrd*tc;
                if (lp.x*lp.x + lp.z*lp.z <= radius*radius) {
                    bestT = tc; hit = true;
                    bestN = vec3(0, sign(capY), 0);
                }
            }
        }
    }
    if (!hit) return false;
    t = bestT;
    n = quatRotate(q, bestN);
    return true;
}

// ---------------------------------------------------------------------------
// Triangle mesh intersection (imported glTF/GLB), accelerated with a BVH.
// Geometry is packed into float textures on the CPU; texelFetch reads it back
// exactly (no filtering) regardless of texture filter mode set elsewhere.
// ---------------------------------------------------------------------------
vec4 fetchTri(sampler2D tex, int texW, int texelIndex){
    ivec2 c = ivec2(texelIndex % texW, texelIndex / texW);
    return texelFetch(tex, c, 0);
}

bool intersectTriangle(vec3 ro, vec3 rd, vec3 v0, vec3 v1, vec3 v2, out float t, out vec2 bary) {
    vec3 e1 = v1 - v0;
    vec3 e2 = v2 - v0;
    vec3 pvec = cross(rd, e2);
    float det = dot(e1, pvec);
    if (abs(det) < 1e-9) return false;
    float invDet = 1.0 / det;
    vec3 tvec = ro - v0;
    float u = dot(tvec, pvec) * invDet;
    if (u < -1e-6 || u > 1.0 + 1e-6) return false;
    vec3 qvec = cross(tvec, e1);
    float v = dot(rd, qvec) * invDet;
    if (v < -1e-6 || u + v > 1.0 + 1e-6) return false;
    float tt = dot(e2, qvec) * invDet;
    if (tt < 1e-4) return false;
    t = tt; bary = vec2(u, v);
    return true;
}

bool intersectAABB(vec3 ro, vec3 invD, vec3 bmin, vec3 bmax, float tmax){
    vec3 t0s = (bmin - ro) * invD;
    vec3 t1s = (bmax - ro) * invD;
    vec3 tsm = min(t0s, t1s);
    vec3 tbg = max(t0s, t1s);
    float tmin = max(max(tsm.x, tsm.y), tsm.z);
    float tEnd = min(min(tbg.x, tbg.y), tbg.z);
    return tEnd >= max(tmin, 0.0) && tmin <= tmax;
}

// BVH node layout: 2 texels per node in uBvhTex
//   texel0 = bmin.xyz, (unused)
//   texel1 = bmax.xyz, packed(leftChild/firstTri, triCount, isLeaf)
// We pack leftChild/firstTri and triCount and isLeaf flag into texel1.w-adjacent
// components using texel2 read via a second fetch offset (see below): to keep
// this simple we use a 3-texel-per-node layout instead.
//   texel0 = bmin.xyz, triCountOrNeg (>=0 => leaf with this many tris; <0 => internal)
//   texel1 = bmax.xyz, leftChildOrFirstTri
//   texel2 = rightChild (internal only), unused, unused, unused
vec4 fetchBvh(int nodeIdx, int slot){
    int texelIndex = nodeIdx*3 + slot;
    ivec2 c = ivec2(texelIndex % uBvhTexW, texelIndex / uBvhTexW);
    return texelFetch(uBvhTex, c, 0);
}

#define BVH_STACK_SIZE 32

// Intersects one mesh's BVH (rooted at rootNode) in the mesh's LOCAL space.
// Returns true on hit, filling localT, triIndex, bary.
bool intersectMeshBVH(vec3 lro, vec3 lrd, int rootNode, float maxT, out float localT, out int triIndex, out vec2 bary){
    vec3 invD = 1.0/lrd;
    int stack[BVH_STACK_SIZE];
    int sp = 0;
    stack[sp++] = rootNode;
    bool hitAny = false;
    localT = maxT;
    while (sp > 0){
        int node = stack[--sp];
        vec4 t0 = fetchBvh(node, 0); // bmin, triCountOrNeg
        vec4 t1 = fetchBvh(node, 1); // bmax, leftChildOrFirstTri
        if (!intersectAABB(lro, invD, t0.xyz, t1.xyz, localT)) continue;
        float triCountOrNeg = t0.w;
        if (triCountOrNeg >= 0.5){
            // leaf: triCountOrNeg tris starting at firstTri (t1.w)
            int firstTri = int(t1.w + 0.5);
            int count = int(triCountOrNeg + 0.5);
            for (int k=0; k<count; k++){
                int ti = firstTri + k;
                vec4 p0 = fetchTri(uTriPosTex, uTriTexW, ti*3+0);
                vec4 p1 = fetchTri(uTriPosTex, uTriTexW, ti*3+1);
                vec4 p2 = fetchTri(uTriPosTex, uTriTexW, ti*3+2);
                float tt; vec2 b;
                if (intersectTriangle(lro, lrd, p0.xyz, p1.xyz, p2.xyz, tt, b) && tt < localT){
                    localT = tt; triIndex = ti; bary = b; hitAny = true;
                }
            }
        } else {
            int left = int(t1.w + 0.5);
            vec4 t2 = fetchBvh(node, 2);
            int right = int(t2.x + 0.5);
            if (sp < BVH_STACK_SIZE-1){ stack[sp++] = left; stack[sp++] = right; }
        }
    }
    return hitAny;
}

uniform float uGroundY;
uniform vec3  uGroundAlbedo;
uniform int   uHasGround;

bool sceneIntersect(vec3 ro, vec3 rd, out Hit h) {
    float closest = 1e30;
    bool hitAny = false;
    h.objIndex = -1;
    h.meshTexIndex = -1;
    h.uv = vec2(0.0);

    for (int i = 0; i < MAX_SPHERES; i++) {
        if (i >= uNumSpheres) break;
        float t;
        vec3 c = uSphereData[i].xyz;
        float r = uSphereData[i].w;
        if (intersectSphere(ro, rd, c, r, t) && t < closest) {
            closest = t;
            hitAny = true;
            h.t = t;
            h.p = ro + rd*t;
            h.n = normalize(h.p - c);
            h.albedo = uSphereMat[i].xyz;
            h.matType = int(uSphereMat[i].w + 0.5);
            h.roughness = uSphereMat2[i].x;
            h.iorOrMetallic = uSphereMat2[i].y;
            h.emissive = uSphereMat2[i].z;
            h.objIndex = i;
            h.isSphere = true;
        }
    }

    for (int i = 0; i < MAX_BOXES; i++) {
        if (i >= uNumBoxes) break;
        float t; vec3 n;
        if (intersectOBB(ro, rd, uBoxCenter[i], uBoxHalf[i], uBoxRotQuat[i], t, n) && t < closest) {
            closest = t;
            hitAny = true;
            h.t = t;
            h.p = ro + rd*t;
            h.n = n;
            h.albedo = uBoxMat[i].xyz;
            h.matType = int(uBoxMat[i].w + 0.5);
            h.roughness = uBoxMat2[i].x;
            h.iorOrMetallic = uBoxMat2[i].y;
            h.emissive = uBoxMat2[i].z;
            h.objIndex = -1;
            h.isSphere = false;
        }
    }

    for (int i = 0; i < MAX_CYLS; i++) {
        if (i >= uNumCyls) break;
        float t; vec3 n;
        if (intersectCylinder(ro, rd, uCylCenter[i], uCylData[i].x, uCylData[i].y, uCylRotQuat[i], t, n) && t < closest) {
            closest = t;
            hitAny = true;
            h.t = t;
            h.p = ro + rd*t;
            h.n = n;
            h.albedo = uCylMat[i].xyz;
            h.matType = int(uCylMat[i].w + 0.5);
            h.roughness = uCylMat2[i].x;
            h.iorOrMetallic = uCylMat2[i].y;
            h.emissive = uCylMat2[i].z;
            h.objIndex = -1;
            h.isSphere = false;
        }
    }

    for (int i = 0; i < MAX_MESH_INSTANCES; i++) {
        if (i >= uNumMeshInstances) break;
        vec4 q = uMeshRotQuat[i];
        vec4 qi = quatConj(q);
        vec3 invScale = 1.0 / max(uMeshScale[i], vec3(1e-6));
        // world -> local: undo translation, undo rotation, undo scale
        vec3 lro = (quatRotate(qi, ro - uMeshPos[i])) * invScale;
        vec3 lrd = normalize(quatRotate(qi, rd) * invScale);
        float localT; int triIndex; vec2 bary;
        if (intersectMeshBVH(lro, lrd, uMeshBvhRoot[i], 1e30, localT, triIndex, bary)){
            vec3 lp = lro + lrd*localT;
            // recover world-space t by projecting local hit point back to world and
            // measuring distance along the original (non-renormalized) rd
            vec3 wp = quatRotate(q, lp*uMeshScale[i]) + uMeshPos[i];
            float wt = dot(wp - ro, rd);
            if (wt > 1e-4 && wt < closest){
                vec4 n0 = fetchTri(uTriNrmTex, uTriTexW, triIndex*3+0);
                vec4 n1 = fetchTri(uTriNrmTex, uTriTexW, triIndex*3+1);
                vec4 n2 = fetchTri(uTriNrmTex, uTriTexW, triIndex*3+2);
                float w0 = 1.0 - bary.x - bary.y;
                vec3 ln = normalize(n0.xyz*w0 + n1.xyz*bary.x + n2.xyz*bary.y);
                vec3 wn = normalize(quatRotate(q, ln * invScale)); // inverse-transpose approx, fine for uniform/near-uniform scale

                vec4 uv0 = fetchTri(uTriUvTex, uTriTexW, triIndex*2+0);
                vec4 uv1 = fetchTri(uTriUvTex, uTriTexW, triIndex*2+1);
                vec2 t0 = uv0.xy, t1 = vec2(uv0.z, uv0.w), t2 = uv1.xy;
                vec2 uv = t0*w0 + t1*bary.x + t2*bary.y;

                closest = wt;
                hitAny = true;
                h.t = wt;
                h.p = wp;
                h.n = wn;
                h.matType = uMeshMatType[i];
                h.albedo = uMeshAlbedo[i];
                h.roughness = uMeshRoughness[i];
                h.iorOrMetallic = uMeshMetallic[i];
                h.emissive = uMeshEmissive[i];
                h.objIndex = -1;
                h.isSphere = false;
                h.meshTexIndex = uMeshTexIndex[i];
                h.uv = uv;
            }
        }
    }

    if (uHasGround == 1 && abs(rd.y) > 1e-6) {
        float t = (uGroundY - ro.y) / rd.y;
        if (t > 1e-4 && t < closest) {
            closest = t;
            hitAny = true;
            h.t = t;
            h.p = ro + rd*t;
            h.n = vec3(0,1,0);
            // procedural checker
            float cx = floor(h.p.x*0.5);
            float cz = floor(h.p.z*0.5);
            float chk = mod(cx+cz, 2.0);
            h.albedo = mix(uGroundAlbedo, uGroundAlbedo*0.35, chk);
            h.matType = 0;
            h.roughness = 0.9;
            h.iorOrMetallic = 0.0;
            h.emissive = 0.0;
            h.objIndex = -1;
            h.isSphere = false;
        }
    }

    return hitAny;
}

bool sceneOccluded(vec3 ro, vec3 rd, float maxDist) {
    Hit h;
    for (int i = 0; i < MAX_SPHERES; i++) {
        if (i >= uNumSpheres) break;
        float t;
        if (intersectSphere(ro, rd, uSphereData[i].xyz, uSphereData[i].w, t) && t < maxDist - 1e-3) return true;
    }
    for (int i = 0; i < MAX_BOXES; i++) {
        if (i >= uNumBoxes) break;
        float t; vec3 n;
        if (intersectOBB(ro, rd, uBoxCenter[i], uBoxHalf[i], uBoxRotQuat[i], t, n) && t < maxDist - 1e-3) return true;
    }
    for (int i = 0; i < MAX_CYLS; i++) {
        if (i >= uNumCyls) break;
        float t; vec3 n;
        if (intersectCylinder(ro, rd, uCylCenter[i], uCylData[i].x, uCylData[i].y, uCylRotQuat[i], t, n) && t < maxDist - 1e-3) return true;
    }
    for (int i = 0; i < MAX_MESH_INSTANCES; i++) {
        if (i >= uNumMeshInstances) break;
        vec4 q = uMeshRotQuat[i];
        vec4 qi = quatConj(q);
        vec3 invScale = 1.0 / max(uMeshScale[i], vec3(1e-6));
        vec3 lro = (quatRotate(qi, ro - uMeshPos[i])) * invScale;
        vec3 lrd = normalize(quatRotate(qi, rd) * invScale);
        float localT; int triIndex; vec2 bary;
        if (intersectMeshBVH(lro, lrd, uMeshBvhRoot[i], 1e30, localT, triIndex, bary)){
            vec3 lp = lro + lrd*localT;
            vec3 wp = quatRotate(q, lp*uMeshScale[i]) + uMeshPos[i];
            float wt = dot(wp - ro, rd);
            if (wt > 1e-4 && wt < maxDist - 1e-3) return true;
        }
    }
    if (uHasGround == 1 && abs(rd.y) > 1e-6) {
        float t = (uGroundY - ro.y) / rd.y;
        if (t > 1e-4 && t < maxDist - 1e-3) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Environment (procedural physical sky if no texture, else equirect sample)
// ---------------------------------------------------------------------------
uniform vec3 uSunDir;
uniform float uSunIntensity;
uniform float uSkyTurbidity;
uniform int uEnvMode;       // 0 = physical sky, 1 = flat studio gradient, 2 = solid color
uniform vec3 uStudioColorHi;
uniform vec3 uStudioColorLo;

vec3 sampleEnv(vec3 dir) {
    if (uUseEnv == 1) {
        float u = atan(dir.z, dir.x) / (2.0*3.14159265359) + 0.5;
        float v = acos(clamp(dir.y,-1.0,1.0)) / 3.14159265359;
        return texture(uEnv, vec2(u, v)).rgb * uEnvIntensity;
    }
    if (uEnvMode == 1) {
        // studio softbox: smooth top-to-bottom gradient, no sun
        float t = clamp(dir.y*0.5+0.5, 0.0, 1.0);
        vec3 sky = mix(uStudioColorLo, uStudioColorHi, smoothstep(0.0,1.0,t));
        return sky * uEnvIntensity;
    }
    if (uEnvMode == 2) {
        return uStudioColorHi * uEnvIntensity;
    }
    // Preetham-ish simple physical sky
    float t = clamp(dir.y*0.5+0.5, 0.0, 1.0);
    vec3 zenith = vec3(0.15, 0.32, 0.65);
    vec3 horizon = vec3(0.75, 0.82, 0.9);
    vec3 sky = mix(horizon, zenith, pow(t, 0.55)) * 1.1;
    float sunDot = max(dot(dir, uSunDir), 0.0);
    float sunDisk = smoothstep(0.9995, 0.9999, sunDot) * uSunIntensity * 8.0;
    float sunGlow = pow(sunDot, 256.0) * uSunIntensity * 0.5 + pow(sunDot,8.0)*0.15;
    sky += vec3(1.0, 0.9, 0.75) * (sunDisk + sunGlow);
    return sky * uEnvIntensity;
}

float envPdf() { return 1.0 / (4.0*3.14159265359); }

// Sample sun as an area light (small disk) for direct lighting NEE
vec3 sampleSunDirection(vec2 u, out float pdf) {
    float sunAngularRadius = 0.02;
    vec3 up = abs(uSunDir.z) < 0.999 ? vec3(0,0,1) : vec3(1,0,0);
    vec3 t = normalize(cross(up, uSunDir));
    vec3 b = cross(uSunDir, t);
    float cosMax = cos(sunAngularRadius);
    float cosTheta = 1.0 - u.x*(1.0-cosMax);
    float sinTheta = sqrt(max(0.0,1.0-cosTheta*cosTheta));
    float phi = 6.28318530718*u.y;
    vec3 dir = normalize(t*cos(phi)*sinTheta + b*sin(phi)*sinTheta + uSunDir*cosTheta);
    pdf = 1.0/(2.0*3.14159265359*(1.0-cosMax));
    return dir;
}

// ---------------------------------------------------------------------------
// Light sampling for NEE: sample a random emissive sphere, sample point on it
// ---------------------------------------------------------------------------
vec3 sampleLightPoint(int lightObjIdx, vec2 u, out vec3 lightN, out float area) {
    vec3 c = uSphereData[lightObjIdx].xyz;
    float r = uSphereData[lightObjIdx].w;
    vec3 dir = uniformSampleSphere(u);
    lightN = dir;
    area = 4.0*3.14159265359*r*r;
    return c + dir*r;
}

float powerHeuristic(float pf, float pg) {
    float f2 = pf*pf, g2=pg*pg;
    return f2 / (f2+g2+1e-9);
}

// ---------------------------------------------------------------------------
// Direct light sampling (NEE) at a shading point with normal n, view v
// Returns Lo contribution (to be weighted by BSDF eval + MIS)
// ---------------------------------------------------------------------------
vec3 directLighting(vec3 p, vec3 n, vec3 v, vec3 albedo, int matType, float roughness, float metallic, vec3 f0) {
    vec3 result = vec3(0.0);

    // --- Sun / sky direct sample ---
    if (uEnvMode == 0) {
        float pdf;
        vec3 ld = sampleSunDirection(rand2(), pdf);
        float ndl = dot(n, ld);
        if (ndl > 0.0 && !sceneOccluded(p + n*1e-3, ld, 1e6)) {
            vec3 Li = sampleEnv(ld) ;
            vec3 h = normalize(v+ld);
            float NdotV = max(dot(n,v), 1e-4);
            float NdotL = max(ndl, 1e-4);
            float NdotH = max(dot(n,h), 0.0);
            float VdotH = max(dot(v,h), 0.0);
            vec3 brdf;
            float bsdfPdf;
            if (matType == 1) {
                float alpha = max(roughness*roughness, 0.001);
                float D = ggxD(NdotH, alpha);
                float G = ggxG(NdotV, NdotL, alpha);
                vec3 F = fresnelSchlickVec(VdotH, f0);
                brdf = (D*G*F) / max(4.0*NdotV*NdotL, 1e-4);
                bsdfPdf = D*NdotH/(4.0*VdotH+1e-4);
            } else {
                brdf = albedo / 3.14159265359;
                bsdfPdf = NdotL/3.14159265359;
            }
            float lightPdf = pdf;
            float w = powerHeuristic(lightPdf, bsdfPdf);
            result += brdf * Li * NdotL * w / max(lightPdf,1e-6);
        }
    }

    // --- Emissive object sampling ---
    if (uNumLights > 0) {
        int li = uLightIndices[int(rand()*float(uNumLights)) % uNumLights];
        if (li != -1) {
            vec3 lc = uSphereData[li].xyz;
            float lr = uSphereData[li].w;
            vec3 toC = lc - p;
            float distC = length(toC);
            if (distC > lr) {
                vec3 lightN; float area;
                vec3 lp = sampleLightPoint(li, rand2(), lightN, area);
                vec3 ld = lp - p;
                float dist2 = dot(ld,ld);
                float dist = sqrt(dist2);
                ld /= dist;
                float ndl = dot(n, ld);
                float lndl = dot(lightN, -ld);
                if (ndl > 0.0 && lndl > 0.0 && !sceneOccluded(p+n*1e-3, ld, dist-2e-3)) {
                    vec3 emit = uSphereMat[li].xyz * uSphereMat2[li].z;
                    float lightPdf = (dist2/(lndl*area)) / float(uNumLights);
                    vec3 h = normalize(v+ld);
                    float NdotV = max(dot(n,v), 1e-4);
                    float NdotL = max(ndl, 1e-4);
                    float NdotH = max(dot(n,h), 0.0);
                    float VdotH = max(dot(v,h), 0.0);
                    vec3 brdf; float bsdfPdf;
                    if (matType == 1) {
                        float alpha = max(roughness*roughness, 0.001);
                        float D = ggxD(NdotH, alpha);
                        float G = ggxG(NdotV, NdotL, alpha);
                        vec3 F = fresnelSchlickVec(VdotH, f0);
                        brdf = (D*G*F) / max(4.0*NdotV*NdotL, 1e-4);
                        bsdfPdf = D*NdotH/(4.0*VdotH+1e-4);
                    } else {
                        brdf = albedo/3.14159265359;
                        bsdfPdf = NdotL/3.14159265359;
                    }
                    float w = powerHeuristic(lightPdf, bsdfPdf);
                    result += brdf * emit * NdotL * w / max(lightPdf,1e-6);
                }
            }
        }
    }

    // --- Analytic point lights (small soft sphere, direct sample) ---
    for (int i = 0; i < MAX_POINT_LIGHTS; i++) {
        if (i >= uNumPointLights) break;
        vec3 lp = uPointLightPos[i];
        float lr = max(uPointLightRadius[i], 0.02);
        vec3 jitter = uniformSampleSphere(rand2()) * lr;
        vec3 samplePos = lp + jitter;
        vec3 toL = samplePos - p;
        float dist2 = dot(toL,toL);
        float dist = sqrt(dist2);
        vec3 ld = toL/dist;
        float ndl = dot(n, ld);
        if (ndl > 0.0 && !sceneOccluded(p + n*1e-3, ld, dist-2e-3)) {
            vec3 h = normalize(v+ld);
            float NdotV = max(dot(n,v), 1e-4);
            float NdotL = max(ndl, 1e-4);
            float NdotH = max(dot(n,h), 0.0);
            float VdotH = max(dot(v,h), 0.0);
            vec3 brdf;
            if (matType == 1) {
                float alpha = max(roughness*roughness, 0.001);
                float D = ggxD(NdotH, alpha);
                float G = ggxG(NdotV, NdotL, alpha);
                vec3 F = fresnelSchlickVec(VdotH, f0);
                brdf = (D*G*F) / max(4.0*NdotV*NdotL, 1e-4);
            } else {
                brdf = albedo / 3.14159265359;
            }
            vec3 intensity = uPointLightColor[i];
            result += brdf * intensity * NdotL / max(dist2, 0.01);
        }
    }

    // --- Rect area lights (uniform sample on rect, NEE with MIS) ---
    for (int i = 0; i < MAX_RECT_LIGHTS; i++) {
        if (i >= uNumRectLights) break;
        vec3 ru = uRectLightU[i], rv = uRectLightV[i];
        vec3 rn = normalize(cross(ru, rv));
        vec2 u2 = rand2()*2.0-1.0;
        vec3 samplePos = uRectLightCenter[i] + ru*u2.x + rv*u2.y;
        vec3 toL = samplePos - p;
        float dist2 = dot(toL,toL);
        float dist = sqrt(dist2);
        vec3 ld = toL/dist;
        float ndl = dot(n, ld);
        float lndl = dot(rn, -ld);
        if (uRectLightTwoSided[i] == 1) lndl = abs(lndl);
        if (ndl > 0.0 && lndl > 0.0 && !sceneOccluded(p+n*1e-3, ld, dist-2e-3)) {
            float area = 4.0*length(ru)*length(rv);
            float lightPdf = dist2/(lndl*area);
            vec3 h = normalize(v+ld);
            float NdotV = max(dot(n,v), 1e-4);
            float NdotL = max(ndl, 1e-4);
            float NdotH = max(dot(n,h), 0.0);
            float VdotH = max(dot(v,h), 0.0);
            vec3 brdf; float bsdfPdf;
            if (matType == 1) {
                float alpha = max(roughness*roughness, 0.001);
                float D = ggxD(NdotH, alpha);
                float G = ggxG(NdotV, NdotL, alpha);
                vec3 F = fresnelSchlickVec(VdotH, f0);
                brdf = (D*G*F) / max(4.0*NdotV*NdotL, 1e-4);
                bsdfPdf = D*NdotH/(4.0*VdotH+1e-4);
            } else {
                brdf = albedo/3.14159265359;
                bsdfPdf = NdotL/3.14159265359;
            }
            float w = powerHeuristic(lightPdf, bsdfPdf);
            result += brdf * uRectLightColor[i] * NdotL * w / max(lightPdf,1e-6);
        }
    }

    return result;
}

// ---------------------------------------------------------------------------
// Main path tracing integrator
// ---------------------------------------------------------------------------
#define MAX_BOUNCES 12

vec3 pathTrace(vec3 ro, vec3 rd) {
    vec3 radiance = vec3(0.0);
    vec3 throughput = vec3(1.0);
    bool specularBounce = true; // camera ray counts as specular (no MIS weight needed)
    float lastBsdfPdf = 1.0;

    for (int bounce = 0; bounce < MAX_BOUNCES; bounce++) {
        Hit h;
        if (!sceneIntersect(ro, rd, h)) {
            vec3 env = sampleEnv(rd);
            if (specularBounce) {
                radiance += throughput * env;
            } else {
                // MIS weight vs light pdf (envmap treated with uniform pdf approx for sun-miss case only)
                radiance += throughput * env;
            }
            break;
        }

        if (h.meshTexIndex >= 0) {
            vec3 texel = texture(uMeshTextures, vec3(h.uv, float(h.meshTexIndex))).rgb;
            h.albedo *= texel;
        }

        if (h.matType == 3) {
            // hit emissive surface
            vec3 emit = h.albedo * h.emissive;
            if (specularBounce) {
                radiance += throughput * emit;
            } else {
                float lr = h.isSphere ? uSphereData[h.objIndex].w : 0.0;
                float area = 4.0*3.14159265359*lr*lr;
                float dist2 = h.t*h.t;
                float cosL = max(dot(h.n, -rd), 1e-4);
                float lightPdf = uNumLights > 0 ? (dist2/(cosL*area))/float(uNumLights) : 1.0;
                float w = powerHeuristic(lastBsdfPdf, lightPdf);
                radiance += throughput * emit * w;
            }
            break;
        }

        vec3 n = h.n;
        vec3 v = -rd;
        bool entering = dot(n, v) > 0.0;
        vec3 nf = entering ? n : -n;

        vec3 f0 = mix(vec3(0.04), h.albedo, h.iorOrMetallic);

        if (h.matType == 0) {
            // ---- Lambertian diffuse ----
            radiance += throughput * directLighting(h.p, nf, v, h.albedo, 0, 0.0, 0.0, f0);

            vec3 newDir = cosineSampleHemisphere(rand2(), nf);
            float pdf = max(dot(nf,newDir),1e-4)/3.14159265359;
            throughput *= h.albedo; // cosine & pdf cancel for lambertian
            lastBsdfPdf = pdf;
            specularBounce = false;
            ro = h.p + nf*1e-3;
            rd = newDir;

        } else if (h.matType == 1) {
            // ---- Metal / rough conductor (GGX) ----
            float roughness = h.roughness;
            float alpha = max(roughness*roughness, 0.001);

            radiance += throughput * directLighting(h.p, nf, v, h.albedo, 1, roughness, h.iorOrMetallic, f0);

            vec3 hvec = sampleGGX(rand2(), alpha, nf);
            vec3 newDir = reflect(-v, hvec);
            if (dot(newDir, nf) <= 0.0) break;

            float NdotV = max(dot(nf,v),1e-4);
            float NdotL = max(dot(nf,newDir),1e-4);
            float NdotH = max(dot(nf,hvec),0.0);
            float VdotH = max(dot(v,hvec),0.0);
            float D = ggxD(NdotH, alpha);
            float G = ggxG(NdotV, NdotL, alpha);
            vec3 F = fresnelSchlickVec(VdotH, f0);
            float pdf = D*NdotH/(4.0*VdotH+1e-4);
            vec3 brdf = (D*G*F)/max(4.0*NdotV*NdotL,1e-4);
            throughput *= brdf * NdotL / max(pdf, 1e-6);
            lastBsdfPdf = pdf;
            specularBounce = false;
            ro = h.p + nf*1e-3;
            rd = newDir;

        } else if (h.matType == 2) {
            // ---- Dielectric (glass) ----
            float ior = max(h.iorOrMetallic, 1.01);
            float eta = entering ? 1.0/ior : ior;
            float cosI = clamp(dot(nf, v), 0.0, 1.0);
            float F = fresnelDielectric(cosI, eta);

            if (rand() < F) {
                vec3 newDir = reflect(-v, nf);
                ro = h.p + nf*1e-3;
                rd = newDir;
            } else {
                vec3 refrDir = refract(-v, nf, eta);
                if (dot(refrDir,refrDir) < 1e-8) {
                    vec3 newDir = reflect(-v, nf);
                    ro = h.p + nf*1e-3;
                    rd = newDir;
                } else {
                    refrDir = normalize(refrDir);
                    throughput *= h.albedo; // tint
                    ro = h.p - nf*1e-3;
                    rd = refrDir;
                }
            }
            specularBounce = true; // delta BSDF: no NEE / MIS needed, avoids double counting
            lastBsdfPdf = 1.0;

        }

        // Russian roulette
        if (bounce > 3) {
            float p = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.95);
            if (rand() > p) break;
            throughput /= p;
        }
    }

    return radiance;
}

void main() {
    vec2 uv = gl_FragCoord.xy / uRes;
    ivec2 pix = ivec2(gl_FragCoord.xy);
    rngState = uint(pix.x) * 1973u + uint(pix.y) * 9277u + uint(uFrame) * 26699u + uint(uTime*1000.0) * 7919u;
    rngState = pcg_hash(rngState);

    vec2 jitter = rand2();
    vec2 ndc = ((gl_FragCoord.xy + jitter) / uRes) * 2.0 - 1.0;
    float aspect = uRes.x / uRes.y;
    float tanFov = tan(radians(uCamFov)*0.5);

    vec3 camDir = normalize(uCamForward + uCamRight*ndc.x*tanFov*aspect + uCamUp*ndc.y*tanFov);

    // Depth of field: thin lens model
    vec3 focalPoint = uCamPos + camDir * uFocusDist;
    vec2 lensSample = rand2();
    float lensR = sqrt(lensSample.x) * uAperture;
    float lensTheta = 6.28318530718*lensSample.y;
    vec3 lensOffset = uCamRight*cos(lensTheta)*lensR + uCamUp*sin(lensTheta)*lensR;
    vec3 ro = uCamPos + lensOffset;
    vec3 rd = normalize(focalPoint - ro);

    vec3 color = pathTrace(ro, rd);
    color = clamp(color, 0.0, 64.0); // firefly clamp for stability at low spp

    vec3 prev = texture(uAccum, uv).rgb;
    float n = float(uFrame);
    vec3 result = (prev*n + color) / (n+1.0);

    fragColor = vec4(result, 1.0);
}
`;

const PT_DISPLAY_FRAG_SRC = `#version 300 es
precision highp float;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uRes;
uniform float uExposure;
uniform int uTonemap; // 0 = ACES, 1 = Reinhard, 2 = clamp
uniform int uDenoise;      // 0 = off, 1 = on
uniform float uDenoiseStrength; // 0..1, typically fades out as spp climbs

vec3 acesFilm(vec3 x) {
    float a=2.51, b=0.03, c=2.43, d=0.59, e=0.14;
    return clamp((x*(a*x+b))/(x*(c*x+d)+e), 0.0, 1.0);
}

// Edge-aware bilateral filter on the raw HDR accumulation buffer. Runs only
// on the display pass — never touches uAccum — so it can't bias or corrupt
// the underlying Monte Carlo estimate; it only affects what's shown/exported.
// Weight falls off with both pixel distance and color difference, so it
// smooths flat noisy regions (e.g. dim GI-only areas) while preserving edges.
vec3 bilateralDenoise(vec2 uv, vec3 center){
    vec2 texel = 1.0/uRes;
    vec3 sum = vec3(0.0);
    float wsum = 0.0;
    const int R = 3;
    for (int dy=-R; dy<=R; dy++){
        for (int dx=-R; dx<=R; dx++){
            vec2 offs = vec2(float(dx), float(dy)) * texel;
            vec3 c = texture(uTex, uv+offs).rgb;
            float spatial = exp(-float(dx*dx+dy*dy) / (2.0*float(R)*float(R)));
            float colorDist = length(c-center);
            float range = exp(-(colorDist*colorDist) / (2.0*0.12*0.12));
            float w = spatial * range;
            sum += c * w;
            wsum += w;
        }
    }
    return wsum > 1e-5 ? sum/wsum : center;
}

void main() {
    vec2 uv = gl_FragCoord.xy / uRes;
    vec3 hdr = texture(uTex, uv).rgb;
    if (uDenoise == 1 && uDenoiseStrength > 0.001){
        vec3 denoised = bilateralDenoise(uv, hdr);
        hdr = mix(hdr, denoised, clamp(uDenoiseStrength, 0.0, 1.0));
    }
    hdr *= uExposure;
    vec3 ldr;
    if (uTonemap == 0) ldr = acesFilm(hdr);
    else if (uTonemap == 1) ldr = hdr/(hdr+vec3(1.0));
    else ldr = clamp(hdr, 0.0, 1.0);
    ldr = pow(ldr, vec3(1.0/2.2));
    fragColor = vec4(ldr, 1.0);
}
`;

export class PathTracer {
  constructor(gl) {
    this.gl = gl;
    this.enabled = false;
    this.frameIndex = 0;
    this.pingpong = 0;
    this.curW = 0; this.curH = 0;
    this.exposure = 1.0;
    this.tonemap = 0; // 0 ACES, 1 Reinhard, 2 clamp
    this.denoise = true;
    this.stillTargetSpp = null; // set only while a Render-modal still image is accumulating
    this.envMode = 0; // 0 physical sky, 1 studio gradient, 2 solid color
    this.studioHi = [0.55, 0.62, 0.72];
    this.studioLo = [0.08, 0.08, 0.09];
    this.hasGround = 0;
    this.groundY = -1.0;
    this.groundAlbedo = [0.18, 0.18, 0.19];

    // Per-Geometry BVH cache: WeakMap so it's automatically dropped when a
    // geometry is garbage collected, and rebuilt lazily only the first time
    // (or after an explicit invalidate) a given geometry is seen.
    this._bvhCache = new WeakMap();

    this._buildPrograms();
    this._buildTargets(1, 1);
    this._meshTriPosTex = this._makeDummyDataTex();
    this._meshTriNrmTex = this._makeDummyDataTex();
    this._meshTriUvTex = this._makeDummyDataTex();
    this._meshBvhTex = this._makeDummyDataTex();
    this._meshTriTexW = 1;
    this._meshBvhTexW = 1;
    this._dummyEnvTex = this._makeDummyEnvTex();

    // Shared CPU-side pools rebuilt fresh each time the scene's mesh set
    // changes shape (mesh added/removed) — cheap enough to just redo every
    // time meshGpuDirty is set, matching Lumen's own approach.
    this._meshGpuDirty = true;
    this._lastMeshList = null;
  }

  _makeDummyDataTex() {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array([0,0,0,0]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  _makeDummyEnvTex() {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0,0,0,255]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return tex;
  }

  _compile(src, type) {
    const gl = this.gl;
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const info = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error('PathTracer shader compile failed: ' + info);
    }
    return sh;
  }

  _link(vsSrc, fsSrc) {
    const gl = this.gl;
    const vs = this._compile(vsSrc, gl.VERTEX_SHADER);
    const fs = this._compile(fsSrc, gl.FRAGMENT_SHADER);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error('PathTracer program link failed: ' + gl.getProgramInfoLog(prog));
    }
    gl.deleteShader(vs); gl.deleteShader(fs);
    return prog;
  }

  _buildPrograms() {
    const gl = this.gl;
    this.ptProgram = this._link(PT_VERT_SRC, PT_FRAG_SRC);
    this.dispProgram = this._link(PT_VERT_SRC, PT_DISPLAY_FRAG_SRC);

    this.quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, -1,1, 1,-1, 1,1]), gl.STATIC_DRAW);

    const setupVAO = (prog) => {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
      const loc = gl.getAttribLocation(prog, 'aPos');
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
      return vao;
    };
    this.ptVAO = setupVAO(this.ptProgram);
    this.dispVAO = setupVAO(this.dispProgram);

    const U = {};
    [
      'uRes','uTime','uFrame','uAccum','uEnv','uUseEnv','uEnvIntensity',
      'uCamPos','uCamForward','uCamRight','uCamUp','uCamFov','uAperture','uFocusDist',
      'uNumSpheres','uSphereData','uSphereMat','uSphereMat2',
      'uNumBoxes','uBoxCenter','uBoxHalf','uBoxRotQuat','uBoxMat','uBoxMat2',
      'uNumCyls','uCylCenter','uCylData','uCylRotQuat','uCylMat','uCylMat2',
      'uNumLights','uLightIndices',
      'uNumPointLights','uPointLightPos','uPointLightColor','uPointLightRadius',
      'uNumRectLights','uRectLightCenter','uRectLightU','uRectLightV','uRectLightColor','uRectLightTwoSided',
      'uGroundY','uGroundAlbedo','uHasGround',
      'uSunDir','uSunIntensity','uSkyTurbidity','uEnvMode','uStudioColorHi','uStudioColorLo',
      'uTriPosTex','uTriNrmTex','uTriUvTex','uBvhTex','uBvhTexW','uTriTexW',
      'uNumMeshInstances','uMeshPos','uMeshRotQuat','uMeshScale','uMeshBvhRoot',
      'uMeshMatType','uMeshAlbedo','uMeshRoughness','uMeshMetallic','uMeshEmissive',
      'uMeshTexIndex','uMeshTextures'
    ].forEach(name => { U[name] = gl.getUniformLocation(this.ptProgram, name); });
    this.U = U;

    const UD = {};
    ['uTex','uRes','uExposure','uTonemap','uDenoise','uDenoiseStrength'].forEach(name => {
      UD[name] = gl.getUniformLocation(this.dispProgram, name);
    });
    this.UD = UD;

    // Texture array holding every distinct imported base-color texture in
    // the scene, one per layer, so the path tracer can sample real material
    // textures instead of falling back to a flat tint (see
    // _rebuildMeshTextureArray below for how layers get populated — each
    // material's existing rasterizer WebGLTexture is blitted into a fixed-
    // size layer via an FBO, since texture arrays require uniform
    // width/height/mip-count across all layers, and imported textures can
    // be any size). Starts as a 1x1 white placeholder so uMeshTextures is
    // always a valid sampler even with zero textured materials in the scene.
    this.meshTextureArray = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.meshTextureArray);
    gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA8, 1, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255,255,255,255]));
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    this._meshTexArrayLayers = 1;
    this._materialLayerMap = new WeakMap(); // Material -> layer index, rebuilt with the array

    // Tiny blit pipeline used only to copy each material's existing 2D
    // texture into one layer of the shared array at a fixed resolution.
    const BLIT_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uSrc;
out vec4 outColor;
void main() { outColor = texture(uSrc, vec2(vUV.x, 1.0 - vUV.y)); }
`;
    this.blitProgram = Material.compile(gl, FULLSCREEN_VERT_SRC, BLIT_FRAG_SRC);
    this.blitUniform = gl.getUniformLocation(this.blitProgram, 'uSrc');
    // FULLSCREEN_VERT_SRC declares aPosition at layout(location = 0) as a
    // vec2, and expects a TRIANGLE_STRIP quad — build a small dedicated
    // buffer/VAO rather than reusing quadBuf/setupVAO above, which are
    // wired for the path tracer's own PT_VERT_SRC (attribute name `aPos`,
    // TRIANGLES winding).
    this.blitQuadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.blitQuadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
    this.blitVAO = gl.createVertexArray();
    gl.bindVertexArray(this.blitVAO);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    const BLIT_SIZE = 512; // fixed per-layer resolution for the array
    this._blitSize = BLIT_SIZE;
    this._blitFBO = gl.createFramebuffer();
    this._blitTex = gl.createTexture(); // scratch RGBA8 target, blitted then copied into the array layer
    gl.bindTexture(gl.TEXTURE_2D, this._blitTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, BLIT_SIZE, BLIT_SIZE, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._blitFBO);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._blitTex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  // Scans the given mesh instances for materials with an active rasterizer
  // texture, and rebuilds `meshTextureArray` with one 512x512 layer per
  // distinct Material found (materials sharing the same texture — e.g.
  // duplicated objects — share a layer instead of wasting one each).
  // Returns nothing; populates this._materialLayerMap for the caller to
  // look up each instance's layer index from.
  //
  // IMPORTANT: this runs mid-frame, from inside _pushSceneUniforms, which
  // itself runs after renderFrame() has already bound the path tracer's
  // own program/VAO/viewport/framebuffer for the draw call still to come
  // later in that same renderFrame(). The blit work below necessarily
  // rebinds a different program/VAO/viewport/framebuffer to render each
  // material's texture into the array — so before returning, every one of
  // those must be explicitly restored to what the caller had bound, or the
  // path-trace draw call right after this returns silently runs with the
  // blit shader/geometry/viewport instead of its own and renders nothing
  // (this previously made textured *and* untextured objects alike vanish
  // the moment any texture rebuild happened while path tracing was on).
  _rebuildMeshTextureArray(instances) {
    const gl = this.gl;
    const layerMap = new WeakMap();
    const uniqueMats = [];
    for (const inst of instances) {
      const mat = inst.mesh.material;
      if (mat && mat.texture && !layerMap.has(mat)) {
        layerMap.set(mat, uniqueMats.length);
        uniqueMats.push(mat);
      }
    }

    // Snapshot exactly what the caller had bound so it can be restored
    // below regardless of which branch (early-out or full rebuild) runs.
    const prevProgram = gl.getParameter(gl.CURRENT_PROGRAM);
    const prevVAO = gl.getParameter(gl.VERTEX_ARRAY_BINDING);
    const prevFBO = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const prevViewport = gl.getParameter(gl.VIEWPORT); // [x, y, w, h]
    const prevDepthTest = gl.getParameter(gl.DEPTH_TEST);
    const prevCullFace = gl.getParameter(gl.CULL_FACE);
    const prevActiveTex = gl.getParameter(gl.ACTIVE_TEXTURE);
    // The blit pass below rebinds TEXTURE0 to both a TEXTURE_2D (each
    // material's source texture) and TEXTURE_2D_ARRAY (the shared array
    // being written into). The path tracer's own draw call also samples
    // TEXTURE0 — as a TEXTURE_2D holding the accumulation buffer (uAccum)
    // — immediately after this function returns. Restoring only *which*
    // unit is active isn't enough; the actual TEXTURE_2D binding on unit 0
    // must be restored too, or uAccum ends up sampling through a slot that
    // still has the texture array bound, producing garbage/incorrect
    // output (seen as a full-screen pulsating pattern rather than the
    // scene). Snapshot bindings on every unit this function touches.
    gl.activeTexture(gl.TEXTURE0);
    const prevTex0_2D = gl.getParameter(gl.TEXTURE_BINDING_2D);
    const prevTex0_2DArray = gl.getParameter(gl.TEXTURE_BINDING_2D_ARRAY);
    gl.activeTexture(prevActiveTex);

    const restoreCallerState = () => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFBO);
      gl.viewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);
      gl.useProgram(prevProgram);
      gl.bindVertexArray(prevVAO);
      if (prevDepthTest) gl.enable(gl.DEPTH_TEST); else gl.disable(gl.DEPTH_TEST);
      if (prevCullFace) gl.enable(gl.CULL_FACE); else gl.disable(gl.CULL_FACE);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, prevTex0_2D);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, prevTex0_2DArray);
      gl.activeTexture(prevActiveTex);
    };

    const layerCount = Math.max(1, uniqueMats.length);
    const size = this._blitSize;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.meshTextureArray);
    if (uniqueMats.length === 0) {
      // No textured materials in the scene — collapse back to the cheap
      // 1x1 white placeholder rather than keeping a stale/oversized array.
      gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA8, 1, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255,255,255,255]));
      this._meshTexArrayLayers = 1;
      this._materialLayerMap = layerMap;
      restoreCallerState();
      return;
    }

    gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA8, size, size, layerCount, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.REPEAT);

    // Blit each material's existing rasterizer texture (any size) into the
    // fixed-size scratch target, then copy that into its array layer.
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.bindVertexArray(this.blitVAO);
    gl.useProgram(this.blitProgram);
    gl.viewport(0, 0, size, size);
    for (let i = 0; i < uniqueMats.length; i++) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._blitFBO);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, uniqueMats[i].texture);
      gl.uniform1i(this.blitUniform, 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.meshTextureArray);
      gl.copyTexSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, i, 0, 0, size, size);
    }

    this._meshTexArrayLayers = layerCount;
    this._materialLayerMap = layerMap;
    restoreCallerState();
  }

  _makeFBOTex(w, h) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, null);
    const ext_lf = gl.getExtension('OES_texture_float_linear');
    const filt = ext_lf ? gl.LINEAR : gl.NEAREST;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filt);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filt);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { tex, fbo };
  }

  _buildTargets(w, h) {
    const gl = this.gl;
    if (this.fboA) { gl.deleteFramebuffer(this.fboA.fbo); gl.deleteTexture(this.fboA.tex); }
    if (this.fboB) { gl.deleteFramebuffer(this.fboB.fbo); gl.deleteTexture(this.fboB.tex); }
    this.fboA = this._makeFBOTex(w, h);
    this.fboB = this._makeFBOTex(w, h);
    this.curW = w; this.curH = h;
    this.frameIndex = 0;
  }

  resize(w, h) {
    w = Math.max(1, Math.floor(w)); h = Math.max(1, Math.floor(h));
    if (w === this.curW && h === this.curH) return;
    this._buildTargets(w, h);
  }

  // Ext GC ext_color_buffer_float must be present; called once lazily.
  ensureExtensions() {
    if (this._extChecked) return;
    this._extChecked = true;
    this.gl.getExtension('EXT_color_buffer_float');
    this.gl.getExtension('OES_texture_float_linear');
  }

  // Call whenever the scene's set of meshes/geometries could have changed
  // (object added/removed/geometry swapped). Cheap to over-call; the BVH
  // per-geometry cache means unchanged meshes cost nothing to re-touch.
  invalidateMeshes() { this._meshGpuDirty = true; }
  invalidateGeometry(geometry) { this._bvhCache.delete(geometry); this._meshGpuDirty = true; }

  // -----------------------------------------------------------------------
  // BVH build (ported directly from Lumen's median-split quickselect BVH),
  // operating on a mint3d Geometry's indexed positions.
  // -----------------------------------------------------------------------
  _buildBVHForGeometry(geometry) {
    const cached = this._bvhCache.get(geometry);
    if (cached) return cached;

    const pos = geometry.positions, nrm = geometry.normals, uv = geometry.uvs, idx = geometry.indices;
    const triCount = idx.length / 3;

    // Expand indexed data into flat per-triangle-vertex arrays (3 verts/tri)
    // — Lumen's BVH/triangle-texture format is unindexed, matching how it
    // ingests glTF primitives after expansion.
    const triPositions = new Array(triCount * 3);
    const triNormals = new Array(triCount * 3);
    const triUVs = new Array(triCount * 3);
    for (let t = 0; t < triCount; t++) {
      for (let k = 0; k < 3; k++) {
        const vi = idx[t * 3 + k];
        triPositions[t * 3 + k] = [pos[vi*3], pos[vi*3+1], pos[vi*3+2]];
        triNormals[t * 3 + k] = nrm && nrm.length >= (vi+1)*3 ? [nrm[vi*3], nrm[vi*3+1], nrm[vi*3+2]] : [0,1,0];
        triUVs[t * 3 + k] = uv && uv.length >= (vi+1)*2 ? [uv[vi*2], uv[vi*2+1]] : [0,0];
      }
    }

    const cx = new Float64Array(triCount), cy = new Float64Array(triCount), cz = new Float64Array(triCount);
    const minx = new Float64Array(triCount), miny = new Float64Array(triCount), minz = new Float64Array(triCount);
    const maxx = new Float64Array(triCount), maxy = new Float64Array(triCount), maxz = new Float64Array(triCount);
    for (let i = 0; i < triCount; i++) {
      const v0 = triPositions[i*3], v1 = triPositions[i*3+1], v2 = triPositions[i*3+2];
      const mnx = Math.min(v0[0],v1[0],v2[0]), mny = Math.min(v0[1],v1[1],v2[1]), mnz = Math.min(v0[2],v1[2],v2[2]);
      const mxx = Math.max(v0[0],v1[0],v2[0]), mxy = Math.max(v0[1],v1[1],v2[1]), mxz = Math.max(v0[2],v1[2],v2[2]);
      minx[i]=mnx; miny[i]=mny; minz[i]=mnz;
      maxx[i]=mxx; maxy[i]=mxy; maxz[i]=mxz;
      cx[i]=(mnx+mxx)*0.5; cy[i]=(mny+mxy)*0.5; cz[i]=(mnz+mxz)*0.5;
    }
    const triOrder = new Int32Array(triCount);
    for (let i = 0; i < triCount; i++) triOrder[i] = i;

    const nodes = [];
    const LEAF_MAX = 4;

    function nthElement(start, end, mid, centroidArr) {
      let lo = start, hi = end - 1;
      while (lo < hi) {
        const pivotVal = centroidArr[triOrder[(lo+hi)>>1]];
        let i = lo, j = hi;
        while (i <= j) {
          while (centroidArr[triOrder[i]] < pivotVal) i++;
          while (centroidArr[triOrder[j]] > pivotVal) j--;
          if (i <= j) { const tmp = triOrder[i]; triOrder[i]=triOrder[j]; triOrder[j]=tmp; i++; j--; }
        }
        if (mid <= j) hi = j; else if (mid >= i) lo = i; else break;
      }
    }

    function build(start, count) {
      let mnx=1e30,mny=1e30,mnz=1e30, mxx=-1e30,mxy=-1e30,mxz=-1e30;
      for (let k = 0; k < count; k++) {
        const i = triOrder[start+k];
        if (minx[i]<mnx) mnx=minx[i]; if (miny[i]<mny) mny=miny[i]; if (minz[i]<mnz) mnz=minz[i];
        if (maxx[i]>mxx) mxx=maxx[i]; if (maxy[i]>mxy) mxy=maxy[i]; if (maxz[i]>mxz) mxz=maxz[i];
      }
      const nodeIdx = nodes.length;
      nodes.push({bmin:[mnx,mny,mnz], bmax:[mxx,mxy,mxz], isLeaf:false, firstTri:0, triCount:0, left:-1, right:-1});

      if (count <= LEAF_MAX) {
        nodes[nodeIdx].isLeaf = true;
        nodes[nodeIdx].firstTri = start;
        nodes[nodeIdx].triCount = count;
        return nodeIdx;
      }

      let cmnx=1e30,cmny=1e30,cmnz=1e30, cmxx=-1e30,cmxy=-1e30,cmxz=-1e30;
      for (let k = 0; k < count; k++) {
        const i = triOrder[start+k];
        if (cx[i]<cmnx) cmnx=cx[i]; if (cy[i]<cmny) cmny=cy[i]; if (cz[i]<cmnz) cmnz=cz[i];
        if (cx[i]>cmxx) cmxx=cx[i]; if (cy[i]>cmxy) cmxy=cy[i]; if (cz[i]>cmxz) cmxz=cz[i];
      }
      const extX=cmxx-cmnx, extY=cmxy-cmny, extZ=cmxz-cmnz;
      let axis=0, extMax=extX;
      if (extY>extMax){axis=1;extMax=extY;}
      if (extZ>extMax){axis=2;extMax=extZ;}
      const centroidArr = axis===0?cx:axis===1?cy:cz;

      const mid = count >> 1;
      if (extMax > 1e-12) nthElement(start, start+count, start+mid, centroidArr);

      if (mid === 0 || mid === count) {
        nodes[nodeIdx].isLeaf = true;
        nodes[nodeIdx].firstTri = start;
        nodes[nodeIdx].triCount = count;
        return nodeIdx;
      }

      const leftIdx = build(start, mid);
      const rightIdx = build(start+mid, count-mid);
      nodes[nodeIdx].left = leftIdx;
      nodes[nodeIdx].right = rightIdx;
      return nodeIdx;
    }

    const rootIdx = triCount > 0 ? build(0, triCount) : -1;

    // Re-order triangle vertex data per triOrder so BVH leaves reference
    // contiguous ranges, matching Lumen's registerMeshAsset step.
    const orderedPositions = [], orderedNormals = [], orderedUVs = [];
    for (const origTri of triOrder) {
      orderedPositions.push(triPositions[origTri*3], triPositions[origTri*3+1], triPositions[origTri*3+2]);
      orderedNormals.push(triNormals[origTri*3], triNormals[origTri*3+1], triNormals[origTri*3+2]);
      orderedUVs.push(triUVs[origTri*3], triUVs[origTri*3+1], triUVs[origTri*3+2]);
    }

    const result = { nodes, positions: orderedPositions, normals: orderedNormals, uvs: orderedUVs, rootIdx, triCount };
    this._bvhCache.set(geometry, result);
    return result;
  }

  // -----------------------------------------------------------------------
  // Walk every Mesh in the scene, build/fetch its BVH, pack all of them
  // into the shared GPU triangle/BVH textures Lumen's shader expects.
  // -----------------------------------------------------------------------
  _rebuildMeshPools(scene) {
    const gl = this.gl;
    const meshes = [];
    scene.traverse((node) => {
      if (node.visible === false) return;
      // isEmissive here means "unlit self-glow marker" (light bulbs, camera
      // bodies/lenses, other editor gizmo geometry) by the same convention
      // the rasterizer already uses — never real scene geometry, and
      // including them made every point light render as an opaque gray
      // sphere sitting in the scene, blocking light instead of casting it.
      if (node.geometry && node.vao && !node.isEmissive) meshes.push(node); // duck-type: a Mesh
    });

    const MAX_MESH_INSTANCES = 24;
    const instances = meshes.slice(0, MAX_MESH_INSTANCES);

    const sharedTriPositions = [], sharedTriNormals = [], sharedTriUVs = [];
    const sharedBvhNodes = [];
    const instanceMeta = []; // {bvhRootNode}

    for (const mesh of instances) {
      const bvh = this._buildBVHForGeometry(mesh.geometry);
      const triBase = sharedTriPositions.length / 3;
      const nodeBase = sharedBvhNodes.length;

      for (let i = 0; i < bvh.positions.length; i++) {
        sharedTriPositions.push(bvh.positions[i]);
        sharedTriNormals.push(bvh.normals[i]);
      }
      for (let i = 0; i < bvh.uvs.length; i++) sharedTriUVs.push(bvh.uvs[i]);

      for (const node of bvh.nodes) {
        sharedBvhNodes.push({
          bmin: node.bmin, bmax: node.bmax, isLeaf: node.isLeaf,
          firstTri: node.isLeaf ? node.firstTri + triBase : 0,
          triCount: node.isLeaf ? node.triCount : 0,
          left: node.isLeaf ? -1 : node.left + nodeBase,
          right: node.isLeaf ? -1 : node.right + nodeBase,
        });
      }

      instanceMeta.push({ mesh, bvhRootNode: bvh.rootIdx >= 0 ? bvh.rootIdx + nodeBase : 0 });
    }

    // Upload triangle position/normal textures (1 texel/vertex, RGBA32F)
    const triVertCount = sharedTriPositions.length;
    if (triVertCount > 0) {
      const texW = Math.max(1, Math.ceil(Math.sqrt(triVertCount)));
      const texH = Math.max(1, Math.ceil(triVertCount / texW));
      const posData = new Float32Array(texW*texH*4);
      const nrmData = new Float32Array(texW*texH*4);
      for (let i = 0; i < triVertCount; i++) {
        const p = sharedTriPositions[i], n = sharedTriNormals[i];
        posData[i*4+0]=p[0]; posData[i*4+1]=p[1]; posData[i*4+2]=p[2]; posData[i*4+3]=0;
        nrmData[i*4+0]=n[0]; nrmData[i*4+1]=n[1]; nrmData[i*4+2]=n[2]; nrmData[i*4+3]=0;
      }
      this._meshTriTexW = texW;
      gl.bindTexture(gl.TEXTURE_2D, this._meshTriPosTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, texW, texH, 0, gl.RGBA, gl.FLOAT, posData);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      gl.bindTexture(gl.TEXTURE_2D, this._meshTriNrmTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, texW, texH, 0, gl.RGBA, gl.FLOAT, nrmData);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      const triCount = triVertCount / 3;
      const uvTexelsNeeded = triCount * 2;
      const uvW = Math.max(1, Math.ceil(Math.sqrt(uvTexelsNeeded)));
      const uvH = Math.max(1, Math.ceil(uvTexelsNeeded / uvW));
      const uvData = new Float32Array(uvW*uvH*4);
      for (let ti = 0; ti < triCount; ti++) {
        const uv0 = sharedTriUVs[ti*3], uv1 = sharedTriUVs[ti*3+1], uv2 = sharedTriUVs[ti*3+2];
        uvData[(ti*2+0)*4+0]=uv0[0]; uvData[(ti*2+0)*4+1]=uv0[1]; uvData[(ti*2+0)*4+2]=uv1[0]; uvData[(ti*2+0)*4+3]=uv1[1];
        uvData[(ti*2+1)*4+0]=uv2[0]; uvData[(ti*2+1)*4+1]=uv2[1]; uvData[(ti*2+1)*4+2]=0; uvData[(ti*2+1)*4+3]=0;
      }
      gl.bindTexture(gl.TEXTURE_2D, this._meshTriUvTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, uvW, uvH, 0, gl.RGBA, gl.FLOAT, uvData);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }

    const nodeCount = sharedBvhNodes.length;
    if (nodeCount > 0) {
      const texelsNeeded = nodeCount * 3;
      const bvhW = Math.max(1, Math.ceil(Math.sqrt(texelsNeeded)));
      const bvhH = Math.max(1, Math.ceil(texelsNeeded / bvhW));
      const bvhData = new Float32Array(bvhW*bvhH*4);
      for (let i = 0; i < nodeCount; i++) {
        const n = sharedBvhNodes[i];
        const triCountOrNeg = n.isLeaf ? n.triCount : -1;
        const leftOrFirst = n.isLeaf ? n.firstTri : n.left;
        bvhData[(i*3+0)*4+0]=n.bmin[0]; bvhData[(i*3+0)*4+1]=n.bmin[1]; bvhData[(i*3+0)*4+2]=n.bmin[2]; bvhData[(i*3+0)*4+3]=triCountOrNeg;
        bvhData[(i*3+1)*4+0]=n.bmax[0]; bvhData[(i*3+1)*4+1]=n.bmax[1]; bvhData[(i*3+1)*4+2]=n.bmax[2]; bvhData[(i*3+1)*4+3]=leftOrFirst;
        bvhData[(i*3+2)*4+0]=n.isLeaf ? 0 : n.right; bvhData[(i*3+2)*4+1]=0; bvhData[(i*3+2)*4+2]=0; bvhData[(i*3+2)*4+3]=0;
      }
      this._meshBvhTexW = bvhW;
      gl.bindTexture(gl.TEXTURE_2D, this._meshBvhTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, bvhW, bvhH, 0, gl.RGBA, gl.FLOAT, bvhData);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }

    this._instanceMeta = instanceMeta;
    this._meshGpuDirty = false;
    this.frameIndex = 0; // geometry changed under us — restart accumulation

    // Rebuild the shared texture array + material->layer map to match
    // whatever textured materials are present on this new instance set.
    this._rebuildMeshTextureArray(instanceMeta);
  }

  // -----------------------------------------------------------------------
  // Push every uniform for one sample pass: camera, sun/sky, point lights,
  // and every mesh instance's transform + material (read live off mint3d's
  // own Material so any Shading-panel edit is reflected next sample).
  // -----------------------------------------------------------------------
  _pushSceneUniforms(scene, camera, sun, pointLights) {
    const gl = this.gl, U = this.U;

    // No analytic spheres/boxes/cylinders in mint3d's scene model — mint3d
    // meshes (including its own cube/sphere/plane primitives) all go through
    // the triangle-mesh path below, so these stay at zero count.
    gl.uniform1i(U.uNumSpheres, 0);
    gl.uniform1i(U.uNumBoxes, 0);
    gl.uniform1i(U.uNumCyls, 0);
    gl.uniform1i(U.uNumLights, 0);

    // Sun / sky
    const d = sun ? sun.getDirection() : new Vec3(0, -1, 0);
    gl.uniform3f(U.uSunDir, -d.x, -d.y, -d.z);
    // The rasterizer's sun.intensity is a cheap flat multiplier on a direct
    // NdotL term (uLightIntensity in the simple shader) — a value like 3.0
    // reads as "very bright" there. Lumen's sun, by contrast, is importance-
    // sampled over a physically tiny solid angle (~0.02 rad disc), so the
    // exact same NEE math that makes real sunlight look right divides each
    // sample's radiance by a huge pdf (~800), crushing sun.intensity=3.0
    // down to an almost invisible per-sample contribution — this was the
    // actual cause of the path-traced view reading much darker and noisier
    // than the live rasterized viewport for the identical scene/lighting.
    // Scaling up here brings a maxed-out Sun slider back to looking like
    // "bright sunlight" instead of "heavy overcast", matching what the
    // rasterizer already shows for the same slider value.
    const sunIntensity = (sun ? sun.intensity : 1.0) * 12.0;
    gl.uniform1f(U.uSunIntensity, sunIntensity);
    gl.uniform1f(U.uSkyTurbidity, 3.0);
    gl.uniform1i(U.uEnvMode, this.envMode);
    gl.uniform3f(U.uStudioColorHi, this.studioHi[0], this.studioHi[1], this.studioHi[2]);
    gl.uniform3f(U.uStudioColorLo, this.studioLo[0], this.studioLo[1], this.studioLo[2]);
    gl.uniform1f(U.uGroundY, this.groundY);
    gl.uniform3f(U.uGroundAlbedo, this.groundAlbedo[0], this.groundAlbedo[1], this.groundAlbedo[2]);
    gl.uniform1i(U.uHasGround, this.hasGround);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this._dummyEnvTex);
    gl.uniform1i(U.uEnv, 1);
    gl.uniform1i(U.uUseEnv, 0);
    gl.uniform1f(U.uEnvIntensity, this._ambientLevel || 1.0);

    // Point lights (mint3d PointLight -> Lumen point light; radius is a
    // fixed small soft-shadow size since mint3d lights are point sources)
    const MAX_POINT_LIGHTS = 8;
    const pls = (pointLights || []).slice(0, MAX_POINT_LIGHTS);
    gl.uniform1i(U.uNumPointLights, pls.length);
    const plPos = new Float32Array(MAX_POINT_LIGHTS*3);
    const plColor = new Float32Array(MAX_POINT_LIGHTS*3);
    const plRadius = new Float32Array(MAX_POINT_LIGHTS);
    pls.forEach((l, i) => {
      // PointLight objects are intentionally never added to the scene graph
      // (only their marker mesh is), so worldMatrix/getWorldPosition() is
      // never refreshed on them and reads back stale identity-matrix data —
      // .position is the one field the gizmo drag and the marker-sync code
      // both keep genuinely current, so read that directly instead.
      const wp = l.position;
      plPos[i*3+0]=wp.x; plPos[i*3+1]=wp.y; plPos[i*3+2]=wp.z;
      const col = l._tintedColor || l.color;
      const intensity = l.intensity || 1.0;
      plColor[i*3+0]=col[0]*intensity; plColor[i*3+1]=col[1]*intensity; plColor[i*3+2]=col[2]*intensity;
      plRadius[i] = 0.15;
    });
    gl.uniform3fv(U.uPointLightPos, plPos);
    gl.uniform3fv(U.uPointLightColor, plColor);
    gl.uniform1fv(U.uPointLightRadius, plRadius);
    gl.uniform1i(U.uNumRectLights, 0);

    // Mesh instances
    if (this._meshGpuDirty) this._rebuildMeshPools(scene);
    const instances = this._instanceMeta || [];
    const MAX_MESH_INSTANCES = 24;
    gl.uniform1i(U.uNumMeshInstances, Math.min(instances.length, MAX_MESH_INSTANCES));

    const mPos = new Float32Array(MAX_MESH_INSTANCES*3);
    const mRot = new Float32Array(MAX_MESH_INSTANCES*4);
    const mScale = new Float32Array(MAX_MESH_INSTANCES*3);
    const mBvhRoot = new Int32Array(MAX_MESH_INSTANCES);
    const mMatType = new Int32Array(MAX_MESH_INSTANCES);
    const mAlbedo = new Float32Array(MAX_MESH_INSTANCES*3);
    const mRough = new Float32Array(MAX_MESH_INSTANCES);
    const mMetal = new Float32Array(MAX_MESH_INSTANCES);
    const mEmit = new Float32Array(MAX_MESH_INSTANCES);
    const mTexIdx = new Int32Array(MAX_MESH_INSTANCES).fill(-1);

    instances.slice(0, MAX_MESH_INSTANCES).forEach((inst, i) => {
      const mesh = inst.mesh;
      const wm = mesh.worldMatrix.e;
      // Decompose world matrix translation directly (columns 12,13,14).
      mPos[i*3+0]=wm[12]; mPos[i*3+1]=wm[13]; mPos[i*3+2]=wm[14];
      const rq = mesh.rotation;
      mRot[i*4+0]=rq.x; mRot[i*4+1]=rq.y; mRot[i*4+2]=rq.z; mRot[i*4+3]=rq.w;
      const sc = mesh.scale;
      mScale[i*3+0]=sc.x; mScale[i*3+1]=sc.y; mScale[i*3+2]=sc.z;
      mBvhRoot[i] = inst.bvhRootNode;

      const mat = mesh.material;
      let matType = 0; // diffuse
      if (mat) {
        if (mat.emissiveStrength > 0.02) matType = 3;
        else if (mat.metalness > 0.5) matType = 1;
        else if (mat.opacity < 0.98 || mat.ior > 1.05 && mat.reflectivity > 0.6) matType = 2;
      }
      mMatType[i] = matType;
      const col = mat ? mat.baseColor : [0.7,0.7,0.7];
      mAlbedo[i*3+0]=col[0]; mAlbedo[i*3+1]=col[1]; mAlbedo[i*3+2]=col[2];
      mRough[i] = mat ? Math.min(1, Math.max(0.02, mat.roughness)) : 0.6;
      mMetal[i] = mat ? (matType === 2 ? Math.max(1.0, mat.ior) : mat.metalness) : 0.0;
      mEmit[i] = mat ? mat.emissiveStrength : 0.0;
      // Look up this material's layer in the shared texture array (built
      // in _rebuildMeshTextureArray, keyed by the same Material instance).
      // Untextured materials, or ones whose texture disappeared since the
      // array was last rebuilt, correctly fall back to -1 (flat albedo).
      if (mat && mat.texture && this._materialLayerMap && this._materialLayerMap.has(mat)) {
        mTexIdx[i] = this._materialLayerMap.get(mat);
      }
    });

    gl.uniform3fv(U.uMeshPos, mPos);
    gl.uniform4fv(U.uMeshRotQuat, mRot);
    gl.uniform3fv(U.uMeshScale, mScale);
    gl.uniform1iv(U.uMeshBvhRoot, mBvhRoot);
    gl.uniform1iv(U.uMeshMatType, mMatType);
    gl.uniform3fv(U.uMeshAlbedo, mAlbedo);
    gl.uniform1fv(U.uMeshRoughness, mRough);
    gl.uniform1fv(U.uMeshMetallic, mMetal);
    gl.uniform1fv(U.uMeshEmissive, mEmit);
    gl.uniform1iv(U.uMeshTexIndex, mTexIdx);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this._meshTriPosTex);
    gl.uniform1i(U.uTriPosTex, 2);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, this._meshTriNrmTex);
    gl.uniform1i(U.uTriNrmTex, 3);
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, this._meshTriUvTex);
    gl.uniform1i(U.uTriUvTex, 4);
    gl.activeTexture(gl.TEXTURE5);
    gl.bindTexture(gl.TEXTURE_2D, this._meshBvhTex);
    gl.uniform1i(U.uBvhTex, 5);
    gl.activeTexture(gl.TEXTURE6);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.meshTextureArray);
    gl.uniform1i(U.uMeshTextures, 6);
    gl.uniform1i(U.uBvhTexW, this._meshBvhTexW);
    gl.uniform1i(U.uTriTexW, this._meshTriTexW);
  }

  // Call once per rendered frame instead of renderer.render() while enabled.
  // scene/camera/sun/pointLights are the same live objects the rasterizer
  // uses — nothing needs to be duplicated by the caller.
  renderFrame(scene, camera, sun, pointLights, canvasW, canvasH, skybox, shading) {
    const gl = this.gl;
    this.ensureExtensions();
    this.resize(canvasW, canvasH);

    // Keep exposure and sky colors in lockstep with the rasterizer's own
    // Shading panel / Skybox settings — without this, toggling Path Tracing
    // on/off visibly jumped in brightness and swapped to an unrelated
    // hardcoded sky, since these values previously never left their
    // constructor defaults.
    if (shading && typeof shading.exposure === 'number') this.exposure = shading.exposure;
    // Ambient level for the sky's contribution to bounce/fill light — kept
    // in a sane 0.6..2.2 range so a very low rasterizer ambient setting
    // can't zero out the path tracer's sky entirely (unlike the sun disc,
    // sky rays actually are the primary source of soft fill/GI light here).
    this._ambientLevel = shading && typeof shading.ambient === 'number'
      ? Math.max(0.6, Math.min(2.2, shading.ambient * 1.8))
      : 1.0;
    // uEnvMode must stay 0 (physical sky) — that's the ONLY mode the
    // fragment shader's directLighting() actually samples the sun from
    // (see the `if (uEnvMode == 0)` gate around sampleSunDirection). Mode 1
    // (flat studio gradient) was tried here to visually match the
    // rasterizer's flat-color skybox, but it silently disables sun NEE
    // sampling entirely — no sun disc, no sun-driven shadows/highlights,
    // Elevation/Azimuth/Hue sliders doing nothing, and the whole scene
    // reading as flat uniform ambient (the "underwater" look). Physical
    // sky's zenith/horizon colors are hardcoded in the shader rather than
    // reading uStudioColorHi/Lo, so a fully custom skybox palette won't be
    // reflected in path-traced mode — real sun lighting is worth more than
    // exact sky-color parity here.
    this.envMode = 0;

    const samplesThisTick = 1; // live viewport: 1 sample/frame, same as Lumen's preview mode

    for (let s = 0; s < samplesThisTick; s++) {
      const readBuf = this.pingpong === 0 ? this.fboA : this.fboB;
      const writeBuf = this.pingpong === 0 ? this.fboB : this.fboA;

      gl.bindFramebuffer(gl.FRAMEBUFFER, writeBuf.fbo);
      gl.viewport(0, 0, this.curW, this.curH);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.CULL_FACE);
      gl.useProgram(this.ptProgram);
      gl.bindVertexArray(this.ptVAO);

      gl.uniform2f(this.U.uRes, this.curW, this.curH);
      gl.uniform1f(this.U.uTime, performance.now() / 1000);
      gl.uniform1i(this.U.uFrame, this.frameIndex);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, readBuf.tex);
      gl.uniform1i(this.U.uAccum, 0);

      const wp = camera.getWorldPosition();
      const fwd = camera.rotation.rotateVector(new Vec3(0, 0, -1)).normalize();
      const right = camera.rotation.rotateVector(new Vec3(1, 0, 0)).normalize();
      const up = camera.rotation.rotateVector(new Vec3(0, 1, 0)).normalize();
      gl.uniform3f(this.U.uCamPos, wp.x, wp.y, wp.z);
      gl.uniform3f(this.U.uCamForward, fwd.x, fwd.y, fwd.z);
      gl.uniform3f(this.U.uCamRight, right.x, right.y, right.z);
      gl.uniform3f(this.U.uCamUp, up.x, up.y, up.z);
      gl.uniform1f(this.U.uCamFov, camera.fov * 180 / Math.PI);
      gl.uniform1f(this.U.uAperture, 0.0);
      gl.uniform1f(this.U.uFocusDist, 10.0);

      this._pushSceneUniforms(scene, camera, sun, pointLights);

      gl.drawArrays(gl.TRIANGLES, 0, 6);

      this.pingpong = 1 - this.pingpong;
      this.frameIndex++;
    }

    // Display pass: tonemap + light denoise -> default framebuffer
    const shownBuf = this.pingpong === 0 ? this.fboA : this.fboB;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvasW, canvasH);
    gl.useProgram(this.dispProgram);
    gl.bindVertexArray(this.dispVAO);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, shownBuf.tex);
    gl.uniform1i(this.UD.uTex, 0);
    gl.uniform2f(this.UD.uRes, canvasW, canvasH);
    gl.uniform1f(this.UD.uExposure, this.exposure);
    gl.uniform1i(this.UD.uTonemap, this.tonemap);
    gl.uniform1i(this.UD.uDenoise, this.denoise ? 1 : 0);
    // Ramp length for the bilateral (spatial) denoise fade: for a still
    // render this tracks the actual sample target the user picked (so a
    // 20-sample "fast, noisy" render still gets denoise help the whole way
    // through, and a 1000-sample "max" render keeps denoising active for
    // proportionally longer before trusting raw accumulated samples alone).
    // Falls back to a fixed 300-frame ramp for the live interactive viewport,
    // which isn't tied to any fixed target and just keeps accumulating.
    const rampFrames = this.stillTargetSpp ? Math.max(10, this.stillTargetSpp) : 300.0;
    const t = Math.min(1.0, this.frameIndex / rampFrames);
    const denoiseStrength = 0.5 * (1.0 - t);
    gl.uniform1f(this.UD.uDenoiseStrength, this.denoise ? denoiseStrength : 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    gl.bindVertexArray(null);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
  }
}


