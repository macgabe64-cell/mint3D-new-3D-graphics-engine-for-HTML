// Mint3D — mesh.js
// Material (PBR shader + compile helpers) and Mesh (drawable Object3D).

import { Geometry } from "./loaders.js";
import { Object3D } from "./scenegraph.js";

const VERTEX_SHADER_SRC = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
uniform mat3 uNormalMatrix;
uniform mat4 uLightViewProj;

out vec3 vWorldNormal;
out vec3 vWorldPos;
out vec2 vUV;
out vec4 vLightSpacePos;

void main() {
  vec4 worldPos = uModel * vec4(aPosition, 1.0);
  vWorldPos = worldPos.xyz;
  vWorldNormal = normalize(uNormalMatrix * aNormal);
  vUV = aUV;
  // Nudge the shadow-sample point slightly along the surface normal before
  // projecting into light space. This (combined with the depth bias in the
  // fragment shader) is what actually fixes moire/banding on curved or
  // faceted surfaces — depth bias alone isn't enough once a surface has many
  // triangles at slightly different angles all close to the same depth.
  vec3 normalOffsetPos = worldPos.xyz + vWorldNormal * 0.04;
  vLightSpacePos = uLightViewProj * vec4(normalOffsetPos, 1.0);
  gl_Position = uProjection * uView * worldPos;
}
`;

const FRAGMENT_SHADER_SRC = `#version 300 es
precision highp float;

in vec3 vWorldNormal;
in vec3 vWorldPos;
in vec2 vUV;
in vec4 vLightSpacePos;

uniform vec3 uBaseColor;
uniform vec3 uLightDir;     // direction the light travels (pointing AWAY from source)
uniform vec3 uLightColor;
uniform float uLightIntensity;
uniform vec3 uAmbientColor;
uniform vec3 uCameraPos;

// Shadow map (directional light only)
uniform sampler2D uShadowMap;
uniform float uShadowsEnabled;
uniform vec2 uShadowMapSize;
uniform float uShadowSoftness;  // 0=hard 1px, 1=wide 5x5 PCF
uniform float uShadowBias;      // user-tunable depth bias (0.001..0.05)

#define MAX_POINT_LIGHTS 8
uniform int uNumPointLights;
uniform vec3 uPointPos[MAX_POINT_LIGHTS];
uniform vec3 uPointColor[MAX_POINT_LIGHTS];
uniform float uPointIntensity[MAX_POINT_LIGHTS];
uniform float uPointRange[MAX_POINT_LIGHTS];
// type: 0=point, 1=spot, 2=area(reserved)
uniform int uPointType[MAX_POINT_LIGHTS];
uniform vec3 uPointDir[MAX_POINT_LIGHTS];    // spotlight direction (normalized)
uniform float uPointInnerCos[MAX_POINT_LIGHTS]; // cos(innerAngle)
uniform float uPointOuterCos[MAX_POINT_LIGHTS]; // cos(outerAngle)
// Per-light shadow & bounce controls
uniform float uPointShadowSoft[MAX_POINT_LIGHTS]; // shadow softness 0..1
uniform float uPointBounce[MAX_POINT_LIGHTS];      // indirect bounce amount 0..1

// Texture
uniform sampler2D uTexture;
uniform float uHasTexture;

// Second texture layer (multi-texture blend)
uniform sampler2D uTexture2;
uniform float uHasTexture2;
uniform float uTexBlend;  // 0=only tex1, 1=only tex2, blend in between
uniform float uTexScale2; // UV scale for second texture

// Refraction (screen-space, for transparent objects)
uniform sampler2D uSceneColor;
uniform float uHasSceneColor;
uniform vec2 uScreenSize2;
uniform float uRefractionStrength;
uniform float uRefractionSharp;  // 0=blurry(wide offset), 1=sharp(tight offset)
uniform mat4 uView; // needed for view-space refraction offset below
// Opaque-scene depth buffer (same G-buffer SSAO/GI/SSR build): .w channel
// is linear view-space depth, used to make refraction thickness-aware —
// it can tell how far the background actually is instead of blindly
// sampling a screen-space offset with no idea what's behind the glass.
uniform sampler2D uSceneDepthBuf;
uniform float uHasSceneDepth;

// Screen-space ambient occlusion
uniform sampler2D uAOMap;
uniform float uAOEnabled;
uniform vec2 uScreenSize;

// Sky colors for hemisphere ambient + IBL approximation
uniform vec3 uSkyTop;
uniform vec3 uSkyHorizon;
uniform vec3 uSkyBottom;

// Global shading controls
uniform float uExposure;
uniform float uSpecStrength;
uniform float uRimStrength;

// Emissive override
uniform float uEmissive;

// Material PBR controls
uniform float uMetalness;
uniform float uRoughness;
uniform float uOpacity;
uniform float uEmissiveStrength;
uniform float uClearcoat;
uniform float uClearcoatRoughness;
uniform float uSubsurface;
uniform float uSheen;
uniform float uAnisotropy;
uniform float uIOR;
uniform float uBump;
uniform float uTint;
uniform float uReflectivity;

// Node graph driven overrides (set by node graph compiler)
uniform float uNodeMetalness;    // -1 = not overridden
uniform float uNodeRoughness;
uniform float uNodeEmissive;
uniform vec3  uNodeColor;
uniform float uNodeColorWeight;  // 0 = use base, 1 = fully override
uniform float uNodeEnabled;      // 1 if node graph is active

// Real-time screen-space GI (progressive path-traced bounce light)
uniform sampler2D uGIMap;
uniform float uGIEnabled;
uniform float uGIStrength;

// Fog
uniform float uFogEnabled;
uniform float uFogDensity;
uniform vec3  uFogColor;
uniform float uFogStart;
uniform float uFogEnd;

uniform float uPostMode;

out vec4 outColor;

// ── ACES filmic tonemap ──
vec3 tonemapACES(vec3 x) {
  const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
  return clamp((x*(a*x+b))/(x*(c*x+d)+e), 0.0, 1.0);
}

// ── PCF soft shadows ──
float sampleShadow(vec3 N, vec3 L) {
  vec3 projCoords = vLightSpacePos.xyz / vLightSpacePos.w;
  projCoords = projCoords * 0.5 + 0.5;
  if (projCoords.x < 0.001 || projCoords.x > 0.999 ||
      projCoords.y < 0.001 || projCoords.y > 0.999 ||
      projCoords.z <= 0.0  || projCoords.z >= 1.0) return 1.0;

  float NdotL = max(dot(N, L), 0.0);
  // Normal-slope-scaled bias: reduces self-shadowing on grazing angles.
  // uShadowBias scales the base amount (user-tunable via slider).
  float bias = uShadowBias * clamp(0.5 * tan(acos(NdotL)), 0.0, 2.0);
  bias = clamp(bias, uShadowBias * 0.25, uShadowBias * 4.0);

  vec2 texelSize = 1.0 / uShadowMapSize;
  float shadow = 0.0;
  float totalW  = 0.0;

  // Softness controls PCF kernel radius: 0=1 sample(hard), 1=3px radius(soft)
  float radius = mix(0.0, 2.5, uShadowSoftness);
  int steps = int(mix(0.0, 2.0, uShadowSoftness)); // 0,1,2 → 1x1,3x3,5x5

  for (int x = -2; x <= 2; x++) {
    for (int y = -2; y <= 2; y++) {
      float fx = float(x), fy = float(y);
      if (abs(fx) > radius + 0.5 || abs(fy) > radius + 0.5) continue;
      // Gaussian weight so centre taps count more than edges
      float gw = exp(-(fx*fx + fy*fy) * 0.3);
      vec2 offset = vec2(fx, fy) * texelSize;
      float pcfDepth = texture(uShadowMap, projCoords.xy + offset).r;
      shadow += gw * (projCoords.z - bias > pcfDepth ? 0.0 : 1.0);
      totalW += gw;
    }
  }
  return shadow / max(totalW, 0.0001);
}

// ── GGX / Cook-Torrance PBR ──

// Normal Distribution Function — GGX Trowbridge-Reitz
float D_GGX(float NdotH, float roughness) {
  float a = roughness * roughness;
  float a2 = a * a;
  float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / (3.14159265 * denom * denom + 1e-7);
}

// Geometry term — Smith GGX
float G_Smith(float NdotV, float NdotL, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) / 8.0;
  float gv = NdotV / (NdotV * (1.0 - k) + k);
  float gl = NdotL / (NdotL * (1.0 - k) + k);
  return gv * gl;
}

// Fresnel — Schlick approximation
vec3 F_Schlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}
vec3 F_SchlickRoughness(float cosTheta, vec3 F0, float roughness) {
  return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Anisotropic GGX (Burley) — stretches the specular highlight along the
// tangent direction when uAnisotropy != 0; falls back to isotropic GGX at 0.
float D_GGX_Aniso(float NdotH, float TdotH, float BdotH, float ax, float ay) {
  float a2 = ax * ay;
  vec3 v = vec3(ay * TdotH, ax * BdotH, a2 * NdotH);
  float v2 = dot(v, v);
  float w2 = a2 / max(v2, 1e-7);
  return a2 * w2 * w2 / 3.14159265;
}

// Converts an index-of-refraction to the normal-incidence Fresnel value F0
vec3 F0_FromIOR(float ior, vec3 albedo, float metalness) {
  float f = (ior - 1.0) / (ior + 1.0);
  vec3 dielectricF0 = vec3(f * f);
  return mix(dielectricF0, albedo, metalness);
}

// ── Oren-Nayar diffuse (realistic rough diffuse — Roblox uses Lambert) ──
// Rougher surfaces scatter light retro-reflectively; this model captures
// the "limb brightening" you see on fabric, clay, and the Moon's surface.
float OrenNayar(float NdotL, float NdotV, float roughness, vec3 N, vec3 L, vec3 V) {
  float r2 = roughness * roughness;
  float A = 1.0 - 0.5 * r2 / (r2 + 0.33);
  float B = 0.45 * r2 / (r2 + 0.09);
  // Compute cos(phi) between the projections of L and V onto the tangent plane
  vec3 Lperp = normalize(L - N * NdotL);
  vec3 Vperp = normalize(V - N * NdotV);
  float cosPhi = max(dot(Lperp, Vperp), 0.0);
  float sinNdotL = sqrt(max(1.0 - NdotL * NdotL, 0.0));
  float sinNdotV = sqrt(max(1.0 - NdotV * NdotV, 0.0));
  float sinAlpha = max(sinNdotL, sinNdotV);
  // Guard against the cot(beta)-style division spiking when BOTH NdotL and
  // NdotV are small at once (grazing silhouette edges) — a larger epsilon
  // floor keeps this a stable, bounded BRDF term instead of blowing up to
  // 10x+ and bleeding into bloom as a bright white edge halo.
  float tanBeta  = min(sinNdotL, sinNdotV) / max(max(NdotL, NdotV), 0.08);
  float oren = (A + B * cosPhi * sinAlpha * tanBeta) / 3.14159265;
  return clamp(oren, 0.0, 1.0);
}

// ── Sheen — Charlie model for cloth (replaces the simple pow approx) ──
float D_Charlie(float NdotH, float roughness) {
  float invR = 1.0 / max(roughness, 0.001);
  float cos2h = NdotH * NdotH;
  float sin2h = max(1.0 - cos2h, 0.0078125);
  return (2.0 + invR) * pow(sin2h, invR * 0.5) / (2.0 * 3.14159265);
}

vec3 evalBRDF(vec3 albedo, vec3 F0, float roughness, float metalness,
              vec3 N, vec3 V, vec3 L, vec3 T, vec3 B, float aniso, float sheen,
              vec3 lightColor, float lightStrength) {
  vec3 H = normalize(V + L);
  float NdotL = max(dot(N, L), 0.0);
  float NdotV = max(dot(N, V), 1e-4);
  float NdotH = max(dot(N, H), 0.0);
  float HdotV = max(dot(H, V), 0.0);

  // Specular lobe — stretched along T/B when aniso != 0
  float rr = roughness * roughness;
  float aspect = sqrt(1.0 - clamp(abs(aniso), 0.0, 0.9) * 0.9);
  float ax = max(rr / aspect, 1e-3);
  float ay = max(rr * aspect, 1e-3);
  float D = (abs(aniso) > 0.01)
    ? D_GGX_Aniso(NdotH, dot(T, H), dot(B, H), ax, ay)
    : D_GGX(NdotH, roughness);
  float G = G_Smith(NdotV, NdotL, roughness);
  vec3  F = F_Schlick(HdotV, F0);
  vec3 specular = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);

  // Sheen — Charlie microfiber model for cloth
  float sheenD = D_Charlie(NdotH, max(roughness, 0.07));
  float sheenTerm = sheen * sheenD * NdotL;

  // Oren-Nayar diffuse instead of plain Lambert — realistic for rough surfaces
  float diffuseTerm = OrenNayar(NdotL, NdotV, roughness, N, L, V);
  vec3 kD = (vec3(1.0) - F) * (1.0 - metalness);
  vec3 diffuse = kD * albedo * diffuseTerm;

  return (diffuse + specular * uSpecStrength + vec3(sheenTerm * 0.2)) * lightColor * lightStrength * NdotL;
}

// ── Improved IBL multi-lobe approximation ──
vec2 envBRDFApprox(float NdotV, float roughness) {
  vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
  vec4 c1 = vec4( 1.0,  0.0425,  1.04, -0.04);
  vec4 r  = roughness * c0 + c1;
  float a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
  return vec2(-1.04, 1.04) * a004 + r.zw;
}

// ── fBm multi-octave noise (dramatically better bump than single-octave) ──
float hash21(vec2 p) {
  p = fract(p * vec2(127.1, 311.7));
  p += dot(p, p + 17.31);
  return fract(p.x * p.y);
}
float valueNoise(vec2 p) {
  vec2 ip = floor(p), fp = fract(p);
  fp = fp * fp * (3.0 - 2.0 * fp);
  return mix(
    mix(hash21(ip), hash21(ip + vec2(1,0)), fp.x),
    mix(hash21(ip + vec2(0,1)), hash21(ip + vec2(1,1)), fp.x),
    fp.y);
}
float fbm(vec2 p, int octaves) {
  float val = 0.0, amp = 0.5, freq = 1.0, tot = 0.0;
  for (int i = 0; i < 6; i++) {
    if (i >= octaves) break;
    val += amp * valueNoise(p * freq);
    tot += amp;
    amp *= 0.5; freq *= 2.13;
  }
  return val / tot;
}

// ── Voronoi cellular pattern (for cracked/rocky surface detail) ──
float voronoi(vec2 p) {
  vec2 ip = floor(p);
  float minDist = 8.0;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 neighbor = vec2(float(dx), float(dy));
      vec2 point = vec2(hash21(ip + neighbor), hash21(ip + neighbor + vec2(17.0, 31.0)));
      float d = length(neighbor + point - fract(p));
      minDist = min(minDist, d);
    }
  }
  return minDist;
}

void main() {
  // For double-sided surfaces (water planes, cloth) drawn with back-face
  // culling off, the same single normal is used for both sides of the
  // triangle — correct for whichever side it was authored to face, but
  // upside-down lighting (dark/wrong) for the opposite side, since the
  // normal points away from the camera there. gl_FrontFacing tells us
  // which side of the triangle we're actually looking at, so flip the
  // normal for the back side and both faces light correctly.
  vec3 N = normalize(vWorldNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(uCameraPos - vWorldPos);

  vec3 albedo = uBaseColor;

  // Node graph color override
  if (uNodeEnabled > 0.5 && uNodeColorWeight > 0.001) {
    albedo = mix(albedo, uNodeColor, uNodeColorWeight);
  }

  if (uHasTexture > 0.5) {
    // sRGB -> linear conversion for physically correct lighting
    vec3 texColor = texture(uTexture, vUV).rgb;
    texColor = pow(texColor, vec3(2.2));
    // Second texture blend
    if (uHasTexture2 > 0.5) {
      vec3 tex2Color = texture(uTexture2, vUV * max(uTexScale2, 0.1)).rgb;
      tex2Color = pow(tex2Color, vec3(2.2));
      texColor = mix(texColor, tex2Color, clamp(uTexBlend, 0.0, 1.0));
    }
    albedo *= texColor;
  }

  if (uEmissive > 0.5) {
    float rim = pow(1.0 - max(dot(N, V), 0.0), 1.5);
    vec3 glow = albedo * (1.6 + rim * 1.4);
    if (uPostMode > 0.5) {
      outColor = vec4(glow * uExposure, 1.0);
      return;
    }
    glow = tonemapACES(glow * uExposure);
    glow = pow(glow, vec3(1.0 / 2.2));
    outColor = vec4(glow, 1.0);
    return;
  }

  // ── Screen-space tangent frame (used for bump + aniso) ──
  vec3 dPdx = dFdx(vWorldPos);
  vec3 dPdy = dFdy(vWorldPos);
  vec3 T = normalize(dPdx - N * dot(dPdx, N));
  vec3 Bn = normalize(cross(N, T));

  // ── Multi-octave fBm bump (replaces single-octave value noise) ──
  // 4 octaves give a natural, varied surface without obvious tiling.
  // The gradient is estimated by central differences in UV space and
  // projected onto the tangent frame — same approach as a normal map.
  if (uBump > 0.01) {
    float bumpScale = 28.0;
    float h0 = fbm(vUV * bumpScale, 4);
    float eps = 0.003;
    float hx = fbm((vUV + vec2(eps, 0.0)) * bumpScale, 4);
    float hy = fbm((vUV + vec2(0.0, eps)) * bumpScale, 4);
    vec2 g = vec2((hx - h0) / eps, (hy - h0) / eps);
    N = normalize(N + (T * g.x + Bn * g.y) * uBump * 3.5);
  }

  // Color tint shifts albedo toward the sky-horizon hue
  if (uTint > 0.01) {
    vec3 tintColor = mix(uSkyBottom, uSkyTop, 0.5);
    albedo = mix(albedo, albedo * tintColor * 1.4, uTint);
  }

  // Apply node graph metalness/roughness if active
  float rough = max(uRoughness, 0.04);
  float metal = uMetalness;
  if (uNodeEnabled > 0.5) {
    if (uNodeRoughness >= 0.0) rough = max(uNodeRoughness, 0.04);
    if (uNodeMetalness >= 0.0) metal = uNodeMetalness;
  }

  // PBR base reflectivity
  vec3 F0 = F0_FromIOR(uIOR, albedo, metal);
  float NdotV = max(dot(N, V), 1e-4);

  // ── Multi-lobe sky IBL ──
  // Sample sky at 3 reflection angles (sharp, blurred, diffuse cap) and
  // blend by roughness — mimics a real filtered env map mip chain without
  // requiring an actual cube map.
  float hemi = N.y * 0.5 + 0.5;
  // Horizon-darkening: real sky is brighter at zenith, dark at nadir
  float horizonFade = smoothstep(-0.3, 0.3, N.y);
  vec3 skyAmbient = mix(uSkyBottom * 0.4, mix(uSkyHorizon, uSkyTop, horizonFade), 0.65) * uAmbientColor;

  vec3 R = reflect(-V, N);
  float reflHorizon = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
  // Mip 0: sharp specular reflection
  vec3 reflSharp = mix(mix(uSkyBottom * 0.3, uSkyHorizon, clamp(R.y + 0.5, 0.0, 1.0)), uSkyTop, clamp(R.y, 0.0, 1.0));
  // Mip 1: blurred (medium roughness)
  float hemiAvgW = clamp(R.y * 0.3 + 0.7, 0.0, 1.0);
  vec3 reflBlur  = mix(uSkyBottom * 0.5, uSkyTop, hemiAvgW) * 0.8;
  // Mip 2: fully diffuse hemisphere
  vec3 hemiAvg   = (uSkyTop + uSkyBottom * 0.4 + uSkyHorizon * 1.6) * 0.25;
  // Blend across roughness^2 for physically-based lobe width
  float mipRough = rough * rough;
  vec3 reflSky   = mix(mix(reflSharp, reflBlur, mipRough), hemiAvg, mipRough * mipRough);

  vec2 envBRDF = envBRDFApprox(NdotV, rough);
  vec3 F_ibl   = F_SchlickRoughness(NdotV, F0, rough);
  vec3 iblSpec = (F_ibl * envBRDF.x + envBRDF.y) * reflSky * uSpecStrength;

  vec3 kD_amb = (vec3(1.0) - F_ibl) * (1.0 - metal);
  // Oren-Nayar for ambient diffuse too — smooth normals and rough
  // diffuse are much more consistent this way
  float ambON = OrenNayar(max(hemi, 0.0), NdotV, rough, N, vec3(0,1,0), V);
  vec3 ambientDiff = kD_amb * albedo * skyAmbient * (ambON * 0.7 + 0.3);

  // AO
  float ao = 1.0;
  if (uAOEnabled > 0.5) {
    vec2 aoUV = gl_FragCoord.xy / uScreenSize;
    ao = texture(uAOMap, aoUV).r;
  }

  // ── Mirror / Reflectivity ──
  vec3 reflSkyMirror = reflSharp;
  reflSkyMirror = mix(reflSkyMirror, reflSkyMirror * albedo * 1.8, 0.18);

  vec3 color = (ambientDiff + iblSpec) * ao;

  // ── Screen-space GI (indirect color bounce) ──
  // Non-metal (dielectric) surfaces absorb/re-emit bounced light tinted by
  // their own albedo — a red wall bounces red light onto its neighbors.
  // Metals don't have a diffuse term at all in a physically-based model —
  // instead of losing most of the bounce (as if metal were dull), they
  // reflect the incoming bounced light back out tinted by their own
  // reflectance color, same as they do with direct specular. Skipping
  // that made metallic objects look like they were sitting in a lighting
  // vacuum next to colorful surfaces, when in reality polished metal
  // picks up and throws back its surroundings' color even more strongly
  // than a matte surface does.
  if (uGIEnabled > 0.5) {
    vec2 giUV = gl_FragCoord.xy / uScreenSize;
    vec3 bounce = texture(uGIMap, giUV).rgb;
    vec3 diffuseBounce = bounce * albedo * (1.0 - metal) * uGIStrength * 2.5 * ao;
    vec3 metalBounce = bounce * mix(vec3(1.0), albedo, 0.85) * metal * (1.0 - rough * 0.6) * uGIStrength * 1.8 * ao;
    color += diffuseBounce + metalBounce;
  }

  // ── Directional sun light ──
  {
    vec3 L = normalize(-uLightDir);
    float shadow = uShadowsEnabled > 0.5 ? sampleShadow(N, L) : 1.0;
    color += evalBRDF(albedo, F0, rough, metal, N, V, L, T, Bn, uAnisotropy, uSheen, uLightColor, uLightIntensity * shadow);

    // Improved SSS: forward scatter (thin-surface translucency) + back-scatter wrap
    if (uSubsurface > 0.01) {
      // Back-scatter wrap: light wraps around the surface
      float wrap = max(dot(N, L) * 0.45 + 0.55, 0.0);
      wrap = pow(wrap, 2.5); // make it a sharper peel
      // Forward scatter: bright halo when light is behind the surface
      float fwdScatter = pow(max(dot(-V, L), 0.0), 8.0) * 0.6;
      // Thickness proxy: less AO = thinner surface = more light through
      float thicknessProxy = 1.0 - ao * 0.7;
      vec3 sssColor = mix(albedo, albedo * vec3(1.2, 0.6, 0.4), 0.4); // warm internal scatter
      color += sssColor * uLightColor * uLightIntensity * shadow * uSubsurface
             * (wrap * 0.4 + fwdScatter * thicknessProxy * 0.6);
    }
  }

  // ── Point / Spot lights ──
  for (int i = 0; i < MAX_POINT_LIGHTS; i++) {
    if (i >= uNumPointLights) break;
    vec3 toLight = uPointPos[i] - vWorldPos;
    float dist = length(toLight);
    vec3 L = toLight / max(dist, 0.0001);

    // Inverse-square falloff clamped to range
    float atten = clamp(1.0 - (dist * dist) / (uPointRange[i] * uPointRange[i]), 0.0, 1.0);
    atten *= atten;

    // Spotlight cone attenuation
    if (uPointType[i] == 1) {
      float cosA = dot(-L, normalize(uPointDir[i]));
      float inner = uPointInnerCos[i];
      float outer = uPointOuterCos[i];
      float spot = clamp((cosA - outer) / max(inner - outer, 0.001), 0.0, 1.0);
      spot = spot * spot; // smooth falloff inside cone
      atten *= spot;
    }

    if (atten < 0.0001) continue;

    float bounce = uPointBounce[i];
    if (bounce > 0.001) {
      float wrap = max(dot(N, L) * 0.5 + 0.5, 0.0);
      float shadowedFill = max(0.0, 1.0 - max(dot(N, L), 0.0));
      color += albedo * uPointColor[i] * uPointIntensity[i] * atten * bounce * shadowedFill * wrap * 0.25;
    }

    color += evalBRDF(albedo, F0, rough, metal, N, V, L, T, Bn, uAnisotropy, uSheen, uPointColor[i], uPointIntensity[i] * atten);
  }

  // ── Clearcoat ──
  if (uClearcoat > 0.01) {
    vec3 Lc = normalize(-uLightDir);
    vec3 Hc = normalize(V + Lc);
    float NdotHc = max(dot(N, Hc), 0.0);
    float NdotVc = max(dot(N, V), 1e-4);
    float NdotLc = max(dot(N, Lc), 0.0);
    float coatRough = max(uClearcoatRoughness, 0.02);
    float Dc = D_GGX(NdotHc, coatRough);
    float Gc = G_Smith(NdotVc, NdotLc, coatRough);
    float Fc = 0.04 + 0.96 * pow(1.0 - max(dot(Hc, V), 0.0), 5.0);
    float coatSpec = (Dc * Gc * Fc) / max(4.0 * NdotVc * NdotLc, 1e-4);
    color = color * (1.0 - uClearcoat * Fc) + coatSpec * uClearcoat * uLightIntensity * uLightColor;
    vec2 coatEnvBRDF = envBRDFApprox(NdotV, coatRough);
    color += (Fc * coatEnvBRDF.x + coatEnvBRDF.y) * reflSharp * uClearcoat * uSpecStrength * 0.5;
  }

  // ── Fresnel rim ──
  float fresnelPow = mix(6.0, 2.5, clamp(rough, 0.0, 1.0));
  float fresnel = pow(1.0 - max(dot(N, V), 0.0), fresnelPow);
  if (uReflectivity > 0.001) {
    float mirrorFresnel = clamp(pow(1.0 - NdotV, 2.0) * 0.6 + uReflectivity, 0.0, 1.0);
    color = mix(color, reflSkyMirror, mirrorFresnel * uReflectivity);
  }

  float fresnelBoost = mix(1.0, 2.2, max(metal, 1.0 - clamp(uOpacity, 0.0, 1.0)));
  color += fresnel * mix(uSkyBottom, uSkyTop, 0.75) * uRimStrength * fresnelBoost;

  // ── Emissive ──
  float emissiveStr = uEmissiveStrength;
  if (uNodeEnabled > 0.5 && uNodeEmissive >= 0.0) emissiveStr = uNodeEmissive;
  if (emissiveStr > 0.01) {
    // Pulsing glow at edges for emissive objects
    float edgeGlow = pow(1.0 - NdotV, 1.8) * 0.5;
    color += albedo * (emissiveStr * 2.0 + edgeGlow * emissiveStr);
  }

  // ── Exponential distance fog ──
  if (uFogEnabled > 0.5) {
    float dist = length(uCameraPos - vWorldPos);
    // Linear + exponential hybrid for artistic control
    float linFog = clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 0.01), 0.0, 1.0);
    float expFog = 1.0 - exp(-uFogDensity * dist * dist * 0.001);
    float fogFactor = max(linFog, expFog * 0.6);
    color = mix(color, uFogColor, clamp(fogFactor, 0.0, 0.95));
  }

  color = color * uExposure;
  if (uPostMode > 0.5) {
    // ── Refraction ──
    // uRefractionStrength/uRefractionSharp are the two material sliders
    // (Refraction / Refr Sharp in the panel). Their meaning:
    //   Refraction (0-1): how strongly the background bends — 0 is a flat
    //     see-through pane with no bend, 1 is the full IOR-driven bend.
    //   Refr Sharp (0-1): how tight/clear the bend looks — 0 is a soft,
    //     wide "swimmy" distortion, 1 is a crisp, minimal-blur bend, like
    //     going from frosted to clear glass.
    float refractAmt = uRefractionStrength * (uIOR - 1.0) * 0.6;
    refractAmt *= mix(1.0, 0.15, uRefractionSharp);
    if (refractAmt > 0.0001 && uHasSceneColor > 0.5) {
      vec2 screenUV = gl_FragCoord.xy / uScreenSize2;

      // Compute refraction in view space for correct perspective-stable offset.
      vec3 Nview = normalize(mat3(uView) * N);
      vec3 Vview = normalize(mat3(uView) * V);
      vec3 refractDirView = refract(-Vview, Nview, 1.0 / uIOR);
      // Total-internal-reflection guard: refract() returns a zero vector
      // when the ray can't exit the surface at this angle/IOR — falling
      // through to that zero offset just samples the surface's own pixel
      // (i.e. "see nothing bent"), which reads fine, so no special case
      // is needed beyond just not letting a zero vector reduce refractAmt.

      // Fixed screen-space scale — perspective-stable regardless of how
      // near/far the camera is from the surface (view-space direction
      // already encodes the correct angle).
      vec2 refractOffset = refractDirView.xy * refractAmt * 0.05;

      // ── Thickness-aware clamp ──
      // Look up the opaque scene's linear depth at both the un-refracted
      // and refracted screen positions. If the refracted sample would
      // land on something noticeably CLOSER to the camera than this
      // glass surface itself (e.g. it wrapped onto an edge, a foreground
      // prop, or empty space where a nearby object's silhouette ends),
      // that sample is not actually "through" this piece of glass — using
      // it either paints the background object onto the inside of the
      // glass (the "seeing inside objects" bug) or, at grazing angles,
      // swims wildly as the offset crosses in and out of valid geometry.
      // Rejecting/fading those samples instead of using them removes both
      // that artifact and the illusion of a fixed refraction "draw
      // distance" that was really just this same failure happening
      // consistently at a particular camera distance.
      float thicknessFade = 1.0;
      if (uHasSceneDepth > 0.5) {
        // Reconstruct this fragment's own linear view depth in the same
        // space the G-buffer stores (straight-line camera distance, which
        // matches this engine's symmetric-frustum gbuffer reconstruction).
        float thisDepth = length(uCameraPos - vWorldPos);
        vec2 sampleUVProbe = clamp(screenUV + refractOffset, 0.001, 0.999);
        float bgDepth = texture(uSceneDepthBuf, sampleUVProbe).w;
        if (bgDepth > 0.0001) {
          // Background must be at least as far as this surface (minus a
          // small tolerance for glass thickness) to count as "seen
          // through" the glass rather than an unrelated nearer object.
          float behindBy = bgDepth - thisDepth;
          thicknessFade = smoothstep(-0.15, 0.05, behindBy);
        } else {
          // Sky / empty background is always valid to refract into.
          thicknessFade = 1.0;
        }
      }
      refractOffset *= thicknessFade;

      // Clamp sample tightly away from the border to avoid edge-wrap artifacts
      vec2 sampleUV = clamp(screenUV + refractOffset, 0.005, 0.995);
      vec3 refractColor = texture(uSceneColor, sampleUV).rgb;
      // The background still shows through the glass at full blend even
      // when thicknessFade clamped the DISTORTION offset to zero — that's
      // what makes a flat pane of glass with a rejected offset just look
      // like clear undistorted glass, rather than punching a hole in it.
      float blend = clamp(1.0 - uOpacity, 0.0, 1.0) * 0.88;
      color = mix(color, refractColor, blend);
    }
    float finalAlphaHDR = mix(uOpacity, 1.0, fresnel * (1.0 - uOpacity));
    outColor = vec4(color, finalAlphaHDR);
    return;
  }
  color = tonemapACES(color);
  color = pow(color, vec3(1.0 / 2.2)); // linear -> sRGB

  float finalAlpha = mix(uOpacity, 1.0, fresnel * (1.0 - uOpacity));
  outColor = vec4(color, finalAlpha);
}
`;

export class Material {
  constructor(gl, baseColor = [0.7, 0.75, 0.85]) {
    this.baseColor = baseColor;
    this.program = Material.compile(gl, VERTEX_SHADER_SRC, FRAGMENT_SHADER_SRC);
    this.uniforms = Material.cacheUniforms(gl, this.program, [
      "uModel", "uView", "uProjection", "uNormalMatrix", "uLightViewProj",
      "uBaseColor", "uLightDir", "uLightColor", "uLightIntensity",
      "uAmbientColor", "uCameraPos", "uTexture", "uHasTexture",
      "uTexture2", "uHasTexture2", "uTexBlend", "uTexScale2",
      "uSceneColor", "uHasSceneColor", "uScreenSize2", "uRefractionStrength", "uRefractionSharp",
      "uHasSceneDepth", "uSceneDepthBuf",
      "uSkyTop", "uSkyHorizon", "uSkyBottom",
      "uNumPointLights", "uPointPos", "uPointColor", "uPointIntensity", "uPointRange",
      "uPointType", "uPointDir", "uPointInnerCos", "uPointOuterCos", "uPointShadowSoft", "uPointBounce",
      "uExposure", "uSpecStrength", "uRimStrength", "uEmissive",
      "uShadowMap", "uShadowsEnabled", "uShadowMapSize", "uShadowSoftness", "uShadowBias",
      "uMetalness", "uRoughness", "uOpacity",
      "uEmissiveStrength", "uClearcoat", "uClearcoatRoughness", "uSubsurface",
      "uSheen", "uAnisotropy", "uIOR", "uBump", "uTint", "uReflectivity",
      "uGIMap", "uGIEnabled", "uGIStrength",
      "uAOMap", "uAOEnabled", "uScreenSize", "uPostMode",
      "uFogEnabled", "uFogDensity", "uFogColor", "uFogStart", "uFogEnd",
      "uNodeEnabled", "uNodeColor", "uNodeColorWeight",
      "uNodeMetalness", "uNodeRoughness", "uNodeEmissive"
    ]);
    this.texture = null;   // WebGLTexture, or null for no texture
    this.textureName = ""; // display name for UI
    this.texture2 = null;  // second texture layer
    this.texture2Name = "";
    // Video texture support: when the uploaded "texture" is a video file,
    // `texture` still holds the live WebGLTexture (same slot the shader
    // already samples via uTexture, so no shader changes are needed), but
    // we additionally keep the backing <video> element + its object URL
    // here so the render loop can push fresh frames into that texture and
    // so play/pause can start/stop actual video decoding.
    this.isVideoTexture = false;
    this.videoElement = null; // HTMLVideoElement backing this.texture, or null
    this.videoObjectURL = null;
    this.texBlend = 0.0;   // blend between tex1 and tex2
    this.texScale2 = 1.0;  // UV scale for tex2
    this.refractionStrength = 1.0; // how much IOR-refraction bends background
    this.refractionSharp = 0.5;    // 0=blurry, 1=sharp/clear
    // Material preset properties (defaults = plain matte plastic-ish look,
    // matching the original engine's appearance before presets existed).
    this.metalness = 0.0;
    this.roughness = 0.6;
    this.opacity = 1.0;
    this.emissiveStrength = 0.0;
    this.clearcoat = 0.0;
    this.clearcoatRoughness = 0.1;
    this.subsurface = 0.0;
    this.sheen = 0.0;
    this.anisotropy = 0.0;
    this.ior = 1.5;
    this.bump = 0.0;
    this.tint = 0.0;
    this.reflectivity = 0.0;
    this.presetName = "Default";
    // When true, back-face culling is disabled for this material's draw
    // call, so the surface is visible from both sides — needed for thin
    // single-layer surfaces like water planes and cloth, which otherwise
    // vanish when viewed from whichever side the triangle winding doesn't
    // face front-on.
    this.doubleSided = false;
  }

  setTextureFromImage(gl, image) {
    // Switching to a still image after a video texture was active — tear
    // down the old <video> element first so it stops decoding in the
    // background.
    this._teardownVideo();
    if (this.texture) gl.deleteTexture(this.texture);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    // Use RGBA8 internal format (explicit sRGB would need SRGB8_ALPHA8 + ext)
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    // Anisotropic filtering for sharper textures at grazing angles
    const anisoExt = gl.getExtension('EXT_texture_filter_anisotropic') ||
                     gl.getExtension('MOZ_EXT_texture_filter_anisotropic') ||
                     gl.getExtension('WEBKIT_EXT_texture_filter_anisotropic');
    if (anisoExt) {
      const maxAniso = gl.getParameter(anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT);
      gl.texParameterf(gl.TEXTURE_2D, anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(16, maxAniso));
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.texture = tex;
    // Keep a reference to the source image so Game Export can serialize
    // the actual texture pixels into the exported HTML — without this the
    // exported runtime has no way to know what image backed this texture.
    this._sourceImage = image;
    this._sourceDataURL = null;
  }

  // Returns a data: URL for this material's base texture, computing and
  // caching it from the stored source <img> the first time it's needed
  // (i.e. when Export Game runs).
  getTextureDataURL() {
    if (!this.texture || !this._sourceImage) return null;
    if (this._sourceDataURL) return this._sourceDataURL;
    try {
      const c = document.createElement('canvas');
      const iw = this._sourceImage.naturalWidth || this._sourceImage.videoWidth || this._sourceImage.width;
      const ih = this._sourceImage.naturalHeight || this._sourceImage.videoHeight || this._sourceImage.height;
      // Cap exported texture size so Game Export doesn't produce enormous
      // HTML files for high-res uploads — 1024px is plenty for in-game use.
      const maxDim = 1024;
      const scale = Math.min(1, maxDim / Math.max(iw, ih, 1));
      c.width = Math.max(1, Math.round(iw * scale));
      c.height = Math.max(1, Math.round(ih * scale));
      const ctx = c.getContext('2d');
      ctx.drawImage(this._sourceImage, 0, 0, c.width, c.height);
      this._sourceDataURL = c.toDataURL('image/png');
    } catch (err) {
      console.warn('Could not encode texture for export:', err);
      this._sourceDataURL = null;
    }
    return this._sourceDataURL;
  }

  // Sets up a video-backed texture. `video` is an HTMLVideoElement (muted,
  // loop, playsInline, already pointed at an object URL) that has fired at
  // least 'loadeddata' so it has a real frame to upload. The WebGLTexture
  // is created once here from whatever frame is currently decoded; every
  // subsequent frame is refreshed in place by updateVideoTexture() rather
  // than recreated, which is what makes per-frame updates cheap.
  setVideoTexture(gl, video) {
    this._teardownVideo();
    if (this.texture) gl.deleteTexture(this.texture);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, video);
    // No mipmaps for video: regenerating a mip chain every frame is
    // expensive and video textures are rarely viewed at oblique grazing
    // angles for long enough that trilinear filtering would matter.
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.texture = tex;
    this.isVideoTexture = true;
    this.videoElement = video;
    // Video textures start paused (frame 0 held) until the scene's Play
    // button is pressed — the render loop drives play()/pause() on
    // `videoElement` based on animPlaying, and calls updateVideoTexture()
    // once per frame while playing to re-upload the current frame.
  }

  // Re-uploads the video element's current decoded frame into the existing
  // WebGLTexture. Cheap: texImage2D with a <video> source just samples
  // whatever frame the browser's decoder currently has ready, no CPU-side
  // pixel copy needed for the caller.
  updateVideoTexture(gl) {
    if (!this.isVideoTexture || !this.videoElement || !this.texture) return;
    const v = this.videoElement;
    // readyState >= 2 (HAVE_CURRENT_DATA) means there's an actual frame to
    // sample; uploading before that would either throw or upload garbage.
    if (v.readyState < 2) return;
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, v);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  // Pauses/plays the backing <video> element. Called from the main loop
  // whenever the global animPlaying flag flips, so video textures are
  // frozen on their current frame any time the scene isn't running —
  // exactly like every other animated element (particles, keyframes).
  setVideoPlaying(playing) {
    if (!this.isVideoTexture || !this.videoElement) return;
    if (playing) {
      this.videoElement.play().catch(() => {}); // autoplay-policy no-ops are fine, muted video
    } else {
      this.videoElement.pause();
    }
  }

  _teardownVideo() {
    if (this.videoElement) {
      this.videoElement.pause();
      this.videoElement.src = "";
      this.videoElement.load();
    }
    if (this.videoObjectURL) {
      URL.revokeObjectURL(this.videoObjectURL);
      this.videoObjectURL = null;
    }
    this.videoElement = null;
    this.isVideoTexture = false;
  }

  clearTexture(gl) {
    this._teardownVideo();
    if (this.texture) gl.deleteTexture(this.texture);
    this.texture = null;
    this.textureName = "";
    this._sourceImage = null;
    this._sourceDataURL = null;
  }

  setTexture2FromImage(gl, image) {
    if (this.texture2) gl.deleteTexture(this.texture2);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.texture2 = tex;
    this._source2Image = image;
    this._source2DataURL = null;
  }

  getTexture2DataURL() {
    if (!this.texture2 || !this._source2Image) return null;
    if (this._source2DataURL) return this._source2DataURL;
    try {
      const c = document.createElement('canvas');
      const iw = this._source2Image.naturalWidth || this._source2Image.width;
      const ih = this._source2Image.naturalHeight || this._source2Image.height;
      const maxDim = 1024;
      const scale = Math.min(1, maxDim / Math.max(iw, ih, 1));
      c.width = Math.max(1, Math.round(iw * scale));
      c.height = Math.max(1, Math.round(ih * scale));
      c.getContext('2d').drawImage(this._source2Image, 0, 0, c.width, c.height);
      this._source2DataURL = c.toDataURL('image/png');
    } catch (err) {
      console.warn('Could not encode texture2 for export:', err);
      this._source2DataURL = null;
    }
    return this._source2DataURL;
  }

  clearTexture2(gl) {
    if (this.texture2) gl.deleteTexture(this.texture2);
    this.texture2 = null;
    this.texture2Name = "";
    this._source2Image = null;
    this._source2DataURL = null;
  }

  static compileShader(gl, type, src) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const info = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error("Shader compile error: " + info);
    }
    return shader;
  }

  static compile(gl, vsSrc, fsSrc) {
    const vs = Material.compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = Material.compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const info = gl.getProgramInfoLog(program);
      throw new Error("Program link error: " + info);
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return program;
  }

  static cacheUniforms(gl, program, names) {
    const out = {};
    for (const name of names) out[name] = gl.getUniformLocation(program, name);
    return out;
  }
}


/* ------------------------------- 5. MESH ---------------------------------- */

export class Mesh extends Object3D {
  constructor(gl, geometry, material) {
    super();
    this.geometry = geometry;
    this.material = material;
    this._uploadBuffers(gl);
  }

  _uploadBuffers(gl) {
    const g = this.geometry;

    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);

    this.positionBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, g.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    this.normalBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.normalBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, g.normals, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    this.uvBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, g.uvs, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);

    this.indexBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.indexBuffer);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, g.indices, gl.STATIC_DRAW);
    this.indexCount = g.indices.length;
    this.indexType = (g.indices instanceof Uint32Array) ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;

    gl.bindVertexArray(null);
  }

  // For a skinned mesh: after Geometry.applySkin() recomputes
  // positions/normals on the CPU from the current bone pose, push the
  // updated data back into the SAME GPU buffers that were already created
  // above (bufferData re-upload, not new buffers) — every other pass
  // (shadow map, gbuffer/SSAO, refraction, main shader) just sees ordinary
  // deformed geometry and needs no changes at all.
  updateSkinnedBuffers(gl) {
    const g = this.geometry;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, g.positions, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.normalBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, g.normals, gl.DYNAMIC_DRAW);
  }
}


/* ------------------------------ 5b. SKYBOX --------------------------------- */

// Full-screen skybox: rendered first as a gradient (or equirectangular
// texture, if the user uploads one) covering the whole background, drawn at
// far depth so geometry always draws on top. Also doubles as the source of
// hemisphere ambient color fed into the main shader.
const SKY_VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPosition;
out vec2 vUV;
uniform mat4 uInvViewProjection;
out vec3 vDir;
void main() {
  vUV = aPosition * 0.5 + 0.5;
  vec4 clip = vec4(aPosition, 1.0, 1.0);
  vec4 world = uInvViewProjection * clip;
  vDir = world.xyz / world.w;
  gl_Position = vec4(aPosition, 1.0, 1.0);
}
`;

const SKY_FRAG_SRC = `#version 300 es
precision highp float;
in vec3 vDir;
uniform vec3 uCameraPos;
uniform vec3 uSkyTop;
uniform vec3 uSkyHorizon;
uniform vec3 uSkyBottom;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform float uHasTexture;
uniform sampler2D uSkyTexture;
uniform float uPostMode;

// ── Volumetric clouds (raymarched, lit, self-shadowing) ──
// A layer of density noise between two world-space altitudes, raymarched
// per-pixel from the camera. Density comes from stacked 3D value-noise
// octaves (a cheap FBM built from a single hash function, no textures
// needed) shaped by a coverage threshold and an altitude falloff so the
// layer reads as puffy cumulus rather than a uniform haze. Lighting adds
// a second short march TOWARD THE SUN from each sample point to get real
// self-shadowing/darkening on the underside of dense puffs, plus a
// forward-scattering silver-lining term for sun-facing edges.
uniform float uCloudsEnabled;
uniform float uCloudCoverage;    // 0=clear sky, 1=overcast (raises/lowers the density threshold)
uniform float uCloudDensity;     // overall density multiplier — thin haze <-> thick fog-like cloud
uniform float uCloudSpeed;       // world units/sec the noise field drifts, wind-style
uniform float uCloudScale;       // noise frequency — bigger value = smaller, more numerous puffs
uniform float uCloudAltitude;    // world-space Y of the cloud layer's base
uniform float uCloudThickness;   // world-space Y extent of the layer above the base
uniform float uTime;
uniform vec3 uCloudColor;        // base tint for cloud material (usually near-white)

out vec4 outColor;

vec3 tonemapACES(vec3 x) {
  const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
  return clamp((x*(a*x+b))/(x*(c*x+d)+e), 0.0, 1.0);
}

// Cheap 3D value-noise hash — no texture lookups, so this works as a
// standalone fullscreen pass with zero extra GPU memory or setup cost.
float hash3(vec3 p) {
  p = fract(p * 0.3183099 + vec3(0.1, 0.2, 0.3));
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float noise3(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash3(i+vec3(0,0,0)), hash3(i+vec3(1,0,0)), f.x),
        mix(hash3(i+vec3(0,1,0)), hash3(i+vec3(1,1,0)), f.x), f.y),
    mix(mix(hash3(i+vec3(0,0,1)), hash3(i+vec3(1,0,1)), f.x),
        mix(hash3(i+vec3(0,1,1)), hash3(i+vec3(1,1,1)), f.x), f.y),
    f.z
  );
}
// Fractal Brownian Motion: 5 octaves gives enough detail for puffy
// cumulus silhouettes without costing too much per raymarch sample —
// this function alone is the single biggest cost in the whole pass, so
// its octave count is the main knob if performance ever needs trimming.
float cloudFBM(vec3 p) {
  float f = 0.0, amp = 0.5, freq = 1.0;
  for (int i = 0; i < 5; i++) {
    f += noise3(p * freq) * amp;
    freq *= 2.02; // slightly off powers-of-two so octaves don't visibly tile together
    amp *= 0.5;
  }
  return f;
}
// A second, higher-frequency FBM pass used purely to carve/erode the
// edges of the base shape below — real cumulus silhouettes are billowy
// and torn-looking at their boundaries, not smooth blobs. Sampled at a
// shifted offset and different (non-integer-ratio) frequency so it never
// visibly lines up with the base shape's own octaves.
float cloudDetailFBM(vec3 p) {
  float f = 0.0, amp = 0.5, freq = 1.0;
  vec3 q = p * 3.7 + vec3(11.3, -4.7, 2.1);
  for (int i = 0; i < 3; i++) {
    f += noise3(q * freq) * amp;
    freq *= 2.17;
    amp *= 0.5;
  }
  return f;
}
// Density at a world-space point: FBM shaped by coverage (raises the
// subtraction threshold so higher coverage = more of the noise field
// reads as "cloud") and by a smooth vertical falloff so the layer has a
// soft, rounded top/bottom instead of a hard-edged slab. The detail FBM
// erodes the result afterward, most strongly right at the coverage edge
// (in the middle of a puff, edgeFactor is ~0 and detail barely touches
// it) so puffs keep solid cores but get torn, billowy boundaries instead
// of a uniformly soft edge everywhere.
float cloudDensity(vec3 pos, float heightFrac) {
  vec3 p = pos * uCloudScale + vec3(uTime * uCloudSpeed, 0.0, uTime * uCloudSpeed * 0.6);
  float base = cloudFBM(p);
  // Vertical shaping: fades in from the base, fades out toward the top,
  // so puffs taper rather than looking like a flat-bottomed, flat-topped box.
  float vFalloff = smoothstep(0.0, 0.2, heightFrac) * smoothstep(1.0, 0.75, heightFrac);
  float coverage = mix(0.15, 0.75, clamp(uCloudCoverage, 0.0, 1.0));
  float edgeDist = base - (1.0 - coverage);
  float d = smoothstep(0.0, 0.18, edgeDist) * vFalloff;
  if (d > 0.001) {
    float detail = cloudDetailFBM(p);
    // Erosion strength peaks near the edge (edgeDist small) and fades to
    // near-zero deep inside the puff, so cores stay dense/readable while
    // boundaries get torn detail instead of the whole cloud looking eaten away.
    float edgeFactor = 1.0 - smoothstep(0.0, 0.35, edgeDist);
    d *= mix(1.0, detail, edgeFactor * 0.85);
  }
  return d * uCloudDensity;
}
// Short march toward the sun from a point already inside the cloud layer,
// accumulating density to approximate how much light is blocked before
// reaching that point — this is what gives clouds a darker, denser-
// looking underside and lighter, sun-facing tops instead of every sample
// getting identical flat lighting regardless of how deep it is in shadow.
// 6 steps (up from 4) at a slightly finer spacing resolves the shadow
// gradient more smoothly, which matters most exactly where it's most
// visible — thick, high-density layers where undersides previously
// stepped abruptly from lit to dark.
float cloudLightMarch(vec3 pos, vec3 sunDir, float heightFrac) {
  float shadow = 0.0;
  vec3 p = pos;
  vec3 step = sunDir * (uCloudThickness * 0.09);
  float weight = 1.0;
  for (int i = 0; i < 6; i++) {
    p += step;
    float hf = clamp((p.y - uCloudAltitude) / max(uCloudThickness, 0.001), 0.0, 1.0);
    shadow += cloudDensity(p, hf) * weight;
    weight *= 0.85; // farther samples contribute less, avoiding over-darkening from distant density
  }
  return shadow;
}

void main() {
  vec3 dir = normalize(vDir - uCameraPos);
  vec3 col;
  if (uHasTexture > 0.5) {
    float u = atan(dir.z, dir.x) / (2.0 * 3.14159265) + 0.5;
    // v is inverted (1.0 - ...) here to match the source image's actual
    // top-to-bottom order: the texture is uploaded with
    // UNPACK_FLIP_Y_WEBGL enabled (see Skybox.setTextureFromImage), which
    // flips row order on upload for standard WebGL "V=0 at bottom"
    // convention — but this equirect formula's un-inverted acos(dir.y)
    // already assumes V=0 is "straight up" (dir.y=1). Combining both
    // flips cancelled out the intent and rendered every imported skybox
    // upside down (ground image showing overhead, sky showing underfoot).
    // Inverting V here undoes the upload flip so "straight up" correctly
    // samples the TOP row of the original image file, matching what every
    // other equirect skybox tool (Blender, Unity, etc.) expects.
    float v = 1.0 - acos(clamp(dir.y, -1.0, 1.0)) / 3.14159265;
    col = texture(uSkyTexture, vec2(u, v)).rgb;
  } else {
    float h = clamp(dir.y, -1.0, 1.0);
    float t = smoothstep(0.0, 0.6, h);
    float b = smoothstep(0.0, -0.6, -h);
    col = mix(uSkyHorizon, uSkyTop, t);
    col = mix(col, uSkyBottom, b);
    // Soft glowing sun disc + halo. Given real HDR headroom (vs. the old
    // hard 0..1 clamp) so the bloom pass has something bright to bleed
    // outward from — a tonemapped-only sun never reads as a true light
    // source the way a value well above 1.0 does once bloomed.
    float sunDot = max(dot(dir, normalize(uSunDir)), 0.0);
    float disc = smoothstep(0.9985, 0.9995, sunDot);
    // In HDR/post mode the bloom pass provides the wide glow — keep the halo
    // tight so it doesn't create a secondary "echo" sun artifact after tonemapping.
    float halo = uPostMode > 0.5
      ? pow(sunDot, 128.0) * 1.2 + pow(sunDot, 24.0) * 0.08
      : pow(sunDot, 64.0) * 0.6 + pow(sunDot, 8.0) * 0.15;
    col += uSunColor * (disc * (uPostMode > 0.5 ? 8.0 : 3.0) + halo);
  }

  // ── Volumetric cloud raymarch ──
  // Cast rays that cross the cloud layer from ABOVE, BELOW, or INSIDE it —
  // a camera flying above the cloud deck and looking down (dir.y < 0) needs
  // to see the tops of the clouds just as much as a ground-based camera
  // looking up into the underside does. Only perfectly horizontal rays
  // (dir.y ~ 0, which would math out to a near-infinite march distance)
  // are skipped.
  if (uCloudsEnabled > 0.5 && abs(dir.y) > 0.001) {
    float layerBase = uCloudAltitude;
    float layerTop = uCloudAltitude + uCloudThickness;
    float camY = uCameraPos.y;
    // Distance along the ray to enter/exit the slab [layerBase, layerTop],
    // valid for a ray travelling in either vertical direction.
    float tEnter, tExit;
    if (camY < layerBase) {
      // Below the layer: only relevant if looking up into it.
      if (dir.y > 0.0) { tEnter = (layerBase - camY) / dir.y; tExit = (layerTop - camY) / dir.y; }
      else { tEnter = tExit = -1.0; }
    } else if (camY > layerTop) {
      // Above the layer: only relevant if looking down into it — this is
      // the "flying above the clouds" case that previously never rendered.
      if (dir.y < 0.0) { tEnter = (layerTop - camY) / dir.y; tExit = (layerBase - camY) / dir.y; }
      else { tEnter = tExit = -1.0; }
    } else {
      // Camera is inside the slab: march starts immediately, and exits
      // through whichever face the ray is heading toward.
      tEnter = 0.0;
      tExit = (dir.y > 0.0) ? (layerTop - camY) / dir.y : (layerBase - camY) / dir.y;
    }
    if (tExit > tEnter && tExit > 0.0) {
      tEnter = max(tEnter, 0.0);
      // Cap total march distance — very shallow/grazing rays would
      // otherwise need thousands of steps to cross the slab; clamping
      // keeps cost bounded while still covering the visually relevant
      // range (clouds far enough away to need a longer march also
      // naturally recede into the horizon haze, so the cutoff isn't
      // visually obvious).
      float marchDist = min(tExit - tEnter, 900.0);
      // 40 steps (up from 24) resolves thick/dense layers without visible
      // banding — the old fixed 24 was tuned for thin haze and broke down
      // into a flat, blocky look once Density/Thickness/Coverage were
      // pushed high, since the same step count then had to resolve far
      // more accumulated alpha. Capped well below anything that would
      // cost real frame time on mobile.
      const int STEPS = 40;
      float stepSize = marchDist / float(STEPS);
      vec3 pos = uCameraPos + dir * (tEnter + stepSize * 0.5);
      vec3 sunDir = normalize(uSunDir);
      float accumAlpha = 0.0;
      vec3 accumColor = vec3(0.0);
      for (int i = 0; i < STEPS; i++) {
        if (accumAlpha > 0.985) break; // early-out once effectively opaque
        float heightFrac = clamp((pos.y - layerBase) / max(uCloudThickness, 0.001), 0.0, 1.0);
        float density = cloudDensity(pos, heightFrac);
        if (density > 0.01) {
          float shadowDensity = cloudLightMarch(pos, sunDir, heightFrac);
          // Beer-Lambert-ish falloff for how much sun reaches this sample
          // through the cloud material above/toward-sun of it.
          float lit = exp(-shadowDensity * 2.2);
          // Ambient term keeps shadowed undersides from going pure black —
          // real cloud undersides pick up bounced sky light, not just direct sun.
          vec3 ambient = mix(uSkyBottom, uSkyHorizon, 0.5) * 0.6;
          vec3 sampleColor = uCloudColor * (uSunColor * lit * 1.4 + ambient);
          // Forward-scattering "silver lining": brightens samples whose
          // view ray is nearly aligned with the sun direction, same visual
          // cue as backlit real clouds getting bright rims.
          float vDotS = max(dot(dir, sunDir), 0.0);
          sampleColor += uSunColor * pow(vDotS, 8.0) * 0.5 * lit;
          float alpha = clamp(density * stepSize * 0.14, 0.0, 1.0);
          // Standard front-to-back compositing.
          accumColor += sampleColor * alpha * (1.0 - accumAlpha);
          accumAlpha += alpha * (1.0 - accumAlpha);
        }
        pos += dir * stepSize;
      }
      // Aerial perspective: fade the accumulated cloud color toward the
      // sky color behind it based on total march distance, same cue real
      // atmosphere gives distant cloud banks. Without this, a thick/high-
      // coverage layer reads as one flat, uniformly-lit wall of white all
      // the way to the horizon — this reintroduces depth and lets nearby
      // puffs read as closer/more solid than the hazy mass behind them.
      float depthFade = 1.0 - exp(-marchDist * 0.0022);
      accumColor = mix(accumColor, col * accumAlpha, clamp(depthFade, 0.0, 0.85));
      col = mix(col, accumColor, clamp(accumAlpha, 0.0, 1.0));
    }
  }

  if (uPostMode > 0.5) {
    outColor = vec4(col, 1.0);
    return;
  }
  col = tonemapACES(col);
  col = pow(col, vec3(1.0/2.2));
  outColor = vec4(col, 1.0);
}
`;

