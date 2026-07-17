// Mint3D — skybox.js
// Skybox (procedural sky dome) and GlowRenderer (emissive glow pass).

import { Mat4 } from "./math.js";
import { Material } from "./mesh.js";

export class Skybox {
  constructor(gl) {
    this.gl = gl;
    this.program = Material.compile(gl, SKY_VERT_SRC, SKY_FRAG_SRC);
    this.uniforms = Material.cacheUniforms(gl, this.program, [
      "uInvViewProjection", "uCameraPos", "uSkyTop", "uSkyHorizon", "uSkyBottom",
      "uSunDir", "uSunColor", "uHasTexture", "uSkyTexture", "uPostMode",
      "uCloudsEnabled", "uCloudCoverage", "uCloudDensity", "uCloudSpeed",
      "uCloudScale", "uCloudAltitude", "uCloudThickness", "uTime", "uCloudColor",
    ]);

    // Default colors — a clear, warm sunset-leaning sky that looks good
    // with the default sun direction out of the box.
    this.top = [0.18, 0.35, 0.66];
    this.horizon = [0.55, 0.52, 0.45];
    this.bottom = [0.05, 0.05, 0.07];
    this.texture = null;
    this.textureName = "";

    // Volumetric cloud layer state — off by default so existing scenes
    // render identically until explicitly turned on from the Environment
    // panel. Altitude/thickness are in the same world units as everything
    // else in the scene, so a default 10-unit-tall ground plane and a
    // cloud base at 60 reads as "clouds well above the terrain" out of
    // the box without the person needing to tune it just to see anything.
    this.cloudsEnabled = false;
    this.cloudCoverage = 0.45;
    this.cloudDensity = 1.0;
    this.cloudSpeed = 1.5;
    this.cloudScale = 0.012;
    this.cloudAltitude = 60;
    this.cloudThickness = 25;
    this.cloudColor = [1.0, 1.0, 1.0];
    this._cloudTime = 0;

    // Full-screen triangle/quad (NDC space, -1..1)
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
      -1, -1,  3, -1,  -1, 3
    ]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
  }

  setTextureFromImage(image) {
    const gl = this.gl;
    if (this.texture) gl.deleteTexture(this.texture);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.texture = tex;
  }

  clearTexture() {
    if (this.texture) this.gl.deleteTexture(this.texture);
    this.texture = null;
    this.textureName = "";
  }

  // Draws the skybox behind everything. Call BEFORE drawing scene geometry,
  // with depth writes disabled (depth test still passes since nothing has
  // been drawn yet at this point in the frame).
  render(camera, postMode = false) {
    const gl = this.gl;
    const u = this.uniforms;

    const vp = new Mat4();
    Mat4.multiply(camera.projectionMatrix, camera.getViewMatrix(), vp);
    const invVP = Mat4.invert(vp);

    gl.depthMask(false);
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);

    gl.uniformMatrix4fv(u.uInvViewProjection, false, invVP.e);
    const camPos = camera.getWorldPosition();
    gl.uniform3f(u.uCameraPos, camPos.x, camPos.y, camPos.z);
    gl.uniform3fv(u.uSkyTop, this.top);
    gl.uniform3fv(u.uSkyHorizon, this.horizon);
    gl.uniform3fv(u.uSkyBottom, this.bottom);
    gl.uniform3f(u.uSunDir, this._sunDirX || 0.5, this._sunDirY || 0.6, this._sunDirZ || 0.3);
    gl.uniform3fv(u.uSunColor, this._sunColor || [1.0, 0.95, 0.85]);
    gl.uniform1f(u.uPostMode, postMode ? 1.0 : 0.0);

    // Volumetric clouds — tracks its own elapsed time via performance.now()
    // since render() isn't passed a per-frame dt, so the drift animation
    // stays smooth and framerate-independent without threading a new
    // parameter through every caller of render().
    if (!this._cloudStartTime) this._cloudStartTime = performance.now();
    gl.uniform1f(u.uCloudsEnabled, this.cloudsEnabled ? 1.0 : 0.0);
    if (this.cloudsEnabled) {
      gl.uniform1f(u.uCloudCoverage, this.cloudCoverage);
      gl.uniform1f(u.uCloudDensity, this.cloudDensity);
      gl.uniform1f(u.uCloudSpeed, this.cloudSpeed);
      gl.uniform1f(u.uCloudScale, this.cloudScale);
      gl.uniform1f(u.uCloudAltitude, this.cloudAltitude);
      gl.uniform1f(u.uCloudThickness, Math.max(this.cloudThickness, 1.0));
      gl.uniform3fv(u.uCloudColor, this.cloudColor);
      gl.uniform1f(u.uTime, (performance.now() - this._cloudStartTime) / 1000);
    }

    if (this.texture) {
      gl.uniform1f(u.uHasTexture, 1.0);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.uniform1i(u.uSkyTexture, 0);
    } else {
      gl.uniform1f(u.uHasTexture, 0.0);
    }

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
  }
}


/* ------------------------- 5c. POINT LIGHT GLOW ---------------------------- */

// Draws a soft, additive, camera-facing glow quad ("halo") behind/around
// each point light marker so it reads as a glowing ball of light rather
// than a flat-shaded sphere. Drawn after all opaque geometry, with depth
// writes off and additive blending on.
const GLOW_VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aCorner; // -1..1 quad corner
uniform mat4 uView;
uniform mat4 uProjection;
uniform vec3 uCenter;
uniform float uSize;
out vec2 vCorner;
void main() {
  vCorner = aCorner;
  // Billboard: take camera right/up vectors from the view matrix directly.
  vec3 right = vec3(uView[0][0], uView[1][0], uView[2][0]);
  vec3 up    = vec3(uView[0][1], uView[1][1], uView[2][1]);
  vec3 worldPos = uCenter + (right * aCorner.x + up * aCorner.y) * uSize;
  gl_Position = uProjection * uView * vec4(worldPos, 1.0);
}
`;

const GLOW_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 vCorner;
uniform vec3 uColor;
uniform float uIntensity;
out vec4 outColor;
void main() {
  float d = length(vCorner);
  float falloff = smoothstep(1.0, 0.0, d);
  falloff = pow(falloff, 1.8);
  outColor = vec4(uColor * uIntensity * falloff, falloff);
}
`;

export class GlowRenderer {
  constructor(gl) {
    this.gl = gl;
    this.program = Material.compile(gl, GLOW_VERT_SRC, GLOW_FRAG_SRC);
    this.uniforms = Material.cacheUniforms(gl, this.program, [
      "uView", "uProjection", "uCenter", "uSize", "uColor", "uIntensity"
    ]);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
      -1, -1,   1, -1,   1, 1,
      -1, -1,   1, 1,   -1, 1
    ]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
  }

  // pointLights: array of PointLight with .position/.color/.intensity
  render(camera, pointLights) {
    if (!pointLights.length) return;
    const gl = this.gl;
    const u = this.uniforms;

    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE); // additive
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);

    const view = camera.getViewMatrix();
    gl.uniformMatrix4fv(u.uView, false, view.e);
    gl.uniformMatrix4fv(u.uProjection, false, camera.projectionMatrix.e);

    for (const light of pointLights) {
      const wp = light.getWorldPosition();
      gl.uniform3f(u.uCenter, wp.x, wp.y, wp.z);
      gl.uniform1f(u.uSize, 0.35 + Math.min(light.intensity, 10) * 0.05);
      gl.uniform3fv(u.uColor, light.color);
      gl.uniform1f(u.uIntensity, Math.min(light.intensity, 12) * 0.35);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.depthMask(true);
  }
}


/* --------------------------- 5b. PARTICLE SYSTEM ---------------------------
   A self-contained, GPU-instanced billboard particle system for realistic
   fire, smoke, rain, snow, sparks, dust and fog effects. Everything is
   simulated on the CPU each frame (positions/velocity/life/etc, one Float32
   array per attribute) and streamed to a single instanced quad every draw —
   no external image assets, all sprite "textures" are generated procedurally
   onto small canvases at emitter-creation time (soft round dot, wispy blob,
   elongated streak) so the whole engine stays a single self-contained HTML
   file. Blending is additive for fire/sparks/embers and normal alpha for
   smoke/rain/snow/dust/fog so smoke properly occludes instead of just
   glowing brighter and brighter. ------------------------------------------ */

