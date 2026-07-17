// Mint3D — renderer.js
// Renderer: main WebGL2 render loop wiring together the pipeline passes.
// FlyCameraControls: simple WASD+mouse-look free camera.

import { Vec3, Mat4, Quat } from "./math.js";
import { Camera } from "./scenegraph.js";
import { Mesh } from "./mesh.js";
import { GlowRenderer } from "./skybox.js";
import { ShadowMap, SSAO, RealtimeGI, PostFX } from "./pipeline.js";

export class Renderer {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
    if (!gl) throw new Error("WebGL2 not supported on this device/browser.");
    this.gl = gl;
    this.canvas = canvas;
    this.drawCalls = 0;
    // Scene fog: { enabled, density, color:[r,g,b], start, end }
    this.fog = { enabled: false };

    // SSAO's G-buffer + AO targets need float color render targets.
    gl.getExtension("EXT_color_buffer_float");
    gl.getExtension("OES_texture_float_linear"); // needed for linear-filtered RGBA16F GI targets

    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.clearColor(0.10, 0.10, 0.10, 1.0);

    // Shadow quality scales down automatically on lower-powered/mobile GPUs
    // (detected via a cheap heuristic) to keep frame time sane.
    const isLikelyMobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    this.shadowMap = new ShadowMap(gl, isLikelyMobile ? 1024 : 2048);
    this.shadowsEnabled = true;
    this.shadowSoftness = 0.3;
    this.shadowBias = 0.005;
    this.ssao = new SSAO(gl);
    this.ssao.enabled = true; // on by default everywhere; scale quality instead of disabling on mobile
    if (isLikelyMobile) { this.ssao.radius = 0.7; this.ssao.range = 1.1; }
    this.gi = new RealtimeGI(gl, this.ssao);
    // Real-time ray-marched GI is now the default lighting model — the
    // rasterized view should look correct (bounced light, contact shadows)
    // without needing to switch into the offline path tracer at all.
    this.gi.enabled = true;
    this.gi.strength = 1.7;
    this.gi.radius = isLikelyMobile ? 2.5 : 4.0;
    // Lower temporal blend = less history weight each frame = bounce light
    // (and flickering/animated point lights) catches up to scene changes
    // noticeably faster, at the cost of very slightly more visible noise
    // while the camera is static — worth it so moving lights/objects read
    // as actually dynamic instead of GI trailing behind them for ~1-2s.
    this.gi.denoise = isLikelyMobile ? 0.82 : 0.72;

    // Post-processing: HDR scene target, bloom, filmic composite, FXAA.
    // On by default — this is the single biggest lever for making the
    // same lit geometry actually look like a modern renderer rather than
    // a flat, clipped, straight-to-screen image.
    this.postfx = new PostFX(gl);
    this.postfx.enabled = true;

    // Set externally once a GlowRenderer exists (it's constructed after
    // the Renderer itself). When present, render() calls it internally at
    // the correct point in the HDR pipeline — inside the same offscreen
    // target as the rest of the scene, before bloom/composite run — so
    // light-glow billboards actually contribute to bloom and blend in
    // linear space instead of getting pasted on top of the final,
    // already-tonemapped image.
    this.glowRenderer = null;

    // Set externally by the 3D SPH liquid module, if/when the user starts
    // the liquid simulator. Called once per frame at the correct point
    // inside render() — see the call site below for why that point matters.
    this.liquidRenderHook = null;
    this.particleRenderHook = null;       // set externally to render all ParticleEmitters
    this.imageBillboardRenderHook = null; // set externally to render all ImageBillboards

    this._lastFrameTime = performance.now() / 1000;

    this._resize();
    window.addEventListener("resize", () => this._resize());
  }

  _resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(this.canvas.clientWidth * dpr);
    const h = Math.floor(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.ssao.resize(w, h);
      this.gi.resize(w, h);
      this.postfx.resize(w, h);
    }
    this._needsAspectUpdate = true;
  }

  // Keeps canvas backing-store size + camera aspect/projection in sync with
  // the element's CSS size. Normally only run as part of render(), but the
  // path tracer bypasses render() entirely while active — without pulling
  // this out, the canvas silently stopped resizing and the camera's
  // projection matrix went stale the moment Path Tracing was toggled on,
  // which is exactly what was throwing off the transform gizmo (it reads
  // camera.projectionMatrix directly for its world-to-screen math).
  syncCanvasAndCamera(camera) {
    this._resize();
    if (this._needsAspectUpdate) {
      camera.aspect = this.canvas.width / this.canvas.height;
      camera.updateProjection();
      this._needsAspectUpdate = false;
    }
  }

  render(scene, camera, light, skybox, pointLights = [], shading = null) {
    const gl = this.gl;
    this.drawCalls = 0;
    const usePost = !!(this.postfx && this.postfx.enabled);

    const sh = shading || { ambient: 0.55, exposure: 1.05, specular: 1.0, rim: 0.25 };

    if (this._needsAspectUpdate) {
      camera.aspect = this.canvas.width / this.canvas.height;
      camera.updateProjection();
      this._needsAspectUpdate = false;
    }

    // Update full scene-graph transforms once per frame.
    scene.updateWorldMatrix(null);
    camera.updateWorldMatrix(null);
    light.updateWorldMatrix(null);
    for (const pl of pointLights) pl.updateWorldMatrix(null);

    // --- Shadow depth pass ---
    // Frame the shadow frustum around the camera position so the
    // fixed-resolution map stays sharp near where the player is looking,
    // rather than spreading its precision over the whole world.
    if (this.shadowsEnabled) {
      const camFocus = camera.getWorldPosition();
      this.shadowMap.updateMatrix(light, camFocus);
      this.shadowMap.render(scene);
      // Depth pass changes viewport/framebuffer/cull state; restore for main
      // pass. When post-processing is active, the "main pass" target is the
      // offscreen HDR buffer rather than the screen itself.
      gl.bindFramebuffer(gl.FRAMEBUFFER, usePost ? this.postfx.hdrTarget.fbo : null);
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
    }

    // --- SSAO: view-space normal/depth prepass, then the AO + blur passes ---
    // Runs before the main pass since the forward shader needs the finished,
    // blurred AO texture available to sample while shading opaque surfaces.
    const viewMatrixForAO = camera.getViewMatrix();
    if (this.ssao.enabled) {
      this.ssao.renderGBuffer(scene, camera, viewMatrixForAO);
      this.ssao.renderAO(camera);
      gl.bindFramebuffer(gl.FRAMEBUFFER, usePost ? this.postfx.hdrTarget.fbo : null);
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    }

    // Refraction needs the opaque-scene linear depth (same G-buffer SSAO/GI/
    // SSR use) to tell how far away the surface being refracted-through
    // actually is, so it can fade/clamp the distortion near geometry edges
    // instead of blindly sampling a screen-space offset with no idea what's
    // actually behind the glass. Cheap presence check — only a handful of
    // materials are ever transparent — so this doesn't force a gbuffer
    // build every frame for scenes with no glass at all.
    let _hasRefractive = false;
    if (!this.ssao.enabled && !this.gi.enabled) {
      scene.traverse((node) => {
        if (_hasRefractive || !(node instanceof Mesh) || node.visible === false) return;
        const m = node.material;
        if (m && m.opacity != null && m.opacity < 0.999 && (m.refractionStrength || 0) > 0.0001) _hasRefractive = true;
      });
      if (_hasRefractive) {
        this.ssao.renderGBuffer(scene, camera, viewMatrixForAO);
        gl.bindFramebuffer(gl.FRAMEBUFFER, usePost ? this.postfx.hdrTarget.fbo : null);
        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      }
    }

    // --- Real-time GI: needs the same G-buffer; render it even if SSAO's
    // own AO darkening is switched off, since GI reads view-space normals
    // and depth from that prepass, not from the AO result itself. ---
    if (this.gi.enabled) {
      if (!this.ssao.enabled) this.ssao.renderGBuffer(scene, camera, viewMatrixForAO);
      // Cold start (GI just enabled, or its targets were just rebuilt by a
      // resize): sceneColorTarget has never been written and still holds
      // uninitialized GPU memory. Seed it from whatever is currently in the
      // draw target — the previous, fully-completed frame's real image —
      // before the ray-march pass is allowed to sample it, so there is no
      // black/garbage first frame to bleed into the temporal accumulation.
      if (!this.gi._primed) {
        this.gi.captureSceneColor(this.canvas.width, this.canvas.height, usePost ? this.postfx.hdrTarget.fbo : null);
        this.gi._primed = true;
      }
      this.gi.render(camera);
      gl.bindFramebuffer(gl.FRAMEBUFFER, usePost ? this.postfx.hdrTarget.fbo : null);
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    }

    // --- SSR also needs the same G-buffer (normal/roughness/depth). Build
    // it here too if nothing else already did, so reflective materials
    // work even with SSAO and GI both switched off. ---
    if (usePost && this.postfx.ssrStrength > 0.001 && !this.ssao.enabled && !this.gi.enabled && !_hasRefractive) {
      this.ssao.renderGBuffer(scene, camera, viewMatrixForAO);
      gl.bindFramebuffer(gl.FRAMEBUFFER, usePost ? this.postfx.hdrTarget.fbo : null);
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    }

    if (usePost) {
      this.postfx.beginScene();
    } else {
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    }

    if (skybox) skybox.render(camera, usePost);

    const viewMatrix = camera.getViewMatrix();
    const lightDir = light.getDirection();
    const camPos = new Vec3(camera.worldMatrix.e[12], camera.worldMatrix.e[13], camera.worldMatrix.e[14]);

    const numPL = Math.min(pointLights.length, 8);
    const plPos = new Float32Array(8 * 3);
    const plColor = new Float32Array(8 * 3);
    const plIntensity = new Float32Array(8);
    const plRange = new Float32Array(8);
    const plType = new Int32Array(8);
    const plDir = new Float32Array(8 * 3);
    const plInnerCos = new Float32Array(8);
    const plOuterCos = new Float32Array(8);
    const plShadowSoft = new Float32Array(8);
    const plBounce = new Float32Array(8);
    for (let i = 0; i < numPL; i++) {
      const pl = pointLights[i];
      const wp = pl.getWorldPosition();
      plPos[i*3] = wp.x; plPos[i*3+1] = wp.y; plPos[i*3+2] = wp.z;
      const lc = pl._tintedColor || pl.color;
      plColor[i*3] = lc[0]; plColor[i*3+1] = lc[1]; plColor[i*3+2] = lc[2];
      plIntensity[i] = pl.intensity;
      plRange[i] = pl.range;
      plType[i] = pl.lightType || 0; // 0=point, 1=spot
      if (pl.lightType === 1) {
        // Spot: direction derived from the light's own rotation (same way sun dir works)
        const sd = pl.getDirection ? pl.getDirection() : new Vec3(0,-1,0);
        plDir[i*3] = sd.x; plDir[i*3+1] = sd.y; plDir[i*3+2] = sd.z;
        plInnerCos[i] = Math.cos((pl.innerAngle || 20) * Math.PI / 180);
        plOuterCos[i] = Math.cos((pl.outerAngle || 35) * Math.PI / 180);
      }
      plShadowSoft[i] = pl.shadowSoft !== undefined ? pl.shadowSoft : 0.5;
      plBounce[i] = pl.bounce !== undefined ? pl.bounce : 0.0;
    }

    const skyTop = skybox ? skybox.top : [0.5, 0.5, 0.5];
    const skyHorizon = skybox ? skybox.horizon : [0.7, 0.7, 0.65];
    const skyBottom = skybox ? skybox.bottom : [0.08, 0.08, 0.08];

    const drawMesh = (node) => {
      const mat = node.material;
      const u = mat.uniforms;

      gl.useProgram(mat.program);
      gl.bindVertexArray(node.vao);

      // Thin single-layer surfaces (water planes, cloth, etc.) need to stay
      // visible from both sides — normal back-face culling would make them
      // disappear entirely from whichever side the triangle winding faces
      // away from (e.g. a flat water plane vanishing when viewed from
      // directly above). Toggled per-mesh since most geometry should still
      // cull normally for performance.
      if (mat.doubleSided) gl.disable(gl.CULL_FACE);

      gl.uniformMatrix4fv(u.uModel, false, _skinnedModelMatrix(node).e);
      gl.uniformMatrix4fv(u.uView, false, viewMatrix.e);
      gl.uniformMatrix4fv(u.uProjection, false, camera.projectionMatrix.e);
      gl.uniformMatrix3fv(u.uNormalMatrix, false, _skinnedNormalMatrix(node));
      gl.uniformMatrix4fv(u.uLightViewProj, false, this.shadowMap.lightViewProj.e);

      gl.uniform3fv(u.uBaseColor, mat.baseColor);
      gl.uniform3f(u.uLightDir, lightDir.x, lightDir.y, lightDir.z);
      gl.uniform3fv(u.uLightColor, light.color);
      gl.uniform1f(u.uLightIntensity, node.isEmissive ? 0.0 : light.intensity);
      {
        const tint = sh.ambientTint || [1, 1, 1];
        gl.uniform3f(u.uAmbientColor, sh.ambient * tint[0], sh.ambient * tint[1], sh.ambient * 1.05 * tint[2]);
      }
      gl.uniform3f(u.uCameraPos, camPos.x, camPos.y, camPos.z);
      gl.uniform3fv(u.uSkyTop, skyTop);
      gl.uniform3fv(u.uSkyHorizon, skyHorizon);
      gl.uniform3fv(u.uSkyBottom, skyBottom);
      gl.uniform1f(u.uExposure, sh.exposure);
      gl.uniform1f(u.uSpecStrength, node.isEmissive ? 0.0 : sh.specular);
      gl.uniform1f(u.uRimStrength, node.isEmissive ? 0.0 : sh.rim);
      gl.uniform1f(u.uEmissive, node.isEmissive ? 1.0 : 0.0);

      gl.uniform1f(u.uShadowsEnabled, (this.shadowsEnabled && !node.isEmissive) ? 1.0 : 0.0);
      gl.uniform2f(u.uShadowMapSize, this.shadowMap.size, this.shadowMap.size);
      gl.uniform1f(u.uShadowSoftness, this.shadowSoftness != null ? this.shadowSoftness : 0.3);
      gl.uniform1f(u.uShadowBias, this.shadowBias != null ? this.shadowBias : 0.005);
      gl.uniform1f(u.uMetalness, mat.metalness || 0.0);
      gl.uniform1f(u.uRoughness, mat.roughness != null ? mat.roughness : 0.6);
      gl.uniform1f(u.uOpacity, mat.opacity != null ? mat.opacity : 1.0);
      gl.uniform1f(u.uEmissiveStrength, mat.emissiveStrength || 0.0);
      gl.uniform1f(u.uClearcoat, mat.clearcoat || 0.0);
      gl.uniform1f(u.uClearcoatRoughness, mat.clearcoatRoughness != null ? mat.clearcoatRoughness : 0.1);
      gl.uniform1f(u.uSubsurface, mat.subsurface || 0.0);
      gl.uniform1f(u.uSheen, mat.sheen || 0.0);
      gl.uniform1f(u.uAnisotropy, mat.anisotropy || 0.0);
      gl.uniform1f(u.uIOR, mat.ior != null ? mat.ior : 1.5);
      gl.uniform1f(u.uBump, mat.bump || 0.0);
      gl.uniform1f(u.uTint, mat.tint || 0.0);
      gl.uniform1f(u.uReflectivity, mat.reflectivity || 0.0);
      gl.uniform1f(u.uGIEnabled, (this.gi && this.gi.enabled && !node.isEmissive) ? 1.0 : 0.0);
      gl.uniform1f(u.uGIStrength, this.gi ? this.gi.strength : 1.0);
      gl.uniform1f(u.uPostMode, usePost ? 1.0 : 0.0);
      // Fog uniforms — set via renderer.fog = { enabled, density, color, start, end }
      const _fog = this.fog || {};
      gl.uniform1f(u.uFogEnabled, _fog.enabled ? 1.0 : 0.0);
      gl.uniform1f(u.uFogDensity, _fog.density != null ? _fog.density : 0.5);
      gl.uniform3fv(u.uFogColor, _fog.color || [0.55, 0.62, 0.72]);
      gl.uniform1f(u.uFogStart, _fog.start != null ? _fog.start : 10.0);
      gl.uniform1f(u.uFogEnd, _fog.end != null ? _fog.end : 80.0);
      // Node graph material overrides
      const _ng = (mat._nodeGraph && mat._nodeGraph.active) ? mat._nodeGraph : null;
      gl.uniform1f(u.uNodeEnabled, _ng ? 1.0 : 0.0);
      gl.uniform3fv(u.uNodeColor, _ng ? _ng.color : [0,0,0]);
      gl.uniform1f(u.uNodeColorWeight, _ng ? (_ng.colorWeight || 0.0) : 0.0);
      gl.uniform1f(u.uNodeMetalness, _ng ? (_ng.metalness != null ? _ng.metalness : -1.0) : -1.0);
      gl.uniform1f(u.uNodeRoughness, _ng ? (_ng.roughness != null ? _ng.roughness : -1.0) : -1.0);
      gl.uniform1f(u.uNodeEmissive, _ng ? (_ng.emissive != null ? _ng.emissive : -1.0) : -1.0);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.gi ? this.gi.giTarget.tex : this.ssao.blurTarget.tex);
      gl.uniform1i(u.uGIMap, 3);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.shadowMap.depthTexture);
      gl.uniform1i(u.uShadowMap, 1);

      gl.uniform1i(u.uNumPointLights, node.isEmissive ? 0 : numPL);
      gl.uniform3fv(u.uPointPos, plPos);
      gl.uniform3fv(u.uPointColor, plColor);
      gl.uniform1fv(u.uPointIntensity, plIntensity);
      gl.uniform1fv(u.uPointRange, plRange);
      gl.uniform1iv(u.uPointType, plType);
      gl.uniform3fv(u.uPointDir, plDir);
      gl.uniform1fv(u.uPointInnerCos, plInnerCos);
      gl.uniform1fv(u.uPointOuterCos, plOuterCos);
      gl.uniform1fv(u.uPointShadowSoft, plShadowSoft);
      gl.uniform1fv(u.uPointBounce, plBounce);

      gl.uniform1f(u.uAOEnabled, (this.ssao.enabled && !node.isEmissive) ? 1.0 : 0.0);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.ssao.blurTarget.tex);
      gl.uniform1i(u.uAOMap, 2);
      gl.uniform2f(u.uScreenSize, this.canvas.width, this.canvas.height);

      if (mat.texture) {
        gl.uniform1f(u.uHasTexture, 1.0);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, mat.texture);
        gl.uniform1i(u.uTexture, 0);
      } else {
        gl.uniform1f(u.uHasTexture, 0.0);
      }
      // Second texture layer
      if (mat.texture2) {
        gl.uniform1f(u.uHasTexture2, 1.0);
        gl.activeTexture(gl.TEXTURE4);
        gl.bindTexture(gl.TEXTURE_2D, mat.texture2);
        gl.uniform1i(u.uTexture2, 4);
        gl.uniform1f(u.uTexBlend, mat.texBlend || 0.0);
        gl.uniform1f(u.uTexScale2, mat.texScale2 || 1.0);
      } else {
        gl.uniform1f(u.uHasTexture2, 0.0);
        gl.uniform1f(u.uTexBlend, 0.0);
        gl.uniform1f(u.uTexScale2, 1.0);
      }
      // Refraction: provide previous frame's scene color for glass objects
      const isGlass = (mat.opacity != null && mat.opacity < 0.999);
      if (isGlass && this.gi && this.gi.sceneColorTarget) {
        gl.uniform1f(u.uHasSceneColor, 1.0);
        gl.activeTexture(gl.TEXTURE5);
        gl.bindTexture(gl.TEXTURE_2D, this.gi.sceneColorTarget.tex);
        gl.uniform1i(u.uSceneColor, 5);
        gl.uniform2f(u.uScreenSize2, this.canvas.width, this.canvas.height);
        gl.uniform1f(u.uRefractionStrength, mat.refractionStrength != null ? mat.refractionStrength : 1.0);
        gl.uniform1f(u.uRefractionSharp, mat.refractionSharp != null ? mat.refractionSharp : 0.5);
        // Opaque-scene linear depth (gbuffer .w) — lets the refraction
        // sample know how far the surface actually behind the glass is,
        // so it can reject/fade offsets that would otherwise sample
        // "through" nearby geometry (the old bug: refraction had zero
        // awareness of what was behind it, so up close it could sample
        // color from well past an edge, reading as seeing inside the
        // object or a hard cutoff at some fake "draw distance").
        const gbufAvailable = this.ssao && this.ssao.gbufferTarget;
        gl.uniform1f(u.uHasSceneDepth, gbufAvailable ? 1.0 : 0.0);
        if (gbufAvailable) {
          gl.activeTexture(gl.TEXTURE6);
          gl.bindTexture(gl.TEXTURE_2D, this.ssao.gbufferTarget.tex);
          gl.uniform1i(u.uSceneDepthBuf, 6);
        }
      } else {
        gl.uniform1f(u.uHasSceneColor, 0.0);
        gl.uniform1f(u.uRefractionStrength, 0.0);
        gl.uniform1f(u.uRefractionSharp, 0.5);
        gl.uniform1f(u.uHasSceneDepth, 0.0);
      }

      gl.drawElements(gl.TRIANGLES, node.indexCount, node.indexType, 0);
      this.drawCalls++;
      if (mat.doubleSided) { gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK); }
    };

    // Split into opaque and transparent (glass-style) passes. Transparent
    // materials draw after all opaque geometry, back-to-front, with
    // blending on and depth-write off — otherwise glass would either
    // occlude things behind it incorrectly or not blend at all.
    const opaqueNodes = [];
    const transparentNodes = [];
    scene.traverse((node) => {
      if (!(node instanceof Mesh)) return;
      if (node.visible === false) return; // e.g. "Hide Light Bulbs" toggle
      const op = node.material.opacity != null ? node.material.opacity : 1.0;
      if (op < 0.999) transparentNodes.push(node);
      else opaqueNodes.push(node);
    });

    for (const node of opaqueNodes) drawMesh(node);

    // ── Capture opaque scene for refraction ──────────────────────────────────
    // Must happen AFTER all opaque geometry is drawn and BEFORE transparent
    // objects draw, so glass sees the correct full opaque scene behind it.
    // We always do this when glass objects exist — independent of GI toggle.
    if (transparentNodes.length && this.gi && this.gi.sceneColorTarget) {
      this.gi.captureSceneColor(this.canvas.width, this.canvas.height,
        usePost ? this.postfx.hdrTarget.fbo : null);
    }

    if (transparentNodes.length) {
      transparentNodes.sort((a, b) => {
        const pa = a.getWorldPosition(), pb = b.getWorldPosition();
        const da = (pa.x-camPos.x)**2 + (pa.y-camPos.y)**2 + (pa.z-camPos.z)**2;
        const db = (pb.x-camPos.x)**2 + (pb.y-camPos.y)**2 + (pb.z-camPos.z)**2;
        return db - da; // far to near
      });
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      for (const node of transparentNodes) drawMesh(node);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }

    gl.bindVertexArray(null);

    // Point-light glow billboards render here — inside the same HDR target
    // as the rest of the scene, before bloom/composite/FXAA run. Drawing
    // them after postfx.resolve() (as a separate call from the outside)
    // would paste them onto the final, already-tonemapped/gamma-corrected
    // image: they'd never contribute to bloom, and additive blending would
    // happen in sRGB space instead of linear, which is the wrong math.
    if (this.glowRenderer) this.glowRenderer.render(camera, pointLights);

    // Liquid simulator hook: set externally (see the 3D SPH liquid module)
    // to a function that renders the liquid surface into this same HDR
    // target, at this exact point — after opaque/transparent/glow, before
    // GI capture and before bloom/tonemap/FXAA run. Composited here (rather
    // than after render() returns) so the liquid surface actually
    // contributes to bloom and gets tonemapped/graded together with the
    // rest of the scene instead of being pasted on top of the final image.
    if (this.liquidRenderHook) this.liquidRenderHook(camera, usePost ? this.postfx.hdrTarget : null);

    // Transparent image billboards (imported PNGs) — unlit cutout/blend
    // cards, drawn after opaque/glass/liquid so they correctly blend over
    // everything already in the scene, before particles layer on top.
    if (this.imageBillboardRenderHook) this.imageBillboardRenderHook(camera);

    // GPU-instanced particle systems (fire/smoke/rain/snow/sparks/dust/fog)
    // — drawn last of all scene content, into this same HDR target, so
    // additive fire/spark particles correctly contribute to bloom.
    if (this.particleRenderHook) this.particleRenderHook(camera);

    // Grab this frame's final lit canvas as next frame's GI bounce-light source.
    // (Refraction capture happens earlier, before the transparent pass.)
    if (this.gi.enabled) {
      this.gi.captureSceneColor(this.canvas.width, this.canvas.height, usePost ? this.postfx.hdrTarget.fbo : null);
    }

    // --- Post-processing resolve: bloom + filmic composite + FXAA, writing
    // the final image to the visible screen framebuffer. Skipped entirely
    // when post-processing is disabled, in which case the main pass above
    // already wrote tonemapped/gamma-correct color straight to the screen
    // exactly as before.
    if (usePost) {
      // Feed sun screen-space position to the god rays pass each frame.
      // Project the sun "origin" (camera pos + sun direction) into screen space.
      const sunWorldDir = light.getDirection().scale(-1); // direction FROM light
      const camPosVec = camera.getWorldPosition();
      // Place sun at "infinity" along its direction from camera
      const sunFar = camPosVec.clone().add(sunWorldDir.clone().scale(100));
      const vp = new Mat4();
      Mat4.multiply(camera.projectionMatrix, camera.getViewMatrix(), vp);
      const e = vp.e;
      let sx = e[0]*sunFar.x + e[4]*sunFar.y + e[8]*sunFar.z + e[12];
      let sy = e[1]*sunFar.x + e[5]*sunFar.y + e[9]*sunFar.z + e[13];
      let sw = e[3]*sunFar.x + e[7]*sunFar.y + e[11]*sunFar.z + e[15];
      if (Math.abs(sw) > 1e-6) { sx /= sw; sy /= sw; }
      // Convert NDC [-1,1] to UV [0,1]
      this.postfx._sunScreenPos = [sx * 0.5 + 0.5, sy * 0.5 + 0.5];
      this.postfx._sunColor = light.color;
      this.postfx._shadowDepthTex = this.shadowMap.depthTexture;
      this.postfx._ssaoGBuffer = this.ssao.gbufferTarget.tex;
      this.postfx._ssrProjection = camera.projectionMatrix.e;
      this.postfx._ssrTanHalfFov = Math.tan(camera.fov / 2);
      this.postfx._ssrAspect = camera.aspect;

      const now = performance.now() / 1000;
      const dt = Math.min(now - this._lastFrameTime, 0.1);
      this._lastFrameTime = now;
      this.postfx.resolve(dt);
    }
  }
}


/* --------------------------- 7b. FLY CAMERA -------------------------------- */

// Camera controller.
// Desktop: WASD/arrows + mouse drag to look, scroll-wheel to zoom.
// Mobile:  1 finger swipe = orbit (look), 2 fingers = pinch-zoom + pan.
export class FlyCameraControls {
  constructor(camera, domElement) {
    this.camera = camera;
    this.dom = domElement;
    this.moveSpeed = 5.0;
    this.boostMultiplier = 3.0;
    this.lookSpeed = 0.0028;

    this.yaw = -0.52;
    this.pitch = -0.38;
    this._initYawPitchFromCamera();

    this.keys = new Set();

    // Mouse look
    this.mouseDragging = false;
    this.mouseLastX = 0;
    this.mouseLastY = 0;

    // Touch: track all active touches by id
    this._touches = new Map(); // id -> {x, y}

    // Touch IDs claimed by the gizmo — camera must not react to these.
    this.blockLookId = null;
    // Also expose for gizmo touch check
    this._gizmoTouchId = null;

    this._bind();
  }

  _initYawPitchFromCamera() {
    const fwd = this.camera.rotation.rotateVector(new Vec3(0, 0, -1));
    this.yaw = Math.atan2(-fwd.x, -fwd.z);
    this.pitch = Math.asin(Math.max(-1, Math.min(1, fwd.y)));
  }

  _bind() {
    window.addEventListener("keydown", (e) => this.keys.add(e.code));
    window.addEventListener("keyup", (e) => this.keys.delete(e.code));

    // ---- Mouse ----
    this.dom.addEventListener("mousedown", (e) => {
      if (e.button === 0 || e.button === 2) {
        this.mouseDragging = true;
        this.mouseLastX = e.clientX;
        this.mouseLastY = e.clientY;
      }
    });
    window.addEventListener("mousemove", (e) => {
      if (!this.mouseDragging) return;
      const dx = e.clientX - this.mouseLastX;
      const dy = e.clientY - this.mouseLastY;
      this.mouseLastX = e.clientX;
      this.mouseLastY = e.clientY;
      this._applyLook(dx, dy);
    });
    window.addEventListener("mouseup", () => { this.mouseDragging = false; });
    this.dom.addEventListener("contextmenu", (e) => e.preventDefault());

    // Scroll-to-zoom
    this.dom.addEventListener("wheel", (e) => {
      e.preventDefault();
      const forward = this.camera.rotation.rotateVector(new Vec3(0, 0, -1));
      this.camera.position.add(forward.clone().scale(-e.deltaY * 0.015));
    }, { passive: false });

    // ---- Touch ----
    this.dom.addEventListener("touchstart", (e) => {
      for (const t of e.changedTouches) {
        this._touches.set(t.identifier, { x: t.clientX, y: t.clientY });
      }
    }, { passive: true });

    this.dom.addEventListener("touchmove", (e) => {
      const prev = new Map(this._touches);
      for (const t of e.changedTouches) {
        this._touches.set(t.identifier, { x: t.clientX, y: t.clientY });
      }
      // Only use touches that aren't claimed by the gizmo
      const gizmoId = this.blockLookId ?? -1;
      const ids = [...this._touches.keys()].filter(id => id !== gizmoId);

      if (ids.length === 1) {
        const id = ids[0];
        const cur = this._touches.get(id), old = prev.get(id);
        if (old) this._applyLook(cur.x - old.x, cur.y - old.y);
      } else if (ids.length >= 2) {
        const [id0, id1] = ids;
        const cur0 = this._touches.get(id0), cur1 = this._touches.get(id1);
        const old0 = prev.get(id0), old1 = prev.get(id1);
        if (!old0 || !old1) return;
        // Pinch → zoom
        const prevDist = Math.hypot(old1.x-old0.x, old1.y-old0.y);
        const curDist  = Math.hypot(cur1.x-cur0.x, cur1.y-cur0.y);
        const forward = this.camera.rotation.rotateVector(new Vec3(0,0,-1));
        this.camera.position.add(forward.clone().scale((curDist - prevDist) * 0.04));
        // Centroid → pan
        const pcx = (old0.x+old1.x)/2, pcy = (old0.y+old1.y)/2;
        const ccx = (cur0.x+cur1.x)/2, ccy = (cur0.y+cur1.y)/2;
        const right = this.camera.rotation.rotateVector(new Vec3(1,0,0));
        const up    = this.camera.rotation.rotateVector(new Vec3(0,1,0));
        this.camera.position.add(right.clone().scale(-(ccx-pcx)*0.012));
        this.camera.position.add(up.clone().scale((ccy-pcy)*0.012));
      }
    }, { passive: true });

    const onTouchEnd = (e) => {
      for (const t of e.changedTouches) this._touches.delete(t.identifier);
    };
    this.dom.addEventListener("touchend", onTouchEnd, { passive: true });
    this.dom.addEventListener("touchcancel", onTouchEnd, { passive: true });
  }

  _applyLook(dx, dy) {
    this.yaw -= dx * this.lookSpeed;
    this.pitch -= dy * this.lookSpeed;
    const limit = Math.PI / 2 - 0.01;
    this.pitch = Math.max(-limit, Math.min(limit, this.pitch));
  }

  isTyping() {
    const el = document.activeElement;
    return el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA");
  }

  update(dt) {
    const yawQ = new Quat().setFromAxisAngle(new Vec3(0, 1, 0), this.yaw);
    const pitchQ = new Quat().setFromAxisAngle(new Vec3(1, 0, 0), this.pitch);
    this.camera.rotation.copy(yawQ).multiply(pitchQ);

    if (this.isTyping()) return;

    const forward = this.camera.rotation.rotateVector(new Vec3(0, 0, -1));
    const right = this.camera.rotation.rotateVector(new Vec3(1, 0, 0));
    const up = new Vec3(0, 1, 0);

    const boosting = this.keys.has("ShiftLeft") || this.keys.has("ShiftRight");
    const speed = this.moveSpeed * (boosting ? this.boostMultiplier : 1) * dt;

    const move = new Vec3(0, 0, 0);
    if (this.keys.has("KeyW") || this.keys.has("ArrowUp")) move.add(forward);
    if (this.keys.has("KeyS") || this.keys.has("ArrowDown")) move.sub(forward);
    if (this.keys.has("KeyD") || this.keys.has("ArrowRight")) move.add(right);
    if (this.keys.has("KeyA") || this.keys.has("ArrowLeft")) move.sub(right);
    if (this.keys.has("KeyE") || this.keys.has("Space")) move.add(up);
    if (this.keys.has("KeyQ") || this.keys.has("ControlLeft")) move.sub(up);

    if (move.length() > 1e-6) {
      move.normalize().scale(speed);
      this.camera.position.add(move);
    }
  }
}



