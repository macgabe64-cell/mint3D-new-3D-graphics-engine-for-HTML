// Mint3D — misc.js
// Clock (frame delta-time helper) and HitboxRenderer (debug wireframe collider draw).

import { Vec3, Mat4 } from "./math.js";

export class Clock {
  constructor() {
    this.last = performance.now();
    this.elapsed = 0;
  }
  tick() {
    const now = performance.now();
    const dt = (now - this.last) / 1000;
    this.last = now;
    this.elapsed += dt;
    return dt;
  }
}


/* =========================================================================
   8. DEMO SCENE — free-fly camera, 10+ varied objects, selection + gizmo,
   OBJ import, and a sample animation clip. Tell me what to build next.
   ========================================================================= */

// ─── Hitbox (collider wireframe) overlay ───────────────────────────────────
// Draws a wireframe outline of every RigidBody's actual collision shape
// (sphere/capsule/cylinder/OBB/convex hull) — not the visual mesh — so you
// can see exactly what the physics solver thinks each object's shape is.
// Invaluable for building simulated scenes: a visual mesh (e.g. an imported
// prop) can be much bigger/smaller than the convex hull actually used for
// collision, and this makes that mismatch obvious at a glance instead of
// discovering it via objects clipping through each other or floating on
// invisible collision padding.
const HITBOX_VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPosition;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
void main() {
  gl_Position = uProjection * uView * uModel * vec4(aPosition, 1.0);
}
`;
const HITBOX_FRAG_SRC = `#version 300 es
precision highp float;
uniform vec3 uColor;
uniform float uAlpha;
out vec4 outColor;
void main() { outColor = vec4(uColor, uAlpha); }
`;

export class HitboxRenderer {
  constructor(gl) {
    this.gl = gl;
    this.enabled = false;
    this.program = Material.compile(gl, HITBOX_VERT_SRC, HITBOX_FRAG_SRC);
    this.uniforms = Material.cacheUniforms(gl, this.program, ["uModel", "uView", "uProjection", "uColor", "uAlpha"]);

    // Unit-sized line geometry per collider shape, built once and reused
    // for every body via the model matrix (translate/rotate/non-uniform
    // scale to the body's actual extents at draw time).
    this._unitBox = this._buildLineBuffer(this._boxLines(1, 1, 1));
    this._unitSphere = this._buildLineBuffer(this._sphereLines(1, 12));
    this._unitCylinder = this._buildLineBuffer(this._cylinderLines(1, 1, 16));
    this._unitCapsule = this._buildLineBuffer(this._capsuleLines(1, 1, 12));
    // Convex-hull edges vary per-body (arbitrary point sets), so those are
    // built lazily and cached on the collider itself the first time it's
    // drawn (invalidated only if the point count changes, which it won't
    // for a given mesh/collider instance).
  }

  _buildLineBuffer(positions) {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(positions), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    return { vao, count: positions.length / 3 };
  }

  // 12 edges of a unit half-extent box, centered at origin.
  _boxLines(hx, hy, hz) {
    const c = [
      [-hx,-hy,-hz],[hx,-hy,-hz],[hx,hy,-hz],[-hx,hy,-hz],
      [-hx,-hy, hz],[hx,-hy, hz],[hx,hy, hz],[-hx,hy, hz],
    ];
    const edges = [[0,1],[1,2],[2,3],[3,0], [4,5],[5,6],[6,7],[7,4], [0,4],[1,5],[2,6],[3,7]];
    const out = [];
    for (const [a,b] of edges) out.push(...c[a], ...c[b]);
    return out;
  }

  // Three orthogonal great-circle rings approximating a sphere wireframe.
  _sphereLines(r, segs) {
    const out = [];
    const ring = (axis) => {
      for (let i = 0; i < segs; i++) {
        const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
        const p0 = this._ringPoint(axis, r, a0), p1 = this._ringPoint(axis, r, a1);
        out.push(...p0, ...p1);
      }
    };
    ring('x'); ring('y'); ring('z');
    return out;
  }
  _ringPoint(axis, r, a) {
    const c = Math.cos(a) * r, s = Math.sin(a) * r;
    if (axis === 'x') return [0, c, s];
    if (axis === 'y') return [c, 0, s];
    return [c, s, 0];
  }

  // Cylinder: two circular caps (top/bottom at +/- halfH) plus vertical struts.
  _cylinderLines(r, halfH, segs) {
    const out = [];
    const capRing = (y) => {
      for (let i = 0; i < segs; i++) {
        const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
        out.push(Math.cos(a0)*r, y, Math.sin(a0)*r, Math.cos(a1)*r, y, Math.sin(a1)*r);
      }
    };
    capRing(halfH); capRing(-halfH);
    const struts = 4;
    for (let i = 0; i < struts; i++) {
      const a = (i / struts) * Math.PI * 2;
      out.push(Math.cos(a)*r, halfH, Math.sin(a)*r, Math.cos(a)*r, -halfH, Math.sin(a)*r);
    }
    return out;
  }

  // Capsule: cylindrical mid-section rings/struts plus two hemisphere caps
  // approximated with a few arcs, so it reads as rounded rather than boxy.
  _capsuleLines(r, halfH, segs) {
    const out = [];
    const capRing = (y) => {
      for (let i = 0; i < segs; i++) {
        const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
        out.push(Math.cos(a0)*r, y, Math.sin(a0)*r, Math.cos(a1)*r, y, Math.sin(a1)*r);
      }
    };
    capRing(halfH); capRing(-halfH);
    const struts = 4;
    for (let i = 0; i < struts; i++) {
      const a = (i / struts) * Math.PI * 2;
      out.push(Math.cos(a)*r, halfH, Math.sin(a)*r, Math.cos(a)*r, -halfH, Math.sin(a)*r);
    }
    // Hemisphere arcs (top and bottom), two perpendicular vertical half-circles each.
    const arcSegs = Math.max(4, Math.floor(segs / 2));
    const hemiArc = (centerY, sign, axis) => {
      for (let i = 0; i < arcSegs; i++) {
        const a0 = (i / arcSegs) * Math.PI, a1 = ((i + 1) / arcSegs) * Math.PI;
        const p0 = axis === 'x' ? [Math.cos(a0)*r, centerY + sign*Math.sin(a0)*r, 0] : [0, centerY + sign*Math.sin(a0)*r, Math.cos(a0)*r];
        const p1 = axis === 'x' ? [Math.cos(a1)*r, centerY + sign*Math.sin(a1)*r, 0] : [0, centerY + sign*Math.sin(a1)*r, Math.cos(a1)*r];
        out.push(...p0, ...p1);
      }
    };
    hemiArc(halfH, 1, 'x'); hemiArc(halfH, 1, 'z');
    hemiArc(-halfH, -1, 'x'); hemiArc(-halfH, -1, 'z');
    return out;
  }

  // Convex hull: draw a line to every other point sampled — not the true
  // hull edges (which we don't compute), but dense enough with the ~64
  // sampled points already used for collision to clearly outline the shape.
  _convexHullBuffer(collider) {
    if (collider._hitboxBuf && collider._hitboxBuf._ptCount === collider.pts.length) return collider._hitboxBuf;
    const pts = collider.pts;
    const out = [];
    // Nearest-neighbor-ish chain: connect each point to the next few by
    // index (cheap, and since pts were sampled in mesh order this traces
    // the surface reasonably well) rather than an O(n^2) full mesh.
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i];
      for (let k = 1; k <= 2; k++) {
        const b = pts[(i + k) % pts.length];
        out.push(a.x, a.y, a.z, b.x, b.y, b.z);
      }
    }
    const buf = this._buildLineBuffer(out);
    buf._ptCount = pts.length;
    collider._hitboxBuf = buf;
    return buf;
  }

  render(bodies, camera) {
    if (!this.enabled || !bodies || !bodies.length) return;
    const gl = this.gl;
    gl.useProgram(this.program);
    const u = this.uniforms;
    gl.uniformMatrix4fv(u.uView, false, camera.getViewMatrix().e);
    gl.uniformMatrix4fv(u.uProjection, false, camera.projectionMatrix.e);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.lineWidth(1);

    for (const body of bodies) {
      const c = body.collider;
      if (!c) continue;
      // Color-code by role so it's easy to read a scene at a glance:
      // green = active dynamic collider, cyan = static/kinematic collider,
      // dim red = collision disabled on this body (still simulates, but
      // never collides — exactly the state that's easy to forget about).
      let color = [0.35, 0.95, 0.4];
      if (!body.collisionEnabled) color = [0.9, 0.25, 0.25];
      else if (body.type !== 'dynamic') color = [0.3, 0.75, 0.95];
      gl.uniform3fv(u.uColor, color);
      gl.uniform1f(u.uAlpha, body.collisionEnabled ? 0.9 : 0.5);

      const pos = colliderCenterWorld(body), rot = body.rotation, s = body.mesh ? body.mesh.scale : new Vec3(1,1,1);
      let buf, model;
      if (c.type === 'sphere') {
        buf = this._unitSphere;
        model = new Mat4().compose(pos, rot, new Vec3(c.radius, c.radius, c.radius));
      } else if (c.type === 'cylinder') {
        buf = this._unitCylinder;
        model = new Mat4().compose(pos, rot, new Vec3(c.radius, c.halfH, c.radius));
      } else if (c.type === 'capsule') {
        buf = this._unitCapsule;
        model = new Mat4().compose(pos, rot, new Vec3(c.radius, c.halfH, c.radius));
      } else if (c.type === 'convex') {
        buf = this._convexHullBuffer(c);
        model = new Mat4().compose(body.position, rot, new Vec3(1, 1, 1));
      } else { // obb
        buf = this._unitBox;
        model = new Mat4().compose(pos, rot, new Vec3(c.h.x, c.h.y, c.h.z));
      }
      gl.uniformMatrix4fv(u.uModel, false, model.e);
      gl.bindVertexArray(buf.vao);
      gl.drawArrays(gl.LINES, 0, buf.count);
    }

    gl.bindVertexArray(null);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
  }
}

