// Mint3D — scenegraph.js
// Object3D base + Camera and light types.

import { Vec3, Mat4, Quat } from "./math.js";

export class Object3D {
  constructor() {
    this.id = _nextObjectId++;
    this.name = "";
    this.position = new Vec3(0, 0, 0);
    this.rotation = new Quat();
    this.scale = new Vec3(1, 1, 1);
    // Editable pivot point: an offset in this object's own LOCAL space (i.e.
    // before its rotation/scale are applied) from its origin. Lets the
    // transform gizmo be placed somewhere other than the object's actual
    // transform origin — e.g. the base of a model rather than its center —
    // without changing the object's actual position/rotation values.
    this.pivotOffset = new Vec3(0, 0, 0);

    this.parent = null;
    this.children = [];

    // When false, this node is skipped entirely by the main render pass —
    // used by the light-marker "Hide Light Bulbs" toggle and available for
    // any future per-object show/hide need. Does not affect physics,
    // picking, or any other system; purely a draw-time skip.
    this.visible = true;

    this.localMatrix = new Mat4();
    this.worldMatrix = new Mat4();
    this.matrixDirty = true;
  }

  add(child) {
    if (child.parent) child.parent.remove(child);
    child.parent = this;
    this.children.push(child);
    return this;
  }

  remove(child) {
    const i = this.children.indexOf(child);
    if (i >= 0) this.children.splice(i, 1);
    child.parent = null;
    return this;
  }

  // Recomputes local + world matrices for this node and all descendants.
  updateWorldMatrix(parentWorld) {
    this.localMatrix.compose(this.position, this.rotation, this.scale);
    if (parentWorld) {
      Mat4.multiply(parentWorld, this.localMatrix, this.worldMatrix);
    } else {
      this.worldMatrix.copy(this.localMatrix);
    }
    for (const child of this.children) child.updateWorldMatrix(this.worldMatrix);
  }

  traverse(fn) {
    fn(this);
    for (const child of this.children) child.traverse(fn);
  }

  getWorldPosition(out = new Vec3()) {
    return out.set(this.worldMatrix.e[12], this.worldMatrix.e[13], this.worldMatrix.e[14]);
  }

  // World-space point the transform gizmo should be drawn at and operate
  // around: the object's world position, shifted by its pivotOffset rotated
  // (and scaled) into world space — so the pivot marker stays glued to the
  // same spot on the mesh as the object turns, rather than sliding off it.
  getGizmoOrigin(out = new Vec3()) {
    const wp = this.getWorldPosition();
    const off = this.pivotOffset;
    if (off.x === 0 && off.y === 0 && off.z === 0) return out.copy(wp);
    const scaled = new Vec3(off.x * this.scale.x, off.y * this.scale.y, off.z * this.scale.z);
    const rotated = this.rotation.rotateVector(scaled);
    return out.copy(wp).add(rotated);
  }
}

export class Camera extends Object3D {
  constructor(fovDeg = 60, aspect = 1, near = 0.1, far = 100) {
    super();
    this.fov = fovDeg * Math.PI / 180;
    this.aspect = aspect;
    this.near = near;
    this.far = far;
    this.projectionMatrix = new Mat4();
    this.updateProjection();
  }

  updateProjection() {
    this.projectionMatrix = Mat4.perspective(this.fov, this.aspect, this.near, this.far);
  }

  // View matrix = inverse of camera's world matrix.
  getViewMatrix() {
    return Mat4.invert(this.worldMatrix);
  }
}

export class DirectionalLight extends Object3D {
  constructor(color = [1, 1, 1], intensity = 1) {
    super();
    this.color = color;
    this.intensity = intensity;
    // Light points along -Z of its own local transform, like a "sun" facing forward.
  }
  getDirection() {
    // Direction is just the rotated default forward (0,0,-1).
    return this.rotation.rotateVector(new Vec3(0, 0, -1)).normalize();
  }
}

// A selectable proxy for the volumetric cloud layer. The clouds themselves
// are a raymarched skybox shader effect (not real geometry), but this
// Object3D stand-in lets the layer be treated like any other scene object:
// it shows up in the outliner, can be clicked to select, and its Y position
// (driven by the gizmo or the Clouds panel's Altitude slider — kept in
// sync both ways) IS the cloud layer's altitude, so dragging it up/down
// moves the clouds and lets the camera fly above or below them.
export class CloudLayer extends Object3D {
  constructor() {
    super();
    this.isCloudLayer = true;
    this._name = "Cloud Layer";
  }
}

// A selectable proxy for the animated water plane surface (see
// ensureWaterPlane/setWaterPlaneHeight). The water plane is a real Mesh
// already, but exposing this flag keeps the same code path used for
// other special object types (icon, sel-info fields, delete handling)
// simple to check via `.isWaterPlane` alongside `_isLiquidSurface`.

// A point light: emits from a world position in all directions, falling off
// with distance. Used for user-placed accent / fill lights in the scene.
export class PointLight extends Object3D {
  constructor(color = [1, 1, 1], intensity = 2, range = 12) {
    super();
    this.color = color;
    this.intensity = intensity;
    this.range = range;     // distance at which falloff reaches ~0
    this.isPointLight = true;
    this._name = "Point Light";
    this.lightType = 0;     // 0 = omni point, 1 = spotlight
    this.innerAngle = 20;   // spotlight inner cone angle (degrees)
    this.outerAngle = 40;   // spotlight outer cone angle (degrees)
    this.shadowSoft = 0.5;  // shadow softness (0 = hard, 1 = very soft)
    this.bounce = 0.0;      // indirect bounce fill amount
    this.temperature = 0;   // color temperature offset (K, 0=neutral, -5000=warm, 5000=cool)
    this.flickerAmount = 0; // 0=steady, 1=heavy flicker
    this.flickerSpeed = 8;  // flicker Hz
    this._baseIntensity = intensity; // cache for flicker
    this._flickerPhase = Math.random() * 100;
    this.castGodrays = false; // volumetric light rays for this point light
  }

  // Returns the direction this spotlight is pointing, based on its rotation.
  // Spotlights point along -Y by default (same convention as the sun).
  getDirection() {
    return this.rotation.rotateVector(new Vec3(0, -1, 0)).normalize();
  }
}


/* ----------------------------- 3. GEOMETRY -------------------------------- */

