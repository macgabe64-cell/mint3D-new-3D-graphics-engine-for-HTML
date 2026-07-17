// Mint3D — gizmo.js
// TransformGizmo: interactive move/rotate/scale/pivot handles for editor-style tools.

import { Vec3, Mat4, Quat } from "./math.js";
import { Material } from "./mesh.js";

// An unlit, vertex-colored shader used only for gizmo handles (no lighting
// math needed — handles should read as flat, saturated axis colors).
const GIZMO_VERTEX_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPosition;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
void main() {
  gl_Position = uProjection * uView * uModel * vec4(aPosition, 1.0);
}
`;
const GIZMO_FRAGMENT_SRC = `#version 300 es
precision highp float;
uniform vec3 uColor;
uniform float uAlpha;
out vec4 outColor;
void main() { outColor = vec4(uColor, uAlpha); }
`;
export class GizmoMaterial {
  constructor(gl) {
    this.program = Material.compile(gl, GIZMO_VERTEX_SRC, GIZMO_FRAGMENT_SRC);
    this.uniforms = Material.cacheUniforms(gl, this.program, ["uModel", "uView", "uProjection", "uColor", "uAlpha"]);
  }
}

// Builds a thin cylinder ("arrow shaft") along +Y so it can be rotated to lie
// on any axis, used for both the translate-arrows and rotate-rings' tubes.
export function buildAxisGeometry(gl) {
  return {
    shaft: new Mesh(gl, Geometry.cylinder(0.035, 0.035, 1, 8), null),
    head: new Mesh(gl, Geometry.cone(0.1, 0.28, 10), null),
    box: new Mesh(gl, Geometry.cube(0.14), null),
    ring: new Mesh(gl, Geometry.torus(0.6, 0.022, 8, 32), null),
  };
}

const AXES = [
  { name: "x", color: [0.92, 0.27, 0.27], dir: new Vec3(1, 0, 0) },
  { name: "y", color: [0.32, 0.85, 0.36], dir: new Vec3(0, 1, 0) },
  { name: "z", color: [0.27, 0.5, 0.95], dir: new Vec3(0, 0, 1) },
];

// A from-scratch transform gizmo modeled on the role Three.js's
// TransformControls plays: translate / rotate / scale handles attached to a
// selected object, with mouse-drag interaction resolved in screen space.
export class TransformGizmo {
  constructor(gl, renderer, camera, domElement) {
    this.gl = gl;
    this.renderer = renderer;
    this.camera = camera;
    this.dom = domElement;
    this.mode = "translate"; // 'translate' | 'rotate' | 'scale'
    this.target = null;
    this.size = 1.0; // world-space scale, kept constant on screen via distance compensation

    this.material = new GizmoMaterial(gl);
    this.geo = buildAxisGeometry(gl);

    this.activeAxis = null; // 'x' | 'y' | 'z' while dragging
    this.dragStart = null;  // { mouse: {x,y}, objectPos, objectRot, objectScale }

    this._bindEvents();
  }

  attach(object) { this.target = object; }
  detach() { this.target = null; this.activeAxis = null; }
  setMode(mode) { this.mode = mode; }

  // Single source of truth for "where the gizmo is drawn and operates from".
  // Normally this is the object's pivot point (world position shifted by its
  // editable pivotOffset). Falls back to plain world position for any
  // target that doesn't implement getGizmoOrigin (shouldn't happen for
  // Object3D/ImportGroupProxy, but kept defensive).
  _gizmoCenter() {
    if (!this.target) return new Vec3();
    return this.target.getGizmoOrigin ? this.target.getGizmoOrigin() : this.target.getWorldPosition();
  }
  // World-space direction a gizmo axis should point/operate along. For a
  // regular object this is the axis rotated by the object's OWN rotation,
  // so the gizmo is LOCAL: the "forward" arrow always points the way the
  // object currently faces, and dragging it always moves the object
  // forward relative to that facing — never inverted or axis-swapped the
  // way a fixed world-axis gizmo gets once you rotate the object past 90°.
  // For unrotated objects local == world, so this changes nothing in the
  // common case. Bones are excluded: their pose/edit handlers already do
  // their own bone-local math and expect plain world axes here, so
  // routing them through a rotated frame would break bone editing.
  _gizmoAxisDir(axisInfo) {
    const t = this.target;
    if (!t || t instanceof Bone || !t.rotation) return axisInfo.dir;
    return t.rotation.rotateVector(axisInfo.dir).normalize();
  }

  // Called once a transform drag ends. Compares the object's pose against
  // the snapshot taken at drag-start; if anything actually moved, pushes
  // a single undo entry covering the whole drag (not one per mouse-move
  // event), so undo steps back through whole gestures rather than tiny
  // sub-pixel deltas.
  _commitDragUndo() {
    const target = this.target;
    const before = this.dragStart;

    // Bones don't fit the generic position/rotation/scale undo shape above:
    // manual-rig bones store their "moved" state in restHead/restTail (set
    // by _dragBoneTranslate) rather than position, and any change needs FK
    // + bindings re-run after undo/redo, not just a value copy.
    if (target instanceof Bone) {
      this._commitBoneDragUndo(target, before);
      return;
    }

    const vecEq = (a, b) => a.x === b.x && a.y === b.y && a.z === b.z;
    const quatEq = (a, b) => a.x === b.x && a.y === b.y && a.z === b.z && a.w === b.w;
    const posChanged = !vecEq(before.pos, target.position);
    const rotChanged = !quatEq(before.rot, target.rotation);
    const scaleChanged = !vecEq(before.scale, target.scale);
    const pivotChanged = before.pivot && target.pivotOffset && !vecEq(before.pivot, target.pivotOffset);
    if (!posChanged && !rotChanged && !scaleChanged && !pivotChanged) return;

    const afterPos = target.position.clone();
    const afterRot = target.rotation.clone();
    const afterScale = target.scale.clone();
    const afterPivot = (target.pivotOffset || new Vec3()).clone();
    const beforePos = before.pos.clone();
    const beforeRot = before.rot.clone();
    const beforeScale = before.scale.clone();
    const beforePivot = (before.pivot || new Vec3()).clone();

    const isGroup = !!target._isGroupProxy;
    const beforeMemberPos = isGroup ? before._memberPositions.map(p => p.clone()) : null;
    const beforeMemberRot = isGroup ? before._memberRotations.map(r => r.clone()) : null;
    const beforeMemberScale = isGroup && before._memberScales ? before._memberScales.map(s => s.clone()) : null;
    const afterMemberPos = isGroup ? target._members.map(m => m.position.clone()) : null;
    const afterMemberRot = isGroup ? target._members.map(m => m.rotation.clone()) : null;
    const afterMemberScale = isGroup ? target._members.map(m => m.scale.clone()) : null;

    const applyPose = (pos, rot, scale, pivot, memberPos, memberRot, memberScale) => {
      target.position.copy(pos);
      target.rotation.copy(rot);
      target.scale.copy(scale);
      if (target.pivotOffset) target.pivotOffset.copy(pivot);
      if (isGroup && memberPos && memberRot) {
        target._members.forEach((m, i) => {
          m.position.copy(memberPos[i]);
          m.rotation.copy(memberRot[i]);
          if (memberScale && memberScale[i]) m.scale.copy(memberScale[i]);
        });
      }
    };

    History.push({
      undo: () => applyPose(beforePos, beforeRot, beforeScale, beforePivot, beforeMemberPos, beforeMemberRot, beforeMemberScale),
      redo: () => applyPose(afterPos, afterRot, afterScale, afterPivot, afterMemberPos, afterMemberRot, afterMemberScale),
    });
  }

  // Bone-specific undo: snapshots whichever of {localRot} (pose/rotate) or
  // {restHead/restTail per descendant} (edit/translate) actually changed,
  // and re-runs FK + bindings on undo/redo so the visible pose/shape and
  // any bound props stay in sync with the restored state.
  _commitBoneDragUndo(bone, before) {
    const afterRot = bone.localRot.clone();
    const beforeRot = before.rot.clone();
    const rotChanged = afterRot.x !== beforeRot.x || afterRot.y !== beforeRot.y || afterRot.z !== beforeRot.z || afterRot.w !== beforeRot.w;

    // Three distinct kinds of rest-pose edits a bone drag can produce,
    // each tracked by its own snapshot map set at drag-start:
    //  - _boneRestSnapshot: rigid whole-subtree shift (root bone move,
    //    OR a child bone's own rigidly-attached descendants during a
    //    localHeadOffset move)
    //  - _boneHeadOffsetSnapshot: a single Vec3 — the dragged child
    //    bone's own localHeadOffset before the drag
    //  - _boneRotRestSnapshot: Edit-mode rotate-bake — restTail (and any
    //    rigid descendants' restHead/restTail) reshaped to face the new
    //    direction, with localRot reset to identity
    const restSnap = before._boneRestSnapshot;
    const headOffsetSnap = before._boneHeadOffsetSnapshot;
    const rotRestSnap = before._boneRotRestSnapshot;
    const afterLocalPos = bone.isImported ? bone.localPos.clone() : null;
    const beforeLocalPos = bone.isImported ? before.pos.clone() : null;
    const localPosChanged = bone.isImported && !(afterLocalPos.x === beforeLocalPos.x && afterLocalPos.y === beforeLocalPos.y && afterLocalPos.z === beforeLocalPos.z);

    if (!rotChanged && !restSnap && !headOffsetSnap && !rotRestSnap && !localPosChanged) return;

    const afterRest = restSnap ? new Map([...restSnap.keys()].map(b => [b, { head: b.restHead.clone(), tail: b.restTail.clone() }])) : null;
    const afterHeadOffset = headOffsetSnap ? bone.localHeadOffset.clone() : null;
    const afterRotRest = rotRestSnap ? new Map([...rotRestSnap.keys()].map(b => [b, { head: b.restHead.clone(), tail: b.restTail.clone() }])) : null;
    const afterRotLocalRot = rotRestSnap ? bone.localRot.clone() : null; // baked to identity by the drag
    const beforeRotLocalRot = rotRestSnap ? beforeRot : null;
    const refresh = () => {
      if (bone.isImported) reskinMeshesForSkeleton(bone.skeleton);
      else skeletonSystem._forwardKinematics();
      for (const b of skeletonSystem.bones) b.applyBindings();
      for (const b of importedBones) b.applyBindings();
    };

    History.push({
      undo: () => {
        if (rotChanged && !rotRestSnap) bone.localRot.copy(beforeRot);
        if (localPosChanged) bone.localPos.copy(beforeLocalPos);
        if (restSnap) for (const [b, rest] of restSnap) { b.restHead.copy(rest.head); b.restTail.copy(rest.tail); }
        if (headOffsetSnap) bone.localHeadOffset.copy(headOffsetSnap);
        if (rotRestSnap) {
          for (const [b, rest] of rotRestSnap) { b.restHead.copy(rest.head); b.restTail.copy(rest.tail); }
          bone.localRot.copy(beforeRotLocalRot);
        }
        refresh();
      },
      redo: () => {
        if (rotChanged && !rotRestSnap) bone.localRot.copy(afterRot);
        if (localPosChanged) bone.localPos.copy(afterLocalPos);
        if (afterRest) for (const [b, rest] of afterRest) { b.restHead.copy(rest.head); b.restTail.copy(rest.tail); }
        if (afterHeadOffset) bone.localHeadOffset.copy(afterHeadOffset);
        if (afterRotRest) {
          for (const [b, rest] of afterRotRest) { b.restHead.copy(rest.head); b.restTail.copy(rest.tail); }
          bone.localRot.copy(afterRotLocalRot);
        }
        refresh();
      },
    });
  }


  _bindEvents() {
    // ---- Mouse ----
    this.dom.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || !this.target) return;
      const axis = this._pickAxis(e.clientX, e.clientY);
      if (axis) {
        e.stopPropagation();
        this.activeAxis = axis;
        this.dragStart = {
          mouseX: e.clientX, mouseY: e.clientY,
          pos: this.target.position.clone(),
          rot: this.target.rotation.clone(),
          scale: this.target.scale.clone(),
          pivot: (this.target.pivotOffset || new Vec3()).clone(),
        };
        this.dragStart._screenAxis = this._computeScreenAxisDir(axis);
        if (this.target._isGroupProxy) {
          this.dragStart._memberPositions = this.target._members.map(m => m.position.clone());
          this.dragStart._memberRotations = this.target._members.map(m => m.rotation.clone());
          this.dragStart._memberScales = this.target._members.map(m => m.scale.clone());
        }
      }
    }, true);

    window.addEventListener("mousemove", (e) => {
      if (!this.activeAxis || !this.target) return;
      this._drag(e.clientX, e.clientY);
    });

    window.addEventListener("mouseup", () => {
      if (this.activeAxis && this.target && this.dragStart) this._commitDragUndo();
      if (this.target && this.target._physBody) this.target._physBody._lastDragTime = null;
      this.activeAxis = null;
      this.dragStart = null;
    });

    // ---- Touch ----
    this._gizmoTouchId = null;

    this.dom.addEventListener("touchstart", (e) => {
      if (!this.target || this._gizmoTouchId !== null) return;
      for (const t of e.changedTouches) {
        const axis = this._pickAxis(t.clientX, t.clientY);
        if (axis) {
          e.stopPropagation();
          this._gizmoTouchId = t.identifier;
          this.activeAxis = axis;
          this.dragStart = {
            mouseX: t.clientX, mouseY: t.clientY,
            pos: this.target.position.clone(),
            rot: this.target.rotation.clone(),
            scale: this.target.scale.clone(),
            pivot: (this.target.pivotOffset || new Vec3()).clone(),
          };
          this.dragStart._screenAxis = this._computeScreenAxisDir(axis);
          if (this.target._isGroupProxy) {
            this.dragStart._memberPositions = this.target._members.map(m => m.position.clone());
            this.dragStart._memberRotations = this.target._members.map(m => m.rotation.clone());
            this.dragStart._memberScales = this.target._members.map(m => m.scale.clone());
          }
          // Tell the camera not to use this touch for look
          if (this._flyControls) this._flyControls.blockLookId = t.identifier;
          break;
        }
      }
    }, true); // capture so we beat the camera

    this.dom.addEventListener("touchmove", (e) => {
      if (!this.activeAxis || !this.target || this._gizmoTouchId === null) return;
      for (const t of e.changedTouches) {
        if (t.identifier === this._gizmoTouchId) {
          this._drag(t.clientX, t.clientY);
          break;
        }
      }
    }, { passive: true });

    const onTouchEnd = (e) => {
      for (const t of e.changedTouches) {
        if (t.identifier === this._gizmoTouchId) {
          if (this.activeAxis && this.target && this.dragStart) this._commitDragUndo();
          this._gizmoTouchId = null;
          this.activeAxis = null;
          this.dragStart = null;
          if (this._flyControls) this._flyControls.blockLookId = null;
        }
      }
    };
    this.dom.addEventListener("touchend", onTouchEnd, { passive: true });
    this.dom.addEventListener("touchcancel", onTouchEnd, { passive: true });
  }

  // Projects a world point to normalized screen pixel coordinates.
  _worldToScreen(worldPos) {
    const view = this.camera.getViewMatrix();
    const vp = Mat4.multiply(this.camera.projectionMatrix, view);
    const e = vp.e;
    const x = worldPos.x, y = worldPos.y, z = worldPos.z;
    const cx = e[0]*x + e[4]*y + e[8]*z + e[12];
    const cy = e[1]*x + e[5]*y + e[9]*z + e[13];
    const cw = e[3]*x + e[7]*y + e[11]*z + e[15];
    const cz = e[2]*x + e[6]*y + e[10]*z + e[14];
    if (Math.abs(cw) < 1e-8) return null;
    const ndcX = cx / cw, ndcY = cy / cw;
    const rect = this.dom.getBoundingClientRect();
    return {
      x: rect.left + (ndcX * 0.5 + 0.5) * rect.width,
      y: rect.top + (1 - (ndcY * 0.5 + 0.5)) * rect.height,
      depth: cz / cw,
    };
  }

  // Picks which axis handle (if any) is near the mouse, by comparing screen
  // distance from the object's center along each axis's screen-projected direction.
  // Used for translate/scale, where the handle really is a straight shaft.
  _pickAxis(mouseX, mouseY) {
    if (!this.target) return null;
    if (this.mode === "rotate") return this._pickRing(mouseX, mouseY);

    const center = this._gizmoCenter();
    const centerScreen = this._worldToScreen(center);
    if (!centerScreen) return null;

    const gizmoScale = this._gizmoScreenScale();
    const dpr = window.devicePixelRatio || 1;
    let best = null, bestDist = 44 / dpr; // pixel hit-test radius (generous for touch, DPR-corrected)

    for (const axis of AXES) {
      const tip = center.clone().add(this._gizmoAxisDir(axis).scale(gizmoScale.world * 1.1));
      const tipScreen = this._worldToScreen(tip);
      if (!tipScreen) continue;

      // distance from mouse to the segment [centerScreen, tipScreen]
      const dist = TransformGizmo._pointToSegmentDist(
        mouseX, mouseY, centerScreen.x, centerScreen.y, tipScreen.x, tipScreen.y
      );
      if (dist < bestDist) { bestDist = dist; best = axis.name; }
    }
    return best;
  }

  // Rotation rings are circles, not straight shafts — hit-testing them
  // against a line segment to one point on the ring (the old behavior,
  // shared with translate/scale) meant most of the visible ring wasn't
  // actually grabbable, and the part that *was* grabbable didn't match
  // where the ring is drawn once the view is foreshortened. This builds
  // each ring as a real polyline in world space, projects every segment to
  // screen space, and finds the true closest point on the loop — so the
  // whole visible circle is grabbable, from any angle or distance.
  _pickRing(mouseX, mouseY) {
    const center = this._gizmoCenter();
    const scaleWorld = this._gizmoScreenScale().world;
    const dpr2 = window.devicePixelRatio || 1;
    let best = null, bestDist = 30 / dpr2; // tighter than translate since rings are thin

    for (const axis of AXES) {
      const pts = this._ringScreenPoints(axis, center, scaleWorld);
      if (!pts) continue;
      for (let i = 0; i < pts.length; i++) {
        const a = pts[i], b = pts[(i + 1) % pts.length];
        const dist = TransformGizmo._pointToSegmentDist(mouseX, mouseY, a.x, a.y, b.x, b.y);
        if (dist < bestDist) { bestDist = dist; best = axis.name; }
      }
    }
    return best;
  }

  // Projects a ring (built in the plane perpendicular to axis.dir) to a
  // closed loop of screen-space points.
  _ringScreenPoints(axis, center, scaleWorld, segments = 32) {
    // World-space axis direction for this object's local gizmo (rotated by
    // the object's own rotation) — the ring's plane is perpendicular to THIS,
    // not the raw world axis, so the visible ring matches the drawn one once
    // the object has been rotated.
    const dir = this._gizmoAxisDir(axis);
    // Two vectors spanning the ring's plane (perpendicular to dir).
    const up = Math.abs(dir.y) > 0.9 ? new Vec3(1, 0, 0) : new Vec3(0, 1, 0);
    const u = Vec3.sub(up, dir.clone().scale(up.dot(dir))).normalize();
    const v = dir.clone().cross(u);
    const pts = [];
    for (let i = 0; i < segments; i++) {
      const a = (i / segments) * Math.PI * 2;
      const worldPt = center.clone()
        .add(u.clone().scale(Math.cos(a) * scaleWorld))
        .add(v.clone().scale(Math.sin(a) * scaleWorld));
      const sp = this._worldToScreen(worldPt);
      if (!sp) return null; // behind camera — skip this ring entirely rather than risk garbage hits
      pts.push(sp);
    }
    return pts;
  }

  static _pointToSegmentDist(px, py, ax, ay, bx, by) {
    const abx = bx - ax, aby = by - ay;
    const apx = px - ax, apy = py - ay;
    const lenSq = abx*abx + aby*aby || 1e-8;
    let t = (apx*abx + apy*aby) / lenSq;
    t = Math.max(0, Math.min(1, t));
    const cx = ax + abx * t, cy = ay + aby * t;
    return Math.hypot(px - cx, py - cy);
  }

  // Keeps the gizmo a constant apparent size regardless of camera distance.
  _gizmoScreenScale() {
    const camPos = this.camera.getWorldPosition ? this.camera.getWorldPosition() : new Vec3(this.camera.worldMatrix.e[12], this.camera.worldMatrix.e[13], this.camera.worldMatrix.e[14]);
    const dist = this.target ? Vec3.sub(this._gizmoCenter(), camPos).length() : 5;
    return { world: dist * 0.18 };
  }

  // Computes the on-screen direction (in pixels) that dragging "along" the
  // given world axis corresponds to, from the object's CURRENT pose. This is
  // only ever called once, at the start of a drag — the result is frozen
  // into dragStart._screenAxis and reused for the rest of that drag.
  //
  // Previously this was recomputed every single mousemove from the live
  // (already-moving) object position. As soon as you dragged an object far
  // enough that its screen-space position crossed behind/past the camera's
  // projection center — or the camera itself was orbiting — the projected
  // axis direction could flip sign mid-gesture. Since the drag delta is a
  // SIGNED projection onto that direction, a sign flip made the object
  // suddenly reverse and fight the direction you were dragging in. Freezing
  // the direction once at the start of each individual drag (mouse/touch
  // down) means a single grab always moves consistently in the direction
  // you started dragging, and letting go and grabbing again just re-freezes
  // a fresh direction for the next drag — it never flips out from under you.
  _computeScreenAxisDir(axisName) {
    const axisInfo = AXES.find(a => a.name === axisName);
    const center = this._gizmoCenter();
    const tip = center.clone().add(this._gizmoAxisDir(axisInfo).scale(this._gizmoScreenScale().world));
    const cs = this._worldToScreen(center);
    const ts = this._worldToScreen(tip);
    if (cs && ts) {
      const ax = ts.x - cs.x, ay = ts.y - cs.y;
      const len = Math.hypot(ax, ay);
      if (len > 0.5) return { x: ax / len, y: ay / len };
    }
    return null; // signals "use the fallback diagonal heuristic" in _drag
  }

  _drag(mouseX, mouseY) {
    const axisInfo = AXES.find(a => a.name === this.activeAxis);

    // Bones are posed/edited differently from every other gizmo target (see
    // _dragBoneTranslate/_dragBoneRotate below) because their "shape" — the
    // head-to-tail stick — and their FK output aren't just a plain
    // position/rotation/scale the way a Mesh's are. Route bone drags to
    // their own handling and bail out before the generic logic below (which
    // would otherwise write to Bone.position/rotation without ever
    // recomputing FK or re-skinning the mesh it deforms).
    if (this.target instanceof Bone) {
      if (this.mode === "rotate") this._dragBoneRotate(axisInfo, mouseX, mouseY);
      else if (this.mode === "translate") this._dragBoneTranslate(axisInfo, mouseX, mouseY);
      return;
    }

    if (this.mode === "rotate") {
      this._dragRotate(axisInfo, mouseX, mouseY);
      return;
    }

    const dx = mouseX - this.dragStart.mouseX;
    const dy = mouseY - this.dragStart.mouseY;

    // Project mouse delta onto the screen-space direction of this axis AS
    // CAPTURED AT THE START OF THIS DRAG (dragStart._screenAxis), not
    // recomputed live from the object's current (already-moving) position.
    // Recomputing it every frame let the projected direction flip sign
    // mid-drag, which made the object suddenly reverse and fight the mouse.
    let delta = 0;
    const sa = this.dragStart._screenAxis;
    if (sa) {
      // sa is already unit-length; this is the signed projection of the
      // mouse delta onto that frozen direction.
      delta = (dx * sa.x + dy * sa.y) * 0.012;
    } else {
      delta = (dx - dy) * 0.008;
    }

    if (this.mode === "translate") {
      const move = this._gizmoAxisDir(axisInfo).scale(delta * this._gizmoScreenScale().world);
      const newPos = this.dragStart.pos.clone().add(move);
      if (this.target._isGroupProxy) {
        // Move all members by the same delta
        const dp = Vec3.sub(newPos, this.target.position);
        for (const m of this.target._members) m.position.add(dp);
        this.target.position.copy(newPos);
      } else {
        this.target.position.copy(newPos);
      }
      // Keep an attached physics body in lockstep with a gizmo drag. Without
      // this, _physBody.position never learns about the drag at all (the
      // sync only ever flows physics -> mesh, in integratePositions), so
      // the very next physics step would silently snap the object back to
      // its pre-drag position — and jiggle, which only reacts to changes in
      // _physBody.linearVel, would never see the drag as motion, making a
      // dragged object with jiggle enabled look completely dead until you
      // let go and it fell under gravity for the first time. Inferring a
      // velocity from the frame-to-frame position delta means letting go
      // mid-swing "throws" the object with that velocity too, and jiggle
      // reacts to the toss the instant you release it, same as any other
      // impact.
      const body = this.target._physBody;
      if (body) {
        const now = performance.now();
        const dtDrag = body._lastDragTime ? Math.max((now - body._lastDragTime) / 1000, 0.001) : 0.016;
        const newBodyPos = this.target._isGroupProxy ? this.target.position : newPos;
        if (body._lastDragTime) {
          body.linearVel.set(
            (newBodyPos.x - body.position.x) / dtDrag,
            (newBodyPos.y - body.position.y) / dtDrag,
            (newBodyPos.z - body.position.z) / dtDrag,
          );
        }
        body.position.copy(newBodyPos);
        body._lastDragTime = now;
        body._awake = true; body._sleepTimer = 0;
      }
    } else if (this.mode === "pivot") {
      // Dragging in pivot-edit mode moves only the gizmo's anchor point on
      // the object — the object itself does not move. The world-space
      // arrow delta is converted into the object's LOCAL space (undoing its
      // rotation/scale) so pivotOffset stays meaningful as the object turns.
      const worldMove = this._gizmoAxisDir(axisInfo).scale(delta * this._gizmoScreenScale().world);
      const rot = this.dragStart.rot;
      const invRot = new Quat(-rot.x, -rot.y, -rot.z, rot.w);
      const localMove = invRot.rotateVector(worldMove);
      const sx = this.dragStart.scale.x || 1, sy = this.dragStart.scale.y || 1, sz = this.dragStart.scale.z || 1;
      const newPivot = this.dragStart.pivot.clone().add(
        new Vec3(localMove.x / sx, localMove.y / sy, localMove.z / sz)
      );
      this.target.pivotOffset.copy(newPivot);
    } else if (this.mode === "scale") {
      const factor = Math.max(0.05, 1 + delta * 0.8);
      const s = this.dragStart.scale;
      const newScale = axisInfo.name === "x" ? new Vec3(s.x*factor, s.y, s.z)
                      : axisInfo.name === "y" ? new Vec3(s.x, s.y*factor, s.z)
                      : new Vec3(s.x, s.y, s.z*factor);
      if (this.target._isGroupProxy) {
        const sf = new Vec3(newScale.x / s.x, newScale.y / s.y, newScale.z / s.z);
        // Scaling a multi-part import has to do two things together: grow
        // each part's own geometry AND push it farther from the pivot along
        // the scaled axis (like scaling a selection box in Blender/Three.js
        // editors). Previously only the first half happened — each part's
        // local scale grew in place but its position never moved apart from
        // its neighbors, so parts intersected/overlapped and inflated into
        // each other instead of the model growing as a whole. That's what
        // produced the corrupted-looking geometry after resizing.
        const pivot = this.dragStart.pos.clone().add(this.target.pivotOffset || new Vec3());
        for (let i = 0; i < this.target._members.length; i++) {
          const m = this.target._members[i];
          const startPos = this.dragStart._memberPositions ? this.dragStart._memberPositions[i] : m.position;
          const startScale = this.dragStart._memberScales ? this.dragStart._memberScales[i] : m.scale;
          const offset = Vec3.sub(startPos, pivot);
          m.position.copy(pivot).add(new Vec3(offset.x * sf.x, offset.y * sf.y, offset.z * sf.z));
          m.scale.set(startScale.x * sf.x, startScale.y * sf.y, startScale.z * sf.z);
        }
        this.target.scale.copy(newScale);
      } else {
        this.target.scale.copy(newScale);
      }
    }
  }

  // Rotation drag: uses an INCREMENTAL approach — each frame we compute
  // how much the angle changed since the previous mouse event and apply only
  // that delta to the CURRENT rotation. This avoids all wrap-around jumps
  // and works correctly at any camera angle, even when the object is rotated
  // more than 180 degrees in a single drag.
  _dragRotate(axisInfo, mouseX, mouseY) {
    const center = this._gizmoCenter();
    const cs = this._worldToScreen(center);
    if (!cs) return;

    // Initialize state on first call of this drag
    if (this.dragStart._prevAngle === undefined) {
      this.dragStart._prevAngle = Math.atan2(
        this.dragStart.mouseY - cs.y,
        this.dragStart.mouseX - cs.x
      );
      this.dragStart._accumAngle = 0;
      this.dragStart._prevRot = this.dragStart.rot.clone();
    }

    const curAngle = Math.atan2(mouseY - cs.y, mouseX - cs.x);
    // Compute smallest signed delta between angles
    let delta = curAngle - this.dragStart._prevAngle;
    if (delta > Math.PI)  delta -= Math.PI * 2;
    if (delta < -Math.PI) delta += Math.PI * 2;

    this.dragStart._prevAngle = curAngle;
    this.dragStart._accumAngle += delta;

    // Determine sign based on camera facing axis (clockwise on screen = correct
    // direction), but freeze BOTH the axis direction and the facing sign at the
    // moment the drag started, rather than recomputing them every frame. Recomputing
    // live used to re-evaluate _gizmoAxisDir() (which rotates with the object) and
    // re-dot it against the camera on every mousemove — so mid-drag, as soon as the
    // axis swept past perpendicular-to-camera (dot crossing 0) or the object's own
    // rotation carried the axis around, `facing` would flip sign instantly and the
    // handle would appear to invert/jerk in the middle of a drag. Freezing both at
    // drag-start makes a single continuous drag always spin one consistent way,
    // matching the arrow the user grabbed.
    if (this.dragStart._frozenAxisDir === undefined) {
      const camPos0 = this.camera.getWorldPosition
        ? this.camera.getWorldPosition()
        : new Vec3(this.camera.worldMatrix.e[12], this.camera.worldMatrix.e[13], this.camera.worldMatrix.e[14]);
      const toCam0 = Vec3.sub(camPos0, center).normalize();
      const axisDir0 = this._gizmoAxisDir(axisInfo);
      this.dragStart._frozenAxisDir = axisDir0.clone();
      this.dragStart._frozenFacing = axisDir0.dot(toCam0) >= 0 ? 1 : -1;
    }
    const facing = this.dragStart._frozenFacing;

    // Build rotation quaternion from accumulated angle, always applied from the
    // drag-start rotation — so the result is deterministic and never drifts.
    const q = new Quat().setFromAxisAngle(this.dragStart._frozenAxisDir, this.dragStart._accumAngle * facing);
    const newRot = this.dragStart.rot.clone();
    newRot.premultiply(q);
    // Renormalize to prevent drift
    const ql = Math.sqrt(newRot.x**2 + newRot.y**2 + newRot.z**2 + newRot.w**2) || 1;
    newRot.x/=ql; newRot.y/=ql; newRot.z/=ql; newRot.w/=ql;

    if (this.target._isGroupProxy) {
      const pivotPoint = this.dragStart.pos.clone().add(this.dragStart.pivot || new Vec3());
      for (let i = 0; i < this.target._members.length; i++) {
        const m = this.target._members[i];
        const offset = Vec3.sub(this.dragStart._memberPositions[i], pivotPoint);
        const rotated = q.rotateVector(offset);
        m.position.copy(pivotPoint).add(rotated);
        m.rotation.copy(this.dragStart._memberRotations[i]).premultiply(q);
      }
      this.target.rotation.copy(newRot);
    } else {
      const pivot = this.dragStart.pivot;
      if (pivot && (pivot.x !== 0 || pivot.y !== 0 || pivot.z !== 0)) {
        // Custom pivot set: the object orbits around the pivot point rather
        // than spinning in place, same as rotating around a 3D cursor in
        // Blender. The pivot's world location is held fixed and the
        // object's position swings around it by the same rotation.
        const pivotPoint = this.dragStart.pos.clone().add(pivot);
        const offset = Vec3.sub(this.dragStart.pos, pivotPoint);
        const rotated = q.rotateVector(offset);
        this.target.position.copy(pivotPoint).add(rotated);
      }
      this.target.rotation.copy(newRot);
    }
  }

  // Gizmo rotate-mode for a Bone: this IS exactly the same ball-joint pose
  // operation as dragging the bone's tail handle directly in the viewport
  // (skeletonSystem.onPointerMove) — rotate this bone's localRot around its
  // head — just driven by the arrow-gizmo's per-axis screen-space angle
  // instead of a free 2D drag. Applied from the drag-start snapshot each
  // move (not accumulated onto the live value) so releasing and re-dragging
  // a different axis never compounds error.
  _dragBoneRotate(axisInfo, mouseX, mouseY) {
    const bone = this.target;
    const center = this._gizmoCenter();
    const cs = this._worldToScreen(center);
    if (!cs) return;

    if (this.dragStart._prevAngle === undefined) {
      this.dragStart._prevAngle = Math.atan2(this.dragStart.mouseY - cs.y, this.dragStart.mouseX - cs.x);
      this.dragStart._accumAngle = 0;
    }
    const curAngle = Math.atan2(mouseY - cs.y, mouseX - cs.x);
    let delta = curAngle - this.dragStart._prevAngle;
    if (delta > Math.PI) delta -= Math.PI * 2;
    if (delta < -Math.PI) delta += Math.PI * 2;
    this.dragStart._prevAngle = curAngle;
    this.dragStart._accumAngle += delta;

    // Freeze the facing sign at drag-start (see the matching comment in
    // _dragRotate above) instead of re-deriving it from the current camera
    // angle on every mousemove. Bones are especially prone to this: posing a
    // bone rotates its own world axis live, and without freezing, the dot
    // product against the camera can cross zero mid-drag and flip the
    // rotation direction — which is exactly the "gizmo inverts when rigged
    // bone rotates past a point" bug on imported rigs.
    if (this.dragStart._frozenFacing === undefined) {
      const camPos0 = this.camera.getWorldPosition();
      const toCam0 = Vec3.sub(camPos0, center).normalize();
      this.dragStart._frozenFacing = axisInfo.dir.dot(toCam0) >= 0 ? 1 : -1;
    }
    const facing = this.dragStart._frozenFacing;

    const q = new Quat().setFromAxisAngle(axisInfo.dir, this.dragStart._accumAngle * facing);
    const newRot = this.dragStart.rot.clone().premultiply(q);
    const ql = Math.sqrt(newRot.x**2 + newRot.y**2 + newRot.z**2 + newRot.w**2) || 1;
    newRot.x/=ql; newRot.y/=ql; newRot.z/=ql; newRot.w/=ql;

    // Edit mode reshapes the rig itself: the bone should end up genuinely
    // FACING the new direction (restTail actually moves), not just
    // holding a temporary pose rotation that snaps back on Reset Pose or
    // never got saved as the bone's real rest shape. Pose mode keeps the
    // old behavior — rotating there is animation data (localRot), and
    // the rest shape must stay untouched so Reset Pose has something to
    // return to.
    if (_rigEditMode && !bone.isImported) {
      if (!this.dragStart._boneRotRestSnapshot) {
        const snap = new Map();
        const capture = (b) => { snap.set(b, { head: b.restHead.clone(), tail: b.restTail.clone() }); for (const c of b.children) capture(c); };
        capture(bone);
        this.dragStart._boneRotRestSnapshot = snap;
        this.dragStart._boneRotHead = bone.restHead.clone();
      }
      // Rotate this bone's rest direction (restTail around restHead) by
      // just the incremental rotation this bone itself picked up versus
      // its rest pose — i.e. newRot with the bone's ORIGINAL rest
      // rotation (identity, since manual bones store shape not rotation)
      // undone. Since a manual bone's rest orientation is implicitly
      // identity, newRot IS that incremental rotation directly.
      const head = this.dragStart._boneRotHead;
      const restSnap = this.dragStart._boneRotRestSnapshot;
      const origTail = restSnap.get(bone).tail;
      const restDir = Vec3.sub(origTail, head);
      const rotatedDir = newRot.rotateVector(restDir);
      bone.restTail.copy(head).add(rotatedDir);
      // Descendants rigidly attached below (localHeadOffset zero) swing
      // along with this bone's new facing, same as any parent reshape.
      for (const [b, rest] of restSnap) {
        if (b === bone) continue;
        const relHead = Vec3.sub(b.restHead, head);
        const relTail = Vec3.sub(rest.tail, head);
        b.restHead.copy(head).add(newRot.rotateVector(relHead));
        b.restTail.copy(head).add(newRot.rotateVector(relTail));
      }
      bone.localRot.identity();
      skeletonSystem._forwardKinematics();
      for (const b of skeletonSystem.bones) b.applyBindings();
      return;
    }

    bone.localRot.copy(newRot);

    // Recompute whichever FK owns this bone and re-skin/redraw immediately,
    // same as dragging the bone handle directly in Pose mode.
    if (bone.skeleton) reskinMeshesForSkeleton(bone.skeleton);
    else skeletonSystem._forwardKinematics();
    for (const b of skeletonSystem.bones) b.applyBindings();
    for (const b of importedBones) b.applyBindings();
  }

  // Gizmo translate-mode for a Bone: since a hand-built rig's FK never
  // reads position (its whole "shape" is the fixed restHead->restTail
  // stick, posed only by rotation — see skeletonSystem._forwardKinematics),
  // moving a bone with the translate gizmo is an EDIT-mode operation: it
  // repositions the bone's rest shape itself, dragging any children along
  // rigidly (their rest offsets from this bone are preserved), rather than
  // posing it. This matches what a user expects "move this bone" to do
  // outside of Pose mode: reshape the skeleton, not animate it.
  _dragBoneTranslate(axisInfo, mouseX, mouseY) {
    const bone = this.target;
    if (bone.isImported) {
      // Imported glTF joints DO use position (localPos) as real TRS data,
      // so translating one is meaningful pose/edit data exactly like any
      // other object — just needs the skeleton's proper matrix FK re-run
      // and the mesh re-skinned afterward.
      const dx = mouseX - this.dragStart.mouseX, dy = mouseY - this.dragStart.mouseY;
      const sa = this.dragStart._screenAxis;
      const delta = sa ? (dx * sa.x + dy * sa.y) * 0.012 : (dx - dy) * 0.008;
      const move = axisInfo.dir.clone().scale(delta * this._gizmoScreenScale().world);
      bone.localPos.copy(this.dragStart.pos.clone().add(move));
      reskinMeshesForSkeleton(bone.skeleton);
      bone.applyBindings();
      return;
    }

    const dx = mouseX - this.dragStart.mouseX, dy = mouseY - this.dragStart.mouseY;
    const sa = this.dragStart._screenAxis;
    const delta = sa ? (dx * sa.x + dy * sa.y) * 0.012 : (dx - dy) * 0.008;
    const move = axisInfo.dir.clone().scale(delta * this._gizmoScreenScale().world);

    if (bone.parent) {
      // Child bone: move IT independently of its parent instead of the
      // old behavior where any change to a non-root bone's restHead got
      // silently discarded next FK pass (head was hard-locked to the
      // parent's tail). The move is stored as localHeadOffset, in the
      // parent's rest-rotation space, so the bone now sits away from the
      // parent's tail by that amount — and its own descendants (still
      // rigidly attached below it) come along for the ride via the same
      // rest-snapshot shift used for whole-tree moves.
      if (!this.dragStart._boneHeadOffsetSnapshot) {
        this.dragStart._boneHeadOffsetSnapshot = bone.localHeadOffset.clone();
        const snap = new Map();
        const capture = (b) => { snap.set(b, { head: b.restHead.clone(), tail: b.restTail.clone() }); for (const c of b.children) capture(c); };
        for (const ch of bone.children) capture(ch);
        this.dragStart._boneRestSnapshot = snap;
      }
      const invParentRot = bone.parent.worldRot.clone();
      const invRot = new Quat(-invParentRot.x, -invParentRot.y, -invParentRot.z, invParentRot.w);
      const localMove = invRot.rotateVector(move);
      bone.localHeadOffset.copy(this.dragStart._boneHeadOffsetSnapshot).add(localMove);
      // Descendants below this bone are still a rigid stick chain (their
      // own localHeadOffset stays zero), so shift their rest shape by the
      // same world-space delta this bone itself just moved by.
      const snap = this.dragStart._boneRestSnapshot;
      for (const [b, rest] of snap) {
        b.restHead.copy(rest.head).add(move);
        b.restTail.copy(rest.tail).add(move);
      }
      skeletonSystem._forwardKinematics();
      for (const b of skeletonSystem.bones) b.applyBindings();
      return;
    }

    // Root bone (no parent): move the whole rigid subtree, exactly as
    // before — this repositions the rig itself, not just one bone.
    // Snapshot the rest-pose delta tree on first move of this drag so every
    // descendant bone (which was NOT individually grabbed) still shifts
    // rigidly with its parent instead of staying pinned in place.
    if (!this.dragStart._boneRestSnapshot) {
      const snap = new Map();
      const capture = (b) => { snap.set(b, { head: b.restHead.clone(), tail: b.restTail.clone() }); for (const c of b.children) capture(c); };
      capture(bone);
      this.dragStart._boneRestSnapshot = snap;
    }
    const snap = this.dragStart._boneRestSnapshot;
    for (const [b, rest] of snap) {
      b.restHead.copy(rest.head).add(move);
      b.restTail.copy(rest.tail).add(move);
      // The user is now manually placing this bone, so it should stop
      // auto-following whatever object it was spawned from -- otherwise
      // _followAttachedObjects() would immediately overwrite this drag
      // with the object's transform on the very next FK pass, making the
      // bone snap back and feel "unmovable".
      if (b.attachedObject) b.attachedObject = null;
    }
    skeletonSystem._forwardKinematics();
    for (const b of skeletonSystem.bones) b.applyBindings();
  }

  // Draws the active handle set on top of the scene (depth test off, so it
  // always reads through geometry like a real editor gizmo).
  render() {
    if (!this.target) return;
    const gl = this.gl;
    const center = this._gizmoCenter();
    const scaleWorld = this._gizmoScreenScale().world;
    const view = this.camera.getViewMatrix();

    gl.useProgram(this.material.program);
    gl.disable(gl.DEPTH_TEST);
    const u = this.material.uniforms;
    gl.uniformMatrix4fv(u.uView, false, view.e);
    gl.uniformMatrix4fv(u.uProjection, false, this.camera.projectionMatrix.e);

    for (const axis of AXES) {
      const isActive = this.activeAxis === axis.name;
      const color = isActive ? [1, 1, 0.3] : axis.color;
      gl.uniform3fv(u.uColor, color);
      gl.uniform1f(u.uAlpha, 1.0);

      // World-space direction this axis points for the CURRENT target: the
      // object's own local axis, rotated by its rotation. For an unrotated
      // object dir == axis.dir (world), so nothing visually changes; once
      // the object is rotated the arrows/rings follow its facing instead of
      // staying world-aligned (which is what made them feel inverted/swapped
      // after rotating the object). Bones keep world axes via _gizmoAxisDir.
      const dir = this._gizmoAxisDir(axis);

      // Orient a +Y-aligned shaft/ring onto this axis direction.
      const rot = TransformGizmo._quatFromTo(new Vec3(0, 1, 0), dir);

      if (this.mode === "translate") {
        const shaftLen = scaleWorld * 0.9;
        const shaftModel = new Mat4().compose(
          center.clone().add(dir.clone().scale(shaftLen / 2)),
          rot, new Vec3(scaleWorld * 0.06, shaftLen, scaleWorld * 0.06)
        );
        gl.uniformMatrix4fv(u.uModel, false, shaftModel.e);
        this._drawPrimitive(this.geo.shaft);

        const headModel = new Mat4().compose(
          center.clone().add(dir.clone().scale(shaftLen * 1.12)),
          rot, new Vec3(scaleWorld * 0.5, scaleWorld * 0.5, scaleWorld * 0.5)
        );
        gl.uniformMatrix4fv(u.uModel, false, headModel.e);
        this._drawPrimitive(this.geo.head);
      } else if (this.mode === "scale") {
        const shaftLen = scaleWorld * 0.8;
        const shaftModel = new Mat4().compose(
          center.clone().add(dir.clone().scale(shaftLen / 2)),
          rot, new Vec3(scaleWorld * 0.06, shaftLen, scaleWorld * 0.06)
        );
        gl.uniformMatrix4fv(u.uModel, false, shaftModel.e);
        this._drawPrimitive(this.geo.shaft);

        const boxModel = new Mat4().compose(
          center.clone().add(dir.clone().scale(shaftLen * 1.15)),
          rot, new Vec3(scaleWorld * 0.45, scaleWorld * 0.45, scaleWorld * 0.45)
        );
        gl.uniformMatrix4fv(u.uModel, false, boxModel.e);
        this._drawPrimitive(this.geo.box);
      } else if (this.mode === "rotate") {
        // Ring is built flat in XY; rotate so its plane is perpendicular to dir.
        const ringRot = TransformGizmo._quatFromTo(new Vec3(0, 0, 1), dir);
        const ringModel = new Mat4().compose(center, ringRot, new Vec3(scaleWorld, scaleWorld, scaleWorld));
        gl.uniformMatrix4fv(u.uModel, false, ringModel.e);
        this._drawPrimitive(this.geo.ring);
      } else if (this.mode === "pivot") {
        // Pivot-edit handles: shorter shafts capped with small diamonds
        // (reusing the scale box geometry) so they read as visually distinct
        // from the translate arrows — this is moving the GIZMO's anchor,
        // not the object itself.
        const shaftLen = scaleWorld * 0.55;
        const shaftModel = new Mat4().compose(
          center.clone().add(dir.clone().scale(shaftLen / 2)),
          rot, new Vec3(scaleWorld * 0.045, shaftLen, scaleWorld * 0.045)
        );
        gl.uniformMatrix4fv(u.uModel, false, shaftModel.e);
        this._drawPrimitive(this.geo.shaft);

        const tipModel = new Mat4().compose(
          center.clone().add(dir.clone().scale(shaftLen * 1.2)),
          rot, new Vec3(scaleWorld * 0.32, scaleWorld * 0.32, scaleWorld * 0.32)
        );
        gl.uniformMatrix4fv(u.uModel, false, tipModel.e);
        this._drawPrimitive(this.geo.box);
      }
    }

    if (this.mode === "pivot") {
      // Small bright marker right at the pivot point itself, so it's clear
      // exactly where the anchor currently sits even between the handles.
      gl.uniform3fv(u.uColor, [1, 1, 1]);
      gl.uniform1f(u.uAlpha, 1.0);
      const markerModel = new Mat4().compose(center, new Quat(), new Vec3(scaleWorld * 0.12, scaleWorld * 0.12, scaleWorld * 0.12));
      gl.uniformMatrix4fv(u.uModel, false, markerModel.e);
      this._drawPrimitive(this.geo.box);
    }

    gl.enable(gl.DEPTH_TEST);
  }

  _drawPrimitive(mesh) {
    const gl = this.gl;
    gl.bindVertexArray(mesh.vao);
    gl.drawElements(gl.TRIANGLES, mesh.indexCount, mesh.indexType, 0);
  }

  // Shortest-arc quaternion rotating vector `from` onto vector `to`.
  static _quatFromTo(from, to) {
    const a = from.clone().normalize();
    const b = to.clone().normalize();
    const dot = Math.max(-1, Math.min(1, a.dot(b)));
    if (dot > 0.99999) return new Quat();
    if (dot < -0.99999) {
      // 180 degrees — pick any orthogonal axis
      let ortho = Math.abs(a.x) < 0.9 ? new Vec3(1,0,0) : new Vec3(0,1,0);
      const axis = Vec3.cross(a, ortho).normalize();
      return new Quat().setFromAxisAngle(axis, Math.PI);
    }
    const axis = Vec3.cross(a, b).normalize();
    const angle = Math.acos(dot);
    return new Quat().setFromAxisAngle(axis, angle);
  }
}


/* =========================================================================
   6d. PHYSICS ENGINE — from-scratch rigid body simulation
   - Shape-matched colliders: Sphere, Capsule, OBB (cube/prism), Cylinder, Convex hull
   - GJK nearest-point collision detection + EPA penetration depth
   - Semi-implicit Euler integration with warm-starting impulse solver
   - Full 6-DOF rigid body (linear + angular velocity, inertia tensor)
   ========================================================================= */

// ─── Vec3 helpers (extend existing Vec3 with static utils) ───────────────
Vec3.addScaled = (a, b, s) => new Vec3(a.x + b.x*s, a.y + b.y*s, a.z + b.z*s);
Vec3.dot = (a, b) => a.x*b.x + a.y*b.y + a.z*b.z;
Vec3.crossStatic = (a, b) => new Vec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
Vec3.len = v => Math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
Vec3.norm = v => { const l = Vec3.len(v) || 1e-10; return new Vec3(v.x/l, v.y/l, v.z/l); };

// ─── Inertia tensor helpers ────────────────────────────────────────────────
