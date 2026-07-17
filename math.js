// Mint3D — math.js
// Vec3, Mat4, Quat: the vector/matrix/quaternion math used by every other module.
// No dependencies.
//
// mint3d — a from-scratch 3D engine built directly on raw WebGL2.
// No Three.js code is used or imported.

export class Vec3 {
  constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }

  set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
  clone() { return new Vec3(this.x, this.y, this.z); }
  copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; return this; }

  add(v) { this.x += v.x; this.y += v.y; this.z += v.z; return this; }
  sub(v) { this.x -= v.x; this.y -= v.y; this.z -= v.z; return this; }
  scale(s) { this.x *= s; this.y *= s; this.z *= s; return this; }

  dot(v) { return this.x * v.x + this.y * v.y + this.z * v.z; }

  cross(v) {
    const ax = this.x, ay = this.y, az = this.z;
    this.x = ay * v.z - az * v.y;
    this.y = az * v.x - ax * v.z;
    this.z = ax * v.y - ay * v.x;
    return this;
  }

  length() { return Math.sqrt(this.dot(this)); }

  normalize() {
    const len = this.length();
    if (len > 1e-8) this.scale(1 / len);
    return this;
  }

  static sub(a, b) { return a.clone().sub(b); }
  static cross(a, b) { return a.clone().cross(b); }
}

// Column-major 4x4 matrix, stored flat (like WebGL expects natively).
export class Mat4 {
  constructor() {
    this.e = new Float32Array(16);
    this.identity();
  }

  identity() {
    const e = this.e;
    e.fill(0);
    e[0] = e[5] = e[10] = e[15] = 1;
    return this;
  }

  copy(m) { this.e.set(m.e); return this; }
  clone() { return new Mat4().copy(this); }

  // this = a * b   (column-major multiply, matches GLSL convention)
  static multiply(a, b, out = new Mat4()) {
    const ae = a.e, be = b.e, te = out.e;
    for (let col = 0; col < 4; col++) {
      for (let row = 0; row < 4; row++) {
        let sum = 0;
        for (let k = 0; k < 4; k++) sum += ae[k * 4 + row] * be[col * 4 + k];
        te[col * 4 + row] = sum;
      }
    }
    return out;
  }

  multiply(m) { return Mat4.multiply(this, m, this); }

  // Extracts the rotation component of a composed TRS world matrix as a
  // quaternion, normalizing out any scale on the basis vectors first (a
  // scaled joint/object would otherwise corrupt the quaternion). Used by
  // Bone.getWorldRotation() for imported glTF joints, which only keep a
  // full composed worldMatrix rather than a standalone worldRot like
  // manually-built bones do.
  static getRotation(m, out = new Quat()) {
    const e = m.e;
    let m00 = e[0], m10 = e[1], m20 = e[2];
    let m01 = e[4], m11 = e[5], m21 = e[6];
    let m02 = e[8], m12 = e[9], m22 = e[10];
    const sx = Math.hypot(m00, m10, m20) || 1;
    const sy = Math.hypot(m01, m11, m21) || 1;
    const sz = Math.hypot(m02, m12, m22) || 1;
    m00 /= sx; m10 /= sx; m20 /= sx;
    m01 /= sy; m11 /= sy; m21 /= sy;
    m02 /= sz; m12 /= sz; m22 /= sz;

    const trace = m00 + m11 + m22;
    if (trace > 0) {
      const s = 0.5 / Math.sqrt(trace + 1.0);
      out.w = 0.25 / s;
      out.x = (m21 - m12) * s;
      out.y = (m02 - m20) * s;
      out.z = (m10 - m01) * s;
    } else if (m00 > m11 && m00 > m22) {
      const s = 2.0 * Math.sqrt(1.0 + m00 - m11 - m22);
      out.w = (m21 - m12) / s;
      out.x = 0.25 * s;
      out.y = (m01 + m10) / s;
      out.z = (m02 + m20) / s;
    } else if (m11 > m22) {
      const s = 2.0 * Math.sqrt(1.0 + m11 - m00 - m22);
      out.w = (m02 - m20) / s;
      out.x = (m01 + m10) / s;
      out.y = 0.25 * s;
      out.z = (m12 + m21) / s;
    } else {
      const s = 2.0 * Math.sqrt(1.0 + m22 - m00 - m11);
      out.w = (m10 - m01) / s;
      out.x = (m02 + m20) / s;
      out.y = (m12 + m21) / s;
      out.z = 0.25 * s;
    }
    return out;
  }

  static perspective(fovYRad, aspect, near, far) {
    const m = new Mat4();
    const f = 1 / Math.tan(fovYRad / 2);
    const e = m.e;
    e.fill(0);
    e[0] = f / aspect;
    e[5] = f;
    e[10] = (far + near) / (near - far);
    e[11] = -1;
    e[14] = (2 * far * near) / (near - far);
    e[15] = 0;
    return m;
  }

  // Orthographic projection — used to build the directional light's shadow
  // frustum (parallel rays, so no perspective divide).
  static ortho(left, right, bottom, top, near, far) {
    const m = new Mat4();
    const e = m.e;
    e.fill(0);
    e[0] = 2 / (right - left);
    e[5] = 2 / (top - bottom);
    e[10] = -2 / (far - near);
    e[12] = -(right + left) / (right - left);
    e[13] = -(top + bottom) / (top - bottom);
    e[14] = -(far + near) / (far - near);
    e[15] = 1;
    return m;
  }

  // Builds a view matrix looking from `eye` toward `target`.
  static lookAt(eye, target, up) {
    const zAxis = Vec3.sub(eye, target).normalize();      // backward
    const xAxis = Vec3.cross(up, zAxis).normalize();       // right
    const yAxis = Vec3.cross(zAxis, xAxis).normalize();    // true up

    const m = new Mat4();
    const e = m.e;
    e[0] = xAxis.x; e[1] = yAxis.x; e[2] = zAxis.x; e[3] = 0;
    e[4] = xAxis.y; e[5] = yAxis.y; e[6] = zAxis.y; e[7] = 0;
    e[8] = xAxis.z; e[9] = yAxis.z; e[10] = zAxis.z; e[11] = 0;
    e[12] = -xAxis.dot(eye);
    e[13] = -yAxis.dot(eye);
    e[14] = -zAxis.dot(eye);
    e[15] = 1;
    return m;
  }

  // Compose from position (Vec3), rotation (Quat), scale (Vec3) -> this
  compose(pos, quat, scale) {
    const e = this.e;
    const { x, y, z, w } = quat;
    const x2 = x + x, y2 = y + y, z2 = z + z;
    const xx = x * x2, xy = x * y2, xz = x * z2;
    const yy = y * y2, yz = y * z2, zz = z * z2;
    const wx = w * x2, wy = w * y2, wz = w * z2;
    const sx = scale.x, sy = scale.y, sz = scale.z;

    e[0] = (1 - (yy + zz)) * sx;
    e[1] = (xy + wz) * sx;
    e[2] = (xz - wy) * sx;
    e[3] = 0;

    e[4] = (xy - wz) * sy;
    e[5] = (1 - (xx + zz)) * sy;
    e[6] = (yz + wx) * sy;
    e[7] = 0;

    e[8] = (xz + wy) * sz;
    e[9] = (yz - wx) * sz;
    e[10] = (1 - (xx + yy)) * sz;
    e[11] = 0;

    e[12] = pos.x;
    e[13] = pos.y;
    e[14] = pos.z;
    e[15] = 1;
    return this;
  }

  // Inverse + transpose of the upper-left 3x3 (for transforming normals correctly under scale).
  static normalMatrixFrom(m4) {
    const e = m4.e;
    // Extract 3x3
    const m00 = e[0], m01 = e[1], m02 = e[2];
    const m10 = e[4], m11 = e[5], m12 = e[6];
    const m20 = e[8], m21 = e[9], m22 = e[10];

    const det = m00 * (m11 * m22 - m12 * m21)
              - m01 * (m10 * m22 - m12 * m20)
              + m02 * (m10 * m21 - m11 * m20);
    const invDet = Math.abs(det) > 1e-9 ? 1 / det : 0;

    // inverse of 3x3, then we store it transposed for the shader (mat3)
    const inv = new Float32Array(9);
    inv[0] = (m11 * m22 - m12 * m21) * invDet;
    inv[3] = -(m01 * m22 - m02 * m21) * invDet;
    inv[6] = (m01 * m12 - m02 * m11) * invDet;

    inv[1] = -(m10 * m22 - m12 * m20) * invDet;
    inv[4] = (m00 * m22 - m02 * m20) * invDet;
    inv[7] = -(m00 * m12 - m02 * m10) * invDet;

    inv[2] = (m10 * m21 - m11 * m20) * invDet;
    inv[5] = -(m00 * m21 - m01 * m20) * invDet;
    inv[8] = (m00 * m11 - m01 * m10) * invDet;

    return inv; // already laid out transposed (inverse-transpose) for column-major mat3
  }

  static invert(m, out = new Mat4()) {
    // Standard 4x4 inverse via cofactor expansion.
    const a = m.e, t = out.e;
    const a00=a[0],a01=a[1],a02=a[2],a03=a[3];
    const a10=a[4],a11=a[5],a12=a[6],a13=a[7];
    const a20=a[8],a21=a[9],a22=a[10],a23=a[11];
    const a30=a[12],a31=a[13],a32=a[14],a33=a[15];

    const b00=a00*a11-a01*a10, b01=a00*a12-a02*a10, b02=a00*a13-a03*a10;
    const b03=a01*a12-a02*a11, b04=a01*a13-a03*a11, b05=a02*a13-a03*a12;
    const b06=a20*a31-a21*a30, b07=a20*a32-a22*a30, b08=a20*a33-a23*a30;
    const b09=a21*a32-a22*a31, b10=a21*a33-a23*a31, b11=a22*a33-a23*a32;

    const det = b00*b11 - b01*b10 + b02*b09 + b03*b08 - b04*b07 + b05*b06;
    if (Math.abs(det) < 1e-12) return out.identity();
    const invDet = 1 / det;

    t[0]=(a11*b11-a12*b10+a13*b09)*invDet;
    t[1]=(a02*b10-a01*b11-a03*b09)*invDet;
    t[2]=(a31*b05-a32*b04+a33*b03)*invDet;
    t[3]=(a22*b04-a21*b05-a23*b03)*invDet;
    t[4]=(a12*b08-a10*b11-a13*b07)*invDet;
    t[5]=(a00*b11-a02*b08+a03*b07)*invDet;
    t[6]=(a32*b02-a30*b05-a33*b01)*invDet;
    t[7]=(a20*b05-a22*b02+a23*b01)*invDet;
    t[8]=(a10*b10-a11*b08+a13*b06)*invDet;
    t[9]=(a01*b08-a00*b10-a03*b06)*invDet;
    t[10]=(a30*b04-a31*b02+a33*b00)*invDet;
    t[11]=(a21*b02-a20*b04-a23*b00)*invDet;
    t[12]=(a11*b07-a10*b09-a12*b06)*invDet;
    t[13]=(a00*b09-a01*b07+a02*b06)*invDet;
    t[14]=(a31*b01-a30*b03-a32*b00)*invDet;
    t[15]=(a20*b03-a21*b01+a22*b00)*invDet;
    return out;
  }
}
// Identity 3x3 (column-major) for uNormalMatrix when a mesh's normals are
// already in world space — imported glTF skinned meshes (see below).
const IDENTITY_NORMALMAT3 = new Float32Array([1,0,0, 0,1,0, 0,0,1]);
// Scratch for _skinnedModelMatrix — the three mesh render passes (shadow,
// gbuffer, forward) run sequentially per frame, never concurrently, so a
// single shared Mat4 avoids a per-mesh-per-frame allocation.
const _skinModelScratch = new Mat4();
// Model matrix to upload as uModel for a mesh. Imported glTF skinned
// meshes keep their vertices in BIND space and let the skeleton's
// rootTransform (synced from mesh.worldMatrix every frame) supply the
// full world placement through the joint matrices — so the shader's own
// uModel must be IDENTITY here. Uploading mesh.worldMatrix instead
// double-transforms the skin: the mesh lands offset from its own bones
// (shifted by the drop position twice over), which is exactly the
// "bones float way below the model, never connect to it" artifact on
// rigged import. Manual-rig skins reset their object transform to
// identity at bind time (see skinObjectToBoneChain), so their
// worldMatrix is already identity and this branch is a no-op for them.
function _skinnedModelMatrix(node, out = _skinModelScratch) {
  if (node.isSkinned && node._skeleton && node._skeleton.rootTransform) return out.identity();
  return out.copy(node.worldMatrix);
}
// Matching normal matrix: identity for imported skinned meshes (their
// normals are already in world space after Geometry.applySkin), otherwise
// the inverse-transpose of the node's world matrix.
function _skinnedNormalMatrix(node) {
  if (node.isSkinned && node._skeleton && node._skeleton.rootTransform) return IDENTITY_NORMALMAT3;
  return Mat4.normalMatrixFrom(node.worldMatrix);
}

export class Quat {
  constructor(x = 0, y = 0, z = 0, w = 1) { this.x = x; this.y = y; this.z = z; this.w = w; }

  identity() { this.x = 0; this.y = 0; this.z = 0; this.w = 1; return this; }

  setFromAxisAngle(axis, angle) {
    const half = angle / 2;
    const s = Math.sin(half);
    this.x = axis.x * s;
    this.y = axis.y * s;
    this.z = axis.z * s;
    this.w = Math.cos(half);
    return this;
  }

  setFromEuler(x, y, z) {
    // intrinsic XYZ order
    const cx = Math.cos(x/2), sx = Math.sin(x/2);
    const cy = Math.cos(y/2), sy = Math.sin(y/2);
    const cz = Math.cos(z/2), sz = Math.sin(z/2);
    this.x = sx*cy*cz + cx*sy*sz;
    this.y = cx*sy*cz - sx*cy*sz;
    this.z = cx*cy*sz + sx*sy*cz;
    this.w = cx*cy*cz - sx*sy*sz;
    return this;
  }

  // Inverse of setFromEuler (intrinsic XYZ order). Used when exporting a
  // scene: the runtime's GameObject stores rotation as Euler angles, but
  // Object3D stores it as a Quat, so this converts on the way out.
  toEuler() {
    const { x, y, z, w } = this;
    // sin(pitch) term, clamped for the gimbal-lock edge case
    const sinX = 2 * (w*x - y*z);
    const pitch = Math.abs(sinX) >= 1 ? Math.sign(sinX) * Math.PI / 2 : Math.asin(sinX);
    const yaw = Math.atan2(2*(w*y + x*z), 1 - 2*(x*x + y*y));
    const roll = Math.atan2(2*(w*z + x*y), 1 - 2*(x*x + z*z));
    return { x: pitch, y: yaw, z: roll };
  }

  multiply(q) {
    const ax=this.x, ay=this.y, az=this.z, aw=this.w;
    const bx=q.x, by=q.y, bz=q.z, bw=q.w;
    this.x = ax*bw + aw*bx + ay*bz - az*by;
    this.y = ay*bw + aw*by + az*bx - ax*bz;
    this.z = az*bw + aw*bz + ax*by - ay*bx;
    this.w = aw*bw - ax*bx - ay*by - az*bz;
    return this;
  }

  clone() { return new Quat(this.x, this.y, this.z, this.w); }
  copy(q) { this.x=q.x; this.y=q.y; this.z=q.z; this.w=q.w; return this; }

  conjugate() { this.x=-this.x; this.y=-this.y; this.z=-this.z; return this; }

  // Premultiply: this = q * this  (apply q "on top of" current orientation)
  premultiply(q) {
    const ax=q.x, ay=q.y, az=q.z, aw=q.w;
    const bx=this.x, by=this.y, bz=this.z, bw=this.w;
    this.x = ax*bw + aw*bx + ay*bz - az*by;
    this.y = ay*bw + aw*by + az*bx - ax*bz;
    this.z = az*bw + aw*bz + ax*by - ay*bx;
    this.w = aw*bw - ax*bx - ay*by - az*bz;
    return this;
  }

  // Rotate a Vec3 by this quaternion, returns a NEW Vec3.
  rotateVector(v) {
    const q = this;
    const ix =  q.w*v.x + q.y*v.z - q.z*v.y;
    const iy =  q.w*v.y + q.z*v.x - q.x*v.z;
    const iz =  q.w*v.z + q.x*v.y - q.y*v.x;
    const iw = -q.x*v.x - q.y*v.y - q.z*v.z;
    const rx = ix*q.w + iw*-q.x + iy*-q.z - iz*-q.y;
    const ry = iy*q.w + iw*-q.y + iz*-q.x - ix*-q.z;
    const rz = iz*q.w + iw*-q.z + ix*-q.y - iy*-q.x;
    return new Vec3(rx, ry, rz);
  }

  // Linear (renormalized) interpolation — good enough for short steps between keyframes.
  static slerp(a, b, t) {
    let bx=b.x, by=b.y, bz=b.z, bw=b.w;
    let cosHalfTheta = a.x*bx + a.y*by + a.z*bz + a.w*bw;
    if (cosHalfTheta < 0) { bx=-bx; by=-by; bz=-bz; bw=-bw; cosHalfTheta=-cosHalfTheta; }
    if (cosHalfTheta > 0.9995) {
      // too close, fall back to lerp+normalize
      const q = new Quat(
        a.x + (bx - a.x) * t,
        a.y + (by - a.y) * t,
        a.z + (bz - a.z) * t,
        a.w + (bw - a.w) * t
      );
      const len = Math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w) || 1;
      q.x/=len; q.y/=len; q.z/=len; q.w/=len;
      return q;
    }
    const halfTheta = Math.acos(cosHalfTheta);
    const sinHalfTheta = Math.sqrt(1 - cosHalfTheta*cosHalfTheta);
    const ratioA = Math.sin((1 - t) * halfTheta) / sinHalfTheta;
    const ratioB = Math.sin(t * halfTheta) / sinHalfTheta;
    return new Quat(
      a.x*ratioA + bx*ratioB,
      a.y*ratioA + by*ratioB,
      a.z*ratioA + bz*ratioB,
      a.w*ratioA + bw*ratioB
    );
  }

  // Decomposes a pure-rotation 3x3 (stored column-major inside a flat 16
  // element mat4-style array, as produced by decomposeNode in GLTFLoader)
  // into a Quat. Standard "largest diagonal element" branch to stay
  // numerically stable for every rotation, not just small ones.
  static _fromMat3(e) {
    const m00=e[0], m10=e[1], m20=e[2];
    const m01=e[4], m11=e[5], m21=e[6];
    const m02=e[8], m12=e[9], m22=e[10];
    const trace = m00 + m11 + m22;
    let x, y, z, w;
    if (trace > 0) {
      const s = 0.5 / Math.sqrt(trace + 1.0);
      w = 0.25 / s;
      x = (m21 - m12) * s;
      y = (m02 - m20) * s;
      z = (m10 - m01) * s;
    } else if (m00 > m11 && m00 > m22) {
      const s = 2.0 * Math.sqrt(1.0 + m00 - m11 - m22);
      w = (m21 - m12) / s;
      x = 0.25 * s;
      y = (m01 + m10) / s;
      z = (m02 + m20) / s;
    } else if (m11 > m22) {
      const s = 2.0 * Math.sqrt(1.0 + m11 - m00 - m22);
      w = (m02 - m20) / s;
      x = (m01 + m10) / s;
      y = 0.25 * s;
      z = (m12 + m21) / s;
    } else {
      const s = 2.0 * Math.sqrt(1.0 + m22 - m00 - m11);
      w = (m10 - m01) / s;
      x = (m02 + m20) / s;
      y = (m12 + m21) / s;
      z = 0.25 * s;
    }
    return new Quat(x, y, z, w);
  }
}


/* --------------------------- 2. SCENE GRAPH ------------------------------ */

let _nextObjectId = 1;

