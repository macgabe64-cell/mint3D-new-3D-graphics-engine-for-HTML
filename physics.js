// Mint3D — physics.js
// Colliders (sphere/capsule/OBB/cylinder/convex-hull), GJK/EPA narrow-phase,
// RigidBody, and PhysicsWorld (broad-phase + solver + stepping).

import { Vec3 } from "./math.js";

export function inertiaSphere(m, r) { const k = 0.4*m*r*r; return [k,k,k]; }
export function inertiaCuboid(m, hx, hy, hz) {
  return [
    m*(hy*hy + hz*hz) / 3,
    m*(hx*hx + hz*hz) / 3,
    m*(hx*hx + hy*hy) / 3,
  ];
}
export function inertiaCylinder(m, r, h) {
  const Ix = m*(3*r*r + h*h)/12;
  return [Ix, 0.5*m*r*r, Ix];
}
export function inertiaCapsule(m, r, h) {
  // Approximate as cylinder + two hemispheres
  const mCyl = m * 0.7, mCap = m * 0.3;
  const Ix = mCyl*(3*r*r+h*h)/12 + mCap*0.4*r*r;
  return [Ix, 0.5*mCyl*r*r + 0.4*mCap*r*r, Ix];
}

// ─── Collider shapes ──────────────────────────────────────────────────────
// All support(dir) returns the support point in the shape's LOCAL space.
// Each shape carries an optional `center` — the shape's centroid relative
// to the mesh's own local origin/pivot. Without this, any mesh whose
// geometry isn't symmetric around its pivot (a wedge/prism, an off-center
// import, etc.) gets a hitbox sized correctly but positioned as if it sat
// exactly on the pivot — which is what produced a collision box that was
// visibly offset from (and wider than) the rendered mesh.
export class SphereCollider {
  constructor(radius, center=null) { this.type='sphere'; this.radius=radius; this.center=center||new Vec3(); }
  support(d) { const l=Vec3.len(d)||1; return new Vec3(d.x/l*this.radius+this.center.x, d.y/l*this.radius+this.center.y, d.z/l*this.radius+this.center.z); }
}
export class CapsuleCollider {
  constructor(radius, halfHeight, center=null) { this.type='capsule'; this.radius=radius; this.halfH=halfHeight; this.center=center||new Vec3(); }
  support(d) {
    const y = d.y > 0 ? this.halfH : -this.halfH;
    const l=Vec3.len(d)||1;
    return new Vec3(d.x/l*this.radius+this.center.x, y + d.y/l*this.radius+this.center.y, d.z/l*this.radius+this.center.z);
  }
}
export class OBBCollider {
  constructor(hx, hy, hz, center=null) { this.type='obb'; this.h=new Vec3(hx,hy,hz); this.center=center||new Vec3(); }
  support(d) {
    return new Vec3(
      (d.x>=0 ? this.h.x : -this.h.x) + this.center.x,
      (d.y>=0 ? this.h.y : -this.h.y) + this.center.y,
      (d.z>=0 ? this.h.z : -this.h.z) + this.center.z
    );
  }
}
export class CylinderCollider {
  constructor(radius, halfHeight, center=null) { this.type='cylinder'; this.radius=radius; this.halfH=halfHeight; this.center=center||new Vec3(); }
  support(d) {
    const rx=d.x, rz=d.z, rLen=Math.sqrt(rx*rx+rz*rz)||1e-10;
    return new Vec3(rx/rLen*this.radius+this.center.x, (d.y>=0?this.halfH:-this.halfH)+this.center.y, rz/rLen*this.radius+this.center.z);
  }
}
export class ConvexHullCollider {
  // pts: array of {x,y,z}
  constructor(pts) { this.type='convex'; this.pts=pts; }
  support(d) {
    let best=null, bestDot=-Infinity;
    for (const p of this.pts) {
      const dt=p.x*d.x+p.y*d.y+p.z*d.z;
      if(dt>bestDot){bestDot=dt;best=p;}
    }
    return best ? new Vec3(best.x,best.y,best.z) : new Vec3();
  }
}

// ─── GJK support in world space (rotating shape A, B) ────────────────────
function supportWorld(collider, rot, scale, worldDir) {
  // rotate worldDir into local space of the body (apply inverse rotation = conjugate)
  const conjRot = rot.clone(); conjRot.x=-conjRot.x; conjRot.y=-conjRot.y; conjRot.z=-conjRot.z;
  const localDir = conjRot.rotateVector(worldDir);
  // also account for scale: in local space the actual extents are scaled, so rescale dir
  const sd = new Vec3(localDir.x/scale.x, localDir.y/scale.y, localDir.z/scale.z);
  const sl = Vec3.len(sd) || 1e-10;
  const localPt = collider.support(new Vec3(sd.x/sl, sd.y/sl, sd.z/sl));
  // scale back to body-local (unscaled) then rotate to world
  const scaledPt = new Vec3(localPt.x*scale.x, localPt.y*scale.y, localPt.z*scale.z);
  return rot.rotateVector(scaledPt);
}

// ─── GJK + EPA ──────────────────────────────────────────────────────────
// Returns {hit:bool, depth:float, normal:Vec3, contactA:Vec3, contactB:Vec3}
// using the Minkowski difference of two convex shapes.

function minkowskiSupport(cA, rA, sA, pA, cB, rB, sB, pB, dir) {
  const sA_ = Vec3.addScaled(pA, supportWorld(cA, rA, sA, dir), 1);
  const nDir = new Vec3(-dir.x, -dir.y, -dir.z);
  const sB_ = Vec3.addScaled(pB, supportWorld(cB, rB, sB, nDir), 1);
  return { pt: Vec3.sub(sA_, sB_), wA: sA_, wB: sB_ };
}

export function gjkEpa(cA, rA, sA, pA, cB, rB, sB, pB) {
  // GJK phase
  const simplex = [];
  let dir = Vec3.sub(pB, pA);
  if (Vec3.len(dir) < 1e-8) dir = new Vec3(1,0,0);

  function addSupport(d) {
    const s = minkowskiSupport(cA,rA,sA,pA, cB,rB,sB,pB, Vec3.norm(d));
    simplex.push(s);
    return Vec3.dot(s.pt, d) > 0;
  }

  if (!addSupport(dir)) return { hit: false };

  dir = new Vec3(-simplex[0].pt.x, -simplex[0].pt.y, -simplex[0].pt.z);

  for (let iter = 0; iter < 64; iter++) {
    if (!addSupport(dir)) return { hit: false };
    const res = doSimplex(simplex, dir);
    if (res.done) {
      // Run EPA to find penetration depth and contact normal
      return epa(simplex, cA,rA,sA,pA, cB,rB,sB,pB);
    }
    dir.x = res.dir.x; dir.y = res.dir.y; dir.z = res.dir.z;
  }
  return { hit: false };
}

// Simplex case handling — returns {done, dir}
function doSimplex(simplex, dir) {
  switch (simplex.length) {
    case 2: return simplexLine(simplex, dir);
    case 3: return simplexTriangle(simplex, dir);
    case 4: return simplexTetrahedron(simplex, dir);
  }
  return { done: false, dir };
}

function simplexLine(s, dir) {
  const [b, a] = [s[0], s[1]];
  const ab = Vec3.sub(b.pt, a.pt), ao = new Vec3(-a.pt.x, -a.pt.y, -a.pt.z);
  if (Vec3.dot(ab, ao) > 0) {
    const d = Vec3.crossStatic(Vec3.crossStatic(ab, ao), ab);
    return { done: false, dir: d };
  }
  s.splice(0, 1);
  return { done: false, dir: ao };
}

function simplexTriangle(s, dir) {
  const [c, b, a] = [s[0], s[1], s[2]];
  const ab=Vec3.sub(b.pt,a.pt), ac=Vec3.sub(c.pt,a.pt), ao=new Vec3(-a.pt.x,-a.pt.y,-a.pt.z);
  const abc = Vec3.crossStatic(ab, ac);

  if (Vec3.dot(Vec3.crossStatic(abc, ac), ao) > 0) {
    if (Vec3.dot(ac, ao) > 0) {
      s.splice(1,1);
      return { done: false, dir: Vec3.crossStatic(Vec3.crossStatic(ac, ao), ac) };
    }
    s.splice(0,1);
    return simplexLine(s, dir);
  }
  if (Vec3.dot(Vec3.crossStatic(ab, abc), ao) > 0) {
    s.splice(0,1);
    return simplexLine(s, dir);
  }
  if (Vec3.dot(abc, ao) > 0) return { done: false, dir: abc };
  [s[0], s[1]] = [s[1], s[0]];
  return { done: false, dir: new Vec3(-abc.x,-abc.y,-abc.z) };
}

function simplexTetrahedron(s, dir) {
  const [d, c, b, a] = [s[0], s[1], s[2], s[3]];
  const ab=Vec3.sub(b.pt,a.pt), ac=Vec3.sub(c.pt,a.pt), ad=Vec3.sub(d.pt,a.pt);
  const ao=new Vec3(-a.pt.x,-a.pt.y,-a.pt.z);
  const abc=Vec3.crossStatic(ab,ac), acd=Vec3.crossStatic(ac,ad), adb=Vec3.crossStatic(ad,ab);

  if (Vec3.dot(abc,ao) > 0) { s.splice(0,1); return simplexTriangle(s, dir); }
  if (Vec3.dot(acd,ao) > 0) { s.splice(1,1); [s[0],s[1]]=[s[1],s[0]]; return simplexTriangle(s, dir); }
  if (Vec3.dot(adb,ao) > 0) { s.splice(2,1); [s[0],s[1]]=[s[1],s[0]]; return simplexTriangle(s, dir); }
  return { done: true, dir };
}

// EPA — Expanding Polytope Algorithm
function epa(simplex, cA,rA,sA,pA, cB,rB,sB,pB) {
  function faceNormal(f) {
    const ab=Vec3.sub(f[1].pt,f[0].pt), ac=Vec3.sub(f[2].pt,f[0].pt);
    const n=Vec3.crossStatic(ab,ac); const l=Vec3.len(n)||1e-10;
    return new Vec3(n.x/l,n.y/l,n.z/l);
  }
  function faceDist(f, n) { return Vec3.dot(n, f[0].pt); }

  const faces = [
    [simplex[0],simplex[1],simplex[2]],
    [simplex[0],simplex[1],simplex[3]],
    [simplex[0],simplex[2],simplex[3]],
    [simplex[1],simplex[2],simplex[3]],
  ];
  // The seed tetrahedron's vertex order does not guarantee every face winds
  // with an outward-pointing normal. A face whose normal points back toward
  // the origin reports a NEGATIVE distance-to-origin, which corrupts the
  // "closest face" search below (it mixes inward- and outward-facing
  // distances as if they were comparable) and the expansion never converges.
  // Fix any inverted face here by swapping two vertices, which flips its
  // normal without changing the triangle it represents.
  for (const f of faces) {
    const n = faceNormal(f);
    if (faceDist(f, n) < 0) { const tmp = f[0]; f[0] = f[1]; f[1] = tmp; }
  }

  for (let iter = 0; iter < 64; iter++) {
    // Find closest face to origin
    let minDist = Infinity, minFace = null, minNorm = null;
    for (const f of faces) {
      const n = faceNormal(f), d = faceDist(f, n);
      if (d < minDist) { minDist=d; minFace=f; minNorm=n; }
    }
    if (minFace === null) break;

    const sup = minkowskiSupport(cA,rA,sA,pA, cB,rB,sB,pB, minNorm);
    const sdist = Vec3.dot(minNorm, sup.pt);

    if (Math.abs(sdist - minDist) < 1e-4) {
      // Compute barycentric contact point on closest face
      const n = minNorm;
      // Project origin onto face to get contact
      const proj = new Vec3(minNorm.x*minDist, minNorm.y*minDist, minNorm.z*minDist);
      // Barycentric average the contact points on A and B
      const contactA = new Vec3(
        (minFace[0].wA.x+minFace[1].wA.x+minFace[2].wA.x)/3,
        (minFace[0].wA.y+minFace[1].wA.y+minFace[2].wA.y)/3,
        (minFace[0].wA.z+minFace[1].wA.z+minFace[2].wA.z)/3,
      );
      const contactB = new Vec3(
        (minFace[0].wB.x+minFace[1].wB.x+minFace[2].wB.x)/3,
        (minFace[0].wB.y+minFace[1].wB.y+minFace[2].wB.y)/3,
        (minFace[0].wB.z+minFace[1].wB.z+minFace[2].wB.z)/3,
      );
      return { hit: true, depth: minDist, normal: n, contactA, contactB };
    }

    // Expand: find horizon edges and add new faces
    const horizon = [];
    const newFaces = [];
    for (let i = faces.length-1; i >= 0; i--) {
      const f = faces[i];
      const n = faceNormal(f);
      if (Vec3.dot(n, Vec3.sub(sup.pt, f[0].pt)) > 0) {
        // Silhouette edges
        for (let j = 0; j < 3; j++) {
          const edge = [f[j], f[(j+1)%3]];
          let shared = false;
          for (let k = 0; k < horizon.length; k++) {
            if (horizon[k][0] === edge[1] && horizon[k][1] === edge[0]) {
              horizon.splice(k,1); shared=true; break;
            }
          }
          if (!shared) horizon.push(edge);
        }
        faces.splice(i,1);
      }
    }
    for (const e of horizon) faces.push([e[0], e[1], sup]);
  }
  return { hit: false };
}

// World-space half-extent AABB [x,y,z] for a RigidBody, scaled by its
// mesh's current scale — used by the character controller's fast
// axis-separated depenetration sweep (_stepCharacter), which trades exact
// GJK/EPA fidelity for the "good enough, always resolves, never fights
// the script" behavior a player mover actually needs. Mirrors the shape
// switch used elsewhere (colliderMinExtent) so every collider type the
// Physics panel supports still gets a shape-appropriate bound rather than
// silently falling back to a generic box.
// World-space center of a RigidBody's collider — body.position is the
// mesh's PIVOT, not necessarily the collider's centroid (see the `center`
// field added to each collider class above). Rotates+scales the local
// offset the same way supportWorld() does, so a rotated wedge/prism-style
// body still gets the correct world center instead of silently assuming
// collider center == pivot position, which would reintroduce the same
// "hitbox floating off to the side" bug for the character controller's
// non-GJK depenetration sweep specifically.
function colliderCenterWorld(body) {
  const c = body.collider;
  if (!c.center || (c.center.x===0 && c.center.y===0 && c.center.z===0)) return body.position;
  // Deliberately the jiggle-independent base scale (falls back to the mesh's
  // current scale for bodies that never jiggle) — jiggle only ever touches
  // mesh.scale for drawing, and reading it here for collision would make a
  // jiggling body's hitbox visibly pulse in and out with its wobble.
  const s = body.jiggle && body.jiggle.enabled ? body._jiggleBaseScale : body.mesh.scale;
  const scaled = new Vec3(c.center.x*s.x, c.center.y*s.y, c.center.z*s.z);
  const worldOffset = body.rotation.rotateVector(scaled);
  return new Vec3(body.position.x+worldOffset.x, body.position.y+worldOffset.y, body.position.z+worldOffset.z);
}

function colliderHalfExtentsWorld(body) {
  const c = body.collider;
  // Same reasoning as colliderCenterWorld above.
  const s = body.jiggle && body.jiggle.enabled ? body._jiggleBaseScale : body.mesh.scale;
  switch (c.type) {
    case 'sphere': { const r = c.radius * Math.max(s.x,s.y,s.z); return { x:r, y:r, z:r }; }
    case 'capsule': return { x: c.radius*s.x, y: (c.halfH + c.radius)*s.y, z: c.radius*s.z };
    case 'cylinder': return { x: c.radius*s.x, y: c.halfH*s.y, z: c.radius*s.z };
    case 'convex': {
      let mnx=Infinity,mny=Infinity,mnz=Infinity,mxx=-Infinity,mxy=-Infinity,mxz=-Infinity;
      for (const p of c.pts) { if(p.x<mnx)mnx=p.x; if(p.x>mxx)mxx=p.x; if(p.y<mny)mny=p.y; if(p.y>mxy)mxy=p.y; if(p.z<mnz)mnz=p.z; if(p.z>mxz)mxz=p.z; }
      return { x:((mxx-mnx)/2||0.5)*s.x, y:((mxy-mny)/2||0.5)*s.y, z:((mxz-mnz)/2||0.5)*s.z };
    }
    default: return { x: c.h.x*s.x, y: c.h.y*s.y, z: c.h.z*s.z };
  }
}

// ─── Rigid Body ───────────────────────────────────────────────────────────
export class RigidBody {
  constructor(mesh, collider, type='dynamic') {
    this.mesh = mesh;
    this.collider = collider;
    this.type = type; // 'dynamic' | 'static' | 'kinematic' | 'character'
    this._id = RigidBody._nextId++; // unique id used to key the warm-start contact cache

    // Physics properties
    this.mass = 1.0;
    this.restitution = 0.3;
    this.friction = 0.5;
    this.linearDamping = 0.05;
    this.angularDamping = 0.05;
    this.collisionEnabled = true; // if false, body still simulates (gravity/animation-driven) but never collides

    // State
    this.position = mesh.position.clone();
    this.rotation = mesh.rotation.clone();
    this.linearVel = new Vec3();
    this.angularVel = new Vec3();

    // Character-only state: vertical speed the engine owns (gravity/jump),
    // kept separate from linearVel so script writes to position every
    // frame never get stomped by an impulse solver that thinks it owns
    // this body's motion.
    this.charVelY = 0;
    this.grounded = false;

    // Inverse mass / inertia (0 = infinite = static)
    this.invMass = type === 'dynamic' ? 1.0 / this.mass : 0;
    this._inertiaLocal = [1,1,1]; // will be recomputed
    this.invInertiaWorld = [1,1,1];

    // Spawn point — where to reset to
    this.spawnPos = mesh.position.clone();
    this.spawnRot = mesh.rotation.clone();

    this._awake = true;
    this._sleepTimer = 0;

    // ── Jiggle physics ──
    // A lightweight squash/stretch spring layered PURELY on top of the
    // mesh's visual scale — it never touches position/rotation/collision,
    // so the rigid body underneath is still exactly rigid as far as the
    // physics solver and every collider test is concerned. What jiggles
    // is only what you SEE: a spring-damper per axis that reacts to
    // sudden changes in this body's velocity (impacts, landings, sharp
    // stops) by momentarily squashing along the impact axis and
    // stretching the other two, then oscillating back to rest — the
    // classic "jelly" look. Fully opt-in and per-object customizable via
    // jiggle.* below; a non-jiggly body pays zero extra cost (the update
    // early-outs when !enabled).
    this.jiggle = {
      enabled: false,
      stiffness: 120,     // spring constant — higher = snaps back faster/stiffer
      damping: 8,          // higher = settles faster, less oscillation ("rigid" <-> "jelly")
      mass: 1.0,            // effective jiggle mass — higher = slower, heavier wobble
      sensitivity: 1.0,     // scales how much a given impact velocity squashes the object
      maxSquash: 0.6,        // clamp on how far any axis can compress/stretch (0-1, fraction of base scale)
    };
    this._jiggleOffset = new Vec3(0, 0, 0);   // current squash/stretch offset per axis (0 = rest)
    this._jiggleVel = new Vec3(0, 0, 0);      // spring velocity per axis
    this._jiggleBaseScale = mesh.scale.clone(); // the TRUE authored scale, never overwritten by jiggle
    this._prevVelForJiggle = new Vec3(0, 0, 0);
    this._lastJiggleScale = null; // set after the first updateJiggle() write; used to detect external scale edits

    this._recomputeInertia();
  }

  _recomputeInertia() {
    if (this.type !== 'dynamic') { this.invInertiaWorld=[0,0,0]; return; }
    const s = this.mesh.scale;
    let ix, iy, iz;
    const c = this.collider;
    if (c.type === 'sphere') {
      [ix,iy,iz] = inertiaSphere(this.mass, c.radius*Math.max(s.x,s.y,s.z));
    } else if (c.type === 'capsule') {
      [ix,iy,iz] = inertiaCapsule(this.mass, c.radius*s.x, c.halfH*s.y*2);
    } else if (c.type === 'cylinder') {
      [ix,iy,iz] = inertiaCylinder(this.mass, c.radius*s.x, c.halfH*s.y);
    } else {
      // OBB or convex — use bounding box approach
      const bMin = this.mesh.geometry ? this.mesh.geometry.boundsMin : new Vec3(-0.5,-0.5,-0.5);
      const bMax = this.mesh.geometry ? this.mesh.geometry.boundsMax : new Vec3(0.5,0.5,0.5);
      const hx = (bMax.x-bMin.x)*0.5*s.x, hy=(bMax.y-bMin.y)*0.5*s.y, hz=(bMax.z-bMin.z)*0.5*s.z;
      [ix,iy,iz] = inertiaCuboid(this.mass, hx, hy, hz);
    }
    this._inertiaLocal = [ix,iy,iz];
    // World inertia is just the diagonal tensor (we rotate angular velocity instead)
    this.invInertiaWorld = [1/ix, 1/iy, 1/iz];
  }

  updateMass(m) {
    this.mass = m;
    this.invMass = this.type==='dynamic' ? 1/m : 0;
    this._recomputeInertia();
  }

  _rotateInvInertia() {
    // Returns diagonal world-space inverse inertia (approximation via rotation)
    // For diagonal tensors this is exact when aligned with principal axes
    const R = this.rotation;
    const [Ix,Iy,Iz] = this._inertiaLocal;
    if (Ix===Iy && Iy===Iz) return [1/Ix,1/Iy,1/Iz];
    return this.invInertiaWorld;
  }

  applyImpulse(j, r) {
    if (this.type !== 'dynamic') return;
    // Clamp per-impulse magnitude to prevent a single deep-penetration event
    // from instantly launching a body to extreme speed.
    const MAX_J = 200;
    const jl2 = j.x*j.x+j.y*j.y+j.z*j.z;
    if (jl2 > MAX_J*MAX_J) { const s=MAX_J/Math.sqrt(jl2); j=new Vec3(j.x*s,j.y*s,j.z*s); }
    this.linearVel.x += j.x * this.invMass;
    this.linearVel.y += j.y * this.invMass;
    this.linearVel.z += j.z * this.invMass;
    const rxj = Vec3.crossStatic(r, j);
    const iInv = this._rotateInvInertia();
    this.angularVel.x += rxj.x * iInv[0];
    this.angularVel.y += rxj.y * iInv[1];
    this.angularVel.z += rxj.z * iInv[2];
  }

  integrateVelocities(dt, gravity) {
    if (this.type !== 'dynamic') return;
    this.linearVel.y += gravity * dt;
    const ld = Math.pow(1 - this.linearDamping, dt);
    const ad = Math.pow(1 - this.angularDamping, dt);
    this.linearVel.x *= ld; this.linearVel.y *= ld; this.linearVel.z *= ld;
    this.angularVel.x *= ad; this.angularVel.y *= ad; this.angularVel.z *= ad;
    // Hard speed cap — prevents extreme impulses from flinging bodies out of scene
    const MAX_LIN = 50, MAX_ANG = 30;
    const lv2 = this.linearVel.x**2+this.linearVel.y**2+this.linearVel.z**2;
    if (lv2 > MAX_LIN*MAX_LIN) { const s=MAX_LIN/Math.sqrt(lv2); this.linearVel.x*=s; this.linearVel.y*=s; this.linearVel.z*=s; }
    const av2 = this.angularVel.x**2+this.angularVel.y**2+this.angularVel.z**2;
    if (av2 > MAX_ANG*MAX_ANG) { const s=MAX_ANG/Math.sqrt(av2); this.angularVel.x*=s; this.angularVel.y*=s; this.angularVel.z*=s; }
  }

  integratePositions(dt) {
    if (this.type !== 'dynamic') return;
    // Position
    this.position.x += this.linearVel.x * dt;
    this.position.y += this.linearVel.y * dt;
    this.position.z += this.linearVel.z * dt;
    // Rotation via quaternion derivative
    const av = this.angularVel;
    const q = this.rotation;
    const dqx = 0.5*(av.z*q.y - av.y*q.z + av.x*q.w);
    const dqy = 0.5*(av.x*q.z - av.z*q.x + av.y*q.w);
    const dqz = 0.5*(av.y*q.x - av.x*q.y + av.z*q.w);
    const dqw = 0.5*(-av.x*q.x - av.y*q.y - av.z*q.z);
    q.x += dqx*dt; q.y += dqy*dt; q.z += dqz*dt; q.w += dqw*dt;
    // Renormalize
    const ql = Math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)||1;
    q.x/=ql; q.y/=ql; q.z/=ql; q.w/=ql;

    // Sync to mesh
    this.mesh.position.copy(this.position);
    this.mesh.rotation.copy(this.rotation);

    if (this.jiggle.enabled) this.updateJiggle(dt);

    // Sleep detection
    const v2 = this.linearVel.x**2+this.linearVel.y**2+this.linearVel.z**2;
    const w2 = this.angularVel.x**2+this.angularVel.y**2+this.angularVel.z**2;
    if (v2 < 0.002 && w2 < 0.002) {
      this._sleepTimer += dt;
      if (this._sleepTimer > 2.0) this._awake = false;
    } else {
      this._sleepTimer = 0; this._awake = true;
    }
  }

  // ── Jiggle update ──
  // A per-axis critically-tunable spring-damper driven by the change in
  // linear velocity since last step (i.e. acceleration/impact force).
  // A sudden stop or impact along one axis compresses that axis and
  // (to conserve the "squish" look) stretches the perpendicular axes,
  // then the spring/damper pair pulls it back to rest over the next few
  // frames — customizable per object via this.jiggle.
  updateJiggle(dt) {
    const j = this.jiggle;

    // Detect external scale edits (Scale gizmo drag, Transform panel, a
    // script, Duplicate, etc.) so jiggle always wobbles around whatever
    // the CURRENT authored scale is instead of the stale value captured
    // when the body was first created. Jiggle itself only ever writes
    // mesh.scale from _jiggleBaseScale * (1 ± offset); if the mesh's
    // current scale doesn't match what jiggle would have produced from
    // last frame's offset, something else changed it — take that as the
    // new rest scale and (harmlessly) keep the current wobble offset.
    const bs = this._jiggleBaseScale;
    const expected = this._lastJiggleScale;
    if (!expected ||
        Math.abs(this.mesh.scale.x - expected.x) > 1e-5 ||
        Math.abs(this.mesh.scale.y - expected.y) > 1e-5 ||
        Math.abs(this.mesh.scale.z - expected.z) > 1e-5) {
      // Reconstruct the rest scale the edit implies: current mesh scale
      // divided back out by the wobble factor currently in effect.
      const fx = (1.0 - this._jiggleOffset.x + (this._jiggleOffset.y + this._jiggleOffset.z) * 0.5) || 1;
      const fy = (1.0 - this._jiggleOffset.y + (this._jiggleOffset.x + this._jiggleOffset.z) * 0.5) || 1;
      const fz = (1.0 - this._jiggleOffset.z + (this._jiggleOffset.x + this._jiggleOffset.y) * 0.5) || 1;
      bs.set(this.mesh.scale.x / fx, this.mesh.scale.y / fy, this.mesh.scale.z / fz);
    }

    // Impact "force" = velocity delta this step, scaled by sensitivity.
    // Using velocity CHANGE (not raw velocity) means steady motion (e.g.
    // constant-speed sliding) never jiggles — only actual impacts,
    // landings, and sudden direction changes do, which is what makes it
    // read as impact-reactive jelly rather than a constant wobble.
    const dvx = this.linearVel.x - this._prevVelForJiggle.x;
    const dvy = this.linearVel.y - this._prevVelForJiggle.y;
    const dvz = this.linearVel.z - this._prevVelForJiggle.z;
    this._prevVelForJiggle.set(this.linearVel.x, this.linearVel.y, this.linearVel.z);

    const impactMag = Math.hypot(dvx, dvy, dvz);
    if (impactMag > 0.001) {
      // Squash along the dominant impact axis (negative offset = compress),
      // stretch the other two a bit for a volume-preserving-ish feel —
      // driven straight into the spring's velocity term so it blends
      // smoothly with any jiggle already in progress instead of snapping.
      const kick = Math.min(impactMag * j.sensitivity * 0.12, j.maxSquash * 2.0);
      const ax = Math.abs(dvx), ay = Math.abs(dvy), az = Math.abs(dvz);
      const total = ax + ay + az || 1;
      this._jiggleVel.x -= (dvx !== 0 ? Math.sign(dvx) : 0) * kick * (ax / total);
      this._jiggleVel.y -= (dvy !== 0 ? Math.sign(dvy) : 0) * kick * (ay / total);
      this._jiggleVel.z -= (dvz !== 0 ? Math.sign(dvz) : 0) * kick * (az / total);
    }

    // Semi-implicit spring-damper integration per axis: F = -k*x - c*v
    const k = Math.max(j.stiffness, 0.01);
    const c = Math.max(j.damping, 0.0);
    const m = Math.max(j.mass, 0.05);
    const axes = ['x', 'y', 'z'];
    for (const ax of axes) {
      const x = this._jiggleOffset[ax];
      const v = this._jiggleVel[ax];
      const accel = (-k * x - c * v) / m;
      const nv = v + accel * dt;
      let nx = x + nv * dt;
      const lim = j.maxSquash;
      if (nx > lim) nx = lim; else if (nx < -lim) nx = -lim;
      this._jiggleVel[ax] = nv;
      this._jiggleOffset[ax] = nx;
    }

    // Apply as a multiplicative offset on top of the TRUE authored scale
    // (never overwritten) — squash on one axis (offset<0 -> smaller
    // multiplier) pairs with stretch on the other two so the object
    // still reads as roughly the same "amount of stuff", jelly-style.
    const sx = bs.x * (1.0 - this._jiggleOffset.x + (this._jiggleOffset.y + this._jiggleOffset.z) * 0.5);
    const sy = bs.y * (1.0 - this._jiggleOffset.y + (this._jiggleOffset.x + this._jiggleOffset.z) * 0.5);
    const sz = bs.z * (1.0 - this._jiggleOffset.z + (this._jiggleOffset.x + this._jiggleOffset.y) * 0.5);
    const fsx = Math.max(sx, 0.05), fsy = Math.max(sy, 0.05), fsz = Math.max(sz, 0.05);
    this.mesh.scale.set(fsx, fsy, fsz);
    if (!this._lastJiggleScale) this._lastJiggleScale = new Vec3();
    this._lastJiggleScale.set(fsx, fsy, fsz);
  }

  // Called whenever the object's authored (non-jiggle) scale changes in
  // the editor (e.g. Scale gizmo, Transform panel) so jiggle keeps
  // wobbling around the NEW rest scale instead of the one captured when
  // the body was first created.
  setBaseScale(x, y, z) {
    this._jiggleBaseScale.set(x, y, z);
  }

  resetToSpawn() {
    this.position.copy(this.spawnPos);
    this.rotation.copy(this.spawnRot);
    this.linearVel.set(0,0,0);
    this.angularVel.set(0,0,0);
    this.charVelY = 0;
    this.grounded = false;
    this.mesh.position.copy(this.spawnPos);
    this.mesh.rotation.copy(this.spawnRot);
    this._awake = true;
    this._sleepTimer = 0;
    // Clear jiggle state and snap the mesh back to its true rest scale —
    // otherwise a body reset mid-wobble would keep its squashed shape.
    this._jiggleOffset.set(0, 0, 0);
    this._jiggleVel.set(0, 0, 0);
    this._prevVelForJiggle.set(0, 0, 0);
    this.mesh.scale.copy(this._jiggleBaseScale);
    this._lastJiggleScale = null;
  }
}
RigidBody._nextId = 1;

// ─── Collider factory — creates the best-fit collider for a mesh ──────────
export function colliderForMesh(mesh) {
  const geo = mesh.geometry;
  const s = mesh.scale;
  const name = (mesh._name || '').toLowerCase();

  if (!geo) return new OBBCollider(0.5*s.x, 0.5*s.y, 0.5*s.z);

  const bMin = geo.boundsMin, bMax = geo.boundsMax;
  const hx=(bMax.x-bMin.x)*0.5*s.x, hy=(bMax.y-bMin.y)*0.5*s.y, hz=(bMax.z-bMin.z)*0.5*s.z;
  // Centroid of the geometry's bounds, relative to the mesh's own local
  // origin/pivot — non-zero whenever the visible mesh isn't symmetric
  // around its pivot (a wedge/prism tapering to one side, an off-center
  // imported model, etc). Every collider below is built in the SAME local
  // space as this offset, so passing it through keeps the hitbox aligned
  // with what's actually drawn instead of always centering on the pivot.
  const center = new Vec3((bMin.x+bMax.x)*0.5*s.x, (bMin.y+bMax.y)*0.5*s.y, (bMin.z+bMax.z)*0.5*s.z);

  // Sphere heuristic
  if (name.includes('sphere') || name.includes('icosphere') || name.includes('ball')) {
    return new SphereCollider(Math.max(hx,hy,hz), center);
  }
  // Capsule
  if (name.includes('capsule')) {
    return new CapsuleCollider(Math.max(hx,hz), hy - Math.max(hx,hz), center);
  }
  // Cylinder / cone
  if (name.includes('cylinder') || name.includes('cone')) {
    return new CylinderCollider(Math.max(hx,hz), hy, center);
  }
  // Torus / star / diamond / arch / convex shapes — build convex hull from geometry vertices
  if (name.includes('torus') || name.includes('star') || name.includes('diamond') ||
      name.includes('arch') || name.includes('prism') || name.includes('imported')) {
    // Sample vertices from geometry positions
    const pts = sampleConvexPts(geo, s, 64);
    if (pts.length >= 4) return new ConvexHullCollider(pts);
  }
  // Default: OBB (cube, plane, misc)
  return new OBBCollider(hx, hy, hz, center);
}

function sampleConvexPts(geo, scale, maxPts) {
  if (!geo._rawPositions) return [];
  const pos = geo._rawPositions;
  const step = Math.max(1, Math.floor(pos.length/3/maxPts));
  const pts = [];
  for (let i=0; i<pos.length; i+=step*3) {
    pts.push(new Vec3(pos[i]*scale.x, pos[i+1]*scale.y, pos[i+2]*scale.z));
  }
  return pts;
}

// Smallest half-extent of a collider — used to decide how far a body can
// safely travel in one physics sub-step before risking tunneling straight
// through a thin shape (e.g. a 0.05-thick ground slab) without GJK ever
// sampling a moment where the two shapes actually overlap.
function colliderMinExtent(collider) {
  switch (collider.type) {
    case 'sphere': return collider.radius;
    case 'capsule': return collider.radius;
    case 'cylinder': return Math.min(collider.radius, collider.halfH);
    case 'obb': return Math.min(collider.h.x, collider.h.y, collider.h.z);
    case 'convex': {
      let minE = Infinity;
      for (const axis of ['x','y','z']) {
        let mn=Infinity, mx=-Infinity;
        for (const p of collider.pts) { if(p[axis]<mn)mn=p[axis]; if(p[axis]>mx)mx=p[axis]; }
        minE = Math.min(minE, (mx-mn)*0.5);
      }
      return minE;
    }
    default: return 0.1;
  }
}

// ─── Physics World ────────────────────────────────────────────────────────
export class PhysicsWorld {
  constructor() {
    this.bodies = [];
    this.gravity = -9.8;
    this.enabled = false;  // true only while actively simulating (animPlaying + armed)
    this.armed  = false;   // true when the Simulate checkbox is checked
    this.substeps = 2;
    this.solverIterations = 12;
    this._contacts = [];
    this._warmCache = new Map();
  }

  add(body) { this.bodies.push(body); }
  remove(body) {
    const i = this.bodies.indexOf(body);
    if (i >= 0) this.bodies.splice(i, 1);
  }

  step(dt) {
    if (!this.enabled) return;
    for (const b of this.bodies) {
      // Character bodies are script/input-driven, exactly like kinematic —
      // whatever moveBy()/position= did to the mesh THIS frame is the
      // authoritative move. The impulse solver below never runs on these
      // bodies at all (see _detectContacts), so there's nothing to fight.
      if (b.type !== 'dynamic') {
        b.position.copy(b.mesh.position);
        b.rotation.copy(b.mesh.rotation);
      }
    }
    // OOB guard: reset any body that has escaped or gone NaN
    const OOB = 200;
    for (const b of this.bodies) {
      if (b.type !== 'dynamic' && b.type !== 'character') continue;
      const p = b.position;
      if (!isFinite(p.x)||!isFinite(p.y)||!isFinite(p.z)||Math.abs(p.x)>OOB||p.y<-OOB||Math.abs(p.z)>OOB) {
        b.resetToSpawn(); this._warmCache.clear();
      }
    }
    const subDt = dt / this.substeps;
    for (let sub = 0; sub < this.substeps; sub++) {
      // 1. Integrate velocities (gravity + damping) — dynamic bodies only;
      // character bodies get their own gravity/depenetration pass below.
      for (const b of this.bodies) { if (b.type === 'dynamic') b.integrateVelocities(subDt, this.gravity); }

      // 2. Slice this substep further if anything is moving fast enough
      // relative to its own (or a partner's) size to risk tunneling clean
      // through a thin collider in one go — e.g. a fast fall onto the
      // ~0.1-thick ground, which a single overlap test per substep would
      // never catch since the body is fully above the floor at the start
      // and fully below it at the end, never overlapping at a sampled instant.
      const microSteps = this._microStepsNeeded(subDt);
      const mdt = subDt / microSteps;
      for (let m = 0; m < microSteps; m++) {
        // 3. Detect contacts ONCE for this micro-step (dynamic/static/
        // kinematic pairs only — character bodies are excluded entirely).
        const contacts = this._detectContacts();
        // 4. Solve velocities: several sequential-impulse iterations over the
        // SAME fixed contact set, so multi-contact situations (e.g. resting on
        // the floor while leaning on a neighbor) actually converge together
        // instead of each pair being resolved once in isolation and stomping
        // on the next pair's resolution.
        this._solveVelocities(contacts, mdt);
        // 5. Integrate positions from the solved velocities
        for (const b of this.bodies) { if (b.type === 'dynamic') b.integratePositions(mdt); }
        // 6. Position correction as PSEUDO-velocity (split impulse): pushes
        // overlapping bodies apart directly in position, fully separated from
        // the real velocities resolved above, so correcting penetration never
        // adds energy to the simulation (no "popping" or bouncing gain).
        this._correctPositions(contacts);
        // 7. Character bodies: gravity integrates into their own owned
        // vertical speed, then a dedicated depenetration sweep (NOT the
        // impulse solver) pushes them out of anything solid — same idea
        // as kinematic push-out, just always-on for a script-driven mover.
        for (const b of this.bodies) { if (b.type === 'character') this._stepCharacter(b, mdt); }
      }
    }
  }

  // ── Character controller pass ─────────────────────────────────────────
  // Runs once per micro-step, after script-driven X/Z motion is already
  // baked into b.mesh.position (and copied to b.position at the top of
  // step()). This function only ever ADDS: gravity integration on Y, then
  // axis-separated depenetration against every other collision-enabled
  // body (static/kinematic/dynamic/other characters). It never reads or
  // writes linearVel, never enters the sequential-impulse solver, and
  // never gets its position overwritten by integratePositions() — so a
  // script's moveBy() this frame is always respected as-is, and the only
  // thing layered on top is "don't let the box end up inside a solid".
  _stepCharacter(b, dt) {
    if (!b.collisionEnabled) {
      b.charVelY += this.gravity * dt;
      b.position.y += b.charVelY * dt;
      b.mesh.position.copy(b.position);
      return;
    }
    // Gravity — integrated on the character's own owned vertical speed,
    // separate from any script writes to position this frame.
    b.charVelY += this.gravity * dt;
    b.position.y += b.charVelY * dt;

    // Shape-accurate depenetration via the same GJK/EPA the rest of the
    // engine uses for dynamic bodies — NOT an axis-aligned box test.
    // An AABB test here sizes the character's push-out box against every
    // other object's UNROTATED local half-extents, so a rotated wall,
    // ramp, or wedge gets a phantom box stretched out around its full
    // rotated footprint — solid empty space floating well past the
    // object's actual visible edges (the "invisible walls" bug). Running
    // the exact convex-shape test here means the collision volume always
    // matches the shape actually drawn, rotated or not.
    let grounded = false;
    for (let iter = 0; iter < 3; iter++) {
      let deepest = null, deepestDepth = 0;
      for (const other of this.bodies) {
        if (other === b) continue;
        if (!other.collisionEnabled) continue;
        if (other.type === 'dynamic' && !other._awake) continue;
        const result = gjkEpa(
          b.collider, b.rotation, b.mesh.scale, b.position,
          other.collider, other.rotation, other.mesh.scale, other.position
        );
        if (!result.hit) continue;
        if (result.depth > deepestDepth) { deepestDepth = result.depth; deepest = { other, result }; }
      }
      if (!deepest) break;
      const { other, result } = deepest;
      // result.normal points from B (other) toward A (b) by gjkEpa's convention.
      const n = result.normal;
      b.position.x += n.x * result.depth;
      b.position.y += n.y * result.depth;
      b.position.z += n.z * result.depth;
      if (n.y > 0.5) {
        grounded = true;
        if (b.charVelY < 0) b.charVelY = 0;
      } else if (n.y < -0.5 && b.charVelY > 0) {
        b.charVelY = 0;
      }
      // A dynamic body under/beside the character gets gently pushed back
      // in return, so standing on or bumping a light prop doesn't feel
      // like touching an immovable wall.
      if (other.type === 'dynamic') {
        if (n.y > 0.5) {
          other.position.y -= result.depth * 0.5;
          if (other.linearVel.y > 0) other.linearVel.y = 0;
        } else {
          other.applyImpulse(new Vec3(-n.x*other.mass*2, -n.y*other.mass*2, -n.z*other.mass*2), new Vec3(0,0,0));
        }
      }
    }
    b.grounded = grounded;
    b.mesh.position.copy(b.position);
  }

  // Returns how many equal slices a substep of length subDt should be split
  // into so that no dynamic body travels more than ~35% of the smallest
  // extent it could be colliding with (itself or any other body) in one slice.
  _microStepsNeeded(subDt) {
    let minExtent = Infinity;
    let maxSpeed = 0;
    for (const b of this.bodies) {
      const ext = colliderMinExtent(b.collider);
      if (ext < minExtent) minExtent = ext;
      if (b.type === 'dynamic') {
        const speed = Vec3.len(b.linearVel);
        if (speed > maxSpeed) maxSpeed = speed;
      }
    }
    if (!isFinite(minExtent) || maxSpeed <= 1e-6) return 1;
    const travel = maxSpeed * subDt;
    const safeTravel = Math.max(minExtent * 0.35, 1e-4);
    const needed = Math.ceil(travel / safeTravel);
    return Math.max(1, Math.min(needed, 8)); // cap to keep cost bounded
  }

  // ── Broad/narrow phase: build the contact manifold for this micro-step ──
  _detectContacts() {
    const bodies = this.bodies;
    const contacts = [];
    for (let i=0; i<bodies.length; i++) {
      const bA = bodies[i];
      for (let j=i+1; j<bodies.length; j++) {
        const bB = bodies[j];
        // Character bodies never enter the sequential-impulse solver — they
        // get their own depenetration pass in _stepCharacter() instead, so
        // a script's position writes are never fought by a second system.
        if (bA.type==='character' || bB.type==='character') continue;
        if (bA.type==='static' && bB.type==='static') continue;
        if (!bA.collisionEnabled || !bB.collisionEnabled) continue;
        if (!bA._awake && !bB._awake) continue;

        const result = gjkEpa(
          bA.collider, bA.rotation, bA.mesh.scale, bA.position,
          bB.collider, bB.rotation, bB.mesh.scale, bB.position
        );
        if (!result.hit) continue;

        const { depth, normal, contactA, contactB } = result;
        let cp = new Vec3((contactA.x+contactB.x)*0.5, (contactA.y+contactB.y)*0.5, (contactA.z+contactB.z)*0.5);
        // Clamp the contact point into the world-space AABB overlap of the
        // two bodies. EPA's raw contactA/contactB are witness points from
        // each shape's support() function, which for a flat box face always
        // returns one of that face's CORNERS (support() picks ±h per axis
        // from the query direction's sign) — never a point near the actual
        // touching region. For a small object overlapping a large flat
        // plane, that corner can be many units away from directly under the
        // object, producing a contact arm (rA/rB) far larger than either
        // shape actually is. That inflates the angular-inertia term in
        // effMassN, which crushes the effective corrective impulse the
        // solver computes — a contact was being detected and even correctly
        // signed, but the impulse it produced was too small by an order of
        // magnitude to actually stop the fall, leaving velocity to grow
        // unbounded frame after frame while position-correction alone
        // (a separate, non-physical hack) kept the body from visibly
        // sinking. Clamping into the true overlap region is a safe,
        // guaranteed-plausible fix without needing a full contact-manifold
        // clipper: the real contact can never be outside either body's own
        // bounding box, so this only ever pulls a bad corner-point back
        // toward the truth, never perturbs an already-good contact point
        // by more than the clamp's own slack.
        const heA = colliderHalfExtentsWorld(bA), heB = colliderHalfExtentsWorld(bB);
        const clampAxis = (v, center, half) => Math.max(center-half, Math.min(center+half, v));
        cp = new Vec3(
          clampAxis(clampAxis(cp.x, bA.position.x, heA.x), bB.position.x, heB.x),
          clampAxis(clampAxis(cp.y, bA.position.y, heA.y), bB.position.y, heB.y),
          clampAxis(clampAxis(cp.z, bA.position.z, heA.z), bB.position.z, heB.z),
        );
        const rA = Vec3.sub(cp, bA.position);
        const rB = Vec3.sub(cp, bB.position);

        // Precompute the tangent basis once per contact (not per iteration)
        // from the relative velocity at the moment of detection — this is
        // the friction direction the solver iterations will work along.
        // Uses the same (vB - vA) convention as the solver above (normal
        // points from A toward B), so vn0 is negative for an approaching
        // contact — required for restitutionBias below to trigger only on
        // real approach speed, not on every contact regardless of motion.
        const vB0 = Vec3.addScaled(bB.linearVel, Vec3.crossStatic(bB.angularVel, rB), 1);
        const vA0 = Vec3.addScaled(bA.linearVel, Vec3.crossStatic(bA.angularVel, rA), 1);
        const relV0 = Vec3.sub(vB0, vA0);
        const vn0 = Vec3.dot(relV0, normal);
        const relVT0 = Vec3.sub(relV0, new Vec3(normal.x*vn0, normal.y*vn0, normal.z*vn0));
        const tvLen0 = Vec3.len(relVT0);
        const tangent = tvLen0 > 1e-6
          ? new Vec3(relVT0.x/tvLen0, relVT0.y/tvLen0, relVT0.z/tvLen0)
          : Vec3.norm(Vec3.crossStatic(normal, Math.abs(normal.x) < 0.9 ? new Vec3(1,0,0) : new Vec3(0,1,0)));

        // Restitution bias is computed ONCE from the initial approach speed,
        // not recomputed every iteration — otherwise it chases its own tail
        // as velocity changes mid-solve and can pump energy into stacks.
        const e = Math.min(bA.restitution, bB.restitution);
        const restitutionBias = vn0 < -0.5 ? -e * vn0 : 0; // small bounces are damped to avoid jitter

        const totalInvMass = bA.invMass + bB.invMass;
        const iIA = bA._rotateInvInertia(), iIB = bB._rotateInvInertia();
        const rxnA = Vec3.crossStatic(rA, normal), rxnB = Vec3.crossStatic(rB, normal);
        const angTermN_A = Vec3.dot(Vec3.crossStatic(new Vec3(rxnA.x*iIA[0],rxnA.y*iIA[1],rxnA.z*iIA[2]), rA), normal);
        const angTermN_B = Vec3.dot(Vec3.crossStatic(new Vec3(rxnB.x*iIB[0],rxnB.y*iIB[1],rxnB.z*iIB[2]), rB), normal);
        const effMassN = totalInvMass + angTermN_A + angTermN_B;

        const rxtA = Vec3.crossStatic(rA, tangent), rxtB = Vec3.crossStatic(rB, tangent);
        const angTermT_A = Vec3.dot(Vec3.crossStatic(new Vec3(rxtA.x*iIA[0],rxtA.y*iIA[1],rxtA.z*iIA[2]), rA), tangent);
        const angTermT_B = Vec3.dot(Vec3.crossStatic(new Vec3(rxtB.x*iIB[0],rxtB.y*iIB[1],rxtB.z*iIB[2]), rB), tangent);
        const effMassT = totalInvMass + angTermT_A + angTermT_B;

        const key = bA._id + '|' + bB._id;
        const warm = this._warmCache.get(key);

        contacts.push({
          bA, bB, normal, tangent, depth, rA, rB,
          totalInvMass, effMassN: effMassN || 1e-10, effMassT: effMassT || 1e-10,
          mu: Math.sqrt(bA.friction * bB.friction),
          restitutionBias,
          key,
          accumN: warm ? warm.jn : 0,
          accumT: warm ? warm.jt : 0,
        });
      }
    }
    return contacts;
  }

  // ── Velocity solve: sequential impulse, several iterations over the same
  // fixed contact set so multi-contact configurations converge together ──
  _solveVelocities(contacts, dt) {
    if (contacts.length === 0) return;

    // Warm start: apply last micro-step's accumulated impulses for matching
    // contacts before iterating, so the solver starts close to the right
    // answer instead of from zero every single step (this is what keeps
    // resting stacks stable instead of slowly sinking into each other).
    for (const c of contacts) {
      if (c.accumN === 0 && c.accumT === 0) continue;
      const jVec = new Vec3(c.normal.x*c.accumN + c.tangent.x*c.accumT,
                             c.normal.y*c.accumN + c.tangent.y*c.accumT,
                             c.normal.z*c.accumN + c.tangent.z*c.accumT);
      c.bB.applyImpulse(jVec, c.rB);
      c.bA.applyImpulse(new Vec3(-jVec.x,-jVec.y,-jVec.z), c.rA);
    }

    for (let iter = 0; iter < this.solverIterations; iter++) {
      for (const c of contacts) {
        const { bA, bB, normal, tangent, rA, rB } = c;

        // Recompute relative velocity at contact (changes each iteration as
        // other contacts apply their own impulses — this coupling is exactly
        // what lets stacked/leaning configurations settle correctly instead
        // of each pair being resolved in isolation).
        // Relative velocity of B with respect to A, projected onto the
        // contact normal (which gjkEpa/EPA always returns pointing FROM A
        // TOWARD B). With that convention, the pair is APPROACHING when
        // vn < 0 (B moving toward A along -normal) and separating when
        // vn > 0. Using (vA - vB) here instead of (vB - vA) silently flips
        // that sign — every genuinely-approaching contact then read as
        // "separating," so the impulse clamp below (accumulated impulse
        // can only push, never pull) threw the corrective impulse away
        // every single iteration. That's what let gravity add unbounded
        // downward velocity to a body frame after frame while only the
        // separate, non-physical position-correction pass kept it from
        // visibly sinking — resting objects looked fine sitting still but
        // were secretly carrying huge fake velocity, which is why contact
        // interactions (bumps, being pushed, sliding off an edge) came out
        // wrong even though basic "does it fall and land" looked plausible.
        const vB = Vec3.addScaled(bB.linearVel, Vec3.crossStatic(bB.angularVel, rB), 1);
        const vA = Vec3.addScaled(bA.linearVel, Vec3.crossStatic(bA.angularVel, rA), 1);
        const relV = Vec3.sub(vB, vA);

        // Normal impulse, clamped so accumulated impulse never goes negative
        // (a contact can only push, never pull — this is what "non-buggy"
        // collision actually means: a constraint solved toward zero
        // violation, not a single stop-dead correction).
        const vn = Vec3.dot(relV, normal);
        let dJn = -(vn - c.restitutionBias) / c.effMassN;
        const newAccumN = Math.max(0, c.accumN + dJn);
        dJn = newAccumN - c.accumN;
        c.accumN = newAccumN;
        // Impulse direction must match the (vB - vA) convention above: a
        // positive dJn (pushing apart) accelerates B along +normal and A
        // along -normal, since normal points from A toward B.
        const jnVec = new Vec3(normal.x*dJn, normal.y*dJn, normal.z*dJn);
        bB.applyImpulse(jnVec, rB);
        bA.applyImpulse(new Vec3(-jnVec.x,-jnVec.y,-jnVec.z), rA);

        // Friction impulse, clamped by Coulomb's law against the CURRENT
        // running total normal impulse (not just this iteration's), which is
        // what accumulated-impulse clamping means in a real solver.
        const vB2 = Vec3.addScaled(bB.linearVel, Vec3.crossStatic(bB.angularVel, rB), 1);
        const vA2 = Vec3.addScaled(bA.linearVel, Vec3.crossStatic(bA.angularVel, rA), 1);
        const relV2 = Vec3.sub(vB2, vA2);
        const vt = Vec3.dot(relV2, tangent);
        let dJt = -vt / c.effMassT;
        const maxFriction = c.mu * c.accumN;
        const newAccumT = Math.max(-maxFriction, Math.min(maxFriction, c.accumT + dJt));
        dJt = newAccumT - c.accumT;
        c.accumT = newAccumT;
        const jtVec = new Vec3(tangent.x*dJt, tangent.y*dJt, tangent.z*dJt);
        bB.applyImpulse(jtVec, rB);
        bA.applyImpulse(new Vec3(-jtVec.x,-jtVec.y,-jtVec.z), rA);
      }
    }

    // Cache accumulated impulses for next micro-step's warm start, and wake
    // sleeping bodies that ended up in contact.
    this._warmCache.clear();
    for (const c of contacts) {
      this._warmCache.set(c.key, { jn: c.accumN, jt: c.accumT });
      if (!c.bA._awake) { c.bA._awake = true; c.bA._sleepTimer = 0; }
      if (!c.bB._awake) { c.bB._awake = true; c.bB._sleepTimer = 0; }
    }
  }

  // ── Split-impulse position correction: directly separates overlapping
  // bodies using pseudo-velocities, kept entirely separate from the real
  // velocity solve above so fixing penetration never adds kinetic energy ──
  _correctPositions(contacts) {
    const slop = 0.002;
    const percent = 0.4;
    for (const c of contacts) {
      const { bA, bB, normal, depth, totalInvMass } = c;
      const correction = Math.max(depth - slop, 0) * percent;
      if (correction <= 0 || totalInvMass <= 1e-10) continue;
      const cx=normal.x*correction/totalInvMass, cy=normal.y*correction/totalInvMass, cz=normal.z*correction/totalInvMass;
      if (bA.type==='dynamic') { bA.position.x-=cx*bA.invMass; bA.position.y-=cy*bA.invMass; bA.position.z-=cz*bA.invMass; }
      if (bB.type==='dynamic') { bB.position.x+=cx*bB.invMass; bB.position.y+=cy*bB.invMass; bB.position.z+=cz*bB.invMass; }
    }
  }

  resetAll() {
    this._warmCache.clear();
    for (const b of this.bodies) b.resetToSpawn();
  }
}

/* ------------------------------ 7. CLOCK ----------------------------------- */

