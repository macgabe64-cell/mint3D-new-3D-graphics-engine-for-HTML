// Mint3D — loaders.js
// Geometry (procedural + buffer builder), OBJLoader, STLLoader, GLTFLoader, ModelImporter.

import { Vec3, Mat4, Quat } from "./math.js";

export class Geometry {
  constructor(positions, normals, uvs, indices) {
    this.positions = positions; // Float32Array, 3 per vertex
    this.normals = normals;     // Float32Array, 3 per vertex
    this.uvs = uvs;             // Float32Array, 2 per vertex
    this.indices = indices;     // Uint16Array / Uint32Array
    this._computeBounds();

    // --- Skinning data (only set for imported rigged meshes) ---------------
    // joints: Uint16Array, 4 per vertex (joint index within the owning
    //   Skeleton.bones array — matches glTF's JOINTS_0).
    // weights: Float32Array, 4 per vertex, sums to ~1 per vertex (WEIGHTS_0).
    // bindPositions/bindNormals: an untouched copy of the bind-pose vertex
    //   data. CPU skinning always blends from THIS snapshot into
    //   `positions`/`normals` each frame rather than re-skinning already-
    //   deformed data, so the mesh can never drift or compound error over
    //   time the way repeatedly skinning skinned output would.
    this.joints = null;
    this.weights = null;
    this.bindPositions = null;
    this.bindNormals = null;
    this.skeleton = null; // the Skeleton this geometry is bound to, if any
  }

  // Local-space axis-aligned bounding box, used for accurate raycasting
  // (object picking) and gizmo-radius framing — much more reliable than
  // guessing a fixed selection radius, especially for imported models
  // whose parts can be any size or aspect ratio.
  _computeBounds() {
    const p = this.positions;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < p.length; i += 3) {
      const x = p[i], y = p[i+1], z = p[i+2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    if (!isFinite(minX)) { minX = minY = minZ = -0.01; maxX = maxY = maxZ = 0.01; }
    this.boundsMin = new Vec3(minX, minY, minZ);
    this.boundsMax = new Vec3(maxX, maxY, maxZ);
    // Keep a reference to raw positions for convex-hull collider sampling
    this._rawPositions = p;
  }

  static cube(size = 1) {
    const s = size / 2;
    // 24 verts (4 per face) so each face gets correct flat normals.
    const positions = new Float32Array([
      // +X
      s,-s,-s,  s, s,-s,  s, s, s,  s,-s, s,
      // -X
      -s,-s, s, -s, s, s, -s, s,-s, -s,-s,-s,
      // +Y
      -s, s,-s, -s, s, s,  s, s, s,  s, s,-s,
      // -Y
      -s,-s, s, -s,-s,-s,  s,-s,-s,  s,-s, s,
      // +Z
      -s,-s, s,  s,-s, s,  s, s, s, -s, s, s,
      // -Z
      s,-s,-s, -s,-s,-s, -s, s,-s,  s, s,-s,
    ]);

    const normals = new Float32Array([
      1,0,0, 1,0,0, 1,0,0, 1,0,0,
      -1,0,0, -1,0,0, -1,0,0, -1,0,0,
      0,1,0, 0,1,0, 0,1,0, 0,1,0,
      0,-1,0, 0,-1,0, 0,-1,0, 0,-1,0,
      0,0,1, 0,0,1, 0,0,1, 0,0,1,
      0,0,-1, 0,0,-1, 0,0,-1, 0,0,-1,
    ]);

    const uvs = new Float32Array([
      0,0, 0,1, 1,1, 1,0,
      0,0, 0,1, 1,1, 1,0,
      0,0, 0,1, 1,1, 1,0,
      0,0, 0,1, 1,1, 1,0,
      0,0, 0,1, 1,1, 1,0,
      0,0, 0,1, 1,1, 1,0,
    ]);

    const indices = new Uint16Array([
      0,1,2,  0,2,3,        // +X
      4,5,6,  4,6,7,        // -X
      8,9,10, 8,10,11,      // +Y
      12,13,14, 12,14,15,   // -Y
      16,17,18, 16,18,19,   // +Z
      20,21,22, 20,22,23,   // -Z
    ]);

    return new Geometry(positions, normals, uvs, indices);
  }

  // --- UV sphere ---
  static sphere(radius = 1, widthSegs = 24, heightSegs = 16) {
    const positions = [], normals = [], uvs = [], indices = [];
    for (let y = 0; y <= heightSegs; y++) {
      const v = y / heightSegs;
      const theta = v * Math.PI; // 0..PI
      const sinT = Math.sin(theta), cosT = Math.cos(theta);
      for (let x = 0; x <= widthSegs; x++) {
        const u = x / widthSegs;
        const phi = u * Math.PI * 2; // 0..2PI
        const sinP = Math.sin(phi), cosP = Math.cos(phi);
        const nx = sinT * cosP, ny = cosT, nz = sinT * sinP;
        positions.push(radius * nx, radius * ny, radius * nz);
        normals.push(nx, ny, nz);
        uvs.push(u, 1 - v);
      }
    }
    const rowSize = widthSegs + 1;
    for (let y = 0; y < heightSegs; y++) {
      for (let x = 0; x < widthSegs; x++) {
        const a = y * rowSize + x;
        const b = a + rowSize;
        // CCW from outside (matches cube winding + back-face cull)
        indices.push(a, a + 1, b,  b, a + 1, b + 1);
      }
    }
    return new Geometry(
      new Float32Array(positions), new Float32Array(normals),
      new Float32Array(uvs), Geometry._packIndices(indices)
    );
  }

  // --- Flat plane on XZ, facing +Y (double-sided: visible and correctly lit from both above and below) ---
  static plane(width = 1, depth = 1, widthSegs = 1, depthSegs = 1) {
    const positions = [], normals = [], uvs = [], indices = [];
    const hw = width / 2, hd = depth / 2;
    const rowSize = widthSegs + 1;
    const vertsPerSide = rowSize * (depthSegs + 1);

    // Top-facing vertices (normal +Y)
    for (let z = 0; z <= depthSegs; z++) {
      const v = z / depthSegs;
      for (let x = 0; x <= widthSegs; x++) {
        const u = x / widthSegs;
        positions.push(-hw + u * width, 0, -hd + v * depth);
        normals.push(0, 1, 0);
        uvs.push(u, v);
      }
    }
    // Bottom-facing vertices (same positions, normal -Y) — duplicated rather than
    // shared so each side gets correct flat shading independent of the other.
    for (let z = 0; z <= depthSegs; z++) {
      const v = z / depthSegs;
      for (let x = 0; x <= widthSegs; x++) {
        const u = x / widthSegs;
        positions.push(-hw + u * width, 0, -hd + v * depth);
        normals.push(0, -1, 0);
        uvs.push(u, v);
      }
    }

    for (let z = 0; z < depthSegs; z++) {
      for (let x = 0; x < widthSegs; x++) {
        const a = z * rowSize + x;
        const b = a + rowSize;
        // Top side: as in the original single-sided plane
        indices.push(a, a + 1, b,  a + 1, b + 1, b);
        // Bottom side: same quad on the duplicated vertex set, with each
        // triangle's vertex order exactly reversed so it faces outward
        // (downward) instead of upward.
        const a2 = a + vertsPerSide, b2 = b + vertsPerSide;
        indices.push(a2, b2, a2 + 1,  a2 + 1, b2, b2 + 1);
        // (reversal of `a,a+1,b` is `a,b,a+1`; of `a+1,b+1,b` is `a+1,b,b+1`)
      }
    }
    return new Geometry(
      new Float32Array(positions), new Float32Array(normals),
      new Float32Array(uvs), Geometry._packIndices(indices)
    );
  }

  // --- Cylinder, or a cone if topRadius = 0 ---
  static cylinder(radiusTop = 1, radiusBottom = 1, height = 2, radialSegs = 20) {
    const positions = [], normals = [], uvs = [], indices = [];
    const halfH = height / 2;
    const slope = (radiusBottom - radiusTop) / height; // for correct side normals

    // side surface
    for (let y = 0; y <= 1; y++) {
      const v = y; // 0 = bottom, 1 = top
      const r = radiusBottom + (radiusTop - radiusBottom) * v;
      const py = -halfH + v * height;
      for (let i = 0; i <= radialSegs; i++) {
        const u = i / radialSegs;
        const theta = u * Math.PI * 2;
        const cx = Math.cos(theta), cz = Math.sin(theta);
        positions.push(r * cx, py, r * cz);
        const n = new Vec3(cx, slope, cz).normalize();
        normals.push(n.x, n.y, n.z);
        uvs.push(u, v);
      }
    }
    const rowSize = radialSegs + 1;
    for (let i = 0; i < radialSegs; i++) {
      const a = i, b = a + rowSize;
      indices.push(a, b, a + 1,  b, b + 1, a + 1);
    }

    // helper to add a flat disc cap
    const addCap = (radius, y, isTop) => {
      const base = positions.length / 3;
      positions.push(0, y, 0);
      normals.push(0, isTop ? 1 : -1, 0);
      uvs.push(0.5, 0.5);
      for (let i = 0; i <= radialSegs; i++) {
        const theta = (i / radialSegs) * Math.PI * 2;
        const cx = Math.cos(theta), cz = Math.sin(theta);
        positions.push(radius * cx, y, radius * cz);
        normals.push(0, isTop ? 1 : -1, 0);
        uvs.push(0.5 + 0.5 * cx, 0.5 + 0.5 * cz);
      }
      for (let i = 0; i < radialSegs; i++) {
        // Fan winding must be CCW as seen from outside the cap (matches the
        // back-face cull convention used everywhere else). The bottom cap
        // (viewed from -Y, i.e. from below) and top cap (viewed from +Y,
        // i.e. from above) need opposite index order to both face outward.
        if (isTop) indices.push(base, base + i + 2, base + i + 1);
        else indices.push(base, base + i + 1, base + i + 2);
      }
    };
    if (radiusTop > 0.0001) addCap(radiusTop, halfH, true);
    if (radiusBottom > 0.0001) addCap(radiusBottom, -halfH, false);

    return new Geometry(
      new Float32Array(positions), new Float32Array(normals),
      new Float32Array(uvs), Geometry._packIndices(indices)
    );
  }

  static cone(radius = 1, height = 2, radialSegs = 20) {
    return Geometry.cylinder(0, radius, height, radialSegs);
  }

  // --- Torus (donut) in the XY plane ---
  static torus(radius = 1, tube = 0.35, radialSegs = 16, tubularSegs = 32) {
    const positions = [], normals = [], uvs = [], indices = [];
    for (let j = 0; j <= radialSegs; j++) {
      const v = j / radialSegs * Math.PI * 2;
      for (let i = 0; i <= tubularSegs; i++) {
        const u = i / tubularSegs * Math.PI * 2;
        const cx = (radius + tube * Math.cos(v)) * Math.cos(u);
        const cy = (radius + tube * Math.cos(v)) * Math.sin(u);
        const cz = tube * Math.sin(v);
        positions.push(cx, cy, cz);

        const centerX = radius * Math.cos(u), centerY = radius * Math.sin(u);
        const n = new Vec3(cx - centerX, cy - centerY, cz).normalize();
        normals.push(n.x, n.y, n.z);
        uvs.push(i / tubularSegs, j / radialSegs);
      }
    }
    const rowSize = tubularSegs + 1;
    for (let j = 0; j < radialSegs; j++) {
      for (let i = 0; i < tubularSegs; i++) {
        const a = j * rowSize + i, b = a + rowSize;
        indices.push(a, a + 1, b,  b, a + 1, b + 1);
      }
    }
    return new Geometry(
      new Float32Array(positions), new Float32Array(normals),
      new Float32Array(uvs), Geometry._packIndices(indices)
    );
  }

  // --- Capsule: cylinder body + two hemisphere caps ---
  static capsule(radius = 0.4, height = 1.2, radialSegs = 20, capSegs = 8) {
    const positions = [], normals = [], uvs = [], indices = [];
    const halfH = height / 2;

    // Top hemisphere
    for (let y = 0; y <= capSegs; y++) {
      const theta = (y / capSegs) * (Math.PI / 2);
      const sinT = Math.sin(theta), cosT = Math.cos(theta);
      for (let x = 0; x <= radialSegs; x++) {
        const phi = (x / radialSegs) * Math.PI * 2;
        const nx = sinT * Math.cos(phi), ny = cosT, nz = sinT * Math.sin(phi);
        positions.push(radius * nx, halfH + radius * ny, radius * nz);
        normals.push(nx, ny, nz);
        uvs.push(x / radialSegs, y / capSegs * 0.25);
      }
    }
    // Bottom hemisphere
    for (let y = 0; y <= capSegs; y++) {
      const theta = (Math.PI / 2) + (y / capSegs) * (Math.PI / 2);
      const sinT = Math.sin(theta), cosT = Math.cos(theta);
      for (let x = 0; x <= radialSegs; x++) {
        const phi = (x / radialSegs) * Math.PI * 2;
        const nx = sinT * Math.cos(phi), ny = cosT, nz = sinT * Math.sin(phi);
        positions.push(radius * nx, -halfH + radius * ny, radius * nz);
        normals.push(nx, ny, nz);
        uvs.push(x / radialSegs, 0.75 + y / capSegs * 0.25);
      }
    }
    const rowSize = radialSegs + 1;
    const totalRows = (capSegs + 1) * 2;
    for (let row = 0; row < totalRows - 1; row++) {
      for (let col = 0; col < radialSegs; col++) {
        const a = row * rowSize + col, b = a + rowSize;
        indices.push(a, a + 1, b,  b, a + 1, b + 1);
      }
    }
    return new Geometry(new Float32Array(positions), new Float32Array(normals), new Float32Array(uvs), Geometry._packIndices(indices));
  }

  // --- Diamond (double pyramid) ---
  static diamond(radius = 0.6, topH = 0.5, bottomH = 1.1, segs = 8) {
    const positions = [], normals = [], uvs = [], indices = [];
    const topY = topH, botY = -bottomH;

    // Build ring of points at equator
    const ring = [];
    for (let i = 0; i < segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      ring.push([Math.cos(a) * radius, 0, Math.sin(a) * radius]);
    }

    const addFace = (p0, p1, p2) => {
      const edge1 = [p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]];
      const edge2 = [p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2]];
      const n = [
        edge1[1]*edge2[2] - edge1[2]*edge2[1],
        edge1[2]*edge2[0] - edge1[0]*edge2[2],
        edge1[0]*edge2[1] - edge1[1]*edge2[0]
      ];
      const len = Math.sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]) || 1;
      const base = positions.length / 3;
      for (const p of [p0, p1, p2]) { positions.push(...p); normals.push(n[0]/len, n[1]/len, n[2]/len); uvs.push(0.5, 0.5); }
      indices.push(base, base+1, base+2);
    };

    for (let i = 0; i < segs; i++) {
      const a = ring[i], b = ring[(i+1) % segs];
      addFace([0, topY, 0], b, a);   // top cap
      addFace([0, botY, 0], a, b);   // bottom cap
    }
    return new Geometry(new Float32Array(positions), new Float32Array(normals), new Float32Array(uvs), Geometry._packIndices(indices));
  }

  // --- Icosphere (subdivided icosahedron) ---
  static icosphere(radius = 0.8, subdivisions = 2) {
    const t = (1 + Math.sqrt(5)) / 2;
    let verts = [
      [-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],[t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]
    ].map(v => { const l = Math.sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); return v.map(x=>x/l); });

    let faces = [
      [0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
      [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]
    ];

    const midCache = new Map();
    const midPoint = (a, b) => {
      const key = Math.min(a,b)*1000+Math.max(a,b);
      if (midCache.has(key)) return midCache.get(key);
      const v = [0,1,2].map(i => (verts[a][i]+verts[b][i])/2);
      const l = Math.sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
      verts.push(v.map(x=>x/l));
      const idx = verts.length - 1;
      midCache.set(key, idx);
      return idx;
    };

    for (let s = 0; s < subdivisions; s++) {
      const newFaces = [];
      for (const [a,b,c] of faces) {
        const ab = midPoint(a,b), bc = midPoint(b,c), ca = midPoint(c,a);
        newFaces.push([a,ab,ca],[b,bc,ab],[c,ca,bc],[ab,bc,ca]);
      }
      faces = newFaces;
    }

    const positions = [], normals = [], uvs = [], idxArr = [];
    for (const v of verts) { positions.push(v[0]*radius, v[1]*radius, v[2]*radius); normals.push(v[0], v[1], v[2]); uvs.push(0.5, 0.5); }
    for (const [a,b,c] of faces) idxArr.push(a,b,c);
    return new Geometry(new Float32Array(positions), new Float32Array(normals), new Float32Array(uvs), Geometry._packIndices(idxArr));
  }

  // --- Triangular prism ---
  static prism(size = 0.8, depth = 1.2) {
    const s = size, h = depth / 2;
    const sq3 = Math.sqrt(3);
    // Equilateral triangle vertices
    const pts = [[0, s, 0], [-sq3/2*s, -s/2, 0], [sq3/2*s, -s/2, 0]];
    const positions = [], normals = [], uvs = [], indices = [];

    // Front face (z = +h)
    const addTri = (p0, p1, p2) => {
      const e1 = [p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]];
      const e2 = [p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2]];
      const n = [e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0]];
      const l = Math.sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]) || 1;
      const base = positions.length/3;
      for (const p of [p0,p1,p2]) { positions.push(...p); normals.push(n[0]/l, n[1]/l, n[2]/l); uvs.push(0.5,0.5); }
      indices.push(base, base+1, base+2);
    };

    addTri([pts[0][0],pts[0][1], h], [pts[1][0],pts[1][1], h], [pts[2][0],pts[2][1], h]);
    addTri([pts[0][0],pts[0][1],-h], [pts[2][0],pts[2][1],-h], [pts[1][0],pts[1][1],-h]);

    const addQuad = (p0, p1, p2, p3) => { addTri(p0,p1,p2); addTri(p0,p2,p3); };
    for (let i = 0; i < 3; i++) {
      const a = pts[i], b = pts[(i+1)%3];
      addQuad([b[0],b[1],-h],[b[0],b[1], h],[a[0],a[1], h],[a[0],a[1],-h]);
    }
    return new Geometry(new Float32Array(positions), new Float32Array(normals), new Float32Array(uvs), Geometry._packIndices(indices));
  }

  // --- Star shape (extruded) ---
  static star(outerR = 0.8, innerR = 0.35, points = 5, depth = 0.3) {
    const positions = [], normals = [], uvs = [], indices = [];
    const pts = [];
    for (let i = 0; i < points * 2; i++) {
      const angle = (i / (points * 2)) * Math.PI * 2 - Math.PI / 2;
      const r = i % 2 === 0 ? outerR : innerR;
      pts.push([Math.cos(angle) * r, Math.sin(angle) * r]);
    }
    const h = depth / 2;
    const addTri = (p0, p1, p2) => {
      const e1 = [p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]];
      const e2 = [p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2]];
      const n = [e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0]];
      const l = Math.sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]) || 1;
      const base = positions.length/3;
      for (const p of [p0,p1,p2]) { positions.push(...p); normals.push(n[0]/l, n[1]/l, n[2]/l); uvs.push(0.5,0.5); }
      indices.push(base, base+1, base+2);
    };
    // Fan from center for top/bottom
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i+1)%pts.length];
      addTri([0,0,h], [a[0],a[1],h], [b[0],b[1],h]);
      addTri([0,0,-h], [b[0],b[1],-h], [a[0],a[1],-h]);
      addTri([a[0],a[1],h],[a[0],a[1],-h],[b[0],b[1],-h]);
      addTri([a[0],a[1],h],[b[0],b[1],-h],[b[0],b[1],h]);
    }
    return new Geometry(new Float32Array(positions), new Float32Array(normals), new Float32Array(uvs), Geometry._packIndices(indices));
  }

  // --- Arch (half-torus / gateway) ---
  static arch(radius = 0.8, tube = 0.22, segs = 16, tubeSegs = 12) {
    const positions = [], normals = [], uvs = [], indices = [];
    // Half torus from 0 to PI (in XY plane, opening downward)
    for (let j = 0; j <= tubeSegs; j++) {
      const v = j / tubeSegs;
      const tubeAngle = v * Math.PI * 2;
      for (let i = 0; i <= segs; i++) {
        const u = i / segs;
        const angle = u * Math.PI; // 0..PI only
        const cx = (radius + tube * Math.cos(tubeAngle)) * Math.cos(angle);
        const cy = (radius + tube * Math.cos(tubeAngle)) * Math.sin(angle);
        const cz = tube * Math.sin(tubeAngle);
        positions.push(cx, cy, cz);
        const centerX = radius * Math.cos(angle), centerY = radius * Math.sin(angle);
        const n = new Vec3(cx - centerX, cy - centerY, cz).normalize();
        normals.push(n.x, n.y, n.z);
        uvs.push(u, v);
      }
    }
    const rowSize = segs + 1;
    for (let j = 0; j < tubeSegs; j++) {
      for (let i = 0; i < segs; i++) {
        const a = j * rowSize + i, b = a + rowSize;
        indices.push(a, a+1, b,  b, a+1, b+1);
      }
    }
    return new Geometry(new Float32Array(positions), new Float32Array(normals), new Float32Array(uvs), Geometry._packIndices(indices));
  }
  static _packIndices(arr) {
    // Never spread a large array into Math.max — that blows the call stack for
    // models with hundreds of thousands of indices. A simple loop is O(n) and
    // works for any size.
    let max = 0;
    for (let i = 0; i < arr.length; i++) { if (arr[i] > max) max = arr[i]; }
    return max > 65535 ? new Uint32Array(arr) : new Uint16Array(arr);
  }

  // Builds a Geometry from raw arrays of vertices already expanded per-triangle
  // (used by the OBJ importer, where normals/uvs may need to be recomputed).
  static fromArrays(positions, normals, uvs, indices) {
    return new Geometry(
      positions instanceof Float32Array ? positions : new Float32Array(positions),
      normals instanceof Float32Array ? normals : new Float32Array(normals),
      uvs instanceof Float32Array ? uvs : new Float32Array(uvs),
      indices instanceof Uint32Array || indices instanceof Uint16Array ? indices : Geometry._packIndices(indices)
    );
  }

  // Attaches glTF skin data to this geometry and snapshots the current
  // (bind-pose) positions/normals to skin from every frame. Called once at
  // import time, right after the unskinned positions/normals have already
  // had the node's static world transform baked in by GLTFLoader.
  setSkinData(joints, weights, skeleton) {
    this.joints = joints;   // Uint16Array, 4 per vertex
    this.weights = weights; // Float32Array, 4 per vertex
    this.skeleton = skeleton;
    this.bindPositions = this.positions.slice();
    this.bindNormals = this.normals.slice();
  }

  // Linear blend skinning, CPU side: for each vertex, blend up to 4 joint
  // matrices (boneMatrices[j] = jointWorld * inverseBindMatrix, already
  // computed by Skeleton.updateBoneMatrices) by that vertex's weights, and
  // apply the blended matrix to the BIND-POSE position/normal. Writes the
  // result back into this.positions/this.normals in place — the exact
  // arrays already uploaded to the mesh's GPU buffers, so the caller just
  // needs to re-upload them (see Mesh.updateSkinnedBuffers).
  applySkin() {
    const sk = this.skeleton;
    if (!sk) return;
    const bp = this.bindPositions, bn = this.bindNormals;
    const J = this.joints, W = this.weights;
    const mats = sk.boneMatrices;
    const vertCount = bp.length / 3;

    // Scratch blended 4x3 (we only need the upper 3x4 of each joint matrix
    // for position, and the 3x3 for normals) accumulated per vertex.
    for (let i = 0; i < vertCount; i++) {
      const j0 = J[i*4], j1 = J[i*4+1], j2 = J[i*4+2], j3 = J[i*4+3];
      const w0 = W[i*4], w1 = W[i*4+1], w2 = W[i*4+2], w3 = W[i*4+3];

      // Blend the 4 joint matrices into one 4x4 weighted sum.
      let m00=0,m01=0,m02=0,m03=0, m10=0,m11=0,m12=0,m13=0, m20=0,m21=0,m22=0,m23=0;
      const accum = (jIdx, w) => {
        if (w <= 0) return;
        const e = mats[jIdx].e;
        m00 += e[0]*w; m01 += e[4]*w; m02 += e[8]*w;  m03 += e[12]*w;
        m10 += e[1]*w; m11 += e[5]*w; m12 += e[9]*w;  m13 += e[13]*w;
        m20 += e[2]*w; m21 += e[6]*w; m22 += e[10]*w; m23 += e[14]*w;
      };
      accum(j0, w0); accum(j1, w1); accum(j2, w2); accum(j3, w3);

      const px = bp[i*3], py = bp[i*3+1], pz = bp[i*3+2];
      this.positions[i*3]   = m00*px + m01*py + m02*pz + m03;
      this.positions[i*3+1] = m10*px + m11*py + m12*pz + m13;
      this.positions[i*3+2] = m20*px + m21*py + m22*pz + m23;

      // Normals use the same blended matrix's upper 3x3 (untranslated).
      // Good enough without a true inverse-transpose as long as joints
      // don't carry non-uniform scale, which covers the vast majority of
      // imported character rigs.
      const nx = bn[i*3], ny = bn[i*3+1], nz = bn[i*3+2];
      let rx = m00*nx + m01*ny + m02*nz;
      let ry = m10*nx + m11*ny + m12*nz;
      let rz = m20*nx + m21*ny + m22*nz;
      const len = Math.sqrt(rx*rx + ry*ry + rz*rz) || 1;
      this.normals[i*3] = rx/len; this.normals[i*3+1] = ry/len; this.normals[i*3+2] = rz/len;
    }
  }
}


/* --------------------------- 3b. MODEL IMPORT ----------------------------- */

// Full Wavefront .obj parser: handles v/vn/vt/f (triangles and n-gons),
// multi-object/group splitting (o/g tags), usemtl per-face material assignment,
// mtllib references (loaded asynchronously), smooth-normal generation (s tag),
// and negative/relative OBJ indices. Returns an array of parts (one per
// object/group+material combination) so complex multi-material models import
// correctly as separate meshes.
export class OBJLoader {
  // Parse OBJ + optional MTL text into an array of geometry parts.
  // mtlMap: Map<name, {color, image}> already resolved by the caller.
  // Async (not just for API consistency): the line-parsing loop below
  // yields back to the browser periodically on large files, so a huge
  // multi-hundred-thousand-line OBJ doesn't lock up the tab as one
  // uninterrupted synchronous pass — without this, the whole import
  // (including the loading overlay meant to show progress) would freeze
  // solid until parsing finished, which on very large files could trip a
  // "page unresponsive" browser warning or, on memory-constrained mobile
  // devices, crash the tab outright before anything ever rendered.
  static async parse(text, mtlMap = new Map()) {
    const positions = [], normals = [], uvs = [];

    // Current group state
    let curMaterial = null;
    let smoothingGroup = 0; // 0 = flat, >0 = smooth

    // Parts accumulator: one entry per (object+material) combination
    const parts = []; // [{ name, material, faces: [{verts:[{vi,ti,ni}], smooth}] }]
    let curPart = null;

    function ensurePart(name, mat) {
      if (!curPart || curPart.material !== mat) {
        curPart = { name: name || 'mesh', material: mat, faces: [] };
        parts.push(curPart);
      }
    }

    let curObjectName = 'mesh';
    ensurePart(curObjectName, curMaterial);

    const lines = text.split(/\r?\n/);
    // Yielding every N lines (rather than every line) keeps the overhead
    // of scheduling those yields negligible on small/medium files while
    // still giving the browser regular chances to paint/respond on huge
    // ones — small files finish inside a single chunk and never yield.
    const YIELD_EVERY_LINES = 20000;
    for (let li = 0; li < lines.length; li++) {
      const line = lines[li].trim();
      if (line && line[0] !== '#') {
      const tok = line.split(/\s+/);
      const tag = tok[0];

      if (tag === 'v') {
        positions.push(parseFloat(tok[1]), parseFloat(tok[2]), parseFloat(tok[3]));
      } else if (tag === 'vn') {
        normals.push(parseFloat(tok[1]), parseFloat(tok[2]), parseFloat(tok[3]));
      } else if (tag === 'vt') {
        uvs.push(parseFloat(tok[1]), parseFloat(tok[2] ?? 0));
      } else if (tag === 'o' || tag === 'g') {
        curObjectName = tok.slice(1).join('_') || 'mesh';
        ensurePart(curObjectName, curMaterial);
      } else if (tag === 'usemtl') {
        curMaterial = tok[1] || null;
        ensurePart(curObjectName, curMaterial);
      } else if (tag === 's') {
        smoothingGroup = (tok[1] === 'off' || tok[1] === '0') ? 0 : parseInt(tok[1]) || 1;
      } else if (tag === 'f') {
        const faceVerts = tok.slice(1).map(token => {
          const idx = token.split('/');
          let vi = parseInt(idx[0], 10);
          let ti = idx[1] ? parseInt(idx[1], 10) : 0;
          let ni = idx[2] ? parseInt(idx[2], 10) : 0;
          vi = vi < 0 ? positions.length / 3 + vi : vi - 1;
          ti = ti ? (ti < 0 ? uvs.length / 2 + ti : ti - 1) : -1;
          ni = ni ? (ni < 0 ? normals.length / 3 + ni : ni - 1) : -1;
          return { vi, ti, ni };
        });
        if (faceVerts.length >= 3) {
          curPart.faces.push({ verts: faceVerts, smooth: smoothingGroup > 0 });
        }
      }
      // mtllib is handled externally before parsing
      }
      if (li % YIELD_EVERY_LINES === YIELD_EVERY_LINES - 1) {
        await new Promise(requestAnimationFrame);
      }
    }

    // Build per-part geometry buffers
    const pNorm = positions.length / 3;
    // Accumulate smooth normals per position index
    const smoothNormAcc = new Float32Array(pNorm * 3);

    return parts.filter(p => p.faces.length > 0).map(part => {
      const outPos = [], outNorm = [], outUV = [], outIdx = [];
      const cache = new Map();
      let next = 0;
      const needSmooth = part.faces.some(f => f.smooth) && normals.length === 0;

      // First pass: accumulate face normals per vertex for smooth groups
      if (needSmooth) {
        smoothNormAcc.fill(0);
        for (const face of part.faces) {
          if (!face.smooth) continue;
          const { verts } = face;
          // Compute face normal from first triangle
          const ia = verts[0].vi * 3, ib = verts[1].vi * 3, ic = verts[2].vi * 3;
          const ax = positions[ib]-positions[ia], ay = positions[ib+1]-positions[ia+1], az = positions[ib+2]-positions[ia+2];
          const bx = positions[ic]-positions[ia], by = positions[ic+1]-positions[ia+1], bz = positions[ic+2]-positions[ia+2];
          const nx = ay*bz - az*by, ny = az*bx - ax*bz, nz = ax*by - ay*bx;
          for (const v of verts) {
            smoothNormAcc[v.vi*3]   += nx;
            smoothNormAcc[v.vi*3+1] += ny;
            smoothNormAcc[v.vi*3+2] += nz;
          }
        }
      }

      for (const face of part.faces) {
        const { verts, smooth } = face;
        const faceIdx = verts.map(({ vi, ti, ni }) => {
          // For smooth shading without file normals, use accumulated per-vertex normal
          let resolvedNi = ni;
          const useSmooth = smooth && normals.length === 0 && needSmooth;
          const key = useSmooth ? `${vi}/${ti}` : `${vi}/${ti}/${ni}`;
          if (cache.has(key)) return cache.get(key);

          outPos.push(positions[vi*3], positions[vi*3+1], positions[vi*3+2]);
          if (ni >= 0 && normals.length > 0) {
            outNorm.push(normals[ni*3], normals[ni*3+1], normals[ni*3+2]);
          } else if (useSmooth) {
            const sx = smoothNormAcc[vi*3], sy = smoothNormAcc[vi*3+1], sz = smoothNormAcc[vi*3+2];
            const sl = Math.sqrt(sx*sx+sy*sy+sz*sz) || 1;
            outNorm.push(sx/sl, sy/sl, sz/sl);
          } else {
            outNorm.push(0, 0, 0); // filled by flat pass below
          }
          if (ti >= 0) outUV.push(uvs[ti*2], 1.0 - uvs[ti*2+1]); // flip V for GL convention
          else outUV.push(0, 0);
          const idx = next++;
          cache.set(key, idx);
          return idx;
        });

        // Fan-triangulate n-gons
        for (let k = 1; k < faceIdx.length - 1; k++) {
          outIdx.push(faceIdx[0], faceIdx[k], faceIdx[k+1]);
        }
      }

      const hasFileNormals = normals.length > 0;
      if (!hasFileNormals && !needSmooth) {
        OBJLoader._computeFlatNormals(outPos, outIdx, outNorm);
      }

      const matInfo = mtlMap.get(part.material) || { color: [0.65, 0.65, 0.68], image: null };
      return {
        geometry: Geometry.fromArrays(outPos, outNorm, outUV, outIdx),
        color: matInfo.color,
        image: matInfo.image,
        name: part.name
      };
    });
  }

  // Face-normal averaging when the file didn't include vn lines.
  static _computeFlatNormals(positions, indices, normalsOut) {
    for (let i = 0; i < indices.length; i += 3) {
      const ia = indices[i] * 3, ib = indices[i+1] * 3, ic = indices[i+2] * 3;
      const a = new Vec3(positions[ia], positions[ia+1], positions[ia+2]);
      const b = new Vec3(positions[ib], positions[ib+1], positions[ib+2]);
      const c = new Vec3(positions[ic], positions[ic+1], positions[ic+2]);
      const n = Vec3.sub(b, a).cross(Vec3.sub(c, a)).normalize();
      for (const idx of [ia, ib, ic]) {
        normalsOut[idx] += n.x; normalsOut[idx+1] += n.y; normalsOut[idx+2] += n.z;
      }
    }
    for (let i = 0; i < normalsOut.length; i += 3) {
      const n = new Vec3(normalsOut[i], normalsOut[i+1], normalsOut[i+2]).normalize();
      normalsOut[i] = n.x; normalsOut[i+1] = n.y; normalsOut[i+2] = n.z;
    }
  }

  // Parse a .mtl file text into a Map<materialName, {color, image}>.
  // Images referenced by map_Kd are loaded if an imageLoader fn is provided.
  static async parseMTL(text, imageLoader = null) {
    const mtlMap = new Map();
    let curName = null;
    let curColor = [0.65, 0.65, 0.68];
    let curMapKd = null;

    const commit = () => {
      if (curName) mtlMap.set(curName, { color: [...curColor], mapKd: curMapKd });
    };

    for (const raw of text.split(/\r?\n/)) {
      const line = raw.trim();
      if (!line || line[0] === '#') continue;
      const tok = line.split(/\s+/);
      const tag = tok[0].toLowerCase();
      if (tag === 'newmtl') { commit(); curName = tok.slice(1).join(' '); curColor = [0.65,0.65,0.68]; curMapKd = null; }
      else if (tag === 'kd') { curColor = [parseFloat(tok[1]), parseFloat(tok[2]), parseFloat(tok[3])]; }
      else if (tag === 'map_kd') { curMapKd = tok.slice(1).join(' '); }
    }
    commit();

    // Resolve map_Kd images if a loader is available
    if (imageLoader) {
      for (const [name, info] of mtlMap) {
        if (info.mapKd) {
          info.image = await imageLoader(info.mapKd).catch(() => null);
        } else {
          info.image = null;
        }
      }
    } else {
      for (const info of mtlMap.values()) info.image = null;
    }
    return mtlMap;
  }

  // Loads an OBJ (+ sidecar .mtl if referenced) from a File and returns
  // an array of parts: [{ geometry, color, image, name }].
  static async loadFromFile(file) {
    const text = await file.text();

    // Extract mtllib reference from the OBJ text
    let mtlMap = new Map();
    const mtlMatch = text.match(/^mtllib\s+(.+)$/m);
    if (mtlMatch) {
      const mtlName = mtlMatch[1].trim();
      // Try to fetch adjacent .mtl file if served over http
      try {
        const base = file.webkitRelativePath || file.name;
        const mtlUrl = new URL(mtlName, location.href.replace(/[^/]+$/, base)).href;
        const res = await fetch(mtlUrl);
        if (res.ok) {
          const mtlText = await res.text();
          mtlMap = await OBJLoader.parseMTL(mtlText, async (imgName) => {
            const imgUrl = new URL(imgName, location.href.replace(/[^/]+$/, base)).href;
            const imgRes = await fetch(imgUrl);
            if (!imgRes.ok) return null;
            return await createImageBitmap(await imgRes.blob());
          });
        }
      } catch (_) { /* no mtl available — use defaults */ }
    }

    const parts = await OBJLoader.parse(text, mtlMap);
    return parts.length > 0 ? parts : [{ geometry: Geometry.fromArrays([],[],[],[]), color: [0.65,0.65,0.68], image: null, name: 'mesh' }];
  }
}

// STL parser: supports both binary STL (the common exported form, with an
// 80-byte header + 4-byte triangle count + 50 bytes per triangle) and ASCII
// STL ("solid ... facet normal ... endsolid"). STL has no UVs and one normal
// per face, so faces are kept flat (not smoothed) — matching how most slicers
// and CAD tools intend the geometry to look.
export class STLLoader {
  static parse(buffer) {
    // Binary STL has a fixed, predictable byte layout. ASCII STL starts with
    // the literal text "solid", but some binary files also begin that way,
    // so the reliable check is whether the byte length matches the binary
    // triangle-count formula.
    const dv = new DataView(buffer);
    const isAsciiHeader = STLLoader._looksAscii(buffer);
    if (!isAsciiHeader) {
      const triCount = dv.getUint32(80, true);
      const expectedLen = 84 + triCount * 50;
      if (expectedLen === buffer.byteLength) return STLLoader._parseBinary(dv, triCount);
    }
    return STLLoader._parseAscii(new TextDecoder().decode(buffer));
  }

  static _looksAscii(buffer) {
    // Binary STL's 80-byte header occasionally also starts with "solid", so
    // length-check first; only fall back to text sniffing if that's ambiguous.
    if (buffer.byteLength < 84) return true;
    const head = new TextDecoder().decode(buffer.slice(0, Math.min(512, buffer.byteLength)));
    return /facet\s+normal/i.test(head) && !/^solid[\s\S]{0,76}[\x00-\x08\x0e-\x1f]/.test(head);
  }

  static _parseBinary(dv, triCount) {
    const positions = [], normals = [], uvs = [], indices = [];
    let offset = 84;
    for (let i = 0; i < triCount; i++) {
      const nx = dv.getFloat32(offset, true), ny = dv.getFloat32(offset + 4, true), nz = dv.getFloat32(offset + 8, true);
      offset += 12;
      const base = positions.length / 3;
      for (let v = 0; v < 3; v++) {
        positions.push(dv.getFloat32(offset, true), dv.getFloat32(offset + 4, true), dv.getFloat32(offset + 8, true));
        normals.push(nx, ny, nz);
        uvs.push(0, 0);
        offset += 12;
      }
      indices.push(base, base + 1, base + 2);
      offset += 2; // skip the 16-bit "attribute byte count"
    }
    return Geometry.fromArrays(positions, normals, uvs, indices);
  }

  static _parseAscii(text) {
    const positions = [], normals = [], uvs = [], indices = [];
    let curNormal = [0, 1, 0];
    let vertsInLoop = [];
    const lines = text.split("\n");
    for (const raw of lines) {
      const line = raw.trim();
      if (line.startsWith("facet normal")) {
        const p = line.split(/\s+/);
        curNormal = [parseFloat(p[2]), parseFloat(p[3]), parseFloat(p[4])];
        vertsInLoop = [];
      } else if (line.startsWith("vertex")) {
        const p = line.split(/\s+/);
        vertsInLoop.push([parseFloat(p[1]), parseFloat(p[2]), parseFloat(p[3])]);
      } else if (line.startsWith("endfacet")) {
        if (vertsInLoop.length === 3) {
          const base = positions.length / 3;
          for (const v of vertsInLoop) {
            positions.push(v[0], v[1], v[2]);
            normals.push(curNormal[0], curNormal[1], curNormal[2]);
            uvs.push(0, 0);
          }
          indices.push(base, base + 1, base + 2);
        }
      }
    }
    return Geometry.fromArrays(positions, normals, uvs, indices);
  }

  static async loadFromFile(file) {
    const buffer = await file.arrayBuffer();
    return STLLoader.parse(buffer);
  }
}

// Full glTF 2.0 / GLB importer: walks the actual scene graph (nodes, not
// just the flat mesh list) so every part ends up where it's supposed to be,
// and resolves each primitive's material to a base color + optional texture
// image. Returns an array of independent parts — one per primitive — each
// already baked into world-relative-to-model-root space with an identity
// transform, so they import already assembled correctly without needing a
// "group" concept the rest of the editor doesn't have yet.
// Out of scope (same as before): skinning, animation, multi-texture PBR
// channels (normal/metalness/emissive maps) — base color only.
export class GLTFLoader {
  static async loadFromFile(file) {
    const buffer = await file.arrayBuffer();
    const isGlb = file.name.toLowerCase().endsWith(".glb");
    let json, binChunk = null;
    const imageBlobs = []; // populated for GLB images stored as bufferView chunks

    if (isGlb) {
      const dv = new DataView(buffer);
      if (dv.getUint32(0, true) !== 0x46546C67) throw new Error("Not a valid GLB file.");
      let offset = 12;
      while (offset < buffer.byteLength) {
        const chunkLen = dv.getUint32(offset, true);
        const chunkType = dv.getUint32(offset + 4, true);
        const chunkStart = offset + 8;
        if (chunkType === 0x4E4F534A) { // "JSON"
          json = JSON.parse(new TextDecoder().decode(buffer.slice(chunkStart, chunkStart + chunkLen)));
        } else if (chunkType === 0x004E4942) { // "BIN\0"
          binChunk = buffer.slice(chunkStart, chunkStart + chunkLen);
        }
        offset = chunkStart + chunkLen;
      }
    } else {
      json = JSON.parse(new TextDecoder().decode(buffer));
    }
    if (!json) throw new Error("Could not find glTF JSON data.");

    // Resolve each buffer to an ArrayBuffer: embedded base64 data URI, the
    // GLB binary chunk (buffer 0 with no uri), or an external file fetched
    // relative to wherever the .gltf was loaded from.
    const buffers = await Promise.all((json.buffers || []).map(async (b) => {
      if (!b.uri) return binChunk; // GLB's embedded binary buffer
      if (b.uri.startsWith("data:")) return GLTFLoader._dataUriToArrayBuffer(b.uri);
      const res = await fetch(GLTFLoader._resolveUri(file, b.uri));
      if (!res.ok) throw new Error(`Could not fetch external buffer: ${b.uri}`);
      return await res.arrayBuffer();
    }));

    const compTypeArray = {
      5120: Int8Array, 5121: Uint8Array, 5122: Int16Array,
      5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array
    };
    const typeComponents = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

    const readAccessor = (accessorIdx) => {
      const acc = json.accessors[accessorIdx];
      const view = json.bufferViews[acc.bufferView];
      const buf = buffers[view.buffer];
      const ArrType = compTypeArray[acc.componentType];
      const numComp = typeComponents[acc.type];
      const elemSize = ArrType.BYTES_PER_ELEMENT * numComp;
      const byteOffset = (view.byteOffset || 0) + (acc.byteOffset || 0);
      // Honor interleaved bufferViews (byteStride) by copying element-by-element
      // instead of assuming tightly packed data — common in glTF-Binary exports
      // from Blender/other DCC tools, and was silently mis-read before.
      if (view.byteStride && view.byteStride !== elemSize) {
        const out = new (ArrType === Float32Array ? Float32Array : ArrType)(acc.count * numComp);
        for (let i = 0; i < acc.count; i++) {
          const elemStart = byteOffset + i * view.byteStride;
          const src = new ArrType(buf, elemStart, numComp);
          out.set(src, i * numComp);
        }
        return out;
      }
      return new ArrType(buf, byteOffset, acc.count * numComp);
    };

    // Decode each glTF image (used by base-color textures) into an ImageBitmap.
    // Images are either embedded as a data URI, an external file resolved
    // relative to the source path, or (GLB only) a bufferView slice of the
    // binary chunk with a mimeType.
    const images = await Promise.all((json.images || []).map(async (img) => {
      try {
        if (img.uri) {
          if (img.uri.startsWith("data:")) {
            const blob = await (await fetch(img.uri)).blob();
            return await createImageBitmap(blob);
          }
          const res = await fetch(GLTFLoader._resolveUri(file, img.uri));
          if (!res.ok) throw new Error("fetch failed");
          return await createImageBitmap(await res.blob());
        }
        if (img.bufferView !== undefined) {
          const view = json.bufferViews[img.bufferView];
          const buf = buffers[view.buffer];
          const slice = buf.slice(view.byteOffset || 0, (view.byteOffset || 0) + view.byteLength);
          const blob = new Blob([slice], { type: img.mimeType || "image/png" });
          return await createImageBitmap(blob);
        }
      } catch (err) {
        console.warn("glTF: could not decode an embedded image, that part will be untextured.", err);
      }
      return null;
    }));

    const getTextureImage = (texInfo) => {
      if (!texInfo || texInfo.index === undefined) return null;
      const tex = (json.textures || [])[texInfo.index];
      if (!tex || tex.source === undefined) return null;
      return images[tex.source] || null;
    };

    const materials = json.materials || [];
    const getMaterialInfo = (matIdx) => {
      if (matIdx === undefined || !materials[matIdx]) {
        return { color: [0.7, 0.7, 0.72], image: null, metalness: 0.0, roughness: 0.6, emissive: [0,0,0], normalImage: null, emissiveImage: null, occlusionImage: null };
      }
      const mat = materials[matIdx];
      const pbr = mat.pbrMetallicRoughness || {};
      const baseColor = pbr.baseColorFactor || [1, 1, 1, 1];
      const image = getTextureImage(pbr.baseColorTexture);
      const metalness = pbr.metallicFactor !== undefined ? pbr.metallicFactor : 0.0;
      const roughness = pbr.roughnessFactor !== undefined ? pbr.roughnessFactor : 0.6;
      const emissiveFactor = mat.emissiveFactor || [0, 0, 0];
      // Extract extra texture channels for richer import results
      const normalImage = getTextureImage(mat.normalTexture);
      const emissiveImage = getTextureImage(mat.emissiveTexture);
      const occlusionImage = getTextureImage((mat.occlusionTexture));
      return {
        color: [baseColor[0], baseColor[1], baseColor[2]],
        image,
        metalness,
        roughness,
        emissive: emissiveFactor,
        normalImage,
        emissiveImage,
        occlusionImage
      };
    };

    // --- Walk the scene graph, baking each node's world transform (relative
    // to the imported model's own root) into a Mat4 per node. Also keep each
    // node's DECOMPOSED local TRS around (not just the composed world
    // matrix) — skin joints need their own local translation/rotation/scale
    // as separate Bone fields, not a single baked matrix, so they can be
    // posed and keyframed individually later. ---
    const nodes = json.nodes || [];
    const nodeWorld = new Array(nodes.length);
    const nodeLocalTRS = new Array(nodes.length); // { pos: Vec3, rot: Quat, scale: Vec3 }
    const decomposeNode = (node) => {
      if (node.matrix) {
        // A baked 4x4 on the node (rare from hand-authored glTF, common from
        // some exporters) — decompose translation directly, approximate
        // rotation/scale from the basis vectors' lengths/orientation.
        const m = new Mat4(); m.e.set(node.matrix);
        const e = m.e;
        const sx = Math.hypot(e[0], e[1], e[2]);
        const sy = Math.hypot(e[4], e[5], e[6]);
        const sz = Math.hypot(e[8], e[9], e[10]);
        const rotM = new Mat4();
        rotM.e.set([e[0]/sx,e[1]/sx,e[2]/sx,0, e[4]/sy,e[5]/sy,e[6]/sy,0, e[8]/sz,e[9]/sz,e[10]/sz,0, 0,0,0,1]);
        return { pos: new Vec3(e[12], e[13], e[14]), rot: Quat._fromMat3(rotM.e), scale: new Vec3(sx, sy, sz), matrix: m };
      }
      const pos = node.translation ? new Vec3(node.translation[0], node.translation[1], node.translation[2]) : new Vec3();
      const rot = node.rotation ? new Quat(node.rotation[0], node.rotation[1], node.rotation[2], node.rotation[3]) : new Quat();
      const scl = node.scale ? new Vec3(node.scale[0], node.scale[1], node.scale[2]) : new Vec3(1, 1, 1);
      return { pos, rot, scale: scl, matrix: new Mat4().compose(pos, rot, scl) };
    };
    const nodeMatrix = (node) => decomposeNode(node).matrix;
    // Iterative BFS traversal — never recurse into the node graph because
    // deeply nested scenes (hundreds of levels) blow the JS call stack just
    // like a large spread into Math.max does.
    const sceneIdx = json.scene !== undefined ? json.scene : 0;
    const rootNodeIndices = (json.scenes && json.scenes[sceneIdx] && json.scenes[sceneIdx].nodes) || [];
    const visitStack = rootNodeIndices.map(idx => ({ idx, parent: null }));
    while (visitStack.length > 0) {
      const { idx, parent } = visitStack.pop();
      const node = nodes[idx];
      const trs = decomposeNode(node);
      nodeLocalTRS[idx] = trs;
      const world = parent ? Mat4.multiply(parent, trs.matrix, new Mat4()) : trs.matrix;
      nodeWorld[idx] = world;
      for (const childIdx of (node.children || [])) {
        visitStack.push({ idx: childIdx, parent: world });
      }
    }
    // Any node not reachable from the active scene (rare, but possible)
    // still gets an identity-rooted transform rather than being skipped.
    for (let i = 0; i < nodes.length; i++) {
      if (!nodeWorld[i]) { const trs = decomposeNode(nodes[i]); nodeLocalTRS[i] = trs; nodeWorld[i] = trs.matrix; }
    }

    // --- Skins: build one Skeleton per glTF skin. Every joint node becomes
    // a Bone (so it's visualized/selected exactly like the manual rig tool's
    // bones) carrying its own local TRS; reparented to whichever OTHER joint
    // node is its parent in the glTF graph (joints can skip non-joint nodes
    // in between, hence the "nearest joint ancestor" walk below). ---
    const skins = json.skins || [];
    const nodeIdxToBone = new Map(); // node index -> Bone, only for joint nodes
    const builtSkeletons = []; // Skeleton[], same order as json.skins

    for (const skin of skins) {
      const joints = skin.joints || [];
      const jointSet = new Set(joints);
      // Read inverse bind matrices (identity if the skin omits them, which
      // is valid glTF when the bind pose IS the rest pose).
      let ibms;
      if (skin.inverseBindMatrices !== undefined) {
        const flat = readAccessor(skin.inverseBindMatrices);
        ibms = joints.map((_, i) => { const m = new Mat4(); m.e.set(flat.subarray(i*16, i*16+16)); return m; });
      } else {
        ibms = joints.map(() => new Mat4());
      }

      // Find the nearest ancestor of `nodeIdx` that is itself a joint in
      // this skin, walking up the real glTF node hierarchy. Needed because
      // some rigs have non-joint "helper" nodes between joints.
      const nodeParent = new Array(nodes.length).fill(null);
      for (let i = 0; i < nodes.length; i++) for (const c of (nodes[i].children || [])) nodeParent[c] = i;
      const nearestJointAncestor = (nodeIdx) => {
        let p = nodeParent[nodeIdx];
        while (p !== null && p !== undefined) {
          if (jointSet.has(p)) return p;
          p = nodeParent[p];
        }
        return null;
      };

      // Create Bones for every joint first (so children can look up an
      // already-created parent regardless of array order), then link
      // parent/child and copy in this joint's local TRS.
      const bones = joints.map((nodeIdx) => {
        const node = nodes[nodeIdx];
        const bone = new Bone(node.name || `joint${nodeIdx}`, new Vec3(), new Vec3(0, 0.1, 0), null);
        nodeIdxToBone.set(nodeIdx, bone);
        return bone;
      });
      joints.forEach((nodeIdx, i) => {
        const bone = bones[i];
        const trs = nodeLocalTRS[nodeIdx];
        bone.localPos.copy(trs.pos);
        bone.localRot.copy(trs.rot);
        bone.localScale.copy(trs.scale);
        const parentNodeIdx = nearestJointAncestor(nodeIdx);
        if (parentNodeIdx !== null) {
          const parentBone = nodeIdxToBone.get(parentNodeIdx);
          bone.parent = parentBone;
          parentBone.children.push(bone);
        }
      });
      // Rest head/tail purely for the existing orange-stick visualization —
      // computed once up front from the bind pose so leaf bones still get a
      // sensible stick length before the first forwardKinematics() call.
      const skeleton = new Skeleton(skin.name || "Armature", bones, ibms, new Mat4());
      skeleton.forwardKinematics();
      for (const b of bones) { b.restHead.copy(b.worldHead); b.restTail.copy(b.worldTail); }
      builtSkeletons.push(skeleton);
    }

    // Transforms a flat position/normal array in place by a Mat4 (positions
    // use the full matrix; normals use the upper 3x3, untranslated).
    const transformPositions = (arr, m) => {
      const e = m.e;
      for (let i = 0; i < arr.length; i += 3) {
        const x = arr[i], y = arr[i+1], z = arr[i+2];
        arr[i]   = e[0]*x + e[4]*y + e[8]*z  + e[12];
        arr[i+1] = e[1]*x + e[5]*y + e[9]*z  + e[13];
        arr[i+2] = e[2]*x + e[6]*y + e[10]*z + e[14];
      }
    };
    const transformNormals = (arr, m) => {
      const nm = Mat4.normalMatrixFrom(m); // already inverse-transpose, laid out for mat3
      for (let i = 0; i < arr.length; i += 3) {
        const x = arr[i], y = arr[i+1], z = arr[i+2];
        const nx = nm[0]*x + nm[3]*y + nm[6]*z;
        const ny = nm[1]*x + nm[4]*y + nm[7]*z;
        const nz = nm[2]*x + nm[5]*y + nm[8]*z;
        const len = Math.sqrt(nx*nx + ny*ny + nz*nz) || 1;
        arr[i] = nx/len; arr[i+1] = ny/len; arr[i+2] = nz/len;
      }
    };

    // --- Build one independent part per primitive. Static (non-skinned)
    // primitives get the node's world transform baked in, same as before.
    // Skinned primitives are left in the skin's bind space (no world
    // transform baked in) because the bone matrices computed at runtime
    // already carry the full world placement — baking the node transform
    // AND applying bone matrices would double-transform the mesh. ---
    const parts = [];
    for (let nodeIdx = 0; nodeIdx < nodes.length; nodeIdx++) {
      const node = nodes[nodeIdx];
      if (node.mesh === undefined) continue;
      const mesh = json.meshes[node.mesh];
      const world = nodeWorld[nodeIdx] || new Mat4();
      const skinIdx = node.skin;
      const skeleton = skinIdx !== undefined ? builtSkeletons[skinIdx] : null;
      // NOTE: skeleton.rootTransform is intentionally NOT set from `world`
      // here — the caller (the model-import UI handler) always overwrites
      // it with wherever the user actually dropped the model, the same way
      // every other (unskinned) import is placed. Setting it here too would
      // just be immediately discarded.

      mesh.primitives.forEach((prim, primIdx) => {
        if (prim.mode !== undefined && prim.mode !== 4) return; // triangles only
        const posAcc = prim.attributes.POSITION;
        if (posAcc === undefined) return;

        const pos = Float32Array.from(readAccessor(posAcc));
        const nrmSrc = prim.attributes.NORMAL !== undefined ? readAccessor(prim.attributes.NORMAL) : null;
        const uvSrc = prim.attributes.TEXCOORD_0 !== undefined ? readAccessor(prim.attributes.TEXCOORD_0) : null;
        const vertCount = pos.length / 3;

        const outPositions = pos; // will transform in place below
        const outNormals = nrmSrc ? Float32Array.from(nrmSrc) : new Float32Array(vertCount * 3);
        const outUVs = uvSrc ? Float32Array.from(uvSrc) : new Float32Array(vertCount * 2);

        let outIndices;
        if (prim.indices !== undefined) {
          const idx = readAccessor(prim.indices);
          outIndices = Array.from(idx);
        } else {
          outIndices = Array.from({ length: vertCount }, (_, i) => i);
        }

        if (!nrmSrc) OBJLoader._computeFlatNormals(outPositions, outIndices, outNormals);

        // JOINTS_0 / WEIGHTS_0: up to 4 joint indices + weights per vertex.
        // JOINTS_0 can be packed as unsigned byte or unsigned short — widen
        // to a plain Uint16Array so Geometry/applySkin never has to care
        // which one the file used.
        let jointsOut = null, weightsOut = null;
        if (skeleton && prim.attributes.JOINTS_0 !== undefined && prim.attributes.WEIGHTS_0 !== undefined) {
          const jSrc = readAccessor(prim.attributes.JOINTS_0);
          const wSrc = Float32Array.from(readAccessor(prim.attributes.WEIGHTS_0));
          jointsOut = new Uint16Array(jSrc.length);
          jointsOut.set(jSrc);
          // Normalize weights so they sum to 1 per vertex — some exporters
          // leave tiny rounding slop that visibly drifts over many frames
          // of CPU skinning otherwise.
          weightsOut = wSrc;
          for (let i = 0; i < vertCount; i++) {
            const sum = weightsOut[i*4] + weightsOut[i*4+1] + weightsOut[i*4+2] + weightsOut[i*4+3];
            if (sum > 1e-6) { weightsOut[i*4]/=sum; weightsOut[i*4+1]/=sum; weightsOut[i*4+2]/=sum; weightsOut[i*4+3]/=sum; }
          }
        }

        // Only bake the node's world transform into vertices for NON-skinned
        // primitives. Skinned primitives stay in bind space; their world
        // placement comes entirely from skeleton.rootTransform + joint
        // matrices at skin time (see Skeleton.forwardKinematics).
        if (!jointsOut) {
          transformPositions(outPositions, world);
          if (nrmSrc) transformNormals(outNormals, world);
        }

        const matInfo = getMaterialInfo(prim.material);
        const geometry = Geometry.fromArrays(outPositions, outNormals, outUVs, outIndices);
        if (jointsOut) geometry.setSkinData(jointsOut, weightsOut, skeleton);
        parts.push({
          geometry,
          color: matInfo.color,
          image: matInfo.image,
          metalness: matInfo.metalness,
          roughness: matInfo.roughness,
          emissive: matInfo.emissive,
          normalImage: matInfo.normalImage,
          emissiveImage: matInfo.emissiveImage,
          skeleton: jointsOut ? skeleton : null,
          name: (mesh.name || node.name || `part`) + (mesh.primitives.length > 1 ? `_${primIdx}` : "")
        });
      });
    }

    if (parts.length === 0) throw new Error("No triangle mesh data found in glTF file.");

    // --- Animations: convert every glTF animation into userKeyframes-style
    // keyframes targeting the Bone objects built above, all sharing the
    // SAME timeline/track system every other object in the scene already
    // uses (see GLTFLoader.animationsToKeyframes below) — there is
    // deliberately no separate per-bone track structure. ---
    const animationKeyframes = GLTFLoader._parseAnimations(json, readAccessor, nodeIdxToBone);

    parts._skeletons = builtSkeletons;       // Skeleton[] built for this import
    parts._animationKeyframes = animationKeyframes; // flat keyframe list, ready for userKeyframes
    return parts;
  }

  // Converts every glTF animation's channels into a flat array of
  // { time, target, position, rotation, scale } keyframes — the exact same
  // shape userKeyframes already stores for every other object in the scene.
  // glTF stores one accessor per (node, property) pair across potentially
  // many distinct timestamps; this resamples each channel onto its own
  // keyframe times but writes a FULL pose (position+rotation+scale) at each
  // one, reading whichever properties weren't animated at that channel from
  // the bone's rest/local values, since applyUserKeyframes always needs all
  // three to interpolate.
  static _parseAnimations(json, readAccessor, nodeIdxToBone) {
    const out = [];
    const animations = json.animations || [];
    for (const anim of animations) {
      // Group this animation's channels by target node so we can merge
      // separate translation/rotation/scale channels (glTF gives each its
      // own accessor) into single per-time keyframes per bone.
      const byNode = new Map(); // nodeIdx -> { translation: {times,values}, rotation: {...}, scale: {...} }
      for (const ch of (anim.channels || [])) {
        const nodeIdx = ch.target.node;
        if (nodeIdx === undefined || !nodeIdxToBone.has(nodeIdx)) continue; // only animate joints
        const sampler = anim.samplers[ch.sampler];
        const times = readAccessor(sampler.input);
        const values = readAccessor(sampler.output);
        if (!byNode.has(nodeIdx)) byNode.set(nodeIdx, {});
        byNode.get(nodeIdx)[ch.target.path] = { times, values };
      }

      for (const [nodeIdx, channels] of byNode) {
        const bone = nodeIdxToBone.get(nodeIdx);
        // Union of every distinct timestamp across this bone's channels —
        // sampling each channel at every other channel's times too, so a
        // bone with separate translation/rotation/scale tracks still gets
        // one clean keyframe per timestamp instead of three offset ones.
        const allTimes = new Set();
        for (const key of ["translation", "rotation", "scale"]) {
          if (channels[key]) for (const t of channels[key].times) allTimes.add(t);
        }
        const sampleAt = (chan, t, numComp, defaultVal) => {
          if (!chan) return defaultVal;
          const { times, values } = chan;
          if (t <= times[0]) return Array.from(values.subarray(0, numComp));
          const last = times.length - 1;
          if (t >= times[last]) return Array.from(values.subarray(last*numComp, last*numComp+numComp));
          for (let i = 0; i < last; i++) {
            if (t >= times[i] && t <= times[i+1]) {
              const span = times[i+1] - times[i];
              const lt = span > 1e-8 ? (t - times[i]) / span : 0;
              const a = values.subarray(i*numComp, i*numComp+numComp);
              const b = values.subarray((i+1)*numComp, (i+1)*numComp+numComp);
              if (numComp === 4) { // quaternion - proper slerp
                const qa = new Quat(a[0],a[1],a[2],a[3]), qb = new Quat(b[0],b[1],b[2],b[3]);
                const r = Quat.slerp(qa, qb, lt);
                return [r.x, r.y, r.z, r.w];
              }
              const res = new Array(numComp);
              for (let k = 0; k < numComp; k++) res[k] = a[k] + (b[k] - a[k]) * lt;
              return res;
            }
          }
          return defaultVal;
        };

        for (const t of allTimes) {
          const p = sampleAt(channels.translation, t, 3, [bone.localPos.x, bone.localPos.y, bone.localPos.z]);
          const r = sampleAt(channels.rotation, t, 4, [bone.localRot.x, bone.localRot.y, bone.localRot.z, bone.localRot.w]);
          const s = sampleAt(channels.scale, t, 3, [bone.localScale.x, bone.localScale.y, bone.localScale.z]);
          out.push({
            time: t,
            target: bone,
            position: new Vec3(p[0], p[1], p[2]),
            rotation: new Quat(r[0], r[1], r[2], r[3]),
            scale: new Vec3(s[0], s[1], s[2]),
          });
        }
      }
    }
    return out;
  }

  static _dataUriToArrayBuffer(uri) {
    const base64 = uri.slice(uri.indexOf(",") + 1);
    const bin = atob(base64);
    const arr = new Uint8Array(bin.length);
    for (let j = 0; j < bin.length; j++) arr[j] = bin.charCodeAt(j);
    return arr.buffer;
  }

  // Resolves a relative URI (buffer or image) against the source file's path
  // when the file was opened from an http(s) location (e.g. a project served
  // over a local dev server). A raw OS file picker has no path context, so
  // this is a best-effort that works in the common "served" case.
  static _resolveUri(file, uri) {
    if (/^https?:\/\//i.test(uri)) return uri;
    const base = file.webkitRelativePath || file.name;
    return new URL(uri, location.href.replace(/[^/]+$/, base)).href;
  }
}

// Single entry point the UI calls: looks at the file extension and routes
// to the right parser, normalizing every format to the same "array of
// parts" contract — { geometry, color, image, name } — so the import
// handler doesn't need format-specific branches. OBJ/STL only ever produce
// one part; glTF/GLB can produce many.
export class ModelImporter {
  static async loadFromFile(file) {
    const ext = file.name.toLowerCase().split(".").pop();
    if (ext === "obj") {
      // OBJLoader now returns an array of parts (multi-material aware)
      return await OBJLoader.loadFromFile(file);
    }
    if (ext === "stl") {
      const geometry = await STLLoader.loadFromFile(file);
      return [{ geometry, color: [0.6, 0.6, 0.65], image: null, name: null }];
    }
    if (ext === "gltf" || ext === "glb") return GLTFLoader.loadFromFile(file);
    throw new Error(`Unsupported model format: .${ext}`);
  }
}


/* ----------------------- 4. SHADERS / MATERIAL ---------------------------- */

