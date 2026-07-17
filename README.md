# Mint3D — standalone WebGL2 3D library

Extracted from the Mint 3D Engine editor. This is the reusable engine core
only — no editor UI, no DOM panels, no toolbar/scripting glue. Everything
here is plain ES modules built directly on raw WebGL2, with zero external
dependencies (no Three.js).

## Install / use

No build step required — these are native ES modules. Serve the files over
http(s) (ES modules don't work over `file://`) and import what you need:

```js
import { Renderer, Object3D, Camera, DirectionalLight,
         Geometry, Material, Mesh } from "./src/index.js";
```

Or import a single module directly if you only need part of it, e.g.
`import { Vec3, Mat4 } from "./src/math.js"`.

See `demo/basic-cube.html` for a complete minimal example (spinning lit
cube, ~40 lines).

## Modules

| File | Exports | What it's for |
|---|---|---|
| `math.js` | `Vec3`, `Mat4`, `Quat` | Vector/matrix/quaternion math. No dependencies — everything else builds on this. |
| `scenegraph.js` | `Object3D`, `Camera`, `DirectionalLight`, `PointLight`, `CloudLayer` | Scene graph node base class (position/rotation/scale, parent/child, `traverse`), camera, lights. |
| `loaders.js` | `Geometry`, `OBJLoader`, `STLLoader`, `GLTFLoader`, `ModelImporter` | Procedural geometry (`Geometry.cube/sphere/plane/cylinder/torus/...`), buffer builder, and file format loaders. |
| `mesh.js` | `Material`, `Mesh` | The PBR shader (metalness/roughness/anisotropy/clearcoat/sheen/refraction) and the drawable scene-graph node that pairs a `Geometry` with a `Material`. |
| `skybox.js` | `Skybox`, `GlowRenderer` | Procedural sky dome and an emissive glow post-pass. |
| `particles.js` | `ParticleEmitter`, `PARTICLE_PRESETS`, `PARTICLE_SPRITE_PAINTERS`, `ImageBillboard` | GPU particle system (fire/smoke/snow/embers/etc. presets) and camera-facing image billboards. |
| `animation.js` | `AnimationTrack`, `AnimationClip`, `AnimationAction`, `AnimationMixer` | Keyframe animation on position/rotation/scale. |
| `pipeline.js` | `ShadowMap`, `SSAO`, `RealtimeGI`, `PostFX`, `PathTracer` | The render pipeline passes: shadow depth pass, screen-space AO, real-time voxel/ray-marched GI, the full post stack (bloom, god rays, lens flare, SSR, FXAA, composite), and an offline BVH path tracer for final-quality renders. |
| `renderer.js` | `Renderer`, `FlyCameraControls` | Ties the pipeline together into one `render(scene, camera, light, skybox, pointLights, shading)` call. Auto-sizes to the canvas's CSS size and handles window resize. Also a simple WASD + mouse-look free camera. |
| `gizmo.js` | `TransformGizmo`, `GizmoMaterial`, `buildAxisGeometry` | Interactive move/rotate/scale/pivot handles, useful if you're building any kind of in-browser editor on top of the library. |
| `physics.js` | `SphereCollider`, `CapsuleCollider`, `OBBCollider`, `CylinderCollider`, `ConvexHullCollider`, `RigidBody`, `PhysicsWorld`, `gjkEpa`, `colliderForMesh`, `inertia*` | Full rigid-body physics: GJK/EPA narrow-phase collision, impulse solver, and a `PhysicsWorld` that steps bodies each frame. |
| `misc.js` | `Clock`, `HitboxRenderer` | Frame delta-time helper and a debug wireframe collider visualizer. |

`index.js` re-exports everything above in one place if you'd rather do a
single import.

## Minimal usage pattern

```js
const canvas = document.getElementById("glcanvas");
const renderer = new Renderer(canvas);
const gl = renderer.gl;

const scene = new Object3D();
const camera = new Camera(60, canvas.clientWidth / canvas.clientHeight, 0.1, 100);
camera.position.set(0, 1.5, 4);

const sun = new DirectionalLight([1, 1, 0.95], 1.2);

const cube = new Mesh(gl, Geometry.cube(1), new Material(gl, [0.3, 0.6, 1.0]));
scene.add(cube);

function frame() {
  renderer.render(scene, camera, sun, /* skybox */ null, /* pointLights */ [], /* shading */ null);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
```

Optional systems (physics, particles, gizmo, path tracer, GI/SSAO/postfx)
are all opt-in — instantiate the ones you want and drive them yourself each
frame; `Renderer.render()` doesn't require any of them.

## Physics example

```js
const world = new PhysicsWorld();
const body = new RigidBody(cube, { type: "dynamic", collider: colliderForMesh(cube) });
world.addBody(body);

function frame(dt) {
  world.step(dt);
  renderer.render(scene, camera, sun, null, []);
}
```

## Notes

- All shaders are `#version 300 es` (WebGL2 required).
- `Renderer` auto-manages canvas backing-store size from `canvas.clientWidth/clientHeight` — don't fight it by setting `canvas.width/height` yourself.
- Scene fog is set via `renderer.fog = { enabled: true, density, color, start, end }`.
- This split preserves 100% of the original engine's rendering/physics/animation capability — only the editor's DOM/UI/toolbar code was left behind. Total: ~11,400 lines across 12 modules.
