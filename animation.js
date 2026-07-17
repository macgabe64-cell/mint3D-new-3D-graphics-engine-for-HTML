import { Vec3, Quat } from "./math.js";

export class AnimationTrack {
  constructor(property, keyframes) {
    this.property = property; // 'position' | 'rotation' | 'scale'
    // keyframes: [{ time: seconds, value: Vec3 or Quat }], sorted ascending by time
    this.keyframes = keyframes.slice().sort((a, b) => a.time - b.time);
  }

  // Samples this track at time t and writes the result into target[this.property].
  apply(target, t) {
    const kfs = this.keyframes;
    if (kfs.length === 0) return;
    if (t <= kfs[0].time) return this._write(target, kfs[0].value);
    if (t >= kfs[kfs.length - 1].time) return this._write(target, kfs[kfs.length - 1].value);

    for (let i = 0; i < kfs.length - 1; i++) {
      const a = kfs[i], b = kfs[i + 1];
      if (t >= a.time && t <= b.time) {
        const span = b.time - a.time;
        const localT = span > 1e-8 ? (t - a.time) / span : 0;
        if (this.property === "rotation") {
          this._write(target, Quat.slerp(a.value, b.value, localT));
        } else {
          const v = new Vec3(
            a.value.x + (b.value.x - a.value.x) * localT,
            a.value.y + (b.value.y - a.value.y) * localT,
            a.value.z + (b.value.z - a.value.z) * localT
          );
          this._write(target, v);
        }
        return;
      }
    }
  }

  _write(target, value) {
    target[this.property].copy ? target[this.property].copy(value) : Object.assign(target[this.property], value);
  }
}

// A named bundle of tracks plus a duration — equivalent in spirit to an
// AnimationClip, applied to one Object3D.
export class AnimationClip {
  constructor(name, tracks, duration = null) {
    this.name = name;
    this.tracks = tracks;
    this.duration = duration ?? Math.max(0, ...tracks.flatMap(tr => tr.keyframes.map(k => k.time)));
  }
}

// Plays one clip on one target object, with loop/ping-pong/once modes and
// adjustable speed — the engine's equivalent of Three.js's AnimationMixer,
// scoped to drive simple position/rotation/scale clips per object.
export class AnimationAction {
  constructor(target, clip, { loop = "repeat", speed = 1 } = {}) {
    this.target = target;
    this.clip = clip;
    this.loop = loop; // 'repeat' | 'once' | 'pingpong'
    this.speed = speed;
    this.time = 0;
    this.playing = true;
    this.direction = 1;
  }

  update(dt) {
    if (!this.playing || this.clip.duration <= 0) return;
    this.time += dt * this.speed * this.direction;

    if (this.loop === "repeat") {
      this.time = ((this.time % this.clip.duration) + this.clip.duration) % this.clip.duration;
    } else if (this.loop === "once") {
      if (this.time >= this.clip.duration) { this.time = this.clip.duration; this.playing = false; }
      if (this.time < 0) { this.time = 0; this.playing = false; }
    } else if (this.loop === "pingpong") {
      if (this.time >= this.clip.duration) { this.time = this.clip.duration; this.direction = -1; }
      if (this.time <= 0) { this.time = 0; this.direction = 1; }
    }

    for (const track of this.clip.tracks) track.apply(this.target, this.time);
  }

  stop() { this.playing = false; }
  play() { this.playing = true; }
}

// Owns and updates every active AnimationAction in the scene each frame.
export class AnimationMixer {
  constructor() { this.actions = []; }
  play(target, clip, opts) {
    const action = new AnimationAction(target, clip, opts);
    this.actions.push(action);
    return action;
  }
  update(dt) { for (const action of this.actions) action.update(dt); }
}


