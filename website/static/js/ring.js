// The heart of the home page: a glass drop of blood, and a ring that links five glass bubbles.
import { THREE, glass, liquid, still } from './studio.js';

const WIDE = 1.5, HIGH = 1.22, RADIUS = .43;
const at = angle => new THREE.Vector3(Math.cos(angle) * WIDE, Math.sin(angle) * HIGH, 0);
const PLACES = { drop: 58, heart: 128, liver: 187, skin: 261, kidneys: 357 };
export const BUBBLES = Object.fromEntries(Object.entries(PLACES).map(([name, degrees]) => [name, at(degrees * Math.PI / 180)]));
export const BUBBLE = RADIUS;

// Soft round light: colours from the centre to the edge
function glow(...stops) {
  const canvas = Object.assign(document.createElement('canvas'), { width: 128, height: 128 }), pen = canvas.getContext('2d'), g = pen.createRadialGradient(64, 64, 0, 64, 64, 64);
  stops.forEach(([where, color]) => g.addColorStop(where, color));
  pen.fillStyle = g;
  pen.fillRect(0, 0, 128, 128);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  return new THREE.Sprite(new THREE.SpriteMaterial({ map, transparent: true, depthWrite: false, toneMapped: false }));
}

function tear() {
  const points = Array.from({ length: 121 }, (_, i) => { const t = Math.PI * (1 - i / 120); return new THREE.Vector2(Math.max(0, 1.02 * Math.sin(t) * Math.sin(t / 2) ** 1.6), 1.25 * Math.cos(t)); });
  return new THREE.LatheGeometry(points, 96);
}

export function makeRing() {
  const group = new THREE.Group(), shape = tear(), blood = liquid();

  // The drop: liquid inside, clear glass outside
  const drop = new THREE.Group();
  const inside = new THREE.Mesh(shape, blood), outside = new THREE.Mesh(shape, glass(0, 1.2, { color: '#ffe3ee' }, .7));
  inside.scale.setScalar(.93);
  inside.position.y = -.03;
  inside.renderOrder = 3;
  outside.renderOrder = 4;
  drop.add(inside, outside);
  drop.position.y = .16;
  drop.scale.setScalar(.7);

  const halo = glow([0, '#ff5f9788'], [.45, '#ff7fb033'], [1, '#ff7fb000']), floor = glow([0, '#ff2f6ecc'], [.4, '#ff6f9f66'], [1, '#ff7fb000']);
  halo.scale.set(3, 3.1, 1);
  halo.position.set(0, .05, -.8);
  halo.renderOrder = 1;
  floor.scale.set(1.7, .34, 1);
  floor.position.set(0, -.74, -.3);
  floor.renderOrder = 2;
  group.add(halo, floor, drop);

  // The ring: one glass tube between each pair of bubbles
  const centres = Object.values(BUBBLES), angles = Object.values(PLACES).map(d => d * Math.PI / 180), tube = glass(.4, 1.1, { color: '#f4ecff' }, .8);
  const free = p => centres.every(c => c.distanceTo(p) > RADIUS * .985);
  angles.forEach((from, i) => {
    let a = from, b = angles[(i + 1) % 5] + (i === 4 ? 2 * Math.PI : 0);
    while (!free(at(a))) a += .004;
    while (!free(at(b))) b -= .004;
    const line = new THREE.CatmullRomCurve3(Array.from({ length: 24 }, (_, k) => at(a + (b - a) * k / 23)));
    const part = new THREE.Mesh(new THREE.TubeGeometry(line, 60, .036, 16), tube);
    part.renderOrder = 3;
    group.add(part);
  });

  // The bubbles
  const ball = new THREE.SphereGeometry(RADIUS, 64, 40), bubbles = {};
  for (const [name, place] of Object.entries(BUBBLES)) {
    const bubble = new THREE.Mesh(ball, glass(.05, 1.2, { color: '#faf6ff' }, 1)), shade = glow([0, '#8d5cff66'], [.55, '#b18aff3a'], [1, '#b18aff00']);
    bubble.position.copy(place);
    bubble.renderOrder = 5;
    shade.position.copy(place).add(new THREE.Vector3(0, -.12, -.6));
    shade.scale.setScalar(1.5);
    shade.renderOrder = 1;
    group.add(shade, bubble);
    bubbles[name] = bubble;
  }

  // Small lights travel along the ring, from one organ to the next
  const lights = [0, 1, 2, 3].map(() => { const light = glow([0, '#ffffff'], [.16, '#ffffff'], [.3, '#ffb9d6bb'], [1, '#ff9cc800']); light.renderOrder = 6; group.add(light); return light; });

  function move(time, beat) {
    blood.userData.uTime.value = time;
    drop.scale.setScalar(.7 * (1 + beat * .016));
    floor.material.opacity = .8 + beat * .2;
    lights.forEach((light, i) => {
      const p = at((i / 4 + .06) * 2 * Math.PI - (still ? 0 : time * .16)), room = Math.min(...centres.map(c => c.distanceTo(p))) - RADIUS;
      light.position.set(p.x, p.y, .06);
      light.material.opacity = Math.max(0, Math.min(1, room / .1));
      light.scale.setScalar(.3 + beat * .04);
    });
  }
  return { group, bubbles, move };
}
