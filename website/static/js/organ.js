// One glass organ that fills with colour. fill(part) sets the level, from 0 to 1.
import { Studio, THREE, candy, lerp, loadModels, soft, still } from './studio.js';

const TILT = { heart: [.05, -.25], liver: [.12, -.2], kidneys: [.02, -.2], drop: [.08, -.1], skin: [.42, .55] };
const SIZE = { heart: 1.6, liver: 1.6, kidneys: 1.6, drop: 1.5, skin: 1.5 };

export async function organ(canvas, shape, level = 0) {
  const geometries = await loadModels(), studio = new Studio(canvas), mesh = new THREE.Mesh(geometries[shape], candy(geometries[shape], 0));
  const { uFill, uTime } = mesh.material.userData;
  studio.addBubbles([[-.68, .7, -1.6, .3, 'glass'], [.58, -.78, -1.2, .36, 'glass'], [.72, .62, -1, .09, 'ruby'], [-.82, -.6, -1.8, .18, 'pearl']]);
  studio.scene.add(mesh);
  let shown = still ? level : 0, rx = 0, ry = 0;
  const begin = performance.now();
  let before = begin;
  requestAnimationFrame(function frame(now) {
    const enter = still ? 1 : 1 - (1 - Math.min(1, Math.max(0, (now - begin) / 1200))) ** 3, time = still ? 0 : now / 1000, [tx, ty] = TILT[shape];
    const dt = Math.min(.1, Math.max(0, (now - before) / 1000)), k = soft(.05, dt);
    before = now;
    studio.watch(dt);
    shown = still ? level : lerp(shown, level, k);
    uFill.value = shown;
    uTime.value = time;
    ry = lerp(ry, studio.pointer.x * .5, k);
    rx = lerp(rx, -studio.pointer.y * .2, k);
    mesh.scale.setScalar(Math.min(1.25, studio.halfWidth / SIZE[shape]) * enter);
    mesh.rotation.set(tx + rx, ty + ry + Math.sin(time * .4) * .3 + (1 - enter) * 2, 0);
    mesh.position.y = (shape === 'heart' ? -.22 : 0) + Math.sin(time * .8) * .05;
    studio.moveBubbles(time, 0, dt);
    studio.render();
    requestAnimationFrame(frame);
  });
  return { fill: part => { level = part; } };
}
