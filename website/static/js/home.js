// Home page: as you scroll, each organ leaves its glass bubble, takes its place, then goes back.
import { ORGANS, Studio, THREE, candy, lerp, loadModels, soft, still } from './studio.js';
import { BUBBLE, BUBBLES, makeRing } from './ring.js';

const { gsap, ScrollTrigger, SplitText, Lenis } = window;
gsap.registerPlugin(ScrollTrigger, SplitText);

const $ = s => document.querySelector(s);
const scenes = [...document.querySelectorAll('.scene')];
const zones = [...document.querySelectorAll('#zones a')];
const phone = () => innerWidth < 900;

// Size of each organ inside its bubble, and how much it moves down to look centred
const HOME = { heart: [.205, .055], liver: [.222, 0], kidneys: [.212, 0], drop: [.245, 0], skin: [.222, -.01] };
// Where each organ goes when it is on stage (x and y: part of the half screen)
const STAGE = {
  ring: { x: .44, y: -.04, scale: 1 }, heart: { x: .46, y: -.15, scale: 1 }, drop: { x: -.46, y: 0, scale: 1.28 }, card: { x: .83, y: .52, scale: .42 },
  kidneys: { x: -.46, y: .02, scale: 1.12 }, skin: { x: .5, y: 0, scale: 1.02 }, liver: { x: -.46, y: 0, scale: 1.18 },
};
const SIZES = { ring: [3.4, 3.95], heart: [3.1, 2.2], drop: [2.6, 1.9], kidneys: [3, 2.9], skin: [2.1, 2.6], liver: [2, 3] };
const TILT = { heart: [.05, -.25, .05], liver: [.12, -.2, 0], kidneys: [.02, -.2, 0], drop: [.08, 0, 0], skin: [.42, .55, 0] };

// ---------------------------------------------------------------- Scroll
let textHeights = [];
const measure = () => { textHeights = scenes.map((s, i) => s.querySelector('.say').offsetHeight + (i === scenes.length - 1 ? $('.foot').offsetHeight : 0)); };
const progress = scenes.map(() => 0);
measure();
ScrollTrigger.addEventListener('refresh', measure);
scenes.slice(1).forEach((section, i) => {
  const save = t => { progress[i + 1] = t.progress; };
  ScrollTrigger.create({ trigger: section, start: 'top 95%', end: 'top 12%', onUpdate: save, onRefresh: save });
});
let lenis;
if (!still) {
  lenis = new Lenis({ lerp: .1, anchors: true });
  lenis.on('scroll', ScrollTrigger.update);
  gsap.ticker.add(time => lenis.raf(time * 1000));
  gsap.ticker.lagSmoothing(0);
}

// ---------------------------------------------------------------- Links on the bubbles
let focus = null;
function watch(el, organ) {
  ['pointerenter', 'focus'].forEach(e => el.addEventListener(e, () => { focus = organ; zones.forEach(z => z.classList.toggle('on', z.dataset.organ === organ)); }));
  ['pointerleave', 'blur'].forEach(e => el.addEventListener(e, () => { focus = null; zones.forEach(z => z.classList.remove('on')); }));
}
[...zones, ...document.querySelectorAll('.pick a')].forEach(el => watch(el, el.dataset.organ));

// ---------------------------------------------------------------- Heartbeat line
function pulseLine() {
  const beat = [[0, 0], [.5, 0], [.68, .16], [.86, 0], [1.02, 0], [1.12, -.16], [1.28, 1.15], [1.46, -.55], [1.6, 0], [1.8, 0], [2.05, .3], [2.32, 0]], points = [];
  for (let k = -1; k < 4; k++) beat.filter(([x]) => k >= 0 || x >= 1.8).forEach(([x, y]) => points.push(new THREE.Vector3(x + k * 2.8, y, Math.sin((x + k * 2.8) * 1.3) * .12)));
  const geometry = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points, false, 'catmullrom', .35), 900, .055, 14);
  const colors = [], rose = new THREE.Color('#e0063f'), lilac = new THREE.Color('#9b6bff'), c = new THREE.Color();
  for (let i = 0; i < geometry.attributes.position.count; i++) {
    c.lerpColors(rose, lilac, Math.min(1, Math.abs(geometry.attributes.position.getX(i) - 1) / 6));
    colors.push(c.r, c.g, c.b);
  }
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geometry.userData = { low: -9, high: 9 };
  const line = new THREE.Mesh(geometry, candy(geometry));
  line.add(new THREE.Mesh(new THREE.SphereGeometry(.12, 32, 20).translate(-1, 0, points[0].z), new THREE.MeshPhysicalMaterial({ color: '#e0063f', roughness: .1, clearcoat: 1 })));
  return line;
}

// ---------------------------------------------------------------- Show
const ease = t => t < .5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;
const between = (a, b, t) => Math.max(0, Math.min(1, (t - a) / (b - a)));
const pulse = t => { const p = t * 1.05 % 1; return Math.exp(-((p - .12) ** 2) / .0022) + .55 * Math.exp(-((p - .34) ** 2) / .0035); };

async function start() {
  const geometries = await loadModels(), studio = new Studio($('#stage')), layer = $('#zones');
  studio.addBubbles([[-.93, .62, -2.4, .62, 'glass'], [.97, -.75, -1.4, .95, 'glass'], [.1, .8, -3, .3, 'pearl'], [-.08, -.72, -1.5, .26, 'glass'], [.93, .5, -2, .34, 'glass'],
    [.03, .25, -1, .11, 'ruby'], [-.62, -.95, -2.8, .4, 'pearl'], [.7, -1.1, -2.2, .24, 'glass'], [-.38, 1.1, -3.4, .5, 'glass'], [.42, 1.2, -1.2, .14, 'pearl'], [-.97, -.25, .4, .1, 'ruby']]);

  const ring = makeRing();
  const organs = Object.fromEntries(ORGANS.map(name => [name, { mesh: new THREE.Mesh(geometries[name], candy(geometries[name])), grow: 1 }]));
  const line = pulseLine(), intro = { t: still ? 1 : 0 };
  studio.scene.add(ring.group, line, ...Object.values(organs).map(o => o.mesh));

  // On phones the object stays above the text
  function stage(i) {
    const name = scenes[i].dataset.stage, p = STAGE[name];
    if (!phone()) return { x: p.x * studio.halfWidth, y: p.y * studio.halfHeight, scale: p.scale * Math.min(1, studio.halfWidth * (name === 'ring' ? .27 : 1 / 3.1)) };
    if (name === 'card') return { x: studio.halfWidth * 2.2, y: studio.halfHeight * .4, scale: .6 };           // no room: it leaves the screen
    const top = 76, free = Math.max(140, innerHeight - textHeights[i] - 56 - top), unit = 2 * studio.halfHeight / innerHeight;
    const scale = Math.min(free * unit / SIZES[name][0], 1.8 * studio.halfWidth / SIZES[name][1]), middle = name === 'heart' ? .34 : 0;
    return { x: 0, y: (1 - 2 * (top + free / 2) / innerHeight) * studio.halfHeight - middle * scale, scale };
  }
  const onStage = (i, organ) => scenes[i].dataset.stage !== 'ring' && scenes[i].dataset.organ === organ;
  const ringPose = i => scenes[i].dataset.stage === 'ring' ? stage(i) : { x: 0, y: -studio.halfHeight - 2.6, scale: 1.3 };

  const v = new THREE.Vector3();
  let flow = null, lookX = 0, lookY = 0, shown = -1;

  gsap.ticker.add((time, ms) => {
    const dt = Math.min(.1, ms / 1000), k = soft(.05, dt);
    studio.watch(ms / 1000);
    const goal = progress.reduce((sum, p) => sum + p, 0), t = still ? 0 : time;
    flow = still ? Math.round(goal) : flow === null || Math.abs(flow - goal) < .0005 ? goal : lerp(flow, goal, soft(.1, dt));
    const i = Math.min(Math.floor(flow), scenes.length - 2), mix = flow - i, e = ease(mix);
    const near = Math.round(flow);
    if (near !== shown) { document.body.style.setProperty('--tone', `var(--${scenes[near].dataset.tone})`); shown = near; }

    lookX = lerp(lookX, studio.pointer.x, k);
    lookY = lerp(lookY, studio.pointer.y, k);
    const enter = 1 - (1 - intro.t) ** 3, turn = Math.sin(t * .35) * .07 + lookX * .16 + (1 - enter) * -1.3, beatNow = still ? 0 : pulse(t);

    // Drop and ring
    const A = ringPose(i), B = ringPose(i + 1);
    const pose = { x: lerp(A.x, B.x, e), y: lerp(A.y, B.y, e) - (1 - enter) * 3.4, scale: lerp(A.scale, B.scale, e) };
    const { group, bubbles } = ring;
    group.position.set(pose.x, pose.y, 0);
    group.scale.setScalar(pose.scale);
    group.rotation.set(-lookY * .1, turn, 0);
    group.visible = pose.y > -studio.halfHeight - 2.4;
    group.updateMatrixWorld();
    if (group.visible) ring.move(t, beatNow);

    // Organs: in their bubble, or on stage
    ORGANS.forEach(name => {
      const o = organs[name], [size, down] = HOME[name], [rx, ry, rz] = TILT[name], place = BUBBLES[name];
      o.grow = lerp(o.grow, focus === name ? 1.16 : 1, soft(.12, dt));
      bubbles[name].scale.setScalar(o.grow);
      group.localToWorld(v.set(place.x, place.y - down, 0));
      const inside = { x: v.x, y: v.y, z: v.z, scale: size * pose.scale * o.grow };
      const on = [i, i + 1].map(k => onStage(k, name));
      const s0 = on[0] ? stage(i) : null, s1 = on[1] ? stage(i + 1) : null;
      const out = s0 && s1 ? 1 : s0 ? 1 - ease(between(0, .75, mix)) : s1 ? ease(between(.25, 1, mix)) : 0;
      const big = s0 && s1 ? { x: lerp(s0.x, s1.x, e), y: lerp(s0.y, s1.y, e), scale: lerp(s0.scale, s1.scale, e) } : s0 ?? s1 ?? inside;
      const beat = name === 'heart' && !still ? 1 + beatNow * .035 : 1;
      o.mesh.position.set(lerp(inside.x, big.x, out), lerp(inside.y, big.y, out) + (still ? 0 : Math.sin(t * .8 + place.x * 4) * .05 * out), lerp(inside.z, 0, out) + Math.sin(Math.PI * out) * 1.1);
      o.mesh.scale.setScalar(lerp(inside.scale, big.scale, out) * beat);
      o.mesh.rotation.set(rx - lookY * .25, ry + Math.sin(t * .4 + place.y * 3) * .3 + lookX * .55 + (1 - out) * 2 * Math.PI, rz);      // one full turn on the way
      o.mesh.visible = o.mesh.position.y > -studio.halfHeight - 1.8;
    });

    // Heartbeat line, behind the heart
    const h = scenes.findIndex(s => s.dataset.organ === 'heart'), trace = flow < h ? between(h - .55, h, flow) : 1, leave = between(h, h + .6, flow);
    line.visible = trace > 0 && leave < 1;
    line.geometry.setDrawRange(0, Math.floor(900 * trace) * 14 * 6);
    const where = stage(h);
    line.position.set(where.x - 1.28 * where.scale, where.y - .1 + leave * 4.5, -1.1);
    line.scale.setScalar(where.scale * 1.1 * (1 + beatNow * .015));

    // Links
    const home = Math.max(i === 0 ? 1 - mix * 5 : 0, i + 1 === scenes.length - 1 && !phone() ? mix * 5 - 4 : 0) * between(.8, 1, intro.t);
    layer.style.opacity = home;
    layer.style.visibility = home > .02 ? 'visible' : 'hidden';
    if (home > 0) {
      layer.style.setProperty('--size', `${BUBBLE * pose.scale * studio.canvas.clientHeight / studio.halfHeight}px`);
      zones.forEach(z => { const [x, y] = studio.project(group.localToWorld(v.copy(BUBBLES[z.dataset.organ]))); z.style.transform = `translate(${x}px, ${y}px)`; });
    }
    studio.moveBubbles(t, flow * .9, dt);
    studio.render();
  });
  if (!still) gsap.to(intro, { t: 1, duration: 2.2, ease: 'power1.out' });
}

// ---------------------------------------------------------------- Titles rise word by word
document.fonts.ready.then(() => {
  if (!still) document.querySelectorAll('.scene h1, .scene h2').forEach(title => {
    const { words } = new SplitText(title, { type: 'words', aria: 'auto' });
    gsap.from(words, { opacity: 0, y: 34, duration: .8, stagger: .06, ease: 'power3.out', scrollTrigger: { trigger: title, start: 'top 82%', toggleActions: 'play none none reverse' } });
  });
  ScrollTrigger.refresh();
  if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
});
const card = $('.receipt');
if (!still) gsap.fromTo(card, { rotateY: -38, rotateX: 14, y: 120, opacity: 0 }, { rotateY: 0, rotateX: 0, y: 0, opacity: 1, ease: 'none', scrollTrigger: { trigger: card.closest('.scene'), start: 'top 75%', end: 'top 5%', scrub: .6 } });
start().catch(error => { console.error(error); document.body.classList.add('flat'); });
