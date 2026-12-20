// The 3D studio: pearl light, glass materials, organs and floating bubbles.
import * as THREE from '../vendor/three.module.min.js';

export { THREE };
export const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
export const lerp = (a, b, t) => a + (b - a) * t;
// Same softness at any number of frames per second
export const soft = (k, dt) => 1 - (1 - k) ** (dt * 60);
export const ORGANS = ['heart', 'liver', 'kidneys', 'drop', 'skin'];
const CAMERA = 7, FOV = 35;

// ---------------------------------------------------------------- Models
let files;
export function loadModels() {
  return files ??= Promise.all([fetch('/static/data/models.json').then(r => r.json()), fetch('/static/data/models.pack').then(r => new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())]).then(([index, buffer]) => {
    const linear = Float32Array.from({ length: 256 }, (_, i) => new THREE.Color().setRGB(i / 255, 0, 0, THREE.SRGBColorSpace).r);
    return Object.fromEntries(Object.entries(index).map(([name, m]) => {
      let at = m.offset;
      const take = (Type, count) => { const block = new Type(buffer, at, count); at += Math.ceil(block.byteLength / 4) * 4; return block; };
      const geometry = new THREE.BufferGeometry(), size = m.vertices * 3;
      geometry.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(take(Int16Array, size), x => x / 32767 * m.scale), 3));
      geometry.setAttribute('normal', new THREE.BufferAttribute(Float32Array.from(take(Int16Array, size), x => x / 32767), 3));
      geometry.setAttribute('color', new THREE.BufferAttribute(Float32Array.from(take(Uint8Array, size), x => linear[x]), 3));
      geometry.setIndex(new THREE.BufferAttribute(take(Uint32Array, m.triangles * 3), 1));
      geometry.userData = { low: m.low, high: m.high };
      return [name, geometry];
    }));
  });
}

// ---------------------------------------------------------------- Materials
function patch(material, key, uniforms, code) {
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = 'varying vec3 vLocal;\n' + shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvLocal = position;');
    const names = Object.keys(uniforms).map(u => `uniform float ${u};`).join('');
    shader.fragmentShader = `varying vec3 vLocal;${names}\n` + shader.fragmentShader.replace('#include <opaque_fragment>', `
      float rim = pow(1. - abs(dot(normal, geometryViewDir)), 2.4), shine = dot(totalSpecular, vec3(.333));
      vec3 pearl = mix(vec3(.52, .36, .95), vec3(.98, .36, .6), smoothstep(-.7, .7, normal.x + normal.y * .4));
      ${code}
      #include <opaque_fragment>`);
  };
  material.customProgramCacheKey = () => key;
  material.userData = uniforms;
  return material;
}

// Clear glass: the edges catch lilac and rose light. white: how white the edges are
export function glass(clear = .05, shine = .55, options = {}, white = 0) {
  return patch(new THREE.MeshPhysicalMaterial({ color: '#efeaff', roughness: .06, clearcoat: 1, clearcoatRoughness: .04, iridescence: 1, iridescenceIOR: 1.35, transparent: true, ...options }),
    'glass', { uClear: { value: clear }, uShine: { value: shine }, uOpacity: { value: 1 }, uWhite: { value: white } }, `
      pearl = mix(pearl, vec3(1.5, 1.42, 1.6), uWhite * smoothstep(.25, .9, rim));
      outgoingLight = mix(outgoingLight, pearl, rim * .6 + .08);
      outgoingLight += totalSpecular * .25;
      diffuseColor.a = clamp(uClear + rim * .85 + shine * uShine, 0., 1.) * uOpacity;`);
}

// Glossy organs: coloured where filled, pale porcelain elsewhere. uFill: the part filled with colour, from 0 to 1
export function candy(geometry, fill = 1) {
  const { low, high } = geometry.userData;
  return patch(new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: .2, clearcoat: 1, clearcoatRoughness: .05, iridescence: .5, iridescenceIOR: 1.3, }),
    'candy', { uFill: { value: fill }, uLow: { value: low }, uHigh: { value: high }, uTime: { value: 0 } }, `
      outgoingLight += diffuseColor.rgb * (rim * .9 + .12) + pearl * rim * .22;
      float level = mix(uLow - .06, uHigh + .06, uFill) + sin(vLocal.x * 5. + uTime * 1.7) * .025;
      float full = smoothstep(level + .012, level - .012, vLocal.y);
      float day = .66 + .4 * max(dot(normal, vec3(.28, .74, .61)), 0.);
      vec3 empty = mix(mix(vec3(.94, .92, 1.), diffuseColor.rgb, .2) * day, pearl, rim * .5) + totalSpecular * .55;
      outgoingLight = mix(empty, outgoingLight, full);
      diffuseColor.a = 1.;`);
}

// Blood inside the glass drop: pale pink above, bright red below a slow wave
export function liquid() {
  return patch(new THREE.MeshPhysicalMaterial({ color: '#ff4f86', roughness: .08, clearcoat: 1, clearcoatRoughness: .04, transparent: true }), 'liquid', { uTime: { value: 0 } }, `
      float level = -.42 + vLocal.x * .5 + sin(vLocal.x * 3.2 + uTime * .9) * .09 + sin(vLocal.z * 2.4 - uTime * .6) * .05;
      float full = smoothstep(level + .014, level - .014, vLocal.y), line = exp(-pow((vLocal.y - level) / .022, 2.));
      vec3 deep = mix(vec3(1., .1, .2), vec3(.62, .0, .1), smoothstep(-1.2, .1, vLocal.y));
      vec3 light = mix(vec3(.96, .1, .3), vec3(.52, .13, .68), smoothstep(-.3, 1.2, vLocal.y));
      light = mix(light, vec3(1., .42, .62), exp(-dot(vLocal.xy - vec2(-.2, -.02), vLocal.xy - vec2(-.2, -.02)) / .16) * .75);      // light through the middle
      deep += vec3(1., .42, .46) * exp(-dot(vLocal.xy - vec2(.22, -1.02), vLocal.xy - vec2(.22, -1.02)) / .07) * .8;             // light gathered at the bottom
      outgoingLight = mix(light, deep, full) * (.92 + .3 * max(dot(normal, vec3(.28, .74, .61)), 0.)) + vec3(1., .62, .74) * line * .5;
      outgoingLight = mix(outgoingLight, vec3(.62, .02, .3), rim * .55) + totalSpecular * .55;
      diffuseColor.a = mix(.84, .97, full);`);
}

// ---------------------------------------------------------------- Studio
export class Studio {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.scene = new THREE.Scene();
    this.scene.environment = this.makeLight();
    this.camera = new THREE.PerspectiveCamera(FOV, 1, .1, 40);
    this.camera.position.z = CAMERA;
    const lamp = (color, power, ...at) => { const l = new THREE.DirectionalLight(color, power); l.position.set(...at); this.scene.add(l); };
    lamp('#ffffff', 1.6, 2, 4, 5);
    lamp('#ff5fa2', 1.5, 5, 0, -2);
    lamp('#7b4dff', 1.4, -5, 1, -1);
    this.pointer = { x: 0, y: 0, on: false };
    this.bubbles = [];
    this.quality = 1;
    this.slow = 0;
    this.resize();
    addEventListener('resize', () => this.resize());
    if (matchMedia('(hover: hover)').matches) addEventListener('pointermove', e => {
      const box = canvas.getBoundingClientRect(), limit = v => Math.max(-1.2, Math.min(1.2, v));
      this.pointer = { x: limit((e.clientX - box.left) / box.width * 2 - 1), y: limit(1 - (e.clientY - box.top) / box.height * 2), on: true };
    });
  }

  // A small photo studio around the objects, used for the reflections
  makeLight() {
    const room = new THREE.Scene();
    room.add(new THREE.Mesh(new THREE.SphereGeometry(10, 32, 16), new THREE.ShaderMaterial({
      side: THREE.BackSide,
      vertexShader: 'varying vec3 p; void main() { p = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
      fragmentShader: `varying vec3 p; void main() {
        vec3 c = mix(vec3(.58, .5, .78), vec3(.95, .94, 1.), smoothstep(-.7, .6, p.y));
        c = mix(c, vec3(.72, .52, 1.), smoothstep(.2, 1., -p.x) * .6);
        c = mix(c, vec3(1., .6, .74), smoothstep(.2, 1., p.x) * .6);
        gl_FragColor = vec4(c * .85, 1.); }`,
    })));
    const panel = (w, h, power, ...at) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(power, power, power), side: THREE.DoubleSide }));
      m.position.set(...at);
      m.lookAt(0, 0, 0);
      room.add(m);
    };
    panel(3, 5, 7, -5, 4, 4);
    panel(1.4, 6, 6, 6, 1, 3);
    panel(6, 1.6, 5, 0, 7, 1);
    panel(2, 2, 3, 2, -5, 4);
    const pmrem = new THREE.PMREMGenerator(this.renderer), texture = pmrem.fromScene(room, .02).texture;
    pmrem.dispose();
    return texture;
  }

  // list: [x, y, z, size, kind]; x and y go from -1 to 1 on the screen
  addBubbles(list) {
    const sphere = new THREE.SphereGeometry(1, 64, 40), clear = glass(.03);
    const pearl = new THREE.MeshPhysicalMaterial({ color: '#ddd3f4', roughness: .42, clearcoat: .5, iridescence: .6 });
    const ruby = new THREE.MeshPhysicalMaterial({ color: '#c1002c', roughness: .08, clearcoat: 1 });
    if (innerWidth < 760) list = list.filter(b => b[4] !== 'ruby');     // on a phone they would cover the text
    list.forEach(([x, y, z, size, kind], i) => {
      const mesh = new THREE.Mesh(sphere, { glass: clear, pearl, ruby }[kind]);
      mesh.scale.setScalar(size);
      this.scene.add(mesh);
      this.bubbles.push({ mesh, x, y, z, size, seed: i * 2.4, dx: 0, dy: 0 });
    });
  }

  moveBubbles(time, scroll = 0, dt = 1 / 60) {
    const k = soft(.06, dt);
    const px = this.pointer.x * this.halfWidth, py = this.pointer.y * this.halfHeight, span = 2.6;
    this.bubbles.forEach(b => {
      const depth = (CAMERA - b.z) / CAMERA, t = still ? 0 : time;
      const y = ((b.y + scroll * (.35 + .25 / depth) + span / 2) % span + span) % span - span / 2;      // they rise as the page scrolls
      const x0 = b.x * this.halfWidth * depth + Math.sin(t * .3 + b.seed) * .09, y0 = y * this.halfHeight * depth + Math.sin(t * .42 + b.seed * 2) * .12;
      let tx = 0, ty = 0;
      if (this.pointer.on && !still) {                                                                  // the mouse pushes them away
        const ox = x0 - px * depth, oy = y0 - py * depth, d = Math.hypot(ox, oy) || 1, push = Math.max(0, 1.1 + b.size - d) * .55;
        tx = ox / d * push;
        ty = oy / d * push;
      }
      b.dx = lerp(b.dx, tx, k);
      b.dy = lerp(b.dy, ty, k);
      b.mesh.position.set(x0 + b.dx, y0 + b.dy, b.z);
    });
  }

  resize() {
    const w = this.canvas.clientWidth || 1, h = this.canvas.clientHeight || 1;
    // Drawn with more pixels than the screen has, so the edges stay sharp. Never below the screen itself
    const small = innerWidth < 760, screen = Math.min(devicePixelRatio, 2);
    this.renderer.setPixelRatio(Math.max(screen, (small ? Math.min(devicePixelRatio, 2.5) : 2) * this.quality));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.halfHeight = CAMERA * Math.tan(FOV * Math.PI / 360);
    this.halfWidth = this.halfHeight * w / h;
  }

  // Screen position, in pixels, of a 3D point
  project(v) {
    const p = v.clone().project(this.camera);
    return [(p.x + 1) / 2 * this.canvas.clientWidth, (1 - p.y) / 2 * this.canvas.clientHeight];
  }

  // After three seconds of slow frames, draw with fewer extra pixels
  watch(dt) {
    this.slow = dt > .03 && dt < .2 ? this.slow + dt : Math.max(0, this.slow - dt);
    if (this.slow > 3 && this.quality > .5) { this.quality -= .25; this.slow = 0; this.resize(); }
  }

  render() { this.renderer.render(this.scene, this.camera); }
}
