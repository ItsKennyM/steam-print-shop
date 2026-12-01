// Headless preview renderer: node render.cjs <sceneDir> <outPrefix>
// Reads sceneDir/scene.json + mesh .bin files, renders with three.js in
// Chromium, writes <outPrefix>-<view>.png for each view.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const HTML = `<!doctype html><html><head><meta charset="utf-8">
<style>html,body{margin:0;background:#eef1f5;overflow:hidden}</style>
<script type="importmap">{"imports":{"three":"/three.module.js"}}</script></head>
<body><script type="module">
import * as THREE from 'three';
const scene = await (await fetch('/scene.json')).json();
const W = scene.width, H = scene.height;
const renderer = new THREE.WebGLRenderer({antialias:true, preserveDrawingBuffer:true});
renderer.setSize(W, H);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
document.body.appendChild(renderer.domElement);
const s = new THREE.Scene();
s.background = new THREE.Color(scene.background || '#eef1f5');
const box = new THREE.Box3();
const samples = [];
for (const m of scene.meshes) {
  const buf = await (await fetch('/' + m.file)).arrayBuffer();
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf), 3));
  g.computeVertexNormals();
  const mat = new THREE.MeshStandardMaterial({color: m.color, roughness: m.roughness ?? 0.6, metalness: m.metalness ?? 0.0});
  const mesh = new THREE.Mesh(g, mat);
  mesh.castShadow = true; mesh.receiveShadow = true;
  if (!m.fitOnly) s.add(mesh);   // fit-only meshes just set the camera framing
  g.computeBoundingBox(); box.union(g.boundingBox);
  const arr = g.attributes.position.array, step = Math.max(1, Math.floor(arr.length / 3 / 40000)) * 3;
  for (let i = 0; i < arr.length; i += step) samples.push(arr[i], arr[i + 1], arr[i + 2]);
}
const hemi = new THREE.HemisphereLight('#ffffff', '#8a8f99', 1.6);
hemi.position.set(0, 0, 1); s.add(hemi);
const size = box.getSize(new THREE.Vector3()), center = box.getCenter(new THREE.Vector3());
const radius = size.length() / 2;
const sun = new THREE.DirectionalLight('#ffffff', 2.2);
sun.position.set(center.x - radius * 0.8, center.y - radius * 1.4, center.z + radius * 2.2);
sun.target.position.copy(center); s.add(sun.target);
sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
const sc = sun.shadow.camera; sc.left = -radius*1.5; sc.right = radius*1.5; sc.top = radius*1.5; sc.bottom = -radius*1.5; sc.near = 0.1; sc.far = radius * 8;
sun.shadow.bias = -0.0005;
s.add(sun);
const fill = new THREE.DirectionalLight('#dfe8ff', 0.7);
fill.position.set(center.x + radius * 2, center.y + radius, center.z + radius); s.add(fill);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(radius * 20, radius * 20), new THREE.ShadowMaterial({opacity: 0.18}));
ground.position.set(center.x, center.y, box.min.z - 0.01); ground.receiveShadow = true; s.add(ground);
const cam = new THREE.PerspectiveCamera(28, W / H, 0.1, radius * 50);
cam.up.set(0, 0, 1);
window.renderView = (az, el) => {
  const a = az * Math.PI / 180, e = el * Math.PI / 180;
  const dir = new THREE.Vector3(Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e));
  const target = center.clone();
  let dist = radius / Math.sin(cam.fov * Math.PI / 360);
  const v = new THREE.Vector3(), right = new THREE.Vector3(), up = new THREE.Vector3();
  for (let i = 0; i < 6; i++) {
    cam.position.copy(target).addScaledVector(dir, dist); cam.lookAt(target); cam.updateMatrixWorld();
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (let k = 0; k < samples.length; k += 3) {
      v.set(samples[k], samples[k + 1], samples[k + 2]).project(cam);
      x0 = Math.min(x0, v.x); x1 = Math.max(x1, v.x); y0 = Math.min(y0, v.y); y1 = Math.max(y1, v.y);
    }
    const halfH = dist * Math.tan(cam.fov * Math.PI / 360), halfW = halfH * cam.aspect;
    right.setFromMatrixColumn(cam.matrixWorld, 0); up.setFromMatrixColumn(cam.matrixWorld, 1);
    target.addScaledVector(right, (x0 + x1) / 2 * halfW).addScaledVector(up, (y0 + y1) / 2 * halfH);
    dist *= Math.max((x1 - x0) / 2, (y1 - y0) / 2) / 0.84;
  }
  cam.position.copy(target).addScaledVector(dir, dist); cam.lookAt(target);
  renderer.render(s, cam);
};
window.__ready = true;
</script></body></html>`;

(async () => {
  const [sceneDir, outPrefix] = process.argv.slice(2);
  const scene = JSON.parse(fs.readFileSync(path.join(sceneDir, 'scene.json'), 'utf8'));
  const three = path.join(__dirname, 'vendor', 'three.module.js');
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: scene.width, height: scene.height }, deviceScaleFactor: 1 });
  page.on('console', (m) => console.log('[page]', m.text()));
  page.on('pageerror', (e) => console.log('[page error]', e.message));
  await page.route('http://ps.local/**', async (route) => {
    const name = new URL(route.request().url()).pathname.slice(1);
    if (name === 'index.html') return route.fulfill({ contentType: 'text/html', body: HTML });
    if (name === 'three.module.js') return route.fulfill({ contentType: 'text/javascript', body: fs.readFileSync(three) });
    return route.fulfill({ contentType: name.endsWith('.json') ? 'application/json' : 'application/octet-stream', body: fs.readFileSync(path.join(sceneDir, name)) });
  });
  await page.goto('http://ps.local/index.html');
  await page.waitForFunction('window.__ready === true', null, { timeout: 180000 });
  for (const v of scene.views) {
    await page.evaluate(([az, el]) => window.renderView(az, el), [v.az, v.el]);
    await page.screenshot({ path: `${outPrefix}-${v.name}.png` });
    console.log(`${outPrefix}-${v.name}.png`);
  }
  await browser.close();
})();
