// Measures ambient occlusion on WebGPURenderer against a ray-traced reference:
// CortaoNode at several settings, and three's GTAONode with DenoiseNode. It
// starts the examples' dev server on the node's source, drives eval.html in
// headless Chromium, and writes a table, metrics and PNGs into out/eval/.
//
//   pnpm --filter @cortao/examples evaluate -- [--scene simple,village] [--config cortao-8,gtao-32]
//       [--size 960x540] [--radius 1] [--rays 512] [--skip time,motion,mover] [--tag name]
//       [--backend webgl] [--reversed] [--ortho] [--samples 4] [--pass-scale 0.5]
//
// The last five choose the backend, a reversed depth buffer, an orthographic
// camera, a multisampled scene pass and a scene pass drawn below the picture's size.
//
// Times are wall-clock milliseconds per frame with the device drained before
// and after, less the same scene without occlusion. On a software rasterizer
// (headless, no GPU) they compare the work the shaders do, not what a GPU
// would take: say which it was when quoting them.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';
import { createServer } from 'vite';
import { CONFIGS } from './configs.mjs';
import { encodePng } from './png.mjs';
import { traceReference } from './reference.mjs';

const { values: flags } = parseArgs({
	options: {
		scene: { type: 'string', default: 'simple' },
		config: { type: 'string', default: Object.keys(CONFIGS).join(',') },
		size: { type: 'string', default: '960x540' },
		radius: { type: 'string' },
		rays: { type: 'string', default: '512' },
		skip: { type: 'string', default: '' },
		tag: { type: 'string', default: '' },
		port: { type: 'string', default: '4792' },
		backend: { type: 'string', default: 'webgpu' },
		reversed: { type: 'boolean', default: false },
		ortho: { type: 'boolean', default: false },
		samples: { type: 'string', default: '0' },
		'pass-scale': { type: 'string', default: '1' },
	},
});
const [WIDTH, HEIGHT] = flags.size.split('x').map(Number);
const RAYS = Number(flags.rays);
const skip = new Set(flags.skip.split(',').filter(Boolean));
const OUT = fileURLToPath(new URL('../../out/eval/', import.meta.url));
mkdirSync(OUT, { recursive: true });

/** Frames drawn before the settled picture is read. */
const SETTLE_FRAMES = 32;
/** Frames read in a row to see how much a still picture changes. */
const FLICKER_FRAMES = 6;
/** Frames the camera turns for, and how far each frame, in radians. */
const ORBIT_FRAMES = 24;
const ORBIT_STEP = 0.01;
/** Frames the mover moves for, where it starts and how far each frame, in world units. */
const MOVER_FRAMES = 24;
const MOVER_START = -2.4;
const MOVER_STEP = 0.06;

const decode = (text) => Uint8Array.from(Buffer.from(text, 'base64'));

function orbit(position, target, radians) {
	const x = position[0] - target[0];
	const z = position[2] - target[2];
	const cos = Math.cos(radians);
	const sin = Math.sin(radians);
	return [target[0] + x * cos + z * sin, position[1], target[2] - x * sin + z * cos];
}

/** A 5x5 box blur, for telling grain from smooth error. */
function blur(values, width, height, radius = 2) {
	const horizontal = new Float32Array(values.length);
	const out = new Float32Array(values.length);
	for (let y = 0; y < height; y++)
		for (let x = 0; x < width; x++) {
			let sum = 0;
			for (let d = -radius; d <= radius; d++) sum += values[y * width + Math.min(width - 1, Math.max(0, x + d))];
			horizontal[y * width + x] = sum / (radius * 2 + 1);
		}
	for (let y = 0; y < height; y++)
		for (let x = 0; x < width; x++) {
			let sum = 0;
			for (let d = -radius; d <= radius; d++) sum += horizontal[Math.min(height - 1, Math.max(0, y + d)) * width + x];
			out[y * width + x] = sum / (radius * 2 + 1);
		}
	return out;
}

/**
 * Where the reference is smooth: no pixel of the 7x7 around differs from the
 * middle by more than 0.04, and none is background. Grain is measured there,
 * where a picture has nothing fine to show.
 */
function smoothMask(reference) {
	const mask = new Uint8Array(reference.length);
	for (let y = 3; y < HEIGHT - 3; y++)
		for (let x = 3; x < WIDTH - 3; x++) {
			const middle = reference[y * WIDTH + x];
			let smooth = middle < 0.999;
			for (let dy = -3; dy <= 3 && smooth; dy++)
				for (let dx = -3; dx <= 3; dx++)
					if (Math.abs(reference[(y + dy) * WIDTH + x + dx] - middle) > 0.04) {
						smooth = false;
						break;
					}
			mask[y * WIDTH + x] = smooth ? 1 : 0;
		}
	return mask;
}
const masks = new WeakMap();

/**
 * How a picture differs from the reference: mean squared error, the mean
 * occlusion, its grain: the root mean square of what a 5x5 blur removes from
 * the picture where the reference is smooth and occluded, and its blotches:
 * the same of what a 21x21 blur removes from the 5x5 blur of its error there.
 */
function compare(pixels, reference) {
	if (!masks.has(reference)) masks.set(reference, smoothMask(reference));
	const mask = masks.get(reference);
	const values = new Float32Array(reference.length);
	let squared = 0;
	let mean = 0;
	for (let i = 0; i < reference.length; i++) {
		const value = pixels[i] / 255;
		values[i] = value;
		squared += (value - reference[i]) ** 2;
		mean += value;
	}
	const smooth = blur(values, WIDTH, HEIGHT);
	const error = values.map((value, i) => value - reference[i]);
	const fine = blur(error, WIDTH, HEIGHT);
	const coarse = blur(error, WIDTH, HEIGHT, 10);
	let grain = 0;
	let blotch = 0;
	let masked = 0;
	for (let i = 0; i < values.length; i++)
		if (mask[i]) {
			grain += (values[i] - smooth[i]) ** 2;
			blotch += (fine[i] - coarse[i]) ** 2;
			masked++;
		}
	const count = reference.length;
	masked = Math.max(1, masked);
	return { mse: squared / count, grain: Math.sqrt(grain / masked), blotch: Math.sqrt(blotch / masked), mean: mean / count };
}

/** Error as colour: red where the picture is darker than the reference, blue where lighter. */
function errorPng(pixels, reference) {
	const rgb = new Uint8Array(reference.length * 3);
	for (let i = 0; i < reference.length; i++) {
		const difference = (pixels[i] / 255 - reference[i]) * 4;
		const amount = Math.min(1, Math.abs(difference));
		const rest = Math.round(255 * (1 - amount));
		rgb[i * 3] = difference < 0 ? 255 : rest;
		rgb[i * 3 + 1] = rest;
		rgb[i * 3 + 2] = difference < 0 ? rest : 255;
	}
	return encodePng(rgb, WIDTH, HEIGHT, 3);
}

const server = await createServer({
	configFile: fileURLToPath(new URL('../../vite.config.js', import.meta.url)),
	root: fileURLToPath(new URL('../../', import.meta.url)),
	mode: 'evaluate',
	logLevel: 'warn',
	server: { host: '127.0.0.1', port: Number(flags.port), strictPort: true },
});
await server.listen();

// `CORTAO_CHROMIUM` picks the browser and `CORTAO_CHROMIUM_ARGS` its flags, e.g. `--use-angle=metal` on a Mac.
const browser = await chromium.launch({
	executablePath: process.env.CORTAO_CHROMIUM || undefined,
	args: (process.env.CORTAO_CHROMIUM_ARGS ?? '--enable-unsafe-webgpu --ignore-gpu-blocklist').split(' ').filter(Boolean),
});

const results = {};
try {
	for (const sceneName of flags.scene.split(',')) {
		const page = await browser.newPage({ viewport: { width: WIDTH, height: HEIGHT } });
		page.on('console', (message) => {
			if (message.type() === 'error' || message.type() === 'warning') console.log(`[${message.type()}]`, message.text().slice(0, 2000));
		});
		page.on('pageerror', (error) => console.log('[pageerror]', error.message));
		await page.goto(
			`http://127.0.0.1:${flags.port}/eval.html?scene=${sceneName}&w=${WIDTH}&h=${HEIGHT}&backend=${flags.backend}&reversed=${flags.reversed ? 1 : 0}&ortho=${flags.ortho ? 1 : 0}&samples=${flags.samples}&passScale=${flags['pass-scale']}`,
		);
		await page.waitForFunction(() => window.lab?.status === 'ready' || window.lab?.status === 'failed', null, { timeout: 180_000 });
		const state = await page.evaluate(() => ({ error: window.lab.error, config: window.lab.config }));
		if (state.error) throw new Error(state.error);
		const scene = state.config;
		const radius = Number(flags.radius ?? scene.radius);
		const adapter = await page.evaluate(() => {
			const info = window.lab.renderer.backend.device?.adapterInfo ?? {};
			return [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') || 'unknown';
		});

		const poses = {
			still: { position: scene.position, mover: null },
			orbit: { position: orbit(scene.position, scene.target, ORBIT_FRAMES * ORBIT_STEP), mover: null },
			mover: { position: scene.position, mover: MOVER_START + MOVER_FRAMES * MOVER_STEP },
		};
		const setPose = (position, mover) =>
			page.evaluate(
				([position, target, mover]) => {
					window.lab.setCamera(position, target);
					window.lab.setMover(mover);
				},
				[position, scene.target, mover],
			);

		// One reference per pose, kept on disk: tracing is the slow part.
		const references = {};
		for (const [name, pose] of Object.entries(poses)) {
			if (skip.has(name === 'still' ? 'still' : name === 'orbit' ? 'motion' : 'mover')) continue;
			const file = `${OUT}reference-${sceneName}-${name}${flags.ortho ? '-ortho' : ''}-${WIDTH}x${HEIGHT}-r${radius}-${RAYS}.f32`;
			if (existsSync(file)) {
				const bytes = readFileSync(file);
				references[name] = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4).slice();
				continue;
			}
			await setPose(pose.position, pose.mover);
			const data = await page.evaluate((mover) => {
				const geometry = window.lab.geometry(mover);
				return {
					...geometry,
					matrixWorld: Array.from(window.lab.camera.matrixWorld.elements),
					orthoHalfHeight: window.lab.orthoHalfHeight,
				};
			}, pose.mover);
			const positions = decode(data.positions);
			const indices = decode(data.indices);
			const started = Date.now();
			let shown = 0;
			references[name] = await traceReference({
				positions: positions.buffer.slice(positions.byteOffset, positions.byteOffset + positions.length),
				indices: indices.buffer.slice(indices.byteOffset, indices.byteOffset + indices.length),
				width: WIDTH,
				height: HEIGHT,
				camera: { matrixWorld: data.matrixWorld, fov: scene.fov, near: scene.near, far: scene.far, orthoHalfHeight: data.orthoHalfHeight },
				radius,
				rays: RAYS,
				onProgress: (done) => {
					if (done - shown >= 0.25) {
						shown = done;
						process.stdout.write(`  reference ${sceneName}/${name} ${Math.round(done * 100)}%\n`);
					}
				},
			});
			console.log(`reference ${sceneName}/${name}: ${((Date.now() - started) / 1000).toFixed(0)} s`);
			writeFileSync(file, Buffer.from(references[name].buffer));
			writeFileSync(
				`${OUT}${sceneName}-${name}${flags.ortho ? '-ortho' : ''}-reference.png`,
				encodePng(
					Uint8Array.from(references[name], (v) => Math.round(v * 255)),
					WIDTH,
					HEIGHT,
				),
			);
		}

		const use = (config, view) =>
			page.evaluate(([method, options, view]) => window.lab.use(method, options, view), [config.method, config.options, view]);
		const draw = (frames) => page.evaluate((frames) => window.lab.draw(frames), frames);
		const read = async () => decode(await page.evaluate(() => window.lab.read()));

		let offTime = null;
		if (!skip.has('time')) {
			await setPose(scene.position, null);
			await use({ method: 'off', options: {} }, 'shaded');
			offTime = await page.evaluate(() => window.lab.time());
		}

		const rows = [];
		for (const name of flags.config.split(',')) {
			const config = CONFIGS[name];
			if (!config) throw new Error(`no config named ${name}`);
			const options = { ...config.options };
			if (config.method !== 'off') options.radius = radius * (config.radiusScale ?? 1);
			const resolved = { method: config.method, options };
			const row = { name };
			const label = flags.tag ? `${name}@${flags.tag}` : name;

			if (references.still) {
				await setPose(scene.position, null);
				await use(resolved, 'ao');
				await draw(1);
				const first = await read();
				row.first = compare(first, references.still);
				await draw(SETTLE_FRAMES - 1);
				const settled = await read();
				row.settled = compare(settled, references.still);
				writeFileSync(`${OUT}${sceneName}-still-${label}.png`, encodePng(settled, WIDTH, HEIGHT));
				writeFileSync(`${OUT}${sceneName}-still-${label}-error.png`, errorPng(settled, references.still));
				writeFileSync(`${OUT}${sceneName}-first-${label}.png`, encodePng(first, WIDTH, HEIGHT));

				// How much a still picture changes from frame to frame.
				const frames = [settled];
				for (let i = 1; i < FLICKER_FRAMES; i++) {
					await draw(1);
					frames.push(await read());
				}
				let deviation = 0;
				for (let i = 0; i < settled.length; i++) {
					let sum = 0;
					let squares = 0;
					for (const frame of frames) {
						sum += frame[i];
						squares += frame[i] * frame[i];
					}
					deviation += Math.sqrt(Math.max(0, squares / frames.length - (sum / frames.length) ** 2));
				}
				row.flicker = deviation / settled.length / 255;
			}

			if (references.orbit) {
				await setPose(scene.position, null);
				await use(resolved, 'ao');
				await draw(SETTLE_FRAMES);
				for (let i = 1; i <= ORBIT_FRAMES; i++) {
					await setPose(orbit(scene.position, scene.target, i * ORBIT_STEP), null);
					await draw(1);
				}
				const moved = await read();
				row.motion = compare(moved, references.orbit);
				writeFileSync(`${OUT}${sceneName}-orbit-${label}.png`, encodePng(moved, WIDTH, HEIGHT));
				writeFileSync(`${OUT}${sceneName}-orbit-${label}-error.png`, errorPng(moved, references.orbit));
			}

			if (references.mover) {
				await setPose(scene.position, MOVER_START);
				await use(resolved, 'ao');
				await draw(SETTLE_FRAMES);
				for (let i = 1; i <= MOVER_FRAMES; i++) {
					await setPose(scene.position, MOVER_START + i * MOVER_STEP);
					await draw(1);
				}
				const moved = await read();
				row.mover = compare(moved, references.mover);
				writeFileSync(`${OUT}${sceneName}-mover-${label}.png`, encodePng(moved, WIDTH, HEIGHT));
				writeFileSync(`${OUT}${sceneName}-mover-${label}-error.png`, errorPng(moved, references.mover));
			}

			if (offTime) {
				await setPose(scene.position, null);
				await use(resolved, 'shaded');
				const time = await page.evaluate(() => window.lab.time());
				row.ms = time.median - offTime.median;
				row.msFastest = time.fastest - offTime.fastest;
			}
			rows.push(row);
			const cell = (value, digits = 5) => (value === undefined ? '-'.padStart(digits + 3) : value.toFixed(digits).padStart(digits + 3));
			console.log(
				`${sceneName.padEnd(8)} ${label.padEnd(26)} first ${cell(row.first?.mse)}  settled ${cell(row.settled?.mse)}  grain ${cell(row.settled?.grain, 4)}  blotch ${cell(row.settled?.blotch, 4)}  mean ${cell(row.settled?.mean, 3)}  flicker ${cell(row.flicker)}  orbit ${cell(row.motion?.mse)}  mover ${cell(row.mover?.mse)}  ms ${cell(row.ms, 1)}`,
			);
		}
		results[sceneName] = { adapter, width: WIDTH, height: HEIGHT, radius, rays: RAYS, offMs: offTime?.median, rows };
		await page.close();
	}
} finally {
	await browser.close();
	await server.close();
}

const file = `${OUT}metrics${flags.tag ? `-${flags.tag}` : ''}.json`;
writeFileSync(file, JSON.stringify(results, null, '\t'));
console.log(`\n${file}`);
for (const [name, scene] of Object.entries(results))
	console.log(`${name}: ${scene.adapter}, scene alone ${scene.offMs?.toFixed(1) ?? '-'} ms`);
