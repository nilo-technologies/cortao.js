// Evaluation page for `scripts/eval`: one scene drawn by WebGPURenderer at a
// fixed size, with CortaoNode or three's GTAONode and DenoiseNode on its depth.
// It draws no frames by itself; the script asks for each through `window.lab`
// and compares what it reads back with a ray-traced reference made in Node.
//
//   /eval.html?scene=simple&w=960&h=540
//
// `backend=webgl` draws with the WebGL 2 backend, `reversed=1` with a reversed
// depth buffer, `ortho=1` with an orthographic camera that shows what the
// perspective one does at the target's distance.
// `samples=4` multisamples the scene pass, and `passScale=0.5` draws it at half
// the picture's size, as dynamic resolution does.
// `lazy=5` leaves out each new pipeline's draws for one to five frames, as a
// host does that compiles pipelines in the background.

import { CortaoNode } from 'cortao.js';
import { denoise } from 'three/addons/tsl/display/DenoiseNode.js';
import { ao as gtao } from 'three/addons/tsl/display/GTAONode.js';
import { pass, vec4 } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { MOVER, SCENES } from './scenes.js';

const query = new URLSearchParams(location.search);
const WIDTH = Number(query.get('w') ?? 960);
const HEIGHT = Number(query.get('h') ?? 540);
const sceneName = query.get('scene') ?? 'simple';
const config = SCENES[sceneName];
const webgl = query.get('backend') === 'webgl';
const reversed = query.get('reversed') === '1';
const orthographic = query.get('ortho') === '1';
const samples = Number(query.get('samples') ?? 0);
const passScale = Number(query.get('passScale') ?? 1);
const lazy = Number(query.get('lazy') ?? 0);

const lab = { status: 'loading', error: null, width: WIDTH, height: HEIGHT };
window.lab = lab;

function base64(bytes) {
	let text = '';
	for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
	return btoa(text);
}

try {
	const renderer = new THREE.WebGPURenderer({ antialias: false, forceWebGL: webgl, reversedDepthBuffer: reversed });
	renderer.setPixelRatio(1);
	renderer.setSize(WIDTH, HEIGHT);
	document.body.append(renderer.domElement);
	await renderer.init();
	if (lazy > 0) {
		// As a host that compiles pipelines in the background: each new pipeline is ready some draws after it was first asked for, and its draws are left out until then.
		const pipelines = renderer._pipelines;
		const isReady = pipelines.isReady.bind(pipelines);
		const asked = new WeakMap();
		let order = 0;
		pipelines.isReady = (renderObject) => {
			let wait = asked.get(renderObject);
			if (wait === undefined) wait = { left: 1 + ((order++ * 3) % lazy) };
			asked.set(renderObject, wait);
			if (wait.left > 0) {
				wait.left--;
				return false;
			}
			return isReady(renderObject);
		};
	}

	const scene = new THREE.Scene();
	scene.background = new THREE.Color(0xb8c4d0);
	scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8070, 2.2));
	const material = new THREE.MeshLambertMaterial({ color: 0xd8d2c8, side: THREE.DoubleSide });
	const geometry = await config.build();
	scene.add(new THREE.Mesh(geometry, material));
	// An object the script moves between frames, to see what its old occlusion leaves behind.
	const mover = new THREE.Mesh(MOVER.build(), material);
	mover.visible = false;
	scene.add(mover);

	const fov = config.fov ?? 60;
	const camera = orthographic
		? new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 200)
		: new THREE.PerspectiveCamera(fov, WIDTH / HEIGHT, 0.1, 200);
	const target = new THREE.Vector3();
	const setCamera = (position, lookAt) => {
		camera.position.fromArray(position);
		target.fromArray(lookAt);
		camera.lookAt(target);
		if (orthographic) {
			const halfHeight = camera.position.distanceTo(target) * Math.tan(THREE.MathUtils.degToRad(fov) / 2);
			lab.orthoHalfHeight = halfHeight;
			camera.top = halfHeight;
			camera.bottom = -halfHeight;
			camera.right = (halfHeight * WIDTH) / HEIGHT;
			camera.left = -camera.right;
			camera.updateProjectionMatrix();
		}
		camera.updateMatrixWorld(true);
	};
	setCamera(config.position, config.target);

	const scenePass = pass(scene, camera, { samples });
	scenePass.setResolutionScale(passScale);
	const depth = scenePass.getTextureNode('depth');
	const color = scenePass.getTextureNode();
	const pipeline = new THREE.RenderPipeline(renderer);
	// Occlusion is read back as drawn, with no colour conversion.
	pipeline.outputColorTransform = false;
	const captureTarget = new THREE.RenderTarget(WIDTH, HEIGHT, { depthBuffer: false });

	// three starts a new frame for its nodes once per animation frame, and passes draw once per
	// frame of theirs. Frames here are drawn faster than that, so each starts its own.
	const nextFrame = () => renderer._nodes.nodeFrame.update();

	let owned = [];
	let occlusion = null;
	const show = (view) => {
		const ao = occlusion;
		pipeline.outputNode = ao === null ? vec4(color.rgb, 1) : view === 'ao' ? vec4(ao, ao, ao, 1) : vec4(color.rgb.mul(ao), 1);
		pipeline.needsUpdate = true;
	};

	Object.assign(lab, {
		config: { ...config, build: undefined, name: sceneName, fov, near: camera.near, far: camera.far },
		renderer,
		camera,
		node: null,

		/** World-space triangles of the scene, as base64 Float32 positions and Uint32 indices, with the mover at `moverX` if given. */
		geometry(moverX = null) {
			const positions = [geometry.attributes.position.array];
			const indices = [geometry.index.array];
			if (moverX !== null) {
				const moved = MOVER.build().translate(moverX, MOVER.y, MOVER.z);
				positions.push(moved.attributes.position.array);
				indices.push(moved.index.array.map((index) => index + geometry.attributes.position.count));
			}
			const join = (arrays, Type) => {
				const joined = new Type(arrays.reduce((length, array) => length + array.length, 0));
				let offset = 0;
				for (const array of arrays) {
					joined.set(array, offset);
					offset += array.length;
				}
				return base64(new Uint8Array(joined.buffer));
			};
			return { positions: join(positions, Float32Array), indices: join(indices, Uint32Array) };
		},

		setCamera,
		/** Shows the mover at `x`, or hides it when null. */
		setMover(x) {
			mover.visible = x !== null;
			if (x !== null) mover.position.set(x, MOVER.y, MOVER.z);
			mover.updateMatrixWorld(true);
		},

		/**
		 * Which occlusion later frames draw: 'off', 'gtao' or 'cortao', with its
		 * options. `view` is 'ao' for the occlusion alone, 'shaded' for the scene
		 * colour times occlusion.
		 */
		use(method, options = {}, view = 'ao') {
			for (const node of owned) node.dispose();
			owned = [];
			occlusion = null;
			lab.node = null;
			if (method === 'gtao') {
				const node = gtao(depth, null, camera);
				node.radius.value = options.radius ?? 1;
				node.scale.value = options.scale ?? 1;
				node.samples.value = options.samples ?? 16;
				node.resolutionScale = options.resolutionScale ?? 1;
				if (options.thickness !== undefined) node.thickness.value = options.thickness;
				owned.push(node);
				lab.node = node;
				if (options.denoise === false) occlusion = node.getTextureNode().r;
				else {
					const smoothed = denoise(node.getTextureNode(), depth, null, camera);
					owned.push(smoothed);
					occlusion = smoothed.r;
				}
			} else if (method === 'cortao') {
				const node = new CortaoNode(depth, () => camera);
				for (const [key, value] of Object.entries(options)) {
					if (key === 'inline') continue;
					if (node[key] !== null && typeof node[key] === 'object' && 'value' in node[key]) node[key].value = value;
					else node[key] = value;
				}
				owned.push(node);
				lab.node = node;
				occlusion = options.inline && node.occlusion ? node.occlusion() : node.getTextureNode().r;
			} else if (method !== 'off') throw new Error(`unknown method ${method}`);
			show(view);
		},

		/** Draws `frames` frames into the capture target. */
		draw(frames = 1) {
			renderer.setRenderTarget(captureTarget);
			for (let i = 0; i < frames; i++) {
				nextFrame();
				pipeline.render();
			}
			renderer.setRenderTarget(null);
		},

		/** The red channel of the last frame drawn, top row first, as base64 bytes. */
		async read() {
			const pixels = await renderer.readRenderTargetPixelsAsync(captureTarget, 0, 0, WIDTH, HEIGHT);
			const red = new Uint8Array(WIDTH * HEIGHT);
			// WebGL reads the bottom row first.
			for (let y = 0; y < HEIGHT; y++) {
				const row = webgl ? HEIGHT - 1 - y : y;
				for (let x = 0; x < WIDTH; x++) red[y * WIDTH + x] = pixels[(row * WIDTH + x) * 4];
			}
			return base64(red);
		},

		/**
		 * Wall-clock milliseconds per frame over `frames` frames, each waited for on
		 * the device: the median, and the fastest. The camera turns a little every
		 * frame, as it would in use.
		 */
		async time(frames = 24, warm = 3) {
			// Until the GPU has done what was asked of it.
			const done = async () => {
				if (renderer.backend.device) await renderer.backend.device.queue.onSubmittedWorkDone();
				else renderer.backend.gl.finish();
			};
			const times = [];
			const start = camera.position.clone();
			for (let i = 0; i < warm + frames; i++) {
				camera.position.sub(target).applyAxisAngle(THREE.Object3D.DEFAULT_UP, 0.002).add(target);
				camera.lookAt(target);
				camera.updateMatrixWorld(true);
				await done();
				const before = performance.now();
				renderer.setRenderTarget(captureTarget);
				nextFrame();
				pipeline.render();
				renderer.setRenderTarget(null);
				await done();
				if (i >= warm) times.push(performance.now() - before);
			}
			camera.position.copy(start);
			camera.lookAt(target);
			camera.updateMatrixWorld(true);
			times.sort((a, b) => a - b);
			return { median: times[times.length >> 1], fastest: times[0] };
		},
	});
	lab.use('off');
	lab.draw(1);
	lab.status = 'ready';
} catch (error) {
	lab.error = String(error?.stack ?? error);
	lab.status = 'failed';
}
