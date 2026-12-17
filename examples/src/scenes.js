// The two test scenes, as single merged geometries with positions and normals only.

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

function prepareGeometry(geometry, matrix) {
	const prepared = geometry.index ? geometry.clone() : geometry.clone().toNonIndexed();
	for (const name of Object.keys(prepared.attributes)) {
		if (name !== 'position' && name !== 'normal') prepared.deleteAttribute(name);
	}
	if (!prepared.index) {
		const count = prepared.attributes.position.count;
		prepared.setIndex([...Array(count).keys()]);
	}
	if (!prepared.attributes.normal) prepared.computeVertexNormals();
	prepared.applyMatrix4(matrix);
	return prepared;
}

/** Needs `pnpm fetch-sponza` first. */
export async function buildSponza() {
	const gltf = await new GLTFLoader().loadAsync(`${import.meta.env.BASE_URL}assets/sponza/Sponza.gltf`);
	gltf.scene.updateMatrixWorld(true);
	const geometries = [];
	gltf.scene.traverse((object) => {
		if (object.isMesh) geometries.push(prepareGeometry(object.geometry, object.matrixWorld));
	});
	return mergeGeometries(geometries);
}

export function buildSimple() {
	const geometries = [];
	const add = (geometry, x, y, z, rotationY = 0, rotationX = 0) => {
		const matrix = new THREE.Matrix4().compose(
			new THREE.Vector3(x, y, z),
			new THREE.Quaternion().setFromEuler(new THREE.Euler(rotationX, rotationY, 0)),
			new THREE.Vector3(1, 1, 1),
		);
		geometries.push(prepareGeometry(geometry, matrix));
	};

	add(new THREE.BoxGeometry(40, 1, 40), 0, -0.5, 0);
	add(new THREE.BoxGeometry(40, 8, 1), 0, 4, -6.5);
	for (let i = 0; i < 5; i++) add(new THREE.CylinderGeometry(0.35, 0.35, 5, 48), -6 + i * 3, 2.5, -4);
	add(new THREE.BoxGeometry(14, 0.5, 1.4), 0, 5.25, -4);

	add(new THREE.BoxGeometry(2, 2, 2), -3.2, 1, -0.5, 0.4);
	add(new THREE.BoxGeometry(1.2, 1.2, 1.2), -3.1, 2.6, -0.4, 1.1);
	add(new THREE.BoxGeometry(1, 1, 1), -1.5, 0.5, 0.6, 0.2);
	add(new THREE.SphereGeometry(1.1, 64, 48), 0.9, 1.1, -0.6);
	add(new THREE.SphereGeometry(0.45, 48, 32), 2.3, 0.45, 0.5);
	add(new THREE.TorusKnotGeometry(0.75, 0.24, 220, 32), 3.9, 1.5, -0.8, 0.5);
	add(new THREE.TorusGeometry(0.8, 0.25, 32, 96), -0.2, 0.25, 2.2, 0, Math.PI / 2);

	// Steps.
	for (let i = 0; i < 6; i++) add(new THREE.BoxGeometry(2.4, 0.25, 0.45), 6, 0.125 + i * 0.25, 1.6 - i * 0.45, -0.5);

	// Thin poles in front of the wall: the depth discontinuities horizon methods struggle with.
	for (let i = 0; i < 14; i++) add(new THREE.BoxGeometry(0.06, 1.6, 0.06), -5.2 + i * 0.32, 0.8, 2.6);
	add(new THREE.BoxGeometry(4.4, 0.06, 0.06), -3.1, 1.6, 2.6);

	return mergeGeometries(geometries);
}

/**
 * A small game-like place: flat-shaded buildings, trees, fences, crates and
 * figures on a ground, the kind of geometry an authored world has.
 */
export function buildVillage() {
	const geometries = [];
	const add = (geometry, x, y, z, rotationY = 0, rotationX = 0, rotationZ = 0) => {
		const matrix = new THREE.Matrix4().compose(
			new THREE.Vector3(x, y, z),
			new THREE.Quaternion().setFromEuler(new THREE.Euler(rotationX, rotationY, rotationZ)),
			new THREE.Vector3(1, 1, 1),
		);
		geometries.push(prepareGeometry(geometry, matrix));
	};
	// The same numbers every run.
	let seed = 7;
	const random = () => {
		seed = (seed * 1664525 + 1013904223) >>> 0;
		return seed / 4294967296;
	};

	add(new THREE.BoxGeometry(60, 1, 60), 0, -0.5, 0);
	const house = (x, z, width, depth, height, turn) => {
		add(new THREE.BoxGeometry(width, height, depth), x, height / 2, z, turn);
		// A four-sided roof, and a door frame and a step to give the wall creases.
		add(new THREE.ConeGeometry(Math.hypot(width, depth) * 0.62, height * 0.6, 4), x, height * 1.3, z, turn + Math.PI / 4);
		const forward = new THREE.Vector3(Math.sin(turn), 0, Math.cos(turn));
		const front = forward.clone().multiplyScalar(depth / 2 + 0.06);
		add(new THREE.BoxGeometry(1.1, 2, 0.12), x + front.x, 1, z + front.z, turn);
		const step = forward.clone().multiplyScalar(depth / 2 + 0.45);
		add(new THREE.BoxGeometry(1.6, 0.2, 0.8), x + step.x, 0.1, z + step.z, turn);
	};
	house(-4.5, -3, 4, 3.4, 2.8, 0.25);
	house(3.6, -4.2, 3.4, 3, 2.6, -0.35);
	house(8.5, 1.5, 3, 3.6, 3.2, -1.2);

	const tree = (x, z, height) => {
		add(new THREE.CylinderGeometry(0.16, 0.22, height * 0.45, 7), x, height * 0.225, z);
		add(new THREE.ConeGeometry(height * 0.32, height * 0.5, 7), x, height * 0.6, z, random());
		add(new THREE.ConeGeometry(height * 0.24, height * 0.4, 7), x, height * 0.85, z, random());
	};
	for (let i = 0; i < 9; i++) tree(-9 + random() * 18, -8 + random() * 3, 2.6 + random() * 1.6);
	tree(-1.2, 1.4, 3.2);
	tree(5.4, 2.8, 2.4);

	// A picket fence: thin posts close together in front of everything else.
	for (let i = 0; i < 22; i++) add(new THREE.BoxGeometry(0.09, 0.9, 0.05), -5.5 + i * 0.26, 0.45, 3.1);
	for (const y of [0.25, 0.7]) add(new THREE.BoxGeometry(5.6, 0.07, 0.04), -2.77, y, 3.06);

	// Crates and barrels, some stacked, some leaning.
	add(new THREE.BoxGeometry(0.9, 0.9, 0.9), 1.2, 0.45, 1.6, 0.3);
	add(new THREE.BoxGeometry(0.9, 0.9, 0.9), 2.15, 0.45, 1.5, -0.1);
	add(new THREE.BoxGeometry(0.7, 0.7, 0.7), 1.65, 1.25, 1.55, 0.7);
	add(new THREE.CylinderGeometry(0.38, 0.38, 1, 12), 3.2, 0.5, 2.2);
	add(new THREE.CylinderGeometry(0.38, 0.38, 1, 12), 3.7, 0.38, 1.5, 0, 0, Math.PI / 2);

	// Figures: a body, a head, arms and legs.
	const figure = (x, z, turn) => {
		add(new THREE.CapsuleGeometry(0.22, 0.5, 4, 10), x, 1.05, z, turn);
		add(new THREE.SphereGeometry(0.2, 12, 8), x, 1.72, z);
		for (const side of [-1, 1]) {
			const across = new THREE.Vector3(Math.cos(turn), 0, -Math.sin(turn)).multiplyScalar(side);
			add(new THREE.CapsuleGeometry(0.08, 0.5, 3, 8), x + across.x * 0.32, 1.05, z + across.z * 0.32, turn, 0, side * 0.2);
			add(new THREE.CapsuleGeometry(0.1, 0.5, 3, 8), x + across.x * 0.13, 0.36, z + across.z * 0.13, turn);
		}
	};
	figure(-0.2, 3.9, 0.4);
	figure(0.7, 4.3, -0.9);
	figure(4.6, 4.1, 2.4);

	// A well: a ring, two posts and a beam.
	add(new THREE.TorusGeometry(0.75, 0.18, 8, 14), -2.6, 0.45, 5.2, 0, Math.PI / 2);
	add(new THREE.CylinderGeometry(0.75, 0.75, 0.45, 14, 1, true), -2.6, 0.22, 5.2);
	for (const side of [-1, 1]) add(new THREE.BoxGeometry(0.1, 1.7, 0.1), -2.6 + side * 0.8, 0.85, 5.2);
	add(new THREE.BoxGeometry(1.8, 0.1, 0.1), -2.6, 1.7, 5.2);

	return mergeGeometries(geometries);
}

/**
 * A meadow as an authored world has it: grass blades and small flowers far
 * thinner than a pixel a few metres out, on rolling ground, with a keep in
 * the distance. Built straight into arrays: there are too many blades to merge.
 */
export function buildMeadow() {
	let seed = 11;
	const random = () => {
		seed = (seed * 1664525 + 1013904223) >>> 0;
		return seed / 4294967296;
	};
	const heightAt = (x, z) => Math.sin(x * 0.045) * 1.4 + Math.sin(z * 0.06 + 1) * 1.8 + Math.sin((x + z) * 0.11) * 0.4;
	const positions = [];
	const triangle = (a, b, c) => {
		positions.push(...a, ...b, ...c);
		// The back as well: the scene's material draws one side.
		positions.push(...a, ...c, ...b);
	};

	// The ground, a grid fine enough to follow the hills.
	const STEP = 2;
	for (let x = -60; x < 60; x += STEP)
		for (let z = -100; z < 12; z += STEP) {
			const corner = (cx, cz) => [cx, heightAt(cx, cz), cz];
			const [a, b, c, d] = [corner(x, z), corner(x + STEP, z), corner(x + STEP, z + STEP), corner(x, z + STEP)];
			positions.push(...a, ...d, ...c, ...a, ...c, ...b);
		}

	// Blades: a tapering triangle, turned and leaning at random.
	for (let i = 0; i < 260000; i++) {
		const x = -46 + random() * 92;
		const z = -84 + random() * 92;
		const y = heightAt(x, z);
		const turn = random() * Math.PI * 2;
		const half = 0.018 + random() * 0.014;
		const height = 0.3 + random() * 0.35;
		const lean = (random() - 0.5) * 0.3;
		const [cos, sin] = [Math.cos(turn), Math.sin(turn)];
		triangle([x - cos * half, y, z - sin * half], [x + cos * half, y, z + sin * half], [x - sin * lean, y + height, z + cos * lean]);
	}

	// Flowers: a six-sided head a few centimetres across on a stem.
	for (let i = 0; i < 2600; i++) {
		const x = -46 + random() * 92;
		const z = -84 + random() * 92;
		const y = heightAt(x, z) + 0.5 + random() * 0.2;
		const size = 0.06 + random() * 0.04;
		const tilt = (random() - 0.5) * 0.8;
		for (let k = 0; k < 6; k++) {
			const [a0, a1] = [(k / 6) * Math.PI * 2, ((k + 1) / 6) * Math.PI * 2];
			triangle(
				[x, y, z],
				[x + Math.cos(a1) * size, y + Math.cos(a1) * size * tilt, z + Math.sin(a1) * size],
				[x + Math.cos(a0) * size, y + Math.cos(a0) * size * tilt, z + Math.sin(a0) * size],
			);
		}
		triangle([x - 0.008, y - 0.6, z], [x + 0.008, y - 0.6, z], [x, y, z]);
	}

	const field = new THREE.BufferGeometry();
	field.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3));
	field.setIndex([...Array(positions.length / 3).keys()]);
	field.computeVertexNormals();

	// A keep on the far hill: walls, towers and a gate, large shapes the occlusion should still shade.
	const geometries = [field];
	const add = (geometry, x, y, z, rotationY = 0) => {
		const matrix = new THREE.Matrix4().compose(
			new THREE.Vector3(x, y + heightAt(-6, -62) - 0.5, z),
			new THREE.Quaternion().setFromEuler(new THREE.Euler(0, rotationY, 0)),
			new THREE.Vector3(1, 1, 1),
		);
		geometries.push(prepareGeometry(geometry, matrix));
	};
	add(new THREE.BoxGeometry(20, 8, 12), -6, 4, -62);
	for (const [x, z] of [
		[-17, -55],
		[5, -55],
		[-17, -69],
		[5, -69],
	]) {
		add(new THREE.CylinderGeometry(2.6, 2.6, 13, 12), x, 6.5, z);
		add(new THREE.ConeGeometry(3.2, 4, 12), x, 15, z);
	}
	add(new THREE.BoxGeometry(5, 5, 1.2), -6, 2.5, -55.2);
	for (let i = 0; i < 9; i++) add(new THREE.BoxGeometry(1.1, 1.2, 1.1), -14.5 + i * 2.1, 8.6, -56);
	// Something large and near: a boulder and a low wall in the grass.
	const near = (geometry, x, y, z, rotationY = 0) => {
		const matrix = new THREE.Matrix4().compose(
			new THREE.Vector3(x, y + heightAt(x, z), z),
			new THREE.Quaternion().setFromEuler(new THREE.Euler(0, rotationY, 0)),
			new THREE.Vector3(1, 1, 1),
		);
		geometries.push(prepareGeometry(geometry, matrix));
	};
	near(new THREE.DodecahedronGeometry(0.9, 0), 2.4, 0.5, 1.5, 0.4);
	near(new THREE.BoxGeometry(3.2, 0.9, 0.5), -3.2, 0.45, 0.5, 0.3);

	return mergeGeometries(geometries);
}

/** A box the evaluation moves across the simple scene and the village, a metre above nothing. */
export const MOVER = {
	y: 0.8,
	z: 3.4,
	build: () => prepareGeometry(new THREE.BoxGeometry(0.8, 1.6, 0.5), new THREE.Matrix4()),
};

export const SCENES = {
	sponza: {
		label: 'Sponza',
		build: buildSponza,
		position: [-9.5, 1.9, -0.5],
		target: [2, 3.6, 1.2],
		radius: 1,
		crop: [300, 330, 320, 180],
	},
	simple: {
		label: 'Simple scene',
		build: buildSimple,
		position: [0.2, 2.5, 6.4],
		target: [0.6, 0.9, 0],
		radius: 1,
		crop: [150, 380, 320, 180],
	},
	meadow: {
		label: 'Meadow',
		build: buildMeadow,
		position: [0, 3.2, 9],
		target: [-2, 1.2, -30],
		radius: 1,
		crop: [330, 190, 320, 180],
	},
	village: {
		label: 'Village',
		build: buildVillage,
		position: [1.4, 2.6, 9.2],
		target: [0.4, 0.9, 0.5],
		radius: 1,
		crop: [300, 300, 320, 180],
	},
};
