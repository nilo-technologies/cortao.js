// The ground truth the evaluation measures against: ambient occlusion ray
// traced on the CPU against the scene's triangles (three-mesh-bvh), with the
// definition CORTAO approximates. Cosine-distributed rays leave each visible
// pixel's surface, and a ray is occluded when it hits geometry closer than the
// occlusion radius, which is limited on screen as CORTAO limits it.
//
// Run as a worker by `traceReference`; each worker traces every nth row.

import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads';
import * as THREE from 'three';
import { MeshBVH } from 'three-mesh-bvh';

/** CORTAO's `maxScreenspaceRadiusHeightRatio`. */
const MAX_SCREEN_RADIUS = 0.2;

function trace({ positions, indices, width, height, camera, radius, rays, rowStart, rowStride }) {
	const geometry = new THREE.BufferGeometry();
	geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3));
	geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(indices), 1));
	const bvh = new MeshBVH(geometry, { targetLeafSize: 4 });

	const world = new THREE.Matrix4().fromArray(camera.matrixWorld);
	const tanHalf = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
	const aspect = width / height;
	// As populateMainPassParameters: the view-space size of a pixel at depth 1, and the radius limit.
	// An orthographic camera's pixel has one size at every depth, and its radius no limit.
	const halfHeight = camera.orthoHalfHeight ?? null;
	const normalBias = ((halfHeight ?? tanHalf) * aspect * Math.SQRT2) / width;
	const maxApparent = tanHalf * MAX_SCREEN_RADIUS * 2;
	const radiusCoefficient = maxApparent / Math.hypot(maxApparent, 1);
	const right = new THREE.Vector3(1, 0, 0).transformDirection(world);
	const up = new THREE.Vector3(0, 1, 0).transformDirection(world);

	// A jittered grid over the disc, so the rays cover the hemisphere evenly.
	const columns = 2 ** Math.ceil(Math.log2(Math.sqrt(rays)));
	const rowsOfRays = rays / columns;
	const origin = new THREE.Vector3().setFromMatrixPosition(world);
	const ray = new THREE.Ray();
	const direction = new THREE.Vector3();
	const normal = new THREE.Vector3();
	const tangent = new THREE.Vector3();
	const bitangent = new THREE.Vector3();
	const forward = new THREE.Vector3(0, 0, -1).transformDirection(world);
	const out = new Float32Array(Math.ceil((height - rowStart) / rowStride) * width);
	let seed = ((rowStart + 1) * 2654435761) >>> 0 || 1;
	const random = () => {
		seed ^= seed << 13;
		seed >>>= 0;
		seed ^= seed >>> 17;
		seed ^= seed << 5;
		seed >>>= 0;
		return seed / 4294967296;
	};

	for (let y = rowStart, row = 0; y < height; y += rowStride, row++) {
		for (let x = 0; x < width; x++) {
			const ndcX = ((x + 0.5) / width) * 2 - 1;
			const ndcY = 1 - ((y + 0.5) / height) * 2;
			if (halfHeight === null) {
				direction.set(ndcX * tanHalf * aspect, ndcY * tanHalf, -1).transformDirection(world);
				ray.origin.copy(origin);
			} else {
				direction.copy(forward);
				ray.origin
					.copy(origin)
					.addScaledVector(right, ndcX * halfHeight * aspect)
					.addScaledVector(up, ndcY * halfHeight);
			}
			ray.direction.copy(direction);
			const hit = bvh.raycastFirst(ray, THREE.DoubleSide, camera.near, camera.far);
			const index = row * width + x;
			if (!hit) {
				out[index] = 1;
				continue;
			}
			const linearDepth = hit.distance * direction.dot(forward);
			normal.copy(hit.face.normal);
			if (normal.dot(direction) > 0) normal.negate();
			const clampedRadius = halfHeight === null ? Math.min(radius, linearDepth * radiusCoefficient) : radius;
			ray.origin.copy(hit.point).addScaledVector(normal, halfHeight === null ? normalBias * linearDepth : normalBias);
			if (Math.abs(normal.y) < 0.99) tangent.set(0, 1, 0).cross(normal).normalize();
			else tangent.set(1, 0, 0).cross(normal).normalize();
			bitangent.crossVectors(normal, tangent);

			const turn = random();
			const shift = random();
			let open = 0;
			for (let i = 0; i < columns; i++) {
				for (let j = 0; j < rowsOfRays; j++) {
					const u = (j + ((random() + shift) % 1)) / rowsOfRays;
					const phi = ((i + random()) / columns + turn) * Math.PI * 2;
					const r = Math.sqrt(u);
					ray.direction
						.copy(normal)
						.multiplyScalar(Math.sqrt(Math.max(1 - u, 0)))
						.addScaledVector(tangent, r * Math.cos(phi))
						.addScaledVector(bitangent, r * Math.sin(phi))
						.normalize();
					if (!bvh.raycastFirst(ray, THREE.DoubleSide, 0, clampedRadius)) open++;
				}
			}
			out[index] = open / (columns * rowsOfRays);
		}
		if (row % 8 === 0) parentPort.postMessage({ rows: 8 });
	}
	return out;
}

if (!isMainThread) {
	const out = trace(workerData);
	parentPort.postMessage({ out, rowStart: workerData.rowStart }, [out.buffer]);
}

/**
 * Occlusion per pixel, 1 where nothing is occluded, top row first.
 * `camera` is `{ matrixWorld, fov, near, far }`, with `orthoHalfHeight` for an orthographic one, `rays` a power of two.
 */
export function traceReference({ positions, indices, width, height, camera, radius, rays = 512, threads = 4, onProgress }) {
	return new Promise((resolve, reject) => {
		const result = new Float32Array(width * height);
		let pending = threads;
		let done = 0;
		for (let thread = 0; thread < threads; thread++) {
			const worker = new Worker(new URL(import.meta.url), {
				workerData: { positions, indices, width, height, camera, radius, rays, rowStart: thread, rowStride: threads },
			});
			worker.on('message', (message) => {
				if (message.rows) {
					done += message.rows;
					onProgress?.(Math.min(done / height, 1));
					return;
				}
				for (let y = message.rowStart, row = 0; y < height; y += threads, row++)
					result.set(message.out.subarray(row * width, (row + 1) * width), y * width);
				pending--;
				if (pending === 0) resolve(result);
			});
			worker.on('error', reject);
		}
	});
}
