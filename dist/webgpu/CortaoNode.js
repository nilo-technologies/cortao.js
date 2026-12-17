// CORTAO (Circular Occluder Ray-Traced Ambient Occlusion) as a TSL node.
//
// A port of the CORTAO reference implementation v1.0.3 by Daniel Isheden,
// https://github.com/theagentd/CORTAO, MIT License, Copyright (c) 2026 Daniel
// Isheden. The reference's notice: "Permission is hereby granted, free of
// charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without
// restriction, including without limitation the rights to use, copy, modify,
// merge, publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so, subject to
// the following conditions: The above copyright notice and this permission
// notice shall be included in all copies or substantial portions of the
// Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND."
//
// The occlusion itself is the reference's main pass. Around it, this differs:
// - It reads only a depth texture; normals are rebuilt from depth.
// - The packed buffer has the reference's layout, linear depth and a 10-bit
//   normal in one 32-bit value, but no mip chain.
// - It draws at a fraction of the picture's size (`resolutionScale`), and never above the depth texture's.
// - The reference leaves its noise to the host's temporal antialiasing. Here
//   each pixel takes its random numbers from a 4x4 tile, and a 4x4 box over
//   pixels of the same surface follows, so every pixel averages the same
//   sixteen patterns; a 3x3 tent two pixels apart then smooths what is left.
//   One frame is clean by itself.
// - Frames are averaged over time (`temporal`), each with other patterns,
//   where the last frame saw the same surface and much the same occlusion.
// - The result is brought to the depth texture's size by the planes of the
//   surfaces, so it stays as sharp as the depth at a silhouette.
// - Perspective and orthographic cameras, ordinary and reversed depth, WebGPU
//   and WebGL 2 backends.
import * as TSL from 'three/tsl';
import * as THREE from 'three/webgpu';
import { createOccluderLookupTable, GOLDEN_ANGLE, RAY_COUNT } from '../lookupTable.js';
/** Defaults from the reference's `CORTAOConfigurationParameters`. */
export const CORTAO_DEFAULTS = {
    maxScreenspaceRadiusHeightRatio: 0.2,
    maxSlopeCompensation: 4,
    backfaceThreshold: 0.5,
    backfaceBoost: 0,
};
const DEFAULTS = CORTAO_DEFAULTS;
/** The side of the tile of sampling patterns, and of the box that averages them. */
const TILE = 4;
const PATTERNS = TILE * TILE;
/**
 * How far off the pixel's own plane, in pixels of its size there, a neighbor
 * stops counting in the box and the smoothing. Half a pixel keeps a step that
 * small apart, and still takes in a curved surface's neighbors.
 */
const SURFACE_TOLERANCE = 0.5;
/** The same for bringing the result to full size, in full-size pixels. */
const UPSAMPLE_TOLERANCE = 1;
/** The smoothing's taps around the pixel: a 3x3 tent two pixels apart, as x, y and weight. */
const SMOOTH_TAPS = [-2, 0, 2].flatMap((y) => [-2, 0, 2].filter((x) => x !== 0 || y !== 0).map((x) => [x, y, x !== 0 && y !== 0 ? 1 : 2]));
/**
 * What a tolerance gains per unit of depth between the two pixels: the normal
 * is stored in eight bits a coordinate, and its error grows with the distance
 * along a surface seen at a grazing angle.
 */
const TOLERANCE_PER_DEPTH = 0.03;
/** Frames the accumulated occlusion averages over, as the weight a new frame takes: one in this many. */
const ACCUMULATED_FRAMES = 16;
/**
 * How far a frame's occlusion may differ from the accumulated one and still be
 * read as the same picture drawn with other samples, and from where it is read
 * as a change that takes the frame's own value at once.
 */
const SAME_PICTURE = 0.06;
const CHANGED_PICTURE = 0.2;
/**
 * How many times wider both are where the smoothing found none of its taps on the pixel's
 * surface: what it could not average differs between frames by the patterns alone.
 */
const UNSMOOTHED_CHANGE = 5;
/** The smoothing's summed weight, over its own pixel's 4, from which a pixel counts as smoothed. */
const SMOOTH_COVERAGE = 6;
/**
 * The summed weight of a pixel's box, itself included, below which the box cannot average the
 * sampling patterns on the pixel's own surface alone and takes its neighbors off it as well.
 */
const BOX_COVERAGE = 6;
/** The reaches, as fractions of `thinSize`, at which the pack looks on each side of a pixel for where its surface stops. */
const THIN_REACHES = [0.25, 0.5, 1];
/** How far off the pixel's plane a neighbor must lie for the surface to have stopped, in pixel sizes per pixel of reach: a slope a surface still has. */
const THIN_SLOPE = 2;
/** How far, as a fraction of its depth, a pixel may lie from where the last frame saw a surface and still be the same surface. */
const SAME_SURFACE = 0.01;
/** How far off, in tolerances squared, a neighbor counts half. */
const UPSAMPLE_SOFTNESS = 0.25;
/**
 * The occluder lookup table, with each 32-bit entry stored as four bytes so it
 * can be sampled as a plain 8-bit texture on every backend.
 */
function createOccluderLookupTexture() {
    const { data, width, height, depth } = createOccluderLookupTable();
    const table = new THREE.Data3DTexture(new Uint8Array(data.buffer), width, height, depth);
    table.format = THREE.RGBAFormat;
    table.type = THREE.UnsignedByteType;
    table.minFilter = THREE.NearestFilter;
    table.magFilter = THREE.NearestFilter;
    table.wrapS = THREE.ClampToEdgeWrapping;
    table.wrapT = THREE.ClampToEdgeWrapping;
    table.wrapR = THREE.ClampToEdgeWrapping;
    table.colorSpace = THREE.NoColorSpace;
    table.generateMipmaps = false;
    table.needsUpdate = true;
    return table;
}
const drawingBufferSize = new THREE.Vector2();
const pictureSize = new THREE.Vector2();
// Undefined until the first draw, as three's own effects pass it.
let rendererState = undefined;
const NORMAL_BITS = 5;
const NORMAL_MASK = (1 << NORMAL_BITS) - 1;
const NORMAL_ZERO = 1 << (NORMAL_BITS - 1);
const NORMAL_SCALE = NORMAL_ZERO - 1;
/** Integer vectors clamp in both shading languages; three's declarations only know floats. */
function clampPixel(coordinates, last) {
    return coordinates.clamp(TSL.ivec2(0, 0), last);
}
/**
 * The reference's packed value: linear depth as a float whose lowest ten
 * mantissa bits hold the normal instead, as two sphere-map coordinates of five
 * bits each. The value still reads as the depth, a hair off.
 */
function packDepthAndNormal(linearDepth, normal) {
    const coordinates = normal.xy
        .mul(TSL.inverseSqrt(normal.z.mul(2).add(2).max(0.0001)))
        .mul(NORMAL_SCALE)
        // Rounded, not dithered as in the reference: its dither is noise the box would have to remove too.
        .add(0.5)
        .floor()
        .add(NORMAL_ZERO)
        .clamp(0, NORMAL_MASK)
        .toConst();
    const bits = TSL.floatBitsToUint(linearDepth)
        .bitAnd(TSL.uint(0xfffffc00))
        .bitOr(TSL.uint(coordinates.x))
        .bitOr(TSL.uint(coordinates.y).shiftLeft(TSL.uint(NORMAL_BITS)));
    return TSL.uintBitsToFloat(bits);
}
function packedNormal(packed) {
    const bits = TSL.floatBitsToUint(packed);
    const coordinates = TSL.vec2(TSL.float(bits.bitAnd(TSL.uint(NORMAL_MASK))), TSL.float(bits.shiftRight(TSL.uint(NORMAL_BITS)).bitAnd(TSL.uint(NORMAL_MASK))))
        .sub(NORMAL_ZERO)
        .div(NORMAL_SCALE)
        .toConst();
    const z = TSL.float(1).sub(TSL.dot(coordinates, coordinates)).max(0).toConst();
    return TSL.vec3(coordinates.mul(z.sqrt().mul(2)), z.mul(2).sub(1));
}
/** A unit vector as two numbers from 0 to 1, a sphere map; exact enough in eight bits each for the box's plane. */
function encodeNormal(normal) {
    return normal.xy.mul(TSL.inverseSqrt(normal.z.mul(8).add(8).max(0.0001))).add(0.5);
}
function decodeNormal(encoded) {
    const coordinates = encoded.mul(4).sub(2).toConst();
    const lengthSquared = TSL.dot(coordinates, coordinates).toConst();
    return TSL.vec3(coordinates.mul(TSL.float(1).sub(lengthSquared.mul(0.25)).max(0).sqrt()), TSL.float(1).sub(lengthSquared.mul(0.5)));
}
/** Frisvad's orthonormal basis around a unit vector. */
function basis(normal) {
    const a = TSL.float(1).div(normal.z.add(1)).toConst();
    const b = normal.x.mul(normal.y).mul(a).toConst();
    return [TSL.vec3(normal.x.mul(normal.x).mul(a).sub(1), b, normal.x), TSL.vec3(b, normal.y.mul(normal.y).mul(a).sub(1), normal.y)];
}
/** 1 up to `flat` of the tolerance, falling to 0 at the tolerance; `error` is in tolerances. */
function surfaceWeight(error) {
    return TSL.float(2).sub(error.mul(error).mul(2)).clamp(0, 1);
}
/**
 * The 4x4 ordered-dither index of a pixel, 0 to 15: any 2x2 block of it holds
 * four indices spread over the range, so even a box an edge cuts short
 * averages patterns that differ.
 */
function tileIndex(pixel) {
    const x = pixel.x.bitAnd(TSL.int(3)).toConst();
    const y = pixel.y.bitAnd(TSL.int(3)).toConst();
    const both = x.bitXor(y).toConst();
    return both
        .bitAnd(TSL.int(1))
        .shiftLeft(TSL.int(3))
        .bitOr(y.bitAnd(TSL.int(1)).shiftLeft(TSL.int(2)))
        .bitOr(both.bitAnd(TSL.int(2)))
        .bitOr(y.bitAnd(TSL.int(2)).shiftRight(TSL.int(1)));
}
/**
 * Ambient occlusion from a scene pass's depth: 1 where nothing is occluded.
 * It draws while `enabled`, before the frame, at `resolutionScale` of the
 * picture's size: pack, occlusion, box, smoothing and, while `temporal`,
 * the average over time. Perspective and orthographic cameras, ordinary and
 * reversed depth.
 *
 * ```ts
 * const scenePass = pass(scene, camera);
 * const cortao = new CortaoNode(scenePass.getTextureNode('depth'), () => camera);
 * pipeline.outputNode = vec4(scenePass.getTextureNode().rgb.mul(cortao.occlusion()), 1);
 * ```
 *
 * `occlusion()` brings the result to full size inside the shader that uses
 * it. `getTextureNode()` draws it to a full-size texture first, one more pass,
 * for a consumer that wants a texture.
 */
export class CortaoNode extends THREE.Node {
    depthNode;
    camera;
    static get type() {
        return 'CortaoNode';
    }
    /** While false nothing is drawn and the result keeps its last contents. */
    enabled = true;
    /** Depth samples per pixel; a change rebuilds the occlusion shader. The box averages sixteen pixels' worth. */
    sampleCount = 16;
    /** Frames seen since creation, whether or not occlusion was drawn. */
    frames = 0;
    /** The occlusion radius, in world units. */
    radius = TSL.uniform(1);
    /**
     * The occlusion raised to this power: 1 is the physically based result,
     * more darkens it for a stylized look.
     */
    intensity = TSL.uniform(1);
    /**
     * How much of its occlusion thin geometry keeps, from 1 (all of it, the
     * physically based result) to 0 (none): grass blades, stems, wires and
     * whatever is small in the distance then neither darken what is behind them
     * nor are darkened. Geometry is thin where the picture shows something
     * farther on both sides of it within `thinSize`.
     */
    thinOcclusion = TSL.uniform(1);
    /** How wide geometry may be and still be thin, as a fraction of the picture's height. */
    thinSize = TSL.uniform(0.006);
    /**
     * The occlusion's size as a fraction of the picture's, the target it is
     * drawn for or the canvas; 0.5 is a quarter of the pixels. It is never above
     * the depth texture's size, so a scene drawn below the picture's size
     * (dynamic resolution) is not made smaller again.
     */
    resolutionScale = 0.5;
    /**
     * Whether frames are averaged over time. Every frame then samples a
     * different pattern, and where the picture holds still the average settles
     * on a smoother one than a frame can draw. Where it moved or changed, the
     * frame's own occlusion shows. Off, every frame is drawn alike and a still
     * picture does not change at all.
     */
    temporal = true;
    packedTarget = new THREE.RenderTarget(1, 1, {
        depthBuffer: false,
        // One 32-bit float per pixel: sampling cost follows the bytes read.
        format: THREE.RedFormat,
        type: THREE.FloatType,
        minFilter: THREE.NearestFilter,
        magFilter: THREE.NearestFilter,
    });
    /** The occlusion in red, and the pixel's own normal in green and blue, which the box needs exactly. */
    occlusionTarget = new THREE.RenderTarget(1, 1, {
        depthBuffer: false,
        minFilter: THREE.NearestFilter,
        magFilter: THREE.NearestFilter,
    });
    filteredTarget = new THREE.RenderTarget(1, 1, {
        depthBuffer: false,
        format: THREE.RedFormat,
        minFilter: THREE.NearestFilter,
        magFilter: THREE.NearestFilter,
    });
    smoothedTarget = new THREE.RenderTarget(1, 1, {
        depthBuffer: false,
        minFilter: THREE.NearestFilter,
        magFilter: THREE.NearestFilter,
    });
    /**
     * The accumulated occlusion, written to one and read from the other in turn: occlusion in red, the
     * pixel's normal in green and blue as the smoothing passes it on, and its linear depth in alpha,
     * which the next frame compares with the surface it sees there.
     */
    historyTargets = [0, 1].map(() => new THREE.RenderTarget(1, 1, {
        depthBuffer: false,
        type: THREE.HalfFloatType,
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
    }));
    /** The result at the depth texture's size, made only once `getTextureNode` asked for it. */
    outputTarget = null;
    textureNode = null;
    lookupTable = createOccluderLookupTexture();
    packMaterial = new THREE.NodeMaterial();
    occlusionMaterial = new THREE.NodeMaterial();
    filterMaterial = new THREE.NodeMaterial();
    smoothMaterial = new THREE.NodeMaterial();
    temporalMaterial = new THREE.NodeMaterial();
    upsampleMaterial = new THREE.NodeMaterial();
    /** One quad per pass: a quad whose material changes every draw is set up again every draw. */
    quads = new Map();
    /** Stored depth to linear depth, `(d * x + y) / (d * z + w)`, for either kind of camera. */
    depthParams = TSL.uniform(new THREE.Vector4(0, 1, 1, 0));
    /** Texture coordinates to view space at depth 1 (or at any depth, orthographic): xy scale, zw offset. */
    unprojectParams = TSL.uniform(new THREE.Vector4());
    /** View space to texture coordinates: xy scale, zw what z adds (perspective) or the offset (orthographic). */
    projectionParams = TSL.uniform(new THREE.Vector4());
    /** How far a pixel is pushed off its surface, per unit of depth (perspective) or in all (orthographic). */
    normalBias = TSL.uniform(0);
    maxApparentCircleRadiusCoefficient = TSL.uniform(0);
    /** The view-space size of a pixel of the occlusion's size, per unit of depth or in all. */
    pixelSize = TSL.uniform(0);
    /** The same for a pixel of the depth texture. */
    fullPixelSize = TSL.uniform(0);
    /** `thinSize` in pixels of the depth texture. */
    thinReach = TSL.uniform(0);
    /** The occlusion's size in pixels. */
    size = TSL.uniform(new THREE.Vector2(1, 1));
    /** Depth texture pixels per occlusion pixel. */
    ratio = TSL.uniform(new THREE.Vector2(2, 2));
    /** Where in an occlusion pixel, from 0 to 1 each way, the depth it holds was read. */
    held = TSL.uniform(new THREE.Vector2(0.25, 0.25));
    /** 1 for a perspective camera, 0 for an orthographic one. */
    perspectiveCamera = TSL.uniform(1);
    /** One sampling pattern per tile index: the sample circle's turn as a 2x2 matrix, mirrored for half of them. */
    circlePatterns = TSL.uniformArray(Array.from({ length: PATTERNS }, () => new THREE.Vector4()), 'vec4');
    /** The rays' turn around the normal as sine and cosine, and where between its two radii each sample lies. */
    rayPatterns = TSL.uniformArray(Array.from({ length: PATTERNS }, () => new THREE.Vector4()), 'vec4');
    /** Added to a pixel's tile index, so each pixel takes every pattern in turn over sixteen frames. */
    patternShift = TSL.uniform(0, 'int');
    /** This frame's view space to the last frame's. */
    reprojection = TSL.uniform(new THREE.Matrix4());
    /** `projectionParams` of the last frame. */
    previousProjectionParams = TSL.uniform(new THREE.Vector4());
    /** 1 while the accumulated occlusion is of no use: at the start, and after a change of size or camera kind. */
    historyReset = TSL.uniform(1);
    previousView = new THREE.Matrix4();
    historyIndex = 0;
    historyValid = false;
    packedNode = TSL.texture(this.packedTarget.texture);
    /** Reads the half-size result, whichever target holds it this frame. */
    resultNode = TSL.texture(this.smoothedTarget.texture);
    previousHistoryNode = TSL.texture(this.historyTargets[1].texture);
    /** The result brought to full size in the shader that uses the node as a value. */
    inlineNode = null;
    targetSize = new THREE.Vector2();
    fullSize = new THREE.Vector2();
    builtSampleCount = -1;
    builtPerspective = true;
    built = false;
    sharedContext = {};
    /**
     * @param depthNode A scene pass's depth texture.
     * @param camera Read every frame, so a pass that changes cameras is followed.
     */
    constructor(depthNode, camera) {
        super('float');
        this.depthNode = depthNode;
        this.camera = camera;
        this.updateBeforeType = THREE.NodeUpdateType.FRAME;
        this.packMaterial.name = 'CORTAO.pack';
        this.occlusionMaterial.name = 'CORTAO.occlusion';
        this.filterMaterial.name = 'CORTAO.filter';
        this.smoothMaterial.name = 'CORTAO.smooth';
        this.temporalMaterial.name = 'CORTAO.temporal';
        this.upsampleMaterial.name = 'CORTAO.upsample';
        for (const material of [
            this.packMaterial,
            this.occlusionMaterial,
            this.filterMaterial,
            this.smoothMaterial,
            this.temporalMaterial,
            this.upsampleMaterial,
        ]) {
            const quad = new THREE.QuadMesh(material);
            quad.name = material.name;
            this.quads.set(material, quad);
        }
        this.setPatterns();
    }
    /**
     * The occlusion at the pixel being shaded, brought to full size there: the
     * cheapest way to use it, with no pass or texture of its own. It is the node
     * itself, used as a value.
     */
    occlusion() {
        return this;
    }
    /** The occlusion in the red channel of a texture of the depth texture's size, drawn by one more pass. */
    getTextureNode() {
        if (!this.textureNode) {
            this.outputTarget = new THREE.RenderTarget(Math.max(1, this.fullSize.x), Math.max(1, this.fullSize.y), {
                depthBuffer: false,
                format: THREE.RedFormat,
            });
            this.textureNode = TSL.passTexture(this, this.outputTarget.texture);
        }
        return this.textureNode;
    }
    /**
     * Sixteen patterns that cover the sample circle, the samples' radii and the rays' turn evenly between
     * them. `frame` shifts all three by a fraction of the step between patterns, a different one every
     * frame, so that frames averaged over time fill in what sixteen patterns leave out.
     */
    setPatterns(frame = 0) {
        // The R2 sequence and the golden ratio: each frame's shifts lie far from the last frames'.
        const shiftTurn = (frame * 0.7548776662) % 1;
        const shiftRadius = (frame * 0.5698402909) % 1;
        const shiftRays = (frame * 0.6180339887) % 1;
        for (let index = 0; index < PATTERNS; index++) {
            const turn = ((index + shiftTurn) / PATTERNS) * Math.PI * 2;
            // A clockwise spiral for every other pattern, as the reference picks at random.
            const mirror = index % 2 === 0 ? 1 : -1;
            this.circlePatterns.array[index].set(mirror * Math.cos(turn), Math.sin(turn), -mirror * Math.sin(turn), Math.cos(turn));
            // The index with its four bits reversed: with the turn, a Hammersley set.
            const reversed = ((index & 1) << 3) | ((index & 2) << 1) | ((index & 4) >> 1) | ((index & 8) >> 3);
            const rays = ((index * 0.6180339887 + 0.5 + shiftRays / PATTERNS) % 1) * Math.PI * 2;
            this.rayPatterns.array[index].set(Math.sin(rays), Math.cos(rays), (reversed + shiftRadius) / PATTERNS, 0);
        }
        // Seven shares no factor with sixteen, so every pixel takes every pattern once in sixteen frames.
        this.patternShift.value = (frame * 7) % PATTERNS;
    }
    linearDepth(depth) {
        const p = this.depthParams;
        return depth.mul(p.x).add(p.y).div(depth.mul(p.z).add(p.w));
    }
    viewPosition(uv, linearDepth, perspective) {
        const xy = uv.mul(this.unprojectParams.xy).add(this.unprojectParams.zw);
        return perspective ? TSL.vec3(xy, -1).mul(linearDepth) : TSL.vec3(xy, linearDepth.negate());
    }
    /** The depth texture's pixel an occlusion pixel stands for. */
    fullPixel(pixel) {
        // A quarter off the middle, so that rounding cannot decide between the two pixels a half-size middle lies between.
        return TSL.ivec2(TSL.vec2(pixel).add(0.5).mul(this.ratio).sub(0.25).floor());
    }
    /**
     * The view-space normal at a pixel of the depth texture, from its neighbors,
     * and the pixel's linear depth and position. `accurate` reads two neighbors
     * each way and follows the side that continues the pixel's own surface, so
     * a pixel beside an edge keeps its surface's normal.
     */
    surface(pixel, perspective, accurate) {
        const size = TSL.ivec2(TSL.textureSize(this.depthNode)).toConst();
        const last = size.sub(1).toConst();
        const texel = TSL.vec2(1).div(TSL.vec2(size)).toConst();
        const load = (x, y) => this.depthNode.load(clampPixel(pixel.add(TSL.ivec2(x, y)), last)).r.toConst();
        const position = (x, y, depth) => this.viewPosition(TSL.vec2(pixel)
            .add(TSL.vec2(x + 0.5, y + 0.5))
            .mul(texel), this.linearDepth(depth), perspective);
        const center = load(0, 0);
        const left = load(-1, 0);
        const right = load(1, 0);
        const above = load(0, -1);
        const below = load(0, 1);
        const linearDepth = this.linearDepth(center).toConst();
        const origin = position(0, 0, center).toConst();
        let dx;
        let dy;
        if (accurate) {
            // How badly each side continues the pixel's depth, extrapolated from two neighbors. Each side's
            // slope counts by the other's misfit: both alike on a smooth surface, which is the central
            // difference, and one alone beside an edge.
            const misfit = (near, x, y) => {
                const error = near.mul(2).sub(load(x, y)).sub(center).toConst();
                return error.mul(error).add(1e-16).toConst();
            };
            const blend = (before, after, misfitBefore, misfitAfter) => before.mul(misfitAfter).add(after.mul(misfitBefore)).div(misfitBefore.add(misfitAfter));
            dx = blend(origin.sub(position(-1, 0, left)), position(1, 0, right).sub(origin), misfit(left, -2, 0), misfit(right, 2, 0));
            dy = blend(origin.sub(position(0, 1, below)), position(0, -1, above).sub(origin), misfit(below, 0, 2), misfit(above, 0, -2));
        }
        else {
            // The side whose depth is nearer the pixel's.
            dx = left
                .sub(center)
                .abs()
                .lessThan(right.sub(center).abs())
                .select(origin.sub(position(-1, 0, left)), position(1, 0, right).sub(origin));
            dy = below
                .sub(center)
                .abs()
                .lessThan(above.sub(center).abs())
                .select(origin.sub(position(0, 1, below)), position(0, -1, above).sub(origin));
        }
        return { normal: TSL.normalize(TSL.cross(dx, dy)), linearDepth, position: origin, depth: center };
    }
    /** Linear depth and normal packed into the red channel; 0 on the background. */
    pack(perspective) {
        const pixel = this.fullPixel(TSL.ivec2(TSL.uv().mul(this.size))).toConst();
        const { normal: normalNode, linearDepth, position, depth } = this.surface(pixel, perspective, false);
        const normal = normalNode.toConst();
        const packed = packDepthAndNormal(linearDepth, normal).toConst();
        // The sign is free: thin geometry is packed negative.
        const thin = this.thin(pixel, position, normal, linearDepth, perspective);
        return TSL.vec4(TSL.isBackgroundDepth(depth).select(0, thin.select(packed.negate(), packed)), 0, 0, 1);
    }
    /**
     * Whether the pixel is on thin geometry: along the picture's rows or its
     * columns, the pixel's own surface stops within `thinSize` on both sides. It
     * stops where what the picture shows there lies off the surface's plane:
     * behind it, where the surface ends, or before it, where something covers
     * it. It must end on one side at least, so the ground seen between two
     * blades of grass, covered on both, is not thin, and a blade half behind
     * another is. A crease rises before the plane on both sides, an edge ends on
     * one side only, and a ridge falls away less steeply than `THIN_SLOPE`.
     */
    thin(pixel, position, normal, linearDepth, perspective) {
        const size = TSL.ivec2(TSL.textureSize(this.depthNode)).toConst();
        const last = size.sub(1).toConst();
        const texel = TSL.vec2(1).div(TSL.vec2(size)).toConst();
        const pixelSize = (perspective ? this.fullPixelSize.mul(linearDepth) : this.fullPixelSize).toConst();
        // Whether the surface ends that way, in x, whether it stops at all, in y, and whether what is there is farther, in z.
        const stops = (x, y) => {
            const found = TSL.vec3(0).toVar();
            for (const fraction of THIN_REACHES) {
                const reach = this.thinReach.mul(fraction).max(1).toConst();
                const neighbor = clampPixel(pixel.add(TSL.ivec2(TSL.vec2(x, y).mul(reach).round())), last).toConst();
                const depth = this.depthNode.load(neighbor).r.toConst();
                const background = TSL.isBackgroundDepth(depth);
                const neighborDepth = this.linearDepth(depth).toConst();
                const there = this.viewPosition(TSL.vec2(neighbor).add(0.5).mul(texel), neighborDepth, perspective);
                // In the heights a surface as steep as `THIN_SLOPE` would reach there.
                const scale = TSL.float(1).div(pixelSize.mul(reach).mul(THIN_SLOPE)).toConst();
                const height = background.select(-1e30, TSL.dot(normal, there.sub(position)).mul(scale)).toConst();
                const farther = background.select(1e30, neighborDepth.sub(linearDepth).mul(scale));
                found.assign(TSL.max(found, TSL.vec3(height.lessThan(-1).select(1, 0), height.abs().greaterThan(1).select(1, 0), farther.greaterThan(1).select(1, 0))));
            }
            return found;
        };
        // A pixel as wide as the geometry has no plane of its own to measure from, only depths: there, farther on both sides.
        const thinAlong = (before, after) => TSL.max(before.y.mul(after.y).mul(TSL.max(before.x, after.x)), before.z.mul(after.z));
        const across = thinAlong(stops(-1, 0).toConst(), stops(1, 0).toConst());
        const along = thinAlong(stops(0, -1).toConst(), stops(0, 1).toConst());
        return TSL.max(across, along).greaterThan(0.5);
    }
    /** The reference's main pass, with the sample loop unrolled. */
    occlusionPass(sampleCount, perspective) {
        const packed = TSL.texture(this.packedTarget.texture);
        const sizeInteger = TSL.ivec2(TSL.textureSize(packed)).toConst();
        const size = TSL.vec2(sizeInteger).toConst();
        const texel = TSL.vec2(1).div(size).toConst();
        const pixel = TSL.ivec2(TSL.uv().mul(size)).toConst();
        const result = TSL.vec4(1, 0.5, 0.5, 1).toVar();
        const own = packed.load(pixel).r.toConst();
        TSL.If(own.notEqual(0), () => {
            // Full precision for the pixel itself; only its neighbors use the packed depth and normal.
            const { normal: normalNode, linearDepth, position: unbiased } = this.surface(this.fullPixel(pixel), perspective, true);
            const normal = normalNode.toConst();
            result.yz.assign(encodeNormal(normal));
            const index = tileIndex(pixel)
                .add(this.patternShift)
                .bitAnd(TSL.int(PATTERNS - 1))
                .toConst();
            const circlePattern = this.circlePatterns.element(index).toConst();
            const rayPattern = this.rayPatterns.element(index).toConst();
            const offsetDither = rayPattern.z;
            // The world radius, limited to a fraction of the screen height.
            const clampedRadius = (perspective ? TSL.min(this.radius, linearDepth.mul(this.maxApparentCircleRadiusCoefficient)) : this.radius).toConst();
            const viewDirection = (perspective ? TSL.normalize(unbiased.negate()) : TSL.vec3(0, 0, 1)).toConst();
            // Pushed out along the normal to avoid self-shadowing.
            const position = unbiased.add(normal.mul(perspective ? this.normalBias.mul(linearDepth) : this.normalBias)).toConst();
            // Three columns that take a sample's place on the unit circle to texture coordinates, times w.
            const projection = this.projectionParams;
            let column0;
            let column1;
            let column2;
            if (perspective) {
                // Near the sampling sphere it covers more of the screen; widen the sampled circle to cover it.
                const circleRadius = clampedRadius
                    .mul(TSL.inverseSqrt(linearDepth.mul(linearDepth).sub(clampedRadius.mul(clampedRadius))))
                    .mul(linearDepth)
                    .toConst();
                const [right, up] = basis(viewDirection);
                const project = (v) => TSL.vec3(v.x.mul(projection.x).add(v.z.mul(projection.z)), v.y.mul(projection.y).add(v.z.mul(projection.w)), v.z.negate());
                column0 = project(right.mul(circlePattern.x).add(up.mul(circlePattern.y)).mul(circleRadius)).toConst();
                column1 = project(right.mul(circlePattern.z).add(up.mul(circlePattern.w)).mul(circleRadius)).toConst();
                column2 = project(position).toConst();
            }
            else {
                const scale = projection.xy.mul(clampedRadius).toConst();
                column0 = TSL.vec3(circlePattern.xy.mul(scale), 0).toConst();
                column1 = TSL.vec3(circlePattern.zw.mul(scale), 0).toConst();
                column2 = TSL.vec3(position.xy.mul(projection.xy).add(projection.zw), 1).toConst();
            }
            const [tangentBase, bitangentBase] = basis(normal);
            const tangent = tangentBase.mul(rayPattern.y).add(bitangentBase.mul(rayPattern.x)).toConst();
            const bitangent = bitangentBase.mul(rayPattern.y).sub(tangentBase.mul(rayPattern.x)).toConst();
            // Where in an occlusion pixel the depth it holds was read, for a sample's exact position.
            const held = this.held.mul(texel).toConst();
            const rayBits = TSL.uint(0).toVar();
            // How strongly samples gather at the center.
            const skew = 3.5;
            // Each sample's ring of the spiral: where it starts, how far it reaches, and its share of the disc.
            const rings = [];
            const weights = [];
            for (let i = 0; i < sampleCount; i++) {
                const angle = i * GOLDEN_ANGLE;
                const innerRadius = i === 0 ? 0 : (i / sampleCount) ** (skew * 0.5);
                const outerRadius = ((i + 1) / sampleCount) ** (skew * 0.5);
                const span = outerRadius - innerRadius;
                rings.push(new THREE.Vector4(Math.cos(angle) * innerRadius, Math.sin(angle) * innerRadius, Math.cos(angle) * span, Math.sin(angle) * span));
                weights.push(Math.sqrt(outerRadius * outerRadius - innerRadius * innerRadius));
            }
            const ringArray = TSL.uniformArray(rings);
            const weightArray = TSL.uniformArray(weights, 'float');
            // One loop in the shader, not a copy of its body for every sample: the shader compiles in a fraction of the time.
            TSL.Loop(sampleCount, ({ i }) => {
                const ring = ringArray.element(i).toConst();
                const sampleWeight = weightArray.element(i).toConst();
                const offset = ring.zw.mul(offsetDither).add(ring.xy).toConst();
                const projected = column0.mul(offset.x).add(column1.mul(offset.y)).add(column2).toConst();
                const sampleUv = (perspective ? projected.xy.div(projected.z) : projected.xy).toConst();
                const fromMiddle = sampleUv.sub(0.5).abs().toConst();
                const onScreen = TSL.max(fromMiddle.x, fromMiddle.y).lessThan(0.5);
                const samplePixel = clampPixel(TSL.ivec2(sampleUv.mul(size)), sizeInteger.sub(1)).toConst();
                const signed = packed.load(samplePixel).r.toConst();
                const sample = signed.abs().toConst();
                const delta = this.viewPosition(TSL.vec2(samplePixel).mul(texel).add(held), sample, perspective).sub(position).toConst();
                const lengthSquared = TSL.dot(delta, delta).toConst();
                // Nothing is there off screen or on the background, whose depth is 0.
                const inside = onScreen
                    .and(sample.greaterThan(0))
                    .and(lengthSquared.lessThan(clampedRadius.mul(clampedRadius)))
                    .and(TSL.dot(delta, normal).greaterThan(0));
                // Samples outside the hemisphere skip the rest, as in the reference.
                TSL.If(inside, () => {
                    const inverseLength = TSL.inverseSqrt(lengthSquared.max(1e-12)).toConst();
                    const direction = delta.mul(inverseLength).toConst();
                    const sampleNormal = packedNormal(sample).toConst();
                    const slopeCompensation = TSL.inverseSqrt(TSL.dot(sampleNormal, viewDirection).max(1 / DEFAULTS.maxSlopeCompensation)).toConst();
                    // A thin occluder covers less of the hemisphere by `thinOcclusion`.
                    const occluderRadius = clampedRadius
                        .mul(sampleWeight)
                        .mul(slopeCompensation)
                        .mul(inverseLength)
                        .mul(signed.lessThan(0).select(this.thinOcclusion, 1))
                        .toConst();
                    // A front-facing occluder moves one radius into its surface so it does not shadow itself;
                    // a back-facing one grows instead, so light does not leak around it.
                    const backface = TSL.dot(sampleNormal, direction).greaterThanEqual(DEFAULTS.backfaceThreshold);
                    const inward = occluderRadius.negate().div(TSL.float(1).sub(occluderRadius.mul(occluderRadius).mul(0.5)).max(0.000001));
                    const occluderDirection = backface.select(direction, TSL.normalize(sampleNormal.mul(inward).add(direction))).toConst();
                    const radius = backface.select(occluderRadius.mul(TSL.mix(1, slopeCompensation, DEFAULTS.backfaceBoost)), occluderRadius);
                    const hemisphere = TSL.vec3(TSL.dot(occluderDirection, tangent), TSL.dot(occluderDirection, bitangent), TSL.dot(occluderDirection, normal)).toConst();
                    const sphereMap = hemisphere.xy.mul(TSL.inverseSqrt(hemisphere.z.mul(8).add(8).max(0.0001))).add(0.5);
                    const entry = TSL.texture3D(this.lookupTable, TSL.vec3(sphereMap, radius.mul(Math.SQRT1_2)), TSL.int(0)).toConst();
                    const byte = (channel, shift) => TSL.uint(channel.mul(255).add(0.5)).shiftLeft(TSL.uint(shift));
                    const blocked = byte(entry.r, 0).bitOr(byte(entry.g, 8)).bitOr(byte(entry.b, 16)).bitOr(byte(entry.a, 24));
                    // The sphere map has no entry for the direction straight down.
                    rayBits.assign(rayBits.bitOr(hemisphere.z.greaterThan(-0.99).select(blocked, TSL.uint(0))));
                });
            });
            const occluded = TSL.float(TSL.countOneBits(rayBits)).div(RAY_COUNT);
            // Thin geometry is itself darkened less, by `thinOcclusion`.
            result.x.assign(TSL.float(1).sub(occluded.mul(own.lessThan(0).select(this.thinOcclusion, 1))));
        });
        return result;
    }
    /**
     * The box: each pixel's 4x4 neighborhood, one pixel of every sampling
     * pattern, weighted by how close each lies to the plane of the pixel's own
     * surface. Neighbors across an edge or a crease fall off that plane and
     * count for nothing.
     */
    filter(perspective) {
        const packed = TSL.texture(this.packedTarget.texture);
        const occlusion = TSL.texture(this.occlusionTarget.texture);
        const sizeInteger = TSL.ivec2(TSL.textureSize(packed)).toConst();
        const last = sizeInteger.sub(1).toConst();
        const size = TSL.vec2(sizeInteger).toConst();
        const texel = TSL.vec2(1).div(size).toConst();
        const pixel = TSL.ivec2(TSL.uv().mul(size)).toConst();
        const result = TSL.float(1).toVar();
        const centerDepth = packed.load(pixel).r.abs().toConst();
        TSL.If(centerDepth.greaterThan(0), () => {
            const center = occlusion.load(pixel).toConst();
            const normal = decodeNormal(center.yz).toConst();
            const uv = TSL.vec2(pixel).add(this.held).mul(texel).toConst();
            const unproject = this.unprojectParams;
            // A neighbor's height over the pixel's plane is `depth * slope + offset`, both linear in its place on screen.
            const xy = uv.mul(unproject.xy).add(unproject.zw).toConst();
            const step = normal.xy.mul(unproject.xy).mul(texel).toConst();
            const along = TSL.dot(normal.xy, xy).toConst();
            const plane = (perspective ? along.sub(normal.z).mul(centerDepth) : along.sub(normal.z.mul(centerDepth))).toConst();
            const tolerance = (perspective ? this.pixelSize.mul(centerDepth) : this.pixelSize).mul(SURFACE_TOLERANCE).toConst();
            const sum = center.x.toVar();
            const weightSum = TSL.float(1).toVar();
            const plainSum = center.x.toVar();
            const plainCount = TSL.float(1).toVar();
            // From two before to one after: one pixel of each of the tile's sixteen patterns.
            for (let y = -TILE / 2; y < TILE / 2; y++) {
                for (let x = -TILE / 2; x < TILE / 2; x++) {
                    if (x === 0 && y === 0)
                        continue;
                    const coordinates = clampPixel(pixel.add(TSL.ivec2(x, y)), last).toConst();
                    const depth = packed.load(coordinates).r.abs().toConst();
                    const alongNeighbor = along.add(step.x.mul(x)).add(step.y.mul(y));
                    const height = perspective ? alongNeighbor.sub(normal.z).mul(depth) : alongNeighbor.sub(normal.z.mul(depth));
                    // The background's depth is 0, far off any plane.
                    const weight = depth
                        .greaterThan(0)
                        .select(surfaceWeight(height.sub(plane).div(tolerance.add(depth.sub(centerDepth).abs().mul(TOLERANCE_PER_DEPTH)))), 0)
                        .toConst();
                    const neighbor = occlusion.load(coordinates).x.toConst();
                    sum.addAssign(neighbor.mul(weight));
                    weightSum.addAssign(weight);
                    const present = depth.greaterThan(0).select(1, 0).toConst();
                    plainSum.addAssign(neighbor.mul(present));
                    plainCount.addAssign(present);
                }
            }
            // Where too few neighbors lie on the pixel's surface to average the patterns (a blade of grass, a
            // gap between leaves), the others count too: what is left is otherwise one pattern's noise, a
            // different one every frame.
            const lacking = TSL.float(1).sub(weightSum.div(BOX_COVERAGE)).clamp(0, 1);
            result.assign(TSL.mix(sum.div(weightSum), plainSum.div(plainCount), lacking));
        });
        return TSL.vec4(result, 0, 0, 1);
    }
    /**
     * A second, wider average of the boxed occlusion: boxes a tile apart, on the
     * pixel's own plane. What the box leaves is as wide as a tile; this is what
     * takes it out.
     */
    smooth(perspective) {
        const packed = TSL.texture(this.packedTarget.texture);
        const occlusion = TSL.texture(this.occlusionTarget.texture);
        const boxed = TSL.texture(this.filteredTarget.texture);
        const sizeInteger = TSL.ivec2(TSL.textureSize(packed)).toConst();
        const last = sizeInteger.sub(1).toConst();
        const size = TSL.vec2(sizeInteger).toConst();
        const texel = TSL.vec2(1).div(size).toConst();
        const pixel = TSL.ivec2(TSL.uv().mul(size)).toConst();
        const result = TSL.vec4(1, 0.5, 0.5, 0).toVar();
        const centerDepth = packed.load(pixel).r.abs().toConst();
        TSL.If(centerDepth.greaterThan(0), () => {
            const encoded = occlusion.load(pixel).yz.toConst();
            result.yz.assign(encoded);
            const normal = decodeNormal(encoded).toConst();
            const uv = TSL.vec2(pixel).add(this.held).mul(texel).toConst();
            const unproject = this.unprojectParams;
            const xy = uv.mul(unproject.xy).add(unproject.zw).toConst();
            const step = normal.xy.mul(unproject.xy).mul(texel).toConst();
            const along = TSL.dot(normal.xy, xy).toConst();
            const plane = (perspective ? along.sub(normal.z).mul(centerDepth) : along.sub(normal.z.mul(centerDepth))).toConst();
            const tolerance = (perspective ? this.pixelSize.mul(centerDepth) : this.pixelSize).mul(SURFACE_TOLERANCE).toConst();
            const sum = boxed.load(pixel).r.mul(4).toVar();
            const weightSum = TSL.float(4).toVar();
            for (const [x, y, tap] of SMOOTH_TAPS) {
                const coordinates = clampPixel(pixel.add(TSL.ivec2(x, y)), last).toConst();
                const depth = packed.load(coordinates).r.abs().toConst();
                const alongNeighbor = along.add(step.x.mul(x)).add(step.y.mul(y));
                const height = perspective ? alongNeighbor.sub(normal.z).mul(depth) : alongNeighbor.sub(normal.z.mul(depth));
                const weight = depth
                    .greaterThan(0)
                    .select(surfaceWeight(height.sub(plane).div(tolerance.add(depth.sub(centerDepth).abs().mul(TOLERANCE_PER_DEPTH)))), 0)
                    .mul(tap)
                    .toConst();
                sum.addAssign(boxed.load(coordinates).r.mul(weight));
                weightSum.addAssign(weight);
            }
            result.x.assign(sum.div(weightSum));
            // How little of it was averaged, for the accumulation.
            result.w.assign(TSL.float(1).sub(weightSum.sub(4).div(SMOOTH_COVERAGE)).clamp(0, 1));
        });
        return result;
    }
    /**
     * This frame's smoothed occlusion averaged into the accumulated one, read where the last frame saw
     * this pixel's surface. It takes the frame's own value instead where the last frame saw another
     * surface there, or the occlusion differs by more than other samples would explain.
     */
    accumulate(perspective) {
        const packed = TSL.texture(this.packedTarget.texture);
        const smoothed = TSL.texture(this.smoothedTarget.texture);
        const sizeInteger = TSL.ivec2(TSL.textureSize(packed)).toConst();
        const size = TSL.vec2(sizeInteger).toConst();
        const texel = TSL.vec2(1).div(size).toConst();
        const pixel = TSL.ivec2(TSL.uv().mul(size)).toConst();
        const current = smoothed.load(pixel).toConst();
        const depth = packed.load(pixel).r.abs().toConst();
        const result = TSL.vec4(current.xyz, depth).toVar();
        TSL.If(depth.greaterThan(0).and(this.historyReset.lessThan(0.5)), () => {
            const position = this.viewPosition(TSL.vec2(pixel).add(this.held).mul(texel), depth, perspective);
            const before = this.reprojection.mul(TSL.vec4(position, 1)).xyz.toConst();
            const projection = this.previousProjectionParams;
            const uvBefore = (perspective
                ? TSL.vec2(before.x.mul(projection.x).add(before.z.mul(projection.z)), before.y.mul(projection.y).add(before.z.mul(projection.w))).div(before.z.negate())
                : before.xy.mul(projection.xy).add(projection.zw)).toConst();
            // Each accumulated pixel belongs where its depth was read, `held` of the pixel.
            const place = uvBefore.mul(size).sub(this.held).add(0.5).mul(texel).toConst();
            const fromMiddle = place.sub(0.5).abs().toConst();
            const history = this.previousHistoryNode.sample(place).toConst();
            // A surface seen at a grazing angle changes depth quickly across a pixel; allow for one pixel of it.
            const normal = decodeNormal(current.yz);
            const depthBefore = before.z.negate().toConst();
            const pixelSize = perspective ? this.pixelSize.mul(depthBefore) : this.pixelSize;
            const tolerance = depthBefore.mul(SAME_SURFACE).add(pixelSize.div(normal.z.abs().max(0.1)));
            const sameSurface = TSL.max(fromMiddle.x, fromMiddle.y).lessThan(0.5).and(history.w.sub(depthBefore).abs().lessThan(tolerance));
            TSL.If(sameSurface, () => {
                const change = history.x.sub(current.x).abs();
                const allowed = TSL.mix(1, UNSMOOTHED_CHANGE, current.w).toConst();
                const weight = TSL.mix(1 / ACCUMULATED_FRAMES, 1, TSL.smoothstep(allowed.mul(SAME_PICTURE), allowed.mul(CHANGED_PICTURE), change));
                result.x.assign(TSL.mix(history.x, current.x, weight));
            });
        });
        return result;
    }
    /**
     * The half-size result at the depth texture's size: the four nearest pixels,
     * each weighted by how close this pixel lies to its surface's plane and it to
     * this pixel's, so occlusion does not bleed across an edge the smaller buffer
     * blurred.
     */
    upsample(packed, filtered) {
        const uv = TSL.uv();
        const depth = this.depthNode.sample(uv).r.toConst();
        const linearDepth = this.linearDepth(depth).toConst();
        const sizeInteger = TSL.ivec2(TSL.textureSize(packed)).toConst();
        const size = TSL.vec2(sizeInteger).toConst();
        const texel = TSL.vec2(1).div(size).toConst();
        // The four whose depths were read nearest this pixel: each read its depth at `held` of itself.
        const place = uv.mul(size).sub(this.held).toConst();
        const origin = place.floor().toConst();
        // The box reaches two pixels back and one forward, so what a boxed pixel holds belongs half a pixel before that.
        const fraction = place.sub(origin).add(0.5).clamp(0, 1).toConst();
        // This pixel in view space; orthographic and perspective by the uniform, as this shader is built once.
        const perspective = this.perspectiveCamera;
        const unproject = this.unprojectParams;
        const viewPosition = (at, z) => {
            const xy = at.mul(unproject.xy).add(unproject.zw);
            return TSL.vec3(xy.mul(TSL.mix(1, z, perspective)), z.negate());
        };
        const position = viewPosition(uv, linearDepth).toConst();
        // This pixel's own plane, from its neighbors on screen. Across a silhouette it is no surface's
        // plane, and there the sample's plane alone decides.
        const normal = TSL.normalize(TSL.cross(TSL.dFdx(position), TSL.dFdy(position))).toConst();
        const tolerance = this.fullPixelSize
            .mul(TSL.mix(1, linearDepth, perspective))
            .mul(UPSAMPLE_TOLERANCE)
            .toConst();
        const sum = TSL.float(0).toVar();
        const weightSum = TSL.float(0).toVar();
        for (const [x, y] of [
            [0, 0],
            [1, 0],
            [0, 1],
            [1, 1],
        ]) {
            const coordinates = clampPixel(TSL.ivec2(origin.add(TSL.vec2(x, y))), sizeInteger.sub(1)).toConst();
            const sampleDepth = packed.load(coordinates).r.abs().toConst();
            const sample = filtered.load(coordinates).toConst();
            // How far this pixel lies off the sample's surface, and the sample off this pixel's.
            const away = position.sub(viewPosition(TSL.vec2(coordinates).add(this.held).mul(texel), sampleDepth)).toConst();
            // Both ways, as either plane alone passes a surface it is seen edge on against.
            const height = TSL.max(TSL.dot(decodeNormal(sample.yz), away).abs(), TSL.dot(normal, away).abs());
            const error = height.div(tolerance.add(sampleDepth.sub(linearDepth).abs().mul(TOLERANCE_PER_DEPTH))).toConst();
            // Each counts by how well it fits against the others, not against a limit: where none lies on
            // this pixel's surface, the best of them still decides.
            const fits = sampleDepth.greaterThan(0).select(TSL.float(1).div(error.mul(error).add(UPSAMPLE_SOFTNESS)), 0);
            const bilinear = (x === 0 ? fraction.x.oneMinus() : fraction.x).mul(y === 0 ? fraction.y.oneMinus() : fraction.y);
            const weight = bilinear.add(0.02).mul(fits.add(1e-6)).toConst();
            sum.addAssign(sample.x.mul(weight));
            weightSum.addAssign(weight);
        }
        const occlusion = TSL.isBackgroundDepth(depth).select(1, sum.div(weightSum));
        return TSL.pow(occlusion, this.intensity);
    }
    setSize(width, height) {
        if (this.targetSize.x === width && this.targetSize.y === height)
            return;
        this.targetSize.set(width, height);
        for (const target of [this.packedTarget, this.occlusionTarget, this.filteredTarget, this.smoothedTarget, ...this.historyTargets])
            target.setSize(width, height);
        this.historyValid = false;
    }
    /** The uniforms that follow the camera's projection and the sizes, for either kind of camera and of depth. */
    setProjection(camera, renderer) {
        const e = camera.projectionMatrix.elements;
        const perspective = e[15] === 0;
        // Stored depth to the projection's depth: WebGL's ordinary depth runs from -1 to 1.
        const zeroToOne = renderer.coordinateSystem === THREE.WebGPUCoordinateSystem ||
            renderer.reversedDepthBuffer === true;
        const scale = zeroToOne ? 1 : 2;
        const offset = zeroToOne ? 0 : -1;
        if (perspective)
            this.depthParams.value.set(0, 1, scale / e[14], (offset + e[10]) / e[14]);
        else
            this.depthParams.value.set(-scale / e[10], (e[14] - offset) / e[10], 0, 1);
        // An off-center projection's shift, which a perspective one applies with depth.
        const centerX = perspective ? -e[8] : e[12];
        const centerY = perspective ? -e[9] : e[13];
        this.unprojectParams.value.set(2 / e[0], -2 / e[5], (-1 - centerX) / e[0], (1 - centerY) / e[5]);
        if (perspective)
            this.projectionParams.value.set(0.5 * e[0], -0.5 * e[5], 0.5 * e[8] - 0.5, -0.5 * e[9] - 0.5);
        else
            this.projectionParams.value.set(0.5 * e[0], -0.5 * e[5], 0.5 + 0.5 * e[12], 0.5 - 0.5 * e[13]);
        // The reference's populateMainPassParameters.
        const size = this.targetSize;
        this.pixelSize.value = 2 / Math.abs(e[0]) / size.x;
        this.fullPixelSize.value = 2 / Math.abs(e[0]) / this.fullSize.x;
        this.thinReach.value = this.thinSize.value * this.fullSize.y;
        this.normalBias.value = this.pixelSize.value * Math.SQRT1_2;
        const maxApparentCircleRadius = (1 / Math.abs(e[5])) * DEFAULTS.maxScreenspaceRadiusHeightRatio * 2;
        this.maxApparentCircleRadiusCoefficient.value = maxApparentCircleRadius / Math.hypot(maxApparentCircleRadius, 1);
        this.size.value.copy(size);
        const ratio = this.ratio.value.set(this.fullSize.x / size.x, this.fullSize.y / size.y);
        // As `fullPixel` picks it; exact for a whole ratio.
        this.held.value.set((Math.floor(ratio.x * 0.5 - 0.25) + 0.5) / ratio.x, (Math.floor(ratio.y * 0.5 - 0.25) + 0.5) / ratio.y);
        this.perspectiveCamera.value = perspective ? 1 : 0;
        return perspective;
    }
    buildPasses(perspective) {
        const shared = () => TSL.context(this.sharedContext);
        const set = (material, node) => {
            material.contextNode = shared();
            material.fragmentNode = TSL.Fn(node)();
            material.needsUpdate = true;
        };
        this.builtSampleCount = this.sampleCount;
        this.builtPerspective = perspective;
        set(this.packMaterial, () => this.pack(perspective));
        set(this.occlusionMaterial, () => this.occlusionPass(this.builtSampleCount, perspective));
        set(this.filterMaterial, () => this.filter(perspective));
        set(this.smoothMaterial, () => this.smooth(perspective));
        set(this.temporalMaterial, () => this.accumulate(perspective));
        this.historyValid = false;
        if (!this.built)
            set(this.upsampleMaterial, () => TSL.vec4(this.upsample(this.packedNode, this.resultNode), 0, 0, 1));
        this.built = true;
    }
    updateBefore(frame) {
        this.frames++;
        const renderer = frame.renderer;
        const camera = this.camera();
        if (!this.enabled || !renderer || !this.built) {
            // What was accumulated is of another time once frames were left out.
            this.historyValid = false;
            return undefined;
        }
        // The picture's size: the target this draw is for, or the canvas.
        const target = renderer.getRenderTarget();
        const picture = target ? pictureSize.set(target.width, target.height) : renderer.getDrawingBufferSize(pictureSize);
        // The scene's own size, which may be below the picture's (dynamic resolution).
        const depth = this.depthNode.value.image;
        const full = depth?.width && depth.height ? drawingBufferSize.set(depth.width, depth.height) : drawingBufferSize.copy(picture);
        // A share of the picture, and no more than the scene has: a scene drawn smaller is not made smaller again.
        const scale = THREE.MathUtils.clamp(this.resolutionScale, 0.25, 1);
        this.setSize(THREE.MathUtils.clamp(Math.round(picture.x * scale), 1, full.x), THREE.MathUtils.clamp(Math.round(picture.y * scale), 1, full.y));
        this.fullSize.copy(full);
        if (this.outputTarget && (this.outputTarget.width !== full.x || this.outputTarget.height !== full.y))
            this.outputTarget.setSize(full.x, full.y);
        const perspective = this.setProjection(camera, renderer);
        if (this.sampleCount !== this.builtSampleCount || perspective !== this.builtPerspective)
            this.buildPasses(perspective);
        const temporal = this.temporal;
        this.setPatterns(temporal ? this.frames % 64 : 0);
        const history = this.historyTargets[this.historyIndex];
        if (temporal) {
            this.previousHistoryNode.value = this.historyTargets[1 - this.historyIndex].texture;
            this.historyReset.value = this.historyValid ? 0 : 1;
            this.reprojection.value.multiplyMatrices(this.previousView, camera.matrixWorld);
        }
        this.resultNode.value = temporal ? history.texture : this.smoothedTarget.texture;
        rendererState = THREE.RendererUtils.resetRendererState(renderer, rendererState);
        renderer.setClearColor(0xffffff, 1);
        const passes = [
            [this.packMaterial, this.packedTarget],
            [this.occlusionMaterial, this.occlusionTarget],
            [this.filterMaterial, this.filteredTarget],
            [this.smoothMaterial, this.smoothedTarget],
        ];
        if (temporal)
            passes.push([this.temporalMaterial, history]);
        if (this.outputTarget)
            passes.push([this.upsampleMaterial, this.outputTarget]);
        // A host that compiles pipelines in the background leaves out a draw whose pipeline is not ready yet.
        const counted = renderer.info.render;
        let whole = true;
        for (const [material, target] of passes) {
            const calls = counted.drawCalls;
            renderer.setRenderTarget(target);
            this.quads.get(material)?.render(renderer);
            if (counted.drawCalls === calls)
                whole = false;
        }
        if (!whole) {
            // Some passes without the others make a picture of no surface: nothing is occluded until all of them draw.
            for (const target of [temporal ? history : this.smoothedTarget, this.outputTarget]) {
                if (!target)
                    continue;
                renderer.setRenderTarget(target);
                renderer.clear();
            }
        }
        THREE.RendererUtils.restoreRendererState(renderer, rendererState);
        // What the next frame needs of this one.
        this.previousView.copy(camera.matrixWorld).invert();
        this.previousProjectionParams.value.copy(this.projectionParams.value);
        this.historyValid = temporal && whole;
        if (temporal)
            this.historyIndex = 1 - this.historyIndex;
        return undefined;
    }
    setup(builder) {
        this.sharedContext = builder.getSharedContext();
        if (!this.built)
            this.buildPasses(this.camera().projectionMatrix.elements[15] === 0);
        // What using the node itself as a value reads: the texture once one was asked for, the occlusion brought to size in place if not.
        if (this.textureNode)
            return this.textureNode;
        this.inlineNode ??= TSL.Fn(() => this.upsample(this.packedNode, this.resultNode))();
        return this.inlineNode;
    }
    dispose() {
        super.dispose();
        this.packedTarget.dispose();
        this.occlusionTarget.dispose();
        this.filteredTarget.dispose();
        this.smoothedTarget.dispose();
        for (const target of this.historyTargets)
            target.dispose();
        this.outputTarget?.dispose();
        this.lookupTable.dispose();
        this.packMaterial.dispose();
        this.occlusionMaterial.dispose();
        this.filterMaterial.dispose();
        this.smoothMaterial.dispose();
        this.temporalMaterial.dispose();
        this.upsampleMaterial.dispose();
    }
}
