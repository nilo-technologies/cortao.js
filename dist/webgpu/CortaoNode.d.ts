import type { Node, NodeBuilder, NodeFrame, TextureNode } from 'three/webgpu';
import * as THREE from 'three/webgpu';
/** Defaults from the reference's `CORTAOConfigurationParameters`. */
export declare const CORTAO_DEFAULTS: {
    readonly maxScreenspaceRadiusHeightRatio: 0.2;
    readonly maxSlopeCompensation: 4;
    readonly backfaceThreshold: 0.5;
    readonly backfaceBoost: 0;
};
type Float = Node<'float'>;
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
export declare class CortaoNode extends THREE.Node<'float'> {
    private readonly depthNode;
    private readonly camera;
    static get type(): string;
    /** While false nothing is drawn and the result keeps its last contents. */
    enabled: boolean;
    /** Depth samples per pixel; a change rebuilds the occlusion shader. The box averages sixteen pixels' worth. */
    sampleCount: number;
    /** Frames seen since creation, whether or not occlusion was drawn. */
    frames: number;
    /** The occlusion radius, in world units. */
    readonly radius: THREE.UniformNode<"float", number>;
    /**
     * The occlusion raised to this power: 1 is the physically based result,
     * more darkens it for a stylized look.
     */
    readonly intensity: THREE.UniformNode<"float", number>;
    /**
     * How much of its occlusion thin geometry keeps, from 1 (all of it, the
     * physically based result) to 0 (none): grass blades, stems, wires and
     * whatever is small in the distance then neither darken what is behind them
     * nor are darkened. Geometry is thin where the picture shows something
     * farther on both sides of it within `thinSize`.
     */
    readonly thinOcclusion: THREE.UniformNode<"float", number>;
    /** How wide geometry may be and still be thin, as a fraction of the picture's height. */
    readonly thinSize: THREE.UniformNode<"float", number>;
    /**
     * The occlusion's size as a fraction of the picture's, the target it is
     * drawn for or the canvas; 0.5 is a quarter of the pixels. It is never above
     * the depth texture's size, so a scene drawn below the picture's size
     * (dynamic resolution) is not made smaller again.
     */
    resolutionScale: number;
    /**
     * Whether frames are averaged over time. Every frame then samples a
     * different pattern, and where the picture holds still the average settles
     * on a smoother one than a frame can draw. Where it moved or changed, the
     * frame's own occlusion shows. Off, every frame is drawn alike and a still
     * picture does not change at all.
     */
    temporal: boolean;
    private readonly packedTarget;
    /** The occlusion in red, and the pixel's own normal in green and blue, which the box needs exactly. */
    private readonly occlusionTarget;
    private readonly filteredTarget;
    private readonly smoothedTarget;
    /**
     * The accumulated occlusion, written to one and read from the other in turn: occlusion in red, the
     * pixel's normal in green and blue as the smoothing passes it on, and its linear depth in alpha,
     * which the next frame compares with the surface it sees there.
     */
    private readonly historyTargets;
    /** The result at the depth texture's size, made only once `getTextureNode` asked for it. */
    private outputTarget;
    private textureNode;
    private readonly lookupTable;
    private readonly packMaterial;
    private readonly occlusionMaterial;
    private readonly filterMaterial;
    private readonly smoothMaterial;
    private readonly temporalMaterial;
    private readonly upsampleMaterial;
    /** One quad per pass: a quad whose material changes every draw is set up again every draw. */
    private readonly quads;
    /** Stored depth to linear depth, `(d * x + y) / (d * z + w)`, for either kind of camera. */
    private readonly depthParams;
    /** Texture coordinates to view space at depth 1 (or at any depth, orthographic): xy scale, zw offset. */
    private readonly unprojectParams;
    /** View space to texture coordinates: xy scale, zw what z adds (perspective) or the offset (orthographic). */
    private readonly projectionParams;
    /** How far a pixel is pushed off its surface, per unit of depth (perspective) or in all (orthographic). */
    private readonly normalBias;
    private readonly maxApparentCircleRadiusCoefficient;
    /** The view-space size of a pixel of the occlusion's size, per unit of depth or in all. */
    private readonly pixelSize;
    /** The same for a pixel of the depth texture. */
    private readonly fullPixelSize;
    /** `thinSize` in pixels of the depth texture. */
    private readonly thinReach;
    /** The occlusion's size in pixels. */
    private readonly size;
    /** Depth texture pixels per occlusion pixel. */
    private readonly ratio;
    /** Where in an occlusion pixel, from 0 to 1 each way, the depth it holds was read. */
    private readonly held;
    /** 1 for a perspective camera, 0 for an orthographic one. */
    private readonly perspectiveCamera;
    /** One sampling pattern per tile index: the sample circle's turn as a 2x2 matrix, mirrored for half of them. */
    private readonly circlePatterns;
    /** The rays' turn around the normal as sine and cosine, and where between its two radii each sample lies. */
    private readonly rayPatterns;
    /** Added to a pixel's tile index, so each pixel takes every pattern in turn over sixteen frames. */
    private readonly patternShift;
    /** This frame's view space to the last frame's. */
    private readonly reprojection;
    /** `projectionParams` of the last frame. */
    private readonly previousProjectionParams;
    /** 1 while the accumulated occlusion is of no use: at the start, and after a change of size or camera kind. */
    private readonly historyReset;
    private readonly previousView;
    private historyIndex;
    private historyValid;
    private readonly packedNode;
    /** Reads the half-size result, whichever target holds it this frame. */
    private readonly resultNode;
    private readonly previousHistoryNode;
    /** The result brought to full size in the shader that uses the node as a value. */
    private inlineNode;
    private readonly targetSize;
    private readonly fullSize;
    private builtSampleCount;
    private builtPerspective;
    private built;
    private sharedContext;
    /**
     * @param depthNode A scene pass's depth texture.
     * @param camera Read every frame, so a pass that changes cameras is followed.
     */
    constructor(depthNode: TextureNode, camera: () => THREE.Camera);
    /**
     * The occlusion at the pixel being shaded, brought to full size there: the
     * cheapest way to use it, with no pass or texture of its own. It is the node
     * itself, used as a value.
     */
    occlusion(): Float;
    /** The occlusion in the red channel of a texture of the depth texture's size, drawn by one more pass. */
    getTextureNode(): TextureNode;
    /**
     * Sixteen patterns that cover the sample circle, the samples' radii and the rays' turn evenly between
     * them. `frame` shifts all three by a fraction of the step between patterns, a different one every
     * frame, so that frames averaged over time fill in what sixteen patterns leave out.
     */
    private setPatterns;
    private linearDepth;
    private viewPosition;
    /** The depth texture's pixel an occlusion pixel stands for. */
    private fullPixel;
    /**
     * The view-space normal at a pixel of the depth texture, from its neighbors,
     * and the pixel's linear depth and position. `accurate` reads two neighbors
     * each way and follows the side that continues the pixel's own surface, so
     * a pixel beside an edge keeps its surface's normal.
     */
    private surface;
    /** Linear depth and normal packed into the red channel; 0 on the background. */
    private pack;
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
    private thin;
    /** The reference's main pass, with the sample loop unrolled. */
    private occlusionPass;
    /**
     * The box: each pixel's 4x4 neighborhood, one pixel of every sampling
     * pattern, weighted by how close each lies to the plane of the pixel's own
     * surface. Neighbors across an edge or a crease fall off that plane and
     * count for nothing.
     */
    private filter;
    /**
     * A second, wider average of the boxed occlusion: boxes a tile apart, on the
     * pixel's own plane. What the box leaves is as wide as a tile; this is what
     * takes it out.
     */
    private smooth;
    /**
     * This frame's smoothed occlusion averaged into the accumulated one, read where the last frame saw
     * this pixel's surface. It takes the frame's own value instead where the last frame saw another
     * surface there, or the occlusion differs by more than other samples would explain.
     */
    private accumulate;
    /**
     * The half-size result at the depth texture's size: the four nearest pixels,
     * each weighted by how close this pixel lies to its surface's plane and it to
     * this pixel's, so occlusion does not bleed across an edge the smaller buffer
     * blurred.
     */
    private upsample;
    private setSize;
    /** The uniforms that follow the camera's projection and the sizes, for either kind of camera and of depth. */
    private setProjection;
    private buildPasses;
    updateBefore(frame: NodeFrame): undefined;
    setup(builder: NodeBuilder): Node;
    dispose(): void;
}
export {};
