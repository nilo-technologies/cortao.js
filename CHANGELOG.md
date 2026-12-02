# Changelog

## 0.4.0

`CortaoNode` no longer looks grainy. Against a ray-traced reference at 1280×720 with 16 samples, a single frame's flicker falls by about half (Sponza) to 60% (simple scene) and its error falls 12 to 15%.

- Packed normals are rounded, not dithered: the filter read the dither as edges and stopped blurring.
- Per-pixel random numbers are interleaved gradient noise, which the filter averages better than white noise.
- A 3x3 depth-weighted tent follows the sparse filter, whose taps are three pixels apart.
- The occlusion is upsampled to the depth texture's size with depth weights instead of the sampler's bilinear filter, so half-resolution occlusion no longer bleeds across edges. `getTextureNode()` is now full size.
- `filterNormalSensitivity` is a uniform on the node.
- Examples: `webgpu.html?manual&scene=` and `demo.snap` for judged captures, `lab.reference` to save the ray-traced reference alone.

Costs about 0.05 to 0.1 ms more per frame on an Apple M1 Pro at 1280×720 (wall clock, vsync off).

## 0.3.0

Follows the CORTAO reference v1.0.3.

- `backfaceBoost` defaults to 0 instead of 0.5: back-facing occluders no longer grow with slope, so thin geometry darkens less.
- `filterNormalSensitivity` defaults to 128 instead of 16: the filter blurs less across pixels whose normals differ, so creases stay sharper.
- The reference's v1.0.2 fix to `unprojectParamsW` with `flipY` changes nothing here: neither port takes that branch.

## 0.2.0

- `CortaoNode` accumulates frames with a reprojected, depth-checked history (`temporalBlend`), and its noise changes every frame, so it stops crawling as the camera moves.
- `CortaoNode` draws at `resolutionScale` of the depth texture's size, 0.5 by default, instead of the drawing buffer's, so it follows a scene pass drawn below the canvas size.
- Each pass has its own quad, so a draw no longer sets up its pipeline again.

## 0.1.0

- `CortaoNode` for `WebGPURenderer`, `CortaoPass` for `WebGLRenderer`.
- Occluder lookup table generated at run time, equal to the reference's 24x24x16 table.
- Examples: comparison harness against GTAOPass and a ray-traced reference, WebGPU demo with GPU ms readout.
