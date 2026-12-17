// What the evaluation draws. `radius` is added by the runner, the same for
// every method and for the reference.

export const CONFIGS = {
	// three's GTAONode as Nilo's editor used it: every pixel, 32 samples, then DenoiseNode.
	'gtao-32': { method: 'gtao', options: { samples: 32, resolutionScale: 1 } },
	'gtao-16': { method: 'gtao', options: { samples: 16, resolutionScale: 1 } },
	'gtao-16-half': { method: 'gtao', options: { samples: 16, resolutionScale: 0.5 } },
	'cortao-4': { method: 'cortao', options: { sampleCount: 4 } },
	'cortao-8': { method: 'cortao', options: { sampleCount: 8 } },
	'cortao-16': { method: 'cortao', options: { sampleCount: 16 } },
	'cortao-32': { method: 'cortao', options: { sampleCount: 32 } },
	// Thin geometry (grass, stems, what is small far off) keeps a part of its occlusion, or none.
	'cortao-16-thin-half': { method: 'cortao', options: { sampleCount: 16, thinOcclusion: 0.5 } },
	'cortao-16-thin-none': { method: 'cortao', options: { sampleCount: 16, thinOcclusion: 0 } },
	// Every frame alike, with no average over time.
	'cortao-8-single': { method: 'cortao', options: { sampleCount: 8, temporal: false } },
	'cortao-16-single': { method: 'cortao', options: { sampleCount: 16, temporal: false } },
	'cortao-8-full': { method: 'cortao', options: { sampleCount: 8, resolutionScale: 1 } },
	'cortao-16-full': { method: 'cortao', options: { sampleCount: 16, resolutionScale: 1 } },
	'cortao-16-three-quarters': { method: 'cortao', options: { sampleCount: 16, resolutionScale: 0.75 } },
	// Brought to full size in the shader that uses it, without a pass of its own.
	'cortao-4-inline': { method: 'cortao', options: { sampleCount: 4, inline: true } },
	'cortao-8-inline': { method: 'cortao', options: { sampleCount: 8, inline: true } },
};
