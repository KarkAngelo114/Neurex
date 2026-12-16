import { COLORS } from "../constants.js";
import { allocateZ, createCube, createSlidingWindow, addParameterStats, clamp } from "../helpers.js";

// Renders Positional Dense like a Connected Layer, plus two nested sliding
// windows: an outer window that steps per timestep and an inner window that
// slides inside it to show the shared dense projection for that timestep.
export function renderPositionalDense(layer, state) {
    const { modelGroup, animatedLayers } = state;

    const units = layer.units || layer.layer_size || 1;
    const rawSeqLen = layer.seqLen || layer.outputShape?.[3] || layer.inputShape?.[3] || 2;
    const seqLen = Math.max(2, Math.min(Math.round(rawSeqLen) || 2, 12));

    const visualWidth = clamp((units * seqLen) / 4, 4, 30);
    const visualHeight = 1;
    const visualDepth = 1;

    const cube = createCube({
        height: visualHeight,
        width: visualWidth,
        depth: visualDepth,
        color: COLORS.positionalDense,
        outlineColor: COLORS.positionalDense,
        opacity: 0.5,
    });

    const centerZ = allocateZ(state, visualDepth);
    cube.position.set(0, 0, centerZ);

    // Make the parent window slightly wider than one timestep for a longer child sweep.
    const sliceW = visualWidth / seqLen;
    const outerW = Math.min(sliceW * 1.25, visualWidth);
    const outerWindow = createSlidingWindow(outerW, visualHeight, visualDepth + 0.3, COLORS.slidingWindow);
    cube.add(outerWindow);

    // Inner window slides inside the outer window (per-timestep projection).
    const innerW = Math.max(sliceW * 0.35, 0.05);
    const innerWindow = createSlidingWindow(innerW, visualHeight * 0.6, visualDepth + 0.6, COLORS.positionalInnerWindow);
    outerWindow.add(innerWindow);

    animatedLayers.push({
        type: "positionalDense",
        parentCube: cube,
        outerWindow,
        innerWindow,
        boundsW: visualWidth,
        outerW,
        boundsH: visualHeight,
        seqLen,
        sliceW,
        innerW,
    });

    modelGroup.add(cube);

    const layerData = {
        name: layer.layer_name,
        inputShape: layer.inputShape,
        outputShape: layer.outputShape,
        desc: "Applies a connected-layer projection at each timestep of the sequence <br/> and shares the same weights across all timesteps. The outer window steps <br/> per timestep and the inner window shows the projection inside that timestep.",
    };

    addParameterStats(layer, layerData);
    cube.userData = layerData;

    return cube;
}
