import { COLORS } from "../constants.js";
import { allocateZ, createCube, addParameterStats, clamp } from "../helpers.js";
import { createAttentionGridMarkers, createMultiHeadArches } from "../shapes.js";

// Renders Simple Attention and Multi Head Attention blocks with moving markers.
export function renderAttention(layer, state) {
    const { modelGroup, animatedLayers } = state;

    const visualWidth = clamp(layer.embedDim / 2, 2, 30);
    const visualHeight = clamp(layer.seqLen / 2, 2, 30);
    const numHeads = layer.numHeads;
    const visualDepth = 2;

    const cube = createCube({
        height: visualHeight,
        width: visualWidth,
        depth: visualDepth,
        color: COLORS.attention,
        outlineColor: COLORS.attentionOutline,
        opacity: 0.3,
    });

    const centerZ = allocateZ(state, visualDepth);
    cube.position.set(0, 0, centerZ);

    const desc =
        layer.layer_name === "Simple Attention"
            ? "Is the implementation of an attention layer in its simpliest and basic form. <br/> This layer creates a single-head Scaled Dot-Product Self-Attention layer <br/> inspired/based on the attention mechanism introduced by Vaswani et al. (2017)."
            : "Is the advance and improved variant of the existing <code>simpleAttention</code>. <br/> It splits Query, Key, and Value projections into multiple independent attention heads.";

    const layerData = {
        name: layer.layer_name,
        inputShape: [1, 1, layer.embedDim, layer.seqLen],
        outputShape: [1, 1, layer.embedDim, layer.seqLen],
        desc,
    };
    cube.userData = layerData;

    // Moving query/key scanning markers
    const seqLen = clamp(Math.round(layer.seqLen), 2, 10);
    const attentionGroup = createAttentionGridMarkers(visualWidth, visualHeight, visualDepth, seqLen);
    cube.add(attentionGroup);

    const animationData = {
        type: "attention",
        parentCube: cube,
        attentionGroup,
        boundsW: visualWidth,
        boundsH: visualHeight,
        boundsD: visualDepth,
        seqLen,
    };

    if (layer.layer_name === "Multi Head Attention") {
        const headsGroup = createMultiHeadArches(visualWidth, visualHeight, numHeads || 4);
        cube.add(headsGroup);
    }

    animatedLayers.push(animationData);
    addParameterStats(layer, layerData);
    modelGroup.add(cube);

    return cube;
}
