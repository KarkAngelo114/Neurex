import { COLORS } from "../constants.js";
import { allocateZ, createCube, createSlidingWindow, addParameterStats, clamp } from "../helpers.js";

// Renders an Embedding Layer as a purple grid with a row-wise sliding window.
export function renderEmbedding(layer, state) {
    const { modelGroup, animatedLayers } = state;

    // Width: EmbeddingDim, Height: Sequence Length
    const visualWidth = clamp(layer.embeddingDim / 2, 2, 30);
    const visualHeight = clamp(layer.maxSequenceLength / 2, 2, 30);
    const visualDepth = 2;

    const cube = createCube({
        height: visualHeight,
        width: visualWidth,
        depth: visualDepth,
        color: COLORS.embedding,
        outlineColor: COLORS.embeddingOutline,
        opacity: 0.6,
    });

    const centerZ = allocateZ(state, visualDepth);
    cube.position.set(0, 0, centerZ);

    const layerData = {
        name: layer.layer_name,
        inputShape: [1, 1, layer.maxSequenceLength],
        outputShape: [1, 1, layer.embeddingDim, layer.maxSequenceLength],
        desc: "Maps discrete token IDs into dense continuous vector representations using a trainable lookup table.",
    };

    addParameterStats(layer, layerData);
    cube.userData = layerData;

    const numRows = clamp(Math.round(layer.maxSequenceLength), 2, 20);
    const rowHeight = visualHeight / numRows;
    const windowMesh = createSlidingWindow(visualWidth, rowHeight, visualDepth + 0.1, COLORS.slidingWindow);
    cube.add(windowMesh);

    animatedLayers.push({
        parentCube: cube,
        windowMesh,
        boundsW: visualWidth,
        boundsH: visualHeight,
        winW: visualWidth, // full width -> no horizontal movement
        winH: rowHeight,
        strideX: visualWidth,
        strideY: rowHeight,
    });

    modelGroup.add(cube);
    return cube;
}
