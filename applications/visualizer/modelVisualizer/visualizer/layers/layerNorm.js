import { COLORS } from "../constants.js";
import { allocateZ, createCube, addParameterStats } from "../helpers.js";

// Renders Layer Normalization as a thin plate matching the previous layer size.
export function renderLayerNorm(layer, state) {
    const { modelGroup, animatedLayers } = state;

    // Inherit spatial dimensions from the previous animated layer
    const prevAnimated = animatedLayers[animatedLayers.length - 1];
    const visualWidth = prevAnimated ? prevAnimated.boundsW : 10;
    const visualHeight = prevAnimated ? prevAnimated.boundsH : 10;
    const visualDepth = 2; // thin depth represents an inline element-wise operation

    const cube = createCube({
        width: visualWidth,
        height: visualHeight,
        depth: visualDepth,
        color: COLORS.layerNorm,
        outlineColor: COLORS.layerNorm,
        opacity: 0.35,
    });

    const centerZ = allocateZ(state, visualDepth);
    cube.position.set(0, 0, centerZ);

    const layerData = {
        name: layer.layer_name,
        inputShape: layer.inputShape,
        outputShape: layer.outputShape,
        desc: "Normalizes features across the hidden dimensions for each individual sample, maintaining shape without spatial downsampling.",
    };

    addParameterStats(layer, layerData);
    cube.userData = layerData;

    modelGroup.add(cube);
    return cube;
}
