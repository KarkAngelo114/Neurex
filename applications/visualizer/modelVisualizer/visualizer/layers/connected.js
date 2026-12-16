import { COLORS } from "../constants.js";
import { allocateZ, createCube, createSlidingWindow, addParameterStats, clamp } from "../helpers.js";

// Renders a Connected Layer as a thin red plate with a 1x1 sliding window.
export function renderConnected(layer, state) {
    const { modelGroup, animatedLayers } = state;
    const rawSize = layer.layer_size;
    const visualWidth = clamp(rawSize / 4, 2, 30);
    const visualHeight = 1;
    const visualDepth = 1;

    const cube = createCube({
        height: visualHeight,
        width: visualWidth,
        depth: visualDepth,
        color: COLORS.connected,
        outlineColor: COLORS.connected,
        opacity: 0.5,
    });

    const centerZ = allocateZ(state, visualDepth);
    cube.position.set(0, 0, centerZ);

    // 1x1 sliding window with stride = 1 for dense layers
    const windowMesh = createSlidingWindow(1, 1, visualDepth + 0.1, COLORS.slidingWindow);
    cube.add(windowMesh);

    animatedLayers.push({
        parentCube: cube,
        windowMesh,
        boundsW: visualWidth,
        boundsH: visualHeight,
        winW: 1,
        winH: 1,
        strideX: 1,
        strideY: 1,
    });

    modelGroup.add(cube);

    const layerData = {
        name: layer.layer_name,
        inputShape: layer.inputShape,
        outputShape: layer.outputShape,
        desc: "Allows you to build a layer with number of neurons and the <br>activation function to use in a layer. Stacking more layers <br> will build connected layers or multilayer perceptron",
    };

    addParameterStats(layer, layerData);
    cube.userData = layerData;

    return cube;
}
