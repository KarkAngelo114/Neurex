import { COLORS } from "../constants.js";
import { allocateZ, createCube, addParameterStats, clamp } from "../helpers.js";
import { createRecurrenceLoop } from "../shapes.js";

// Renders a Recurrent Cell with spinning recurrence loops on top.
export function renderRecurrent(layer, state) {
    const { modelGroup, animatedLayers } = state;

    const visualWidth = clamp(layer.units / 2, 2, 30);
    const visualHeight = 4;
    const visualDepth = 4;
    const zExtent = visualWidth;

    const cube = createCube({
        height: visualHeight,
        width: visualWidth,
        depth: visualDepth,
        color: COLORS.recurrent,
        outlineColor: COLORS.recurrent,
        opacity: 0.6,
    });

    const centerZ = allocateZ(state, zExtent);
    cube.rotation.y = Math.PI / 2;
    cube.position.set(0, 0, centerZ);

    const recurrenceLoop = createRecurrenceLoop(visualWidth, visualHeight, visualDepth);
    cube.add(recurrenceLoop);

    animatedLayers.push({
        type: "rnn",
        parentCube: cube,
        recurrenceLoop,
        boundsW: zExtent,
        boundsH: visualHeight,
        boundsD: visualDepth,
    });

    const layerData = {
        name: layer.layer_name,
        inputShape: layer.inputShape,
        outputShape: layer.outputShape,
        desc: "is the fundamental building block of a Recurrent Neural Network (RNN) <br/> designed to process sequential data. It maintains an internal `memory` by <br/> taking its output from the previous time step and feeding <br/> it back into itself alongside the new input.",
    };

    addParameterStats(layer, layerData);
    cube.userData = layerData;

    modelGroup.add(cube);
    return cube;
}
