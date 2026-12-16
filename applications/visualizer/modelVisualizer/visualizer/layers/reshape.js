import { COLORS } from "../constants.js";
import { allocateZ, createCube, addEngravedLabel } from "../helpers.js";

// Renders the thin labelled Reshape connector block.
export function renderReshape(layer, state) {
    const { modelGroup } = state;
    const visualDepth = 1;

    const cube = createCube({
        width: 30,
        height: 1,
        depth: 10,
        color: COLORS.reshape,
        outlineColor: COLORS.reshape,
        opacity: 0.5,
    });

    const centerZ = allocateZ(state, visualDepth);
    cube.position.set(0, 0, centerZ);

    modelGroup.add(cube);
    addEngravedLabel(cube, "RESHAPE", 30, 10);

    cube.userData = {
        name: "Reshape",
        inputShape: layer.inputShape,
        outputShape: layer.outputShape,
        desc: "The <b>Reshape</b> layer changes the dimensions (shape) of the data passing through <br/> it without changing the data values. This acts as the `connector` to bridge data from different <br/> layers (e.g: from connected layer to convolutional layer)",
    };

    return cube;
}
