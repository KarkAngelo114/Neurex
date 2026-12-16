import { allocateZ } from "../helpers.js";
import { createResidualConnection } from "../residualConnection.js";

// Residual Start is not a block: it marks where the skip path leaves the model.
export function renderResidualStart(layer, state) {
    const startZ = allocateZ(state, 0);

    state.residualStack.push({
        startZ,
        level: state.residualStack.length,
    });
}

// Residual End is not a block either: it receives the connection from its
// matching Residual Start and joins back into the main path with an arrow.
export function renderResidualEnd(layer, state) {
    const endZ = allocateZ(state, 0);
    const start = state.residualStack.pop();

    if (!start) return; // no matching start: nothing to connect

    const connection = createResidualConnection(start, endZ);
    state.modelGroup.add(connection);
}
