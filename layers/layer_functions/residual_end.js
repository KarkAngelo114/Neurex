
const { element_wise_add } = require("../../core/bindings/entry");
const { setResidual, getResidual } = require("./residual");
const errFlags = require('../../err_flags');

// residual layers has no params. So, return with defaults and empty arrays. Shapes also must be preserved to pass it to the next layer
const initParams = (size, shape, layer_data) => {

    return {
        updatedSize: size,
        updatedShape: shape,
        weights: [],
        biases: [],
        weightGrads: [],
        biasGrads: [],
        inputShape: shape,
        outputShape: shape,
        paramShape: [],
    }
}


const feedforward = (data) => {
    // residualEnd will add the projected output by the previous layers to the stored input in an element-wise manner
    const input = data.input;
    const modelID = data.modelID;
    const layerData = data.layerData;
    const layerID = layerData.layerID;

    const cached = getResidual(modelID); // this must be the cached input by the `residualStart`

    if (input.length != cached.length) {
        console.error(`[ERROR] Residual end expects vector size of ${cached.length}. Received ${input.length} instead.`);
        throw new Error(errFlags.UNEQUAL_SIZE);
    }

    const output = element_wise_add(cached, input, modelID, layerID);

    if (output.some(v => Number.isNaN(v))) throw new Error("RESIDUAL_ADD_ERROR: output contains NaNs.");

    return {
        outputs: output,
        z_values: output,
    }
}

const projectDeltaBackward = (data) => {
    // if the feedforward does the adding of cached input and the projected transformed output, delta projection does the opposite, it will perform what the `residualStart` do during feedforward
    const delta = data.delta;
    const modelID = data.modelID;
    setResidual(modelID, delta); // store the projected delta to be use later by the `residualStart` during backpropagation

    return delta; // delta will pass through

}

const applyDerivativeAndComputeGradients = (data) => {
    return data.delta;
}


module.exports = {
    initParams,
    feedforward,
    projectDeltaBackward,
    applyDerivativeAndComputeGradients
}