const { createTensorBuffer, concatenateFloat32Array, ifOneHotEndcoded } = require("../../utils");
const bindings = require('../../core/bindings');
const errFlag = require('../../err_flags');
const activation = require('../../core/bindings');
const { recurrentForward, recurrentBackward, element_wise_sub, cacheOutputLayerDelta } = bindings;

/**
 * Initializes parameters for this layer.
 * Incoming shape is [H, W, D, S] when the previous layer produces sequences,
 * otherwise [H, W, D]. Use layer.reshape() to bridge incompatible layers.
 * @param {Number} size number of neurons for this layer
 * @param {Array<Number>} shape shape of the incoming input
 * @param {Object} layer_data layer configuration
 */
const initParams = (size, shape, layer_data) => {
    const { units, useBias } = layer_data;

    if (shape.length < 3) {
        console.error(`Incoming tensor shape is not compatible with ${layer_data.layer_name}. Connect with layer.reshape() first.`);
        console.log("Expecting [H, W, D, S], received [H, W, D] instead.");
        throw new Error(errFlag.ERR_TENSOR_SHAPE_INCOMPATIBLE);
    }

    const feature_size = shape[2];
    const seqLen = shape[3] || 1;
    const return_sequence = layer_data.return_sequence || false;

    const input_weight_count = feature_size * units;
    const recurrent_weight_count = units * units;

    const input_weights = createTensorBuffer([input_weight_count], { prefilledWith: "xavier", min: feature_size, max: units }).data;
    const recurrent_weights = createTensorBuffer([recurrent_weight_count], { prefilledWith: "xavier", min: units, max: units }).data;
    const biases = useBias ? createTensorBuffer([units], { prefilledWith: "xavier", min: feature_size, max: units }).data : createTensorBuffer([units], { prefilledWith: "zeroes" }).data;

    // Gradient buffers. recurrentBackward accumulates into these in place.
    const weightGrads = createTensorBuffer([input_weight_count + recurrent_weight_count], { prefilledWith: "zeroes" }).data;
    const biasGrads = createTensorBuffer([units], { prefilledWith: "zeroes" }).data;

    // Layout: [ W_input (feature_size x units) | W_recurrent (units x units) ]
    const concatenated_weights = concatenateFloat32Array([input_weights, recurrent_weights]);

    layer_data.seqLen = seqLen;

    // return_sequence: keep every timestep. Otherwise emit only the last hidden state.
    const updatedShape = return_sequence ? [1, 1, units, seqLen] : [1, 1, units, 1];
    const outputUnits = return_sequence ? units * seqLen : units;

    return {
        updatedSize: outputUnits,
        updatedShape,
        weights: concatenated_weights,
        biases,
        weightGrads,
        biasGrads,
        inputShape: [1, 1, size],
        outputShape: updatedShape,
        paramShape: [feature_size, units, units, units],
    };
};


/**
 * Forward pass over the whole sequence in one native call.
 */
const feedforward = (data) => {
    const { layerData, modelID } = data;
    const layerID = layerData.layerID;
    const seqLen = layerData.seqLen || 1;
    const activationFuncString = layerData.activation_function.name;
    const weights = layerData.weights;
    const biases = layerData.biases;
    const [_, units] = layerData.weightShape;

    const { activatedOutput, z_values } = recurrentForward(
        data.input,
        weights,
        biases,
        layerData.weightShape,
        seqLen,
        activationFuncString,
        modelID,
        layerID
    );

    if (activatedOutput.some(Number.isNaN)) {
        console.error('NaN detected in activated outputs during feedforward in Recurrent Cell');
        throw new Error(errFlag.NAN_ERR);
    }
    if (z_values.some(Number.isNaN)) {
        console.error('NaN detected in z values during feedforward in Recurrent Cell');
        throw new Error(errFlag.NAN_ERR);
    }

    // if `returnSequence` is true, return the entire hidden states, otherwise return only the last N elements representing the last vector
    const output = layerData.return_sequence ? activatedOutput : activatedOutput.subarray(-units);

    layerData.cache = {
        input: data.input,
        layer_output: output,
        zs: z_values
    };

    return {
        outputs: output,
        z_values: z_values,
    };
};

/**
 * Pass-through. The layer above hands us dL/dh; no work is needed here.
 */
const projectDeltaBackward = (data) => data.delta;

/**
 * @returns {{delta: Float32Array, weightGrads: Float32Array, biasGrads: Float32Array}}
 */
const applyDerivativeAndComputeGradients = (data) => {
    const { layerData } = data;
    const [featureSize, units] = layerData.weightShape
    const weights = layerData.weights;
    const weight_grads = layerData.weightGrads || createTensorBuffer([featureSize * units + units * units], {prefilledWith:"zeroes"}).data;
    const bias_grads = layerData.biasGrads || createTensorBuffer([units], {prefilledWith:"zeroes"}).data;

    const { delta, weightGrads, biasGrads } = recurrentBackward(
        data.delta,                                   
        data.input,          
        data.z_value,
        weights,
        weight_grads,
        bias_grads,
        layerData.weightShape,
        layerData.seqLen,
        layerData.activation_function.name,
        layerData.return_sequence,
        data.deltaAlreadyIncludesActivationDerivative === true,
        data.modelID,
        layerData.layerID
    );

    if (delta.some(v => Number.isNaN(v))) {
        console.error("NaN detected during derivative application in recurrent Cell");
        throw new Error(errFlag.NAN_ERR);
    }

    if (weightGrads.some(v => Number.isNaN(v)) || biasGrads.some(v => Number.isNaN(v))) {
        console.error("NaN detected during gradient accumulation in recurrent Cell");
        throw new Error(errFlag.NAN_ERR);
    }

    layerData.weightGrads = weightGrads;
    layerData.biasGrads = biasGrads;

    return delta;
};

module.exports = {
    initParams,
    feedforward,
    projectDeltaBackward,
    applyDerivativeAndComputeGradients,
};