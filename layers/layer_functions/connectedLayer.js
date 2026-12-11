const { DenseForward, fusedFinalDeltaProjector_ForDense, DeltaMatMul } = require("../../core/bindings");
const { createTensorBuffer } = require("../../utils/utils");
const errFlags = require('../../err_flags');

const initParams = (size, shape, layer_data) => {
    const inputSize = size;
    const outputSize = layer_data.layer_size;
    const TotalWeightSize = outputSize * inputSize;
    const useBias = layer_data.useBias;
    
    let weights = createTensorBuffer([TotalWeightSize], {prefilledWith:'xavier', min: inputSize, max: outputSize}).data;
    let biases = createTensorBuffer([outputSize], {prefilledWith:'zeroes'}).data;
    
    if (useBias) {
        biases = createTensorBuffer([outputSize], {prefilledWith:'xavier', min: inputSize, max: outputSize}).data;
    }    
    
    const weightShape = [inputSize, outputSize];
    const updatedShape = [1, 1, outputSize];

    return {
        updatedSize: outputSize,
        updatedShape: updatedShape,
        weights: weights,
        biases: biases,
        inputShape: [1, 1, size],
        outputShape: updatedShape,
        paramShape: weightShape,
    }
}

const feedforward = (data) => {
    const input = data.input;
    const layerData = data.layerData; // data.LayerData holds the metadata object of a layer during init params and build time
    const modelID = data.modelID;
    const layerID = layerData.layerID;
    const weights = layerData.weights;
    const biases = layerData.biases;

    const weightShape = layerData.weightShape;

    const activation_function = layerData.activation_function.name;

    const {activated_output, z_values} = DenseForward(input, weights, biases, weightShape, activation_function, modelID, layerID);

    if (activated_output.some(v => Number.isNaN(v))) {
        console.error("NaN detected during feedforward in connected layer");
        throw new Error(errFlags.NAN_ERR);
    }

    layerData.cache = {
        input: input,
        layer_output: activated_output,
        zs: z_values
    };

    return { 
        outputs: activated_output, 
        z_values: z_values, 
    };
}

const projectDeltaBackward = (data) => {
    const layerData = data.layerData;
    const modelID = data.modelID;
    const delta = data.delta;
    const layerID = layerData.layerID;
    const weights = layerData.weights;

    const [inputSize, outputSize] = layerData.weightShape;

    const result = DeltaMatMul(delta, inputSize, outputSize, weights, modelID, layerID);

    if (result.some(v => Number.isNaN(v))) {
        console.error("NaN detected during delta projection in connected layer");
        throw new Error(errFlags.NAN_ERR);
    };

    return result;
}

const applyDerivativeAndComputeGradients = (data) => {
    const layerData = data.layerData;
    const modelID = data.modelID;
    const incoming_delta = data.delta;
    const z = data.z_value;
    const layerInput = data.input;
    const layerOutput = layerData.cache.layer_output;
    const weightShape = layerData.weightShape;
    const layerID = layerData.layerID;

    const wg = layerData.weightGrads || createTensorBuffer(weightShape, {prefilledWith:"zeroes"}).data;
    const bg = layerData.biasGrads || createTensorBuffer([layerData.layer_size], {prefilledWith:'zeroes'}).data;
    const activationString = layerData.activation_function.name;
    

    const {delta, weightGrads, biasGrads} = fusedFinalDeltaProjector_ForDense(z, layerInput, layerOutput, incoming_delta, wg, bg, weightShape, activationString, modelID, layerID, !data.deltaAlreadyIncludesActivationDerivative);

    if (delta.some(v => Number.isNaN(v))) {
        console.error("NaN detected during derivative application in connected layer");
        throw new Error(errFlags.NAN_ERR);
    }

    if (weightGrads.some(v => Number.isNaN(v)) || biasGrads.some(v => Number.isNaN(v))) {
        console.error("NaN detected during gradient accumulation in connected layer");
        throw new Error(errFlags.NAN_ERR);
    }

    layerData.weightGrads = weightGrads;
    layerData.biasGrads = biasGrads;

    return delta;
}


module.exports = {
    initParams,
    feedforward,
    projectDeltaBackward,
    applyDerivativeAndComputeGradients,
}
