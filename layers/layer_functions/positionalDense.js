const { createTensorBuffer } = require("../../utils/utils");
const errFlags = require('../../err_flags');
const { positionalDenseForward, positionalDenseBackward } = require("../../core/bindings/entry");

const initParams = (size, shape, layer_data) => {
    const [, , featureSize, seqLen] = shape; // shape arrangement: [H, W, D, S]
    const outputSize = layer_data.units;

    const TotalWeightSize = outputSize * featureSize;
    const useBias = layer_data.useBias;
    
    let weights = createTensorBuffer([TotalWeightSize], {prefilledWith:'xavier', min: featureSize, max: outputSize}).data;
    let biases = createTensorBuffer([outputSize], {prefilledWith:'zeroes'}).data;
    
    if (useBias) {
        biases = createTensorBuffer([outputSize], {prefilledWith:'xavier', min: featureSize, max: outputSize}).data;
    }    
    
    const weightShape = [featureSize, outputSize];
    // return_sequence keeps every timestep; otherwise only the last timestep is emitted.
    const return_sequence = layer_data.return_sequence ?? true;
    const updatedShape = return_sequence ? [1, 1, outputSize, seqLen] : [1, 1, outputSize, 1];
    const updatedSize = return_sequence ? outputSize * seqLen : outputSize;
    layer_data.seqLen = seqLen;

    return {
        updatedSize: updatedSize,
        updatedShape: updatedShape,
        weights: weights,
        biases: biases,
        inputShape: [1, 1, size],
        outputShape: updatedShape,
        paramShape: weightShape,
    }
}

const feedforward = (data) => {
    const layerData = data.layerData;
    const input = data.input;
    const modelID = data.modelID;
    const weightShape = layerData.weightShape;
    const weights = layerData.weights;
    const biases = layerData.biases;
    const layerID = layerData.layerID;
    const seqLen = layerData.seqLen;
    const activation = layerData.activation_function.name;
    const return_sequence = layerData.return_sequence ?? true;

    const {activatedOutput, z_values} = positionalDenseForward(input, weights, biases, weightShape, seqLen, activation, modelID, layerID, return_sequence);

    if (activatedOutput.some(v => Number.isNaN(v)) || z_values.some(v => Number.isNaN(v))) {
        console.error("NaN detected during feedforward in positional dense layer");
        throw new Error(errFlags.NAN_ERR);
    }

    layerData.cache = {
        input: input,
        layer_output: activatedOutput,
        zs: z_values
    };


    return { 
        outputs: activatedOutput, 
        z_values: z_values, 
    };
}

const projectDeltaBackward = (data) => data.delta;

const applyDerivativeAndComputeGradients = (data) => {
    const { layerData } = data;
    const [, units] = layerData.weightShape;
    const return_sequence = layerData.return_sequence ?? true;
    const weightGrads = layerData.weightGrads || createTensorBuffer(layerData.weightShape, { prefilledWith: "zeroes" }).data;
    const biasGrads = layerData.biasGrads || createTensorBuffer([units], { prefilledWith: "zeroes" }).data;

    const { delta, weightGrads: updatedWeightGrads, biasGrads: updatedBiasGrads } = positionalDenseBackward(
        data.input,
        layerData.cache.layer_output,
        data.z_value,
        data.delta,
        layerData.weights,
        weightGrads,
        biasGrads,
        layerData.weightShape,
        layerData.seqLen,
        layerData.activation_function.name,
        data.deltaAlreadyIncludesActivationDerivative === true,
        data.modelID,
        layerData.layerID,
        return_sequence
    );

    if (delta.some(Number.isNaN)) {
        console.error("NaN detected during derivative application in positional dense layer");
        throw new Error(errFlags.NAN_ERR);
    }
    if (updatedWeightGrads.some(Number.isNaN) || updatedBiasGrads.some(Number.isNaN)) {
        console.error("NaN detected during gradient accumulation in positional dense layer");
        throw new Error(errFlags.NAN_ERR);
    }

    layerData.weightGrads = updatedWeightGrads;
    layerData.biasGrads = updatedBiasGrads;

    return delta;
};

module.exports = {
    initParams,
    feedforward,
    projectDeltaBackward,
    applyDerivativeAndComputeGradients
}


