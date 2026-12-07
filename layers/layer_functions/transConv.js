const {reset, yellow } = require('../../color-code');
const {transConvForward, transConvBackward, fusedFinalDeltaProjector_ForTransConv} = require("../../core/bindings");
const { calculateTransposedTensorShape, createTensorBuffer } = require('../../utils/utils');
const errFlags = require('../../err_flags');

const initParams = (size, shape, layer_data) => {
    try {
        const useBias = layer_data.useBias;
        const [iH, iW, iD] = shape || [28, 28, 1];

        // check if the height and width values. If height (shape[0]) is 1 and width (shape[1]) is also 1, warn the user the that it should use reshape() first to properly reshape the data
        if (iH == 1 || iW == 1 ) {
            console.warn(`${yellow}[WARN]${reset} It seems you haven't reshape the data first to properly represent the data as a spatial tensor.`);
            console.warn(`${yellow}[WARN]${reset} Note that the data may be interpreted correctly, and will be propagated to subsequent layers.`);
            console.warn(`${yellow}[WARN]${reset} Incoming layer shape: [${shape}]`);
        } 
        
        const filters = layer_data.filters;
        const padding = layer_data.padding || "same";
        const [kh, kw] = layer_data.kernel_size || [3, 3];
        const strides = layer_data.strides || 1;
        const TotalSize = filters * kh * kw * iD;

        
        const fanIn = kh * kw * iD;
        const fanOut = kh * kw * filters;

        let weights = createTensorBuffer([TotalSize], {prefilledWith:'xavier', min: fanIn, max: fanOut}).data;
        let biases = useBias ? createTensorBuffer([filters], {prefilledWith:'xavier', min: fanIn, max: fanOut}).data : createTensorBuffer([filters], {prefilledWith:"zeroes"}).data;

        // calculate output shape
        const {OutputHeight, OutputWidth, CalculatedTensorShape} = calculateTransposedTensorShape(iH, iW, kh, kw, filters, strides, padding);

        // output shape and weight shape
        const outputShape = [OutputHeight, OutputWidth, filters];
        const weightShape = [filters, kh, kw, iD];

        layer_data.weightShape = weightShape;
                        
        return {
            updatedSize: CalculatedTensorShape,
            updatedShape: outputShape,
            weights: weights,
            biases: biases,
            inputShape: shape,
            outputShape: outputShape,
            paramShape: weightShape,
        }
    }
    catch (error) {
        console.log(error);
        process.exit(1)
    }
    
}

const feedforward = (data) => {
    const layerData = data.layerData;
    const input = data.input;
    const modelID = data.modelID;
    const layerID = layerData.layerID;
    
    const inputShape = layerData.inputShape; // [iH, iW, iD]
    const outputShape = layerData.outputShape; // [oH, oW, oD]
    const weightShape = layerData.weightShape; // [f, kh, kw, d]
    const strides = layerData.strides;
    const filters = layerData.filters;
    const activation_function_string = layerData.activation_function.name;
    const weights = layerData.weights;
    const biases = layerData.biases;

    const {z_values, activated_output} = transConvForward(
        input,
        weights, 
        biases,
        inputShape, 
        outputShape, 
        strides, 
        filters, 
        weightShape, 
        activation_function_string, 
        modelID, 
        layerID
    );


    if (activated_output.some(v => Number.isNaN(v))) {
        console.error("[Trans Conv Error] output array has NaNs after applying activation");
        throw new Error(errFlags.NAN_ERR);
    }

    layerData.cache = {
        input: input,
        layer_output: activated_output,
        zs: z_values
    }

    return {
        outputs: activated_output,
        z_values: z_values,
    }
}

const projectDeltaBackward = (data) => {
    const layerData = data.layerData;
    const modelID = data.modelID;
    const delta = data.delta;
    const inputShape = layerData.inputShape;
    const outputShape = layerData.outputShape;
    const weightShape = layerData.weightShape;
    const strides = layerData.strides;
    const filters = layerData.filters;
    const layerID = layerData.layerID;
    const weights = layerData.weights;

    const result = transConvBackward(delta, weights, inputShape, outputShape, strides, filters, weightShape, modelID, layerID);
    if (result.some(v => Number.isNaN(v))) {
        console.error("[Trans Conv Delta Projection Error] output array has NaNs after transConvBackward() Ops");
        throw new Error(errFlags.NAN_ERR);
    }
    
    return result;
}

const applyDerivativeAndComputeGradients = (data) => {
    const layerData = data.layerData;
    const incoming_delta = data.delta;
    const z = data.z_value;
    const layerInput = data.input;
    const layerOutput = layerData.cache.layer_output;
    const kernelShape = layerData.weightShape;
    const inputShape = layerData.inputShape;
    const outputShape = layerData.outputShape; 

    const wg = layerData.weightGrads || createTensorBuffer(kernelShape, {prefilledWith:"zeroes"}).data;
    const bg = layerData.biasGrads || createTensorBuffer([layerData.filters], {prefilledWith:"zeroes"}).data;
    
    const activationString = layerData.activation_function.name;

    const {delta, weightGrads, biasGrads} = fusedFinalDeltaProjector_ForTransConv(
        z, 
        layerInput, 
        layerOutput, 
        incoming_delta, 
        wg, 
        bg, 
        inputShape, 
        outputShape, 
        kernelShape, 
        layerData.strides, 
        activationString, 
        !data.deltaAlreadyIncludesActivationDerivative, 
        data.modelID, 
        layerData.layerID
    );
    
    if (delta.some(v => Number.isNaN(v))) {
        console.error("NaN detected during derivative application in convolutional layer");
        throw new Error(errFlags.NAN_ERR);
    }
    
    if (weightGrads.some(v => Number.isNaN(v)) || biasGrads.some(v => Number.isNaN(v))) {
        console.error("NaN detected during gradient accumulation in convolutional layer");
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
    applyDerivativeAndComputeGradients
}