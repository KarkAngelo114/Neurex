let path = require('path');
const float32_Modules = require('./float32Ops');
const { globalState } = require('../../gpu/modeSelector'); 
const { red, reset, yellow } = require('../../color-code');
const errFlags = require('../../err_flags');

let addon;
let functions;

const init = () => {    

    try {

        const {computeBackend, device} = globalState(); 

        if (computeBackend === "pure-js") {
            console.log(`${yellow}[INFO]${reset} Defaulting to pure JS implementation. To speed things up, consider using native C++ bindigs by setting your compute backend to "cpu" if you have dedicated GPUs, consider using "opencl"`);
            functions = float32_Modules;
            return;
        }

        addon = require(path.join(__dirname, 'prebuilds', `${process.platform}-${process.arch}`, 'neurex-core-native.node'));

        if (computeBackend === "cpu") {
            console.log(`${yellow}[INFO]${reset} Neurex will use native binaries optimized for CPU-based functions`);
            addon.setComputeBackendType(computeBackend);
            functions = addon;
            return;
        }

        if (computeBackend === "opencl" && device) {
            const vramGB = (Number(device.globalMemBytes) / (1024 ** 3)).toFixed(2);

            console.log(
`\n⚡ I, ${path.join(__dirname,"..", "..", "gpu", "gpu_init.js")} found a device:`+ 
`\n- GPU: ${yellow}${device.gpu}${reset}` +
`\n- Vendor: (${yellow}${device.vendor}${reset})` +
`\n- VRAM capacity: ${yellow}${vramGB} GB${reset}` +
`\n- Compute units: ${yellow}${device.computeUnits}${reset} compute units` +
`\n- OpenCL version: ${device.openclVersion.trim()}`
            );

            const kernelSource = path.join(__dirname, "..", "..", "gpu", "kernels");

            console.log("Compiling kernels...");
            const res = addon.Init_GPU(kernelSource, device.index); // to compile OpenCL kernels

            if (!res.ok) {
                console.warn(`\n${yellow}[WARN]${reset} GPU kernel initialization failed. Falling back to CPU.`);
                console.warn(res.error);
                addon.setComputeBackendType("cpu"); // force to cpu if kernel compilation failed even OpenCL successfully detect GPU
                functions = addon;
                return;
            }

            console.log(`${yellow}[INFO]${reset} Kernels successfully compiled on ${device.gpu}.`);
            addon.setComputeBackendType(computeBackend); // pass device type on C++ addon if "opencl"
            functions = addon;
            return;
        }

        if (computeBackend === "cuda") {
            // coming soon..
        }

        
    }
    catch (error) {
        console.error(error);
    }
}

const shutdown = (modelID) => {
    const {computeBackend} = globalState();
    if (computeBackend === "opencl") {
        addon.shutdown();
        addon.ReleaseParams(modelID);
    }
}


/**
 *
 * @param {Float32Array} input 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns 
 */
const relu = (input, modelID, layerID) => functions.Relu(input, modelID, layerID);
/**
 *
 * @param {Float32Array} input 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns 
 */
const sigmoid = (input, modelID, layerID) => functions.Sigmoid(input, modelID, layerID);
/**
 * 
 * @param {Float32Array} input 
 * @param {String} modelID
 * @param {String} layerID 
 * @returns 
 */
const tanh = (input, modelID, layerID) => functions.Tanh(input, modelID, layerID);
/**
 *
 * @param {Float32Array} input 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns 
 */
const softmax = (input, modelID, layerID) => functions.Softmax(input, modelID, layerID);
/**
 *
 * @param {Float32Array} input 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns 
 */
const linear = (input, modelID, layerID) => functions.Linear(input, modelID, layerID); 
/**
 * 
 * @param {Float32Array} input 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns 
 */
const drelu = (input, modelID, layerID) => functions.DReLu(input, modelID, layerID);
/**
 * 
 * @param {Float32Array} input 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns 
 */
const dsigmoid = (input, modelID, layerID) => float32_Modules.DSigmoid(input, modelID, layerID);
/**
 * 
 * @param {Float32Array} input 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns 
 */
const dtanh = (input, modelID, layerID) => functions.DTanh(input, modelID, layerID);

/**
 *
 * @param {Float32Array} arr1 
 * @param {Float32Array} arr2 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns 
 */
const dsoftmax = (arr1, arr2, modelID, layerID) => float32_Modules.DSoftmax(arr1, arr2, modelID, layerID);

/**
 *
 * @param {Float32Array} input
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns 
 */
const dlinear = (input, modelID, layerID) => functions.DLinear(input, modelID, layerID);

/**
 * 
 * @function getEmbeddings
 * @param {Array<Number>} tokenVector an array of token vector 
 * @param {Array<Number>} weights
 * @param {Number} embeddingDim embedding dim value
 * @param {String} modelID model ID
 * @param {String} layerID layerID
 * @returns {Float32Array} flattened embeddings
 */
const getEmbeddings = (tokenVector, weights, embeddingDim, modelID, layerID) => functions.getEmbeddings(
    Array.from(tokenVector), 
    embeddingDim, 
    weights, 
    modelID,
    layerID
)

const sinusoidalPE = (input, embeddingDim, sequenceLength, modelID, layerID) => float32_Modules.SinusoidalPositionalEncoding(
    input, 
    embeddingDim, 
    sequenceLength,
    modelID,
    layerID
);

/**
 *
 * @param {Array<Number>} activated_outputs activation outputs. During feedfoward, the activation outputs before going to the embedding layer is actually the raw token array
 * @param {Float32Array} delta float32array delta 
 * @param {Float32Array} weightGrads initialized 0s
 * @param {Number} dim - Embedding Dim
 * @param {String} modelID model ID
 * @param {String} layerID layerID
 * @returns {Float32Array} 
 */
const returnEmbeddings = (activated_outputs, delta, weightGrads, dim, modelID, layerID) => functions.returnEmbeddings(
    Array.from(activated_outputs), 
    delta, 
    weightGrads, 
    dim,
    modelID,
    layerID
);

/**
 * 
 * Performs a linear operation of a classic dense layer and applies activation directly to the output as one bulk operation. 
 * @param {Float32Array} input 
 * @param {Array<Number>} weightShape 
 * @param {String} activationFunc 
 * @param {Float32Array} weights
 * @param {Float32Array} biases
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns {{z_values: Float32Array, activated_output: Float32Array}}
 */
const DenseForward = (input, weights, biases, weightShape, activationFunc, modelID, layerID) =>  functions.DenseForward(
    input, 
    weightShape,
    activationFunc.toLowerCase(),
    weights, 
    biases,
    modelID, 
    layerID
);


/**
 *
 * @function DeltaMatMul
 * @param {Float32Array} deltas
 * @param {Float32Array} weights 
 * @param {Number} inputSize 
 * @param {Number} outputSize 
 * @param {String} modelID
 * @param {String} layerID
 */
const DeltaMatMul = (deltas, inputSize, outputSize, weights, modelID, layerID) => functions.DeltaMatMul(
    deltas, 
    inputSize, 
    outputSize, 
    weights,
    modelID,
    layerID
);


/**
 * A utility function that performs derivative activation function, element-wise multiplication, and gradient computation internally as one fused bulk operation.
 * @param {Float32Array} zs 
 * @param {Float32Array} layerInput The activation entering this layer, used for weight gradients
 * @param {Float32Array} layerOutput This layer's activated output, used by the softmax derivative
 * @param {Float32Array} incoming_delta 
 * @param {Float32Array} weightGrads 
 * @param {Float32Array} biasGrads
 * @param {Array<Number>} weightShape  
 * @param {String} activationFunc 
 * @param {String} modelID 
 * @param {String} layerID 
 * @param {Boolean} applyActivationDerivative
 * @returns {{delta: Float32Array, weightGrads: Float32Array, biasGrads: Float32Array}}
 */
const fusedFinalDeltaProjector_ForDense = (zs, layerInput, layerOutput, incoming_delta, weightGrads, biasGrads, weightShape, activationFunc, modelID, layerID, applyActivationDerivative = true) => functions.fusedFinalDeltaProjector_ForDense(
    zs,
    layerInput,
    layerOutput,
    incoming_delta,
    weightGrads, 
    biasGrads,
    weightShape,
    activationFunc.toLowerCase(),
    applyActivationDerivative,
    modelID,
    layerID,
);

/**
 * 
 * @param {Float32Array} p 
 * @param {Float32Array} a 
 * @returns 
 */
const mse = (p, a) => functions.mse(new Float32Array(p), new Float32Array(a));
/**
 *
 * @param {Float32Array} p 
 * @param {Float32Array} a 
 * @returns 
 */
const mae = (p, a) => functions.mae(new Float32Array(p), new Float32Array(a));
/**
 * 
 * @param {Float32Array} p 
 * @param {Arrayy<Number>} a 
 * @param {Number} epsilon 
 * @returns 
 */
const categorical_cross_entropy = (p, a, epsilon = 1e-15) => float32_Modules.categorical_cross_entropy(new Float32Array(p), new Float32Array(a), epsilon);
/**
 * 
 * @param {Float32Array} p 
 * @param {Arrayy<Number>} a 
 * @param {Number} epsilon 
 * @param {Array<Number>} ignored_indexes
 * @returns 
 */
const sparse_categorical_cross_entropy = (p, a, epsilon = 1e-15, ignoreIndexes) => functions.sparse_categorical_cross_entropy(
    new Float32Array(p), 
    new Int32Array(a), 
    epsilon, 
    ignoreIndexes
);
/**
 * 
 * @param {Float32Array} p 
 * @param {Arrayy<Number>} a 
 * @param {Number} epsilon 
 * @returns 
 */
const binary_cross_entropy = (p, a, epsilon = 1e-15) => float32_Modules.binary_cross_entropy(new Float32Array(p), new Float32Array(a), epsilon);

/**
 * Performs the classic operation of a convolution layer and applies activation function directly to the output as one bulk operation
 * @param {Float32Array} input 
 * @param {Float32Array} weights 
 * @param {Float32Array} biases 
 * @param {Array<Number>} inputShape 
 * @param {Array<Number>} outputShape 
 * @param {Array<Number>} kernelShape 
 * @param {String} activationFunc 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns {{z_values: Float32Array,activated_output: Float32Array }}
 */
const ConvolveForward = (input, weights, biases, inputShape, outputShape, kernelShape, activationFunc, modelID, layerID) => functions.ConvolveForward(
    input,
    inputShape,
    outputShape,
    kernelShape,
    activationFunc.toLowerCase(),
    weights, 
    biases,
    modelID,
    layerID
);

/**
 * 
 * @param {Float32Array} input 
 * @param {Float32Array} weights
 * @param {Array<Number>} OutputProjectionShape 
 * @param {Array<Number>} deltaInputShape 
 * @param {Array<Number>} kernelShape 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns 
 */
const ConvolveBackward = (input, weights, OutputProjectionShape, deltaInputShape, kernelShape, modelID, layerID) => functions.ConvolveBackward(
    input,
    OutputProjectionShape,
    deltaInputShape,
    kernelShape,
    weights,
    modelID,
    layerID
);

/**
 *
 * @param {Float32Array} zs 
 * @param {Float32Array} layerInput The activation entering this layer, used for weight gradients
 * @param {Float32Array} layerOutput This layer's activated output, used by the softmax derivative
 * @param {Float32Array} incomingDelta 
 * @param {Float32Array} weightGrads 
 * @param {Float32Array} biasGrads 
 * @param {Array<Number>} inputShape 
 * @param {Array<Number>} outputShape 
 * @param {Array<Number>} kernelShape 
 * @param {Number} strides
 * @param {String} activationFunc 
 * @param {String} modelID 
 * @param {String} layerID 
 * @param {Boolean} applyActivationDerivative
 * @returns {{ delta: Float32Array, weightGrads: Float32Array, biasGrads: Float32Array}}
 */
const fusedFinalDeltaProjector_ForConv = (zs, layerInput, layerOutput, incomingDelta, weightGrads, biasGrads, inputShape, outputShape, kernelShape, strides, activationFunc, modelID, layerID, applyActivationDerivative = true) => functions.fusedFinalDeltaProjector_ForConv(
    zs,
    layerInput,
    layerOutput,
    incomingDelta,
    weightGrads,
    biasGrads,
    inputShape,
    outputShape,
    kernelShape,
    strides,
    activationFunc.toLowerCase(),
    applyActivationDerivative,
    modelID,
    layerID,
);


/**
 * 
 *
 * @param {Float32Array} weights flattened weight parameters
 * @param {Float32Array} weightGrads flattened weight gradients
 * @param {Float32Array} weightVelocity weight momentum state
 * @param {Float32Array} biases bias parameters
 * @param {Float32Array} biasGrads bias gradients
 * @param {Float32Array} biasVelocity bias momentum state
 * @param {Number} learning_rate learning rate value
 * @param {Number} momentum momentum value
 * @param {Number} batchSize batchSize
 * @param {Boolean} useBias whether bias parameters should be updated
 * @param {String} modelID model identifier to fetch data using a model ID from the global store
 * @param {String} layeerID layer type identifier to fetch data using a layer ID from the global store
 * @returns {{weights: Float32Array, weightVelocity: Float32Array, biases: Float32Array, biasVelocity: Float32Array}}
 */
const ApplySGD = (weights, weightGrads, weightVelocity, biases, biasGrads, biasVelocity, lr, momentum = 0.9, batchSize = 1, useBias = true, modelID, layerID) => functions.SGD(
    weights,
    weightGrads,
    weightVelocity,
    biases,
    biasGrads,
    biasVelocity,
    lr,
    momentum,
    batchSize,
    useBias,
    modelID,
    layerID
);

/**
 * @param {Float32Array} weights 
 * @param {Float32Array} weightGrads 
 * @param {Float32Array} biases 
 * @param {Float32Array} biasGrads 
 * @param {Float32Array} m_weights 
 * @param {Float32Array} m_biases 
 * @param {Float32Array} v_weights 
 * @param {Float32Array} v_biases 
 * @param {Number} t 
 * @param {Number} learning_rate 
 * @param {Number} beta1 
 * @param {Number} beta2 
 * @param {Number} epsilon 
 * @param {Number} batchSize 
 * @param {Boolean} useBias 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns {{weights: Float32Array, biases: Float32Array, m_weights: Float32Array, m_biases: Float32Array, v_weights: Float32Array, v_biases: Float32Array}}
 */
const ApplyAdam = (weights, weightGrads, biases, biasGrads, m_weights, m_biases, v_weights, v_biases, t, learning_rate, beta1, beta2, epsilon, batchSize, useBias, modelID, layerID) => functions.Adam(
    weights,
    weightGrads, 
    biases,
    biasGrads, 
    m_weights, 
    m_biases,
    v_weights,
    v_biases, 
    t, 
    learning_rate, 
    beta1, 
    beta2, 
    epsilon, 
    batchSize,
    useBias,
    modelID, 
    layerID
);
 
/**
 *
 * @param {Float32Array} weights 
 * @param {Float32Array} weightGrads 
 * @param {Float32Array} biases 
 * @param {Float32Array} biasGrads 
 * @param {Float32Array} sqAvg_weights 
 * @param {Float32Array} sqAvg_biases 
 * @param {Number} lr 
 * @param {Number} epsilon 
 * @param {Number} decayRate 
 * @param {Number} batchSize 
 * @param {Boolean} useBias 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns {{weights: Float32Array, biases: Float32Array, sqAvg_weights: Float32Array, sqAvg_biases: Float32Array}}
 */
const ApplyRMSProp = (weights, weightGrads, biases, biasGrads, sqAvg_weights, sqAvg_biases, lr, epsilon, decayRate, batchSize, useBias, modelID, layerID) => functions.RMSProp(
    weights,
    weightGrads,
    biases,
    biasGrads,
    sqAvg_weights,
    sqAvg_biases,
    lr,
    epsilon,
    decayRate,
    batchSize,
    useBias,
    modelID,
    layerID
);

/**
 * 
 * @param {Float32Array} input - float32Array input
 * @param {Number} scalingValue - scaling value
 * @param {String} modelID model ID
 * @param {String} layerID layerID
 * @returns A float32 array of scaled outpur
 */
const scale = (input, scalingValue, modelID, layerID) => functions.scale(input, scalingValue, modelID, layerID);

/**
 * 
 * @param {*} flat_arr_1 
 * @param {*} flat_arr_2 
 * @param {*} modelID 
 * @returns 
 */
const element_wise_mul = (flat_arr_1, flat_arr_2, modelID, layerID) => {

    if (flat_arr_1.length != flat_arr_2.length) {
        console.error(`${red}[ERROR]${reset}Error: Both arrays are not equal in length. array1: ${flat_arr_1.length} | array2:${flat_arr_2.length}`);
        throw new Error(errFlags.UNEQUAL_SIZE);
    }    
    
    return functions.element_wise_mul(flat_arr_1, flat_arr_2, modelID, layerID);
}

/**
 * 
 *
 * @function
 * @param {Array<Number>} flat_arr_1 - a flat array input
 * @param {Array<Number>} flat_arr_2 - a flat array input
 * @param {String} modelID model ID
 * @param {String} layerID layerID
 * @returns A flat array output after subtracting input_array_1[i] to the values of input_array_2[i]
 * @throws am error will occured if both array are not equal in length
 */
const element_wise_sub = (flat_arr_1, flat_arr_2, modelID, layerID) => {

    if (flat_arr_1.length != flat_arr_2.length) {
        console.error(`${red}[ERROR]${reset} Error: Both arrays are not equal in length. array1: ${flat_arr_1.length} | array2:${flat_arr_2.length}`);
        throw new Error(errFlags.UNEQUAL_SIZE);
    }
    return functions.element_wise_sub(new Float32Array(flat_arr_1), new Float32Array(flat_arr_2), modelID, layerID);
}

/**
 * @param {Array<Number>} arr1 - a flat array input
 * @param {Array<Number>} arr2- a flat array input
 * @param {String} modelID model ID
 * @param {String} layerID layerID
 * @returns A flat array output after adding input_array_1[i] to the values of input_array_2[i]
 * @throws am error will occured if both array are not equal in length
 */
const element_wise_add = (arr1, arr2, modelID, layerID) => {
    if (arr1.length != arr2.length) {
        console.error(`[ERROR] Error: Both arrays are not equal in length. array1: ${arr1.length} | array2:${arr2.length}`);
        throw new Error(errFlags.UNEQUAL_SIZE);
    }

    return functions.element_wise_add(arr1, arr2, modelID, layerID);
}

/**
 * @param {Foat32Array} arr1 a flat array input
 * @param {Foat32Array} arr2 a flat array input
 * @param {Foat32Array} arr3 a flat array input
 * @param {String} modelID model ID
 * @param {String} layerID layerID
 * @returns a flat array after performing `(arr1[i] - arr2[i]) * arr3[i]`
 * @throws {Error} - if any of the input array are not equal in length
 */
const scaleDiff = (arr1, arr2, arr3, modelID, layerID) => {
    if (arr1.length !== arr2.length || arr2.length !== arr3.length || arr1.length !== arr3.length) {
        console.error(`${red}[ERROR]${reset} Error: All arrays must be equal in length. array1: ${arr1.length} | array2: ${arr2.length} | array3: ${arr3.length}`);
        throw new Error(errFlags.UNEQUAL_SIZE);
    }

    return functions.scaleDiff(arr1, arr2, arr3, modelID, layerID);
}

/**
 * @function MaxPool
 * @param {Float32Array} input - current input passed down to this layer 
 * @param {Array<Number>} poolSize - pool size of the sliding window
 * @param {Array<Number>} inputShape - input shape of the current tensor
 * @param {Array<Number>} outputShape - output shape of the tensor
 * @param {Number} strides - determines how many pixels it will skipped
 * @param {String} modelID model ID
 * @param {String} layerID layerID
 */
const MaxPool = (input, poolSize, inputShape, outputShape, strides, modelID, layerID) => functions.MaxPooling(
    input, 
    poolSize, 
    inputShape, 
    outputShape, 
    strides,
    modelID, 
    layerID
);

/**
 * @param {Float32Array} delta incoming 
 * @param {Int32Array} indices an array containing the index corresponding to the max pooled value
 * @param {Number} h height of the input tensor
 * @param {Number} w width of the input tensor
 * @param {Number} d depth of the input tensor
 * @param {String} modelID model ID
 * @param {String} layerID layerID
 * @returns 
 */
const MaxPoolDelta = (delta, indices, h, w, d, modelID, layerID) => functions.MaxPoolDelta(
    delta, 
    indices, 
    h, 
    w, 
    d,
    modelID,
    layerID
);

/**
 * @param {Float32Array} input 
 * @param {Float32Array} weights 
 * @param {Float32Array} biases 
 * @param {Array<Number>} weightShape 
 * @param {Number} seqLen 
 * @param {String} activationFunc 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns {{activatedOutput: Float32Array, z_values: Float32Array}}
 */
const recurrentForward = (input, weights, biases, weightShape, seqLen, activationFunc, modelID, layerID) => functions.recurrentForward(
    input,
    weightShape,
    weights,
    biases,
    seqLen,
    activationFunc.toLowerCase(),
    modelID,
    layerID
);

/**
 * @param {Float32Array} delta 
 * @param {Float32Array} input 
 * @param {Float32Array} zValues 
 * @param {Float32Array} weights
 * @param {Float32Array} weightGrads 
 * @param {Float32Array} biasGrads 
 * @param {Array<Number>} weightShape 
 * @param {Number} seqLen 
 * @param {String} activationFunc 
 * @param {Boolean} returnSequence 
 * @param {Boolean} deltaAlreadyIncludesActivationDerivative 
 * @param {String} modelID
 * @param {String} layerID
 * @returns {{delta: Float32Array, weightGrads: Float32Array, biasGrads: Float32Array}}
 */
const recurrentBackward = (
    delta,
    input,
    zValues,
    weights,
    weightGrads,
    biasGrads,
    weightShape,
    seqLen,
    activationFunc,
    returnSequence,
    deltaAlreadyIncludesActivationDerivative = false,
    modelID,
    layerID,
) => functions.recurrentBackward(
    delta,
    input,
    zValues,
    weights,
    weightGrads,
    biasGrads,
    weightShape,
    seqLen,
    activationFunc.toLowerCase(),
    returnSequence,
    deltaAlreadyIncludesActivationDerivative,
    modelID,
    layerID
);


/**
 * 
 * @param {Float32Array} weightGrads 
 * @param {Float32Array} biasGrads 
 * @param {Number} threshold 
 * @param {Boolean} useBias 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns {{weightGrads: Float32Array, biasGrads: Float32Array}}
 */
const gradientClipping = (weightGrads, biasGrads, threshold, useBias, modelID, layerID) => functions.gradientClipping(
    weightGrads,
    biasGrads,
    threshold,
    useBias,
    modelID,
    layerID
);

/**
 * Performs the transpose convolution operation and applies activation output directly as one bulk operation
 * @param {Float32Array} input 
 * @param {Float32Array} weights 
 * @param {Float32Array} biases 
 * @param {Array<Number>} inputShape 
 * @param {Array<Number>} outputShape 
 * @param {Number} strides 
 * @param {Number} filters 
 * @param {Array<Number>} weightShape 
 * @param {String} activationType
 * @param {String} modelID model ID
 * @param {String} layerID 
 * @returns {{z_values: Float32Array, activated_output: Float32Array}}
 */
const transConvForward = (input, weights, biases, inputShape, outputShape, strides, filters, weightShape, activationType, modelID, layerID) => functions.transConvForward(
    input, 
    inputShape, 
    outputShape, 
    strides, 
    filters, 
    weightShape,
    activationType.toLowerCase(),
    weights, 
    biases,
    modelID,
    layerID
);

/**
 * 
 * @param {Float32Array} input 
 * @param {Float32Array} weights
 * @param {Array<Number>} inputShape 
 * @param {Array<Number>} outputShape 
 * @param {Number} strides 
 * @param {Number} filters 
 * @param {Array<Number>} weightShape 
 * @param {String} modelID
 * @param {String} layerID
 * @returns {Float32Array}
 */
const transConvBackward = (input, weights, inputShape, outputShape, strides, filters, weightShape,  modelID, layerID) => functions.transConvBackward(
    input,
    inputShape,
    outputShape,
    strides,
    filters,
    weightShape,
    weights,
    modelID,
    layerID
);

/**
 * "☑️" A specialized operation for transconv layer that performs derivative activation and gradient computation as one bulk operation
 * @param {Float32Array} zs 
 * @param {Float32Array} layerInput The activation entering this layer, used for weight gradients
 * @param {Float32Array} layerOutput This layer's activated output, used by the softmax derivative
 * @param {Float32Array} incomingDelta 
 * @param {Float32Array} weightGrads 
 * @param {Float32Array} biasGrads 
 * @param {Array<Number>} inputShape 
 * @param {Array<Number>} outputShape 
 * @param {Array<Number>} kernelShape 
 * @param {Number} strides
 * @param {String} activationFunc 
 * @param {Boolean} applyActivationDerivative
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns {{delta: Float32Array, weightGrads: Float32Array, biasGrads: Float32Array}}
 */
const fusedFinalDeltaProjector_ForTransConv = (zs, layerInput, layerOutput, incomingDelta, weightGrads, biasGrads, inputShape, outputShape, kernelShape, strides, activationFunc, applyActivationDerivative = true, modelID, layerID) => functions.fusedFinalDeltaProjector_ForTransConv(
    zs,
    layerInput,
    layerOutput,
    incomingDelta,
    weightGrads,
    biasGrads,
    inputShape,
    outputShape,
    kernelShape,
    strides,
    activationFunc.toLowerCase(),
    applyActivationDerivative,
    modelID,
    layerID
);

/**
 * @param {Float32Array} input 
 * @param {Float32Array} weights 
 * @param {Float32Array} biases 
 * @param {number} size 
 * @param {number} eps
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns 
 */
const computeLayerNorm = (input, weights, biases, size, eps, modelID, layerID) => functions.computelayerNorm(
    input, 
    size, 
    weights, 
    biases, 
    eps,
    modelID,
    layerID
);

/**
 * @param {Float32Array} dY incoming delta 
 * @param {Float32Array} X cached input during forward pass 
 * @param {Float32Array} weights
 * @param {Float32Array} weightGrads
 * @param {Float32Array} biasGrads
 * @param {Number} size feature size 
 * @param {String} modelID
 * @param {String} layerID 
 * @returns {{ delta: Float32Array, weightGrads: Float32Array, biasGrads: Float32Array }}
 */
const computeLayerNormBackward = (dY, X, weights, weightGrads, biasGrads , size, eps, modelID, layerID) => functions.computeLayerNormBackward(
    dY,
    X,
    weights,
    weightGrads,
    biasGrads,
    size, 
    eps,
    modelID,
    layerID
);

/**
 * 
 * @param {*} flat_arr_1 
 * @param {*} flat_arr_2 
 * @param {*} flat_arr_3 
 * @param {*} modelID 
 * @returns 
 */
const accumulate_element_wise_mul = (flat_arr_1, flat_arr_2, flat_arr_3) => {

    if (!flat_arr_1 || !flat_arr_2 || !flat_arr_3) throw new Error("[ERROR]------- requires '3' input arrays for this operation."); 

    if (flat_arr_1.length !== flat_arr_2.length || flat_arr_1.length !== flat_arr_3.length) {
        console.error(`${red}[ERROR]------- Error: 3 input arrays are not equal in length. array1: ${flat_arr_1.length} | array2: ${flat_arr_2.length} ${reset} | array3: ${flat_arr_3.length}`);
        throw new Error(errFlags.UNEQUAL_SIZE);
    }

    return functions.accumulate_element_wise_mul(flat_arr_1, flat_arr_2, flat_arr_3);
};

/**
 * @param {Float32Array} input the input tensor
 * @param {Float32Array} weights 
 * @param {Float32Array} biases
 * @param {Number} embedDim embedding dimension
 * @param {Number} seqLen sequence length value 
 * @param {Number} dkRoot dkRoot value. Used for scaling attention scores
 * @param {Boolean} useCausalMasking cacusal masking boolean value 
 * @param {String} modelID model ID
 * @param {String} layerID layerID
 * @returns {{ X: Float32Array, Q: Float32Array, K: Float32Array, V: Float32Array, S: Float32Array, output: Float32Array}}
 */
const CoreSimpleAttention = (input, weights, biases, embedDim, seqLen, dkRoot, useCausalMasking, modelID, layerID) => functions.CoreSimpleAttention(
    input, 
    weights,
    biases,
    embedDim,
    seqLen,
    dkRoot,
    useCausalMasking,
    modelID,
    layerID
);

/**
 * @param {Float32Array} delta incoming delta
 * @param {Float32Array} weights
 * @param {Float32Array} Q cached Q
 * @param {Float32Array} K cached K
 * @param {Float32Array} V cached V
 * @param {Float32Array} S cached softmax outputs
 * @param {Float32Array} weightGrads weight gradients to accumulate
 * @param {Float32Array} biasGrads bias gradients to accumulate
 * @param {Float32Array} activated_output the final output vector of this layer during feedforward
 * @param {Number} embedDim embedding dimension
 * @param {Number} seqLen sequence length value 
 * @param {Number} dkRoot dkRoot value. Used for scaling attention delta scores
 * @param {Boolean} useCausalMasking cacusal masking boolean value
 * @param {String} modelID model ID
 * @param {String} layerID layerID
 * @returns {{delta: Float32Array, weightGrads: Float32Array, biasGrads: Float32Array}}
 */
const CoreSimpleAttentionBackward = (delta, weights, Q, K, V, S, weightGrads, biasGrads, activated_output, embedDim, seqLen, dkRoot, useCausalMasking,  modelID, layerID) => functions.CoreSimpleAttentionBackward(
    delta, 
    Q, 
    K,
    V, 
    S,
    weights,
    weightGrads,
    biasGrads,
    activated_output,
    embedDim,
    seqLen,
    dkRoot,
    useCausalMasking,
    modelID,
    layerID
);

/**
 *
 * @param {Float32Array} input 
 * @param {Float32Array} weights 
 * @param {Float32Array} biases 
 * @param {Number} embedDim embedding dimension
 * @param {Number} seqLen sequence length value 
 * @param {Number} numHeads number of heads that process scaled dot product in parallel
 * @param {Number} headDim head dim value
 * @param {Number} dkRoot dkRoot value. Used for scaling attention scores
 * @param {Boolean} useCausalMasking causal masking state. If set to `true`, it will apply casual masking on the attention scores in order to not look up to future tokens.
 * @param {String} modelID string value to reference model's unique parameters
 * @param {String} layerID string value to reference model's unique parameters
 * @returns {{X: Float32Array, Q: Float32Array, K: Float32Array, V: Float32Array, mhaOutput: Float32Array, S_perHead: Float32Array, finalOutput: Float32Array}}
 */
const CoreMultiHeadAttention = (input, weights, biases, embedDim, seqLen, numHeads, headDim, dkRoot, useCausalMasking = false, modelID, layerID) => functions.CoreMultiHeadAttention(
    input,
    weights,
    biases,
    embedDim,
    seqLen, 
    numHeads,
    headDim, 
    dkRoot,
    useCausalMasking,
    modelID,
    layerID
);

/**
 * performs the calculation of gradients for a multi-head attention layer. 
 * @param {Float32Array} delta 
 * @param {Float32Array} weights 
 * @param {Float32Array} Q 
 * @param {Float32Array} K 
 * @param {Float32Array} V 
 * @param {Float32Array} S 
 * @param {Float32Array} mhaOutput 
 * @param {Float32Array} activatedOutput 
 * @param {Float32Array} weightGrads 
 * @param {Float32Array} biasGrads 
 * @param {Number} embedDim 
 * @param {Number} seqLen 
 * @param {Number} numHeads 
 * @param {Number} headDim 
 * @param {Number} dkRoot 
 * @param {Boolean} useCausalMasking 
 * @param {String} modelID 
 * @param {String} layerID 
 * @returns {{delta: Float32Array, weightGrads: Float32Array, biasGrads: Float32Array}}
 */
const CoreMultiHeadAttentionBackward = (delta, weights, Q, K, V, S, mhaOutput, activatedOutput, weightGrads, biasGrads, embedDim, seqLen, numHeads, headDim, dkRoot, useCausalMasking = false,  modelID, layerID) => functions.CoreMultiHeadAttentionBackward(
    delta,
    weights,
    Q,
    K,
    V,
    S,
    mhaOutput,
    activatedOutput,
    weightGrads,
    biasGrads,
    embedDim,
    seqLen,
    numHeads,
    headDim,
    dkRoot,
    useCausalMasking,
    modelID,
    layerID
);

/**
 * 
 * @param {Float32Array} input 
 * @param {Float32Array} weights 
 * @param {Float32Array} biases 
 * @param {Array<Number>} weightShape 
 * @param {Number} seqLen 
 * @param {String} activationString 
 * @param {String} modelID 
 * @param {String} layerID 
 * @param {Boolean} returnSequence whether to return every timestep or only the last one 
 * @returns {{activatedOutput: Float32Array, z_values: Float32Array}}
 */
const positionalDenseForward = (input, weights, biases, weightShape, seqLen, activationString, modelID, layerID, returnSequence = true) => functions.positionalDenseForward(
    input, 
    weights,
    biases,
    weightShape,
    seqLen,
    activationString.toLowerCase(),
    returnSequence !== false,
    modelID,
    layerID,
);

const positionalDenseBackward = (
    layerInput,
    layerOutput,
    zValues,
    delta,
    weights,
    weightGrads,
    biasGrads,
    weightShape,
    seqLen,
    activationString,
    deltaAlreadyIncludesActivationDerivative = false,
    modelID,
    layerID,
    returnSequence = true
) => functions.positionalDenseBackward(
    layerInput,
    layerOutput,
    zValues,
    delta,
    weights,
    weightGrads,
    biasGrads,
    weightShape,
    seqLen,
    activationString.toLowerCase(),
    deltaAlreadyIncludesActivationDerivative,
    returnSequence !== false,
    modelID,
    layerID,
);

/**
 * 
 * @param {String} global_id 
 * @param {String} local_id 
 * @param {Float32Array} host_weight_buffer 
 * @param {Float32Array} host_bias_buffer 
 * @returns {{weights: Float32Array, biases: Float32Array}}
 */
const getWeightAndBiasesBuffer = (global_id, local_id, host_weight_buffer, host_bias_buffer) => {
    const weights = host_weight_buffer
        ? functions?.getWeights(global_id, local_id, host_weight_buffer) || host_weight_buffer
        : [];
    const biases = host_bias_buffer
        ? functions?.getBiases(global_id, local_id, host_bias_buffer) || host_bias_buffer
        : [];

    return {
        weights: weights,
        biases: biases
    }
}

const _UpdateWeightsAndBiases = (weights, biases, modelID, layerID, useBias) => {
    if (globalState().computeBackend !== "opencl") return;
    if (typeof functions?.UpdateWeightsAndBiases !== "function") {
        throw new Error("The native addon does not support GPU parameter updates. Rebuild it with the latest native bindings.");
    }
    return functions.UpdateWeightsAndBiases(weights, biases, modelID, layerID, useBias);
};

const _ReadWeightAndBiasGradients = (weightGrads, biasGrads, modelID, layerID, useBias) => {
    if (globalState().computeBackend !== "opencl") {
        return { weightGrads, biasGrads };
    }
    if (typeof functions?.ReadWeightAndBiasGradients !== "function") {
        throw new Error("The native addon does not support GPU gradient readback. Rebuild it with the latest native bindings.");
    }
    return functions.ReadWeightAndBiasGradients(weightGrads, biasGrads, modelID, layerID, useBias);
};

const _ResetGradients = (modelID, layerID, useBias) => {

    if (globalState().computeBackend !== "opencl") return;
    
    if (typeof functions?.ResetGradients !== "function") {
        throw new Error("The native addon does not support GPU gradient reset. Rebuild it with the latest native bindings.");
    }
    return functions.ResetGradients(modelID, layerID, useBias);
};


module.exports = {
    init,
    shutdown,

    relu,
    sigmoid,
    tanh,
    softmax,
    linear,

    drelu,
    dsigmoid,
    dtanh,
    dlinear,
    dsoftmax,

    getEmbeddings,
    returnEmbeddings,
    sinusoidalPE,

    DenseForward,
    DeltaMatMul,
    fusedFinalDeltaProjector_ForDense,
    
    ConvolveForward,
    ConvolveBackward,
    fusedFinalDeltaProjector_ForConv,

    transConvForward,
    transConvBackward,
    fusedFinalDeltaProjector_ForTransConv,

    element_wise_mul,
    element_wise_sub,
    element_wise_add,
    accumulate_element_wise_mul,
    scale,
    scaleDiff,

    ApplySGD,
    ApplyAdam,
    ApplyRMSProp,
    
    MaxPool,
    MaxPoolDelta,

    mse,
    mae,
    categorical_cross_entropy,
    sparse_categorical_cross_entropy,
    binary_cross_entropy,

    recurrentForward,
    recurrentBackward,

    gradientClipping,

    CoreSimpleAttention,
    CoreSimpleAttentionBackward,

    CoreMultiHeadAttention,
    CoreMultiHeadAttentionBackward,

    computeLayerNorm,
    computeLayerNormBackward,

    positionalDenseForward,
    positionalDenseBackward,

    getWeightAndBiasesBuffer,

    _UpdateWeightsAndBiases,
    _ReadWeightAndBiasGradients,
    _ResetGradients,

    derivatives: {
        relu: drelu,
        sigmoid: dsigmoid,
        tanh: dtanh,
        softmax: dsoftmax,
        linear: dlinear
    },
}