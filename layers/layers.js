/**
 * This is the Layers class, each layers (except inputShape()) has their own:
 * - initParams()
 * - feedforward()
 * - projectDeltaBackward() 
 * - applyDerivativeAndComputeGradients()
 *
 */

const activation = require('../core/bindings/entry');

// import modular functions of different layers.
const errFlags = require('../err_flags');
const inputConfig = require('./layer_functions/inputLayer');
const ann = require('./layer_functions/connectedLayer');
const cnn = require('./layer_functions/convolutionalLayer');
const maxpool = require('./layer_functions/maxPooling');
const embedding = require('./layer_functions/embeddingLayer');
const rnn = require('./layer_functions/recurrentCell');
const trans = require('./layer_functions/transConv');
const reshaper = require('./layer_functions/reshape');
const simple_attention = require("./layer_functions/simpleAttention");
const mha = require("./layer_functions/MultiHeadAttention");
const normModule = require('./layer_functions/layerNorm');
const residual_start = require('./layer_functions/residual_start');
const residual_end = require('./layer_functions/residual_end');
const spe = require('./layer_functions/sinusoidal_positionalEncoding');
const pd = require('./layer_functions/positionalDense');

class Layers {
    /**
     * @method inputShape
     * @param {object} shapeConfig - specify the number of features
     * @returns {Object}
     * @example
     * model.sequentialBuild([
        layer.inputShape({features: 4}),
        layer.connectedLayer("relu", 5),
        layer.connectedLayer("softmax", 3);
     ]);

     the inputShape() method allows you to get the shape of your input.
     */
    inputShape = (shapeConfig) => inputConfig(shapeConfig);
    
    /**
     * @method reshape changes the dimensions (shape) of the data passing through it without changing the data values. This acts as the `input layer` to bridge data from layers that outputs 1D vector to be feed to convolutional layers which works on spatial grid-like data. 
     * @param targetShape specify the target shape for the data to be reshape. Default is `[28, 28, 3]`
     * @returns {Object} The reshape layer object configuration
    */
    reshape(targetShape = [28, 28, 3]) {
        
        if (typeof targetShape !== "string" && targetShape.some(n => !n || n <= 0)) {
            console.error(`[ERROR]------- Values should never be 0, null or a negative value.`);
            throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
        }   

        return {
            layer_name: 'Reshape',
            targetShape: targetShape,
            isParametric: false,
            initParams: (size, shape, layer_data) => reshaper.initParams(size, shape, layer_data),
            feedforward: (data) => reshaper.feedforward(data),
            projectDeltaBackward: (data) => data.delta,
            applyDerivativeAndComputeGradients: (data) => reshaper.applyDerivativeAndComputeGradients(data)
        }
    }

    /**
    * Creates an embedding layer for token encoding.
    *
    * @param {Number} vocabSize - The size of the vocabulary.
    * @param {Number} embeddingDim - The size of the dense vector used to represent each token.
    * @param {Number} maxSequenceLength - The length of the encoded token containing token IDs.
    * @returns {Object} - The embedding layer object configuration
    */
    embeddingLayer(vocabSize, embeddingDim, maxSequenceLength) {
        if (vocabSize <= 0 || embeddingDim <= 0 || maxSequenceLength <= 0) {
            console.error(`VocabSize or embeddingDim should not be a negative number or 0. vocabSize: ${vocabSize} | embeddingDim: ${embeddingDim} | maxSequenceLength: ${maxSequenceLength}`);
            throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
        }

        return {
            layer_name:"Embedding Layer",
            vocabSize: vocabSize,
            embeddingDim: embeddingDim,
            maxSequenceLength: maxSequenceLength,
            useBias: false, // Embedding layer doesn't have a bias
            shapeType: "sequential",
            isParametric: true,
            initParams: (size, shape, layer_data) => embedding.initParams(size, shape, layer_data),
            feedforward: (data) => embedding.feedforward(data),
            projectDeltaBackward: (data) => data.delta,
            applyDerivativeAndComputeGradients: (data) => embedding.applyDerivativeAndComputeGradients(data)
        }
    }

    /**
     * A classic sinusoidal positional encoding
     * @returns {Object}
     */
    sinusoidalEncoding() {
        return {
            layer_name:"Sinusoidal Encoding",
            shapeType: "sequential",
            useBias: false,
            isParametric: false,
            initParams: (size, shape, layer_data) => spe.initParams(size, shape, layer_data),
            feedforward: (data) => spe.feedforward(data),
            projectDeltaBackward: (data) => data.delta,
            applyDerivativeAndComputeGradients: (data) => spe.applyDerivativeAndComputeGradients(data)
        }
    }

    /**
     * @method connectedLayer
     * @param {Number} layer_size specify the number of neuron for this layer. Default is `5`
     * @param {String} activation specify the activation function for this layer (Available: sigmoid, relu, tanh, linear, softmax). Default is `relu`.
     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
     * @throws {Error} When activation function is undefined (no activation is provided) or layer size is not provided or it's 0
     * @returns {Object}
     *
     * Allows you to build a layer with number of neurons and the activation function to use in a layer. Stacking more layers will
     * build connected layers or multilayer perceptron
     */
    connectedLayer(layer_size = 5, activation_function = 'relu', useBias = true) {
        try {

            if (!activation_function || !layer_size || layer_size <= 0) {
                throw new Error(errFlags.ARGUMENT_NULL_OR_UNDEFINED);
            }

            let function_name = activation_function.toLowerCase();

            if (!activation[function_name] || !activation.derivatives[function_name]) {
                throw new Error(errFlags.ACTIVATION_TYPE_ERR);
            }

            return {
                layer_name: "Connected Layer", 
                activation_function: activation[function_name], 
                derivative_activation_function: activation.derivatives[function_name],
                layer_size: layer_size,
                useBias: useBias,
                shapeType: "flat",
                isParametric: true,
                initParams: (size, shape, layer_data) => ann.initParams(size, shape, layer_data),
                feedforward: (data) => ann.feedforward(data),
                projectDeltaBackward: (data) => ann.projectDeltaBackward(data),
                applyDerivativeAndComputeGradients: (data) => ann.applyDerivativeAndComputeGradients(data),
            };
        }
        catch (error) {
            console.error(error.message);
            throw error;
        }
    }

    /**
     * 
     * @method convolutionalLayer
     * @param {Number} filters - the number of filters for this convolutional layer. Produces the same number of output features
     * @param {Number} strides - It determines how much the filter overlaps with the input as it slides across.
     * @param {Array<Number>} kernel_size - the size of the kernel (or filter) that will slide and extracts input features
     * @param {String} activation_function - the activation function to be use for this layer
     * @param {String} padding - adds extra values (typically 0s) around the border of an input before applying a convolutional filter
     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
     * @throws {Error} - if any of the parameters are invalid.
     * @returns {Object}
     *
     * Allows you to add convolutional layers in your model architecture in sequential building.
     */
    convolutionalLayer(filters = 1, strides = 1, kernel_size = [3, 3], activation_function = 'relu', padding = 'same', useBias = true) {
        try {
            if (!filters || filters <= 0) throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
            if (!strides || strides <= 0) throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
            if (!kernel_size || kernel_size.length === 0 || kernel_size[0] <= 0 || kernel_size[1] <= 0) throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
            if (!activation_function) throw new Error(errFlags.ARGUMENT_NULL_OR_UNDEFINED);
            if (!padding) throw new Error(errFlags.ARGUMENT_NULL_OR_UNDEFINED);

            // check if the padding is same/valid, otherwise throw error
            let paddings = ["same", "valid"];
            if (!paddings.includes(padding.toLowerCase())) {
                throw new Error(errFlags.ARGUMENT_NULL_OR_UNDEFINED);
            }

            // check if the activation function is valid
            const function_name = activation_function.toLowerCase();

            if (!activation[function_name] || !activation.derivatives[function_name]) {
                throw new Error(errFlags.ACTIVATION_TYPE_ERR);
            }

            return {
                layer_name: "Convolutional Layer",
                activation_function: activation[function_name],
                derivative_activation_function: activation.derivatives[function_name],
                kernel_size: kernel_size,
                filters: filters,
                padding: padding.toLowerCase(),
                strides: strides,
                useBias: useBias,
                shapeType: "spatial",
                isParametric: true,
                initParams: (size, shape, layer_data) => cnn.initParams(size, shape, layer_data),
                feedforward: (data) => cnn.feedforward(data),
                projectDeltaBackward: (data) => cnn.projectDeltaBackward(data),
                applyDerivativeAndComputeGradients: (data) => cnn.applyDerivativeAndComputeGradients(data),
            }
        }
        catch (error) {
            console.error(error.message);
            throw error;
        }
    }

    /**
     * @method maxPooling
     * @param {Array<Number>} poolSize - determines the pool size window 
     * @param {Number} strides - It determines how much the pool window slides across the input tensor.
     * @param {String} padding - `same` or `valid`
     * @throws {Error} - if any of the values are 0s or negative for the pool size and strides or the padding is invalid
     *
     * `maxPooling` is use for downsampling operation that reduces the spatial dimensions of an input tensor by taking the maximum value over a defined sliding window
     */
    maxPooling(poolSize = [2, 2], strides = 2, padding = "valid") {
        try {
            if (!poolSize || poolSize.length < 2) {
                throw new Error(errFlags.ARGUMENT_NULL_OR_UNDEFINED);
            }
            if (poolSize[0] <= 0 || poolSize[1] <= 0) {
                throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
            }

            // check if the padding is same/valid, otherwise throw error
            let paddings = ["same", "valid"];
            if (!paddings.includes(padding.toLowerCase())) {
                throw new Error(errFlags.ARGUMENT_NULL_OR_UNDEFINED);
            }

            if (!strides || strides <= 0) throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);

            return {
                layer_name: "Max Pooling",
                poolSize: poolSize,
                padding: padding,
                strides: strides,
                shapeType: "spatial",
                isParametric: false,
                useBias: false,
                initParams: (size, shape, layer_data) => maxpool.initParams(size, shape, layer_data),
                feedforward: (data) => maxpool.feedforward(data),
                projectDeltaBackward: (data) => data.delta, // pass through
                applyDerivativeAndComputeGradients: (data) => maxpool.applyDerivativeAndComputeGradients(data),
            }
        }
        catch (error) {
            console.error(error.message);
            throw error;
        }
    }

    /**
     * 
     * @param {Number} units This is the number of hidden units (neurons) in the layer. It dictates the dimensionality of the layer's output space and its internal memory state. 
     * @param {String} activation_function The activation function applied to the internal hidden state. Default value is `tanh`.
     * @param {Boolean} return_sequence default value is `false`. If `false`, Outputs only the final hidden state vector at the very last time step. If set to `true`, Outputs the hidden state vector for every single time step in the sequence. Must be set to `true` if another RNN layer follows.
     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
     */
    recurrentCell(units, activation_function = "tanh", return_sequence = false, useBias = true) {
        try {
            let function_name = activation_function.toLowerCase();

            if (!activation[function_name] || !activation.derivatives[function_name]) throw new Error(errFlags.ACTIVATION_TYPE_ERR);
            if (!units || units <= 0) throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);

            return {
                layer_name: "Recurrent Cell", 
                activation_function: activation[function_name], 
                derivative_activation_function: activation.derivatives[function_name],
                units: units,
                return_sequence: return_sequence,
                useBias: useBias,
                shapeType: "sequential",
                isParametric: true,
                initParams: (size, shape, layer_data) => rnn.initParams(size, shape, layer_data),
                feedforward: (data) => rnn.feedforward(data),
                projectDeltaBackward: (data) => rnn.projectDeltaBackward(data),
                applyDerivativeAndComputeGradients: (data) => rnn.applyDerivativeAndComputeGradients(data), 
            }
        }
        catch (error) {
            console.error(error.message);
            throw error;
        }
    }

    /**
     * 
     * @method transConvLayer
     * @param {Number} filters the number of filters for this convolutional layer. Produces the same number of output features
     * @param {Number} strides It determines how much the filter overlaps with the input as it slides across.
     * @param {Array<Number>} kernel_size the size of the kernel (or filter) that will slide and extracts input features
     * @param {String} activation_function the activation function to be use for this layer
     * @param {String} padding adds N amount of padding on all sides. Default is 0
     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
     * @return {Object} transConv layer configs
     * @throws {Error} if any of the parameters are invalid.
     */
    transConvLayer(filters = 1, strides = 1, kernel_size = [3, 3], activation_function = 'relu', padding = "Same", useBias = true) {
        try {
            if (!filters || filters <= 0) throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
            if (!strides || strides <= 0) throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
            if (!kernel_size || kernel_size.length === 0 || kernel_size[0] <= 0 || kernel_size[1] <= 0) throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
            if (!activation_function) throw new Error(errFlags.ARGUMENT_NULL_OR_UNDEFINED);
            if (!padding) throw new Error(errFlags.ARGUMENT_NULL_OR_UNDEFINED);

            // check if the padding is same/valid, otherwise throw error
            let paddings = ["same", "valid"];
            if (!paddings.includes(padding.toLowerCase())) {
                throw new Error(errFlags.ARGUMENT_NULL_OR_UNDEFINED);
            }

            // check if the activation function is valid
            const function_name = activation_function.toLowerCase();

            if (!activation[function_name] || !activation.derivatives[function_name]) {
                throw new Error(errFlags.ACTIVATION_TYPE_ERR);
            }

            return {
                layer_name: "Trans Convolution",
                activation_function: activation[function_name],
                derivative_activation_function: activation.derivatives[function_name],
                kernel_size: kernel_size,
                filters: filters,
                padding: padding.toLowerCase(),
                strides: strides,
                useBias: useBias,
                shapeType: "spatial",
                isParametric: true,
                initParams: (size, shape, layer_data) => trans.initParams(size, shape, layer_data),
                feedforward: (data) => trans.feedforward(data),
                projectDeltaBackward: (data) => trans.projectDeltaBackward(data),
                applyDerivativeAndComputeGradients: (data) => trans.applyDerivativeAndComputeGradients(data),
            }
        }
        catch (error) {
            console.error(error.message);
            throw error;
        }
    }

    /**
     * @method `simpleAttention` layer is the implementation of an attention mechanism in its basic form.
     * @param {Boolean} useCausalMasking A boolean indicating whether to apply a causal mask to prevent tokens from attending to future tokens . Default is `false`
     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`. 
     * @return {Object} simple attention layer configs
     */
    simpleAttention(useCausalMasking = false, useBias = true) {

        let function_name = "softmax";// default is softmax

        return {
            layer_name: "Simple Attention",
            useBias: useBias,
            activation_function: activation[function_name], 
            derivative_activation_function: activation.derivatives[function_name],
            useBias: useBias,
            useCausalMasking: useCausalMasking,
            shapeType: "sequential",
            isParametric: true,
            initParams: (size, shape, layer_data) => simple_attention.initParams(size, shape, layer_data),
            feedforward: (data) => simple_attention.feedforward(data),
            projectDeltaBackward: (data) => simple_attention.projectDeltaBackward(data),
            applyDerivativeAndComputeGradients: (data) => simple_attention.applyDerivativeAndComputeGradients(data),
        };
    }

    /**
     * @method `multiHeadAttention` is the advance and improved variant of the existing `simpleAttention`. It splits Q, K, and V into different parts called `heads`
     * @param {number} numHeads Total number of attention heads. Default is `8.`
     * @param {Boolean} useCausalMasking A boolean indicating whether to apply a causal mask to prevent tokens from attending to future tokens . Default is `false`
     * @param {boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`. 
     * @returns {object} multiHeadAttention config
     */
    multiHeadAttention(numHeads = 8, useCausalMasking = false, useBias = true) {
        try {
            if (numHeads <= 0 || !numHeads) {
                throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
            }
            
            let function_name = "softmax";// same for the simpleAttention, default is softmax

            return {
                layer_name: "Multi Head Attention",
                useBias: useBias,
                activation_function: activation[function_name], 
                derivative_activation_function: activation.derivatives[function_name],
                useBias: useBias,
                numHeads: numHeads,
                useCausalMasking: useCausalMasking,
                shapeType: "sequential",
                isParametric: true,
                initParams: (size, shape, layer_data) => mha.initParams(size, shape, layer_data),
                feedforward: (data) => mha.feedforward(data),
                projectDeltaBackward: (data) => mha.projectDeltaBackward(data),
                applyDerivativeAndComputeGradients: (data) => mha.applyDerivativeAndComputeGradients(data),
            }

        }
        catch (error) {
            console.error(error.message);
            throw error;
        }
    }

    /**
    * @method layerNorm normalizes the activations of the previous layer for each individual sample independently.
    * @param {Number} eps Small epsilon constant to prevent division by zero. Default is 1e-5.
    * @returns {Object} LayerNorm configuration object
    */
    layerNorm(epsilon = 1e-5) {
        return {
            layer_name: "Layer Normalization",
            eps: epsilon,
            shapeType: "flat",
            useBias: true, // true by default
            isParametric: true,
            initParams: (size, shape, layer_data) => normModule.initParams(size, shape, layer_data),
            feedforward: (data) => normModule.feedforward(data),
            projectDeltaBackward: (data) => data.delta,
            applyDerivativeAndComputeGradients: (data) => normModule.applyDerivativeAndComputeGradients(data),
        }
    }

    
    /**
     * this layer will cache the incoming input to be used by the `residualEnd`.
     */ 
    residualStart() {
        return {
            layer_name: "Residual Start",
            shapeType: null,
            endConnection: false,
            useBias: false,
            isParametric: false,
            initParams: (size, shape, layer_data) => residual_start.initParams(size, shape, layer_data),
            feedforward: (data) => residual_start.feedforward(data),
            projectDeltaBackward: (data) => residual_start.projectDeltaBackward(data),
            applyDerivativeAndComputeGradients: (data) => residual_start.applyDerivativeAndComputeGradients(data)
        }
    }

    /**
     * this layer will use the cached original input by the `residualStart` and add the input to the transformed output
      */
    residualEnd() {
        return {
            layer_name: "Residual End",
            shapeType: null,
            endConnection: true,
            useBias: false,
            isParametric: false,
            initParams: (size, shape, layer_data) => residual_end.initParams(size, shape, layer_data),
            feedforward: (data) => residual_end.feedforward(data),
            projectDeltaBackward: (data) => residual_end.projectDeltaBackward(data),
            applyDerivativeAndComputeGradients: (data) => residual_end.applyDerivativeAndComputeGradients(data)
        }
    }

    /**
     * A `positionalDense` applies a connected-layer projection independently at each timestep, sharing the same weights across the sequence.
     * Unlike a recurrent cell, it has no hidden state.
     * @param {Number} units output size per timestep. Default is `32`.
     * @param {String} activation_function specify the activation function for this layer (Available: sigmoid, relu, tanh, linear, softmax). Default is `relu`.
     * @param {Boolean} return_sequence default value is `true`. If `false`, outputs only the final timestep's output vector. If `true`, outputs every timestep's output vector.
     * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
     * @returns {Object} `positional dense` layer config
     */
    positionalDense(units = 32, activation_function = "relu", return_sequence = true, useBias = true) {
        if (!activation_function || !units || units <= 0) {
            throw new Error(errFlags.ARGUMENT_NULL_OR_UNDEFINED);
        }

        let function_name = activation_function.toLowerCase();

        if (!activation[function_name] || !activation.derivatives[function_name]) {
            throw new Error(errFlags.ACTIVATION_TYPE_ERR);
        }

        return {
            layer_name: "Positional Dense",
            activation_function: activation[function_name], 
            derivative_activation_function: activation.derivatives[function_name],
            units: units,
            useBias: useBias,
            return_sequence: return_sequence,
            shapeType: "sequential",
            isParametric: true,
            initParams: (size, shape, layer_data) => pd.initParams(size, shape, layer_data),
            feedforward: (data) => pd.feedforward(data),
            projectDeltaBackward: (data) => pd.projectDeltaBackward(data),
            applyDerivativeAndComputeGradients: (data) => pd.applyDerivativeAndComputeGradients(data),
        }
    }

}

module.exports = Layers;
