
/**
 * `Neurex` a Trainable Neural Network Framework for NodeJS | Author: Kark Angelo V. Pada
 * 
 * Copyright (c) all rights reserved
 * 
 * Licensed under the MIT License.
 * See LICENSE file in the project root for full license information.
 *
 * Top level module of `Neurex`.
 * @example
 * // ES module
 * import * as nrx from 'neurex'
 * 
 * // CommonJS
 * const nrx = require('neurex');
 *

 * @module neurex
 * 
 */
declare module 'neurex' {
    /**
    * CsvDataHandler is a utility tool for that allows you to extract and manipulate data from your .csv dataset.
    *
    * @class
    */
    export class CsvDataHandler {
        /**
        * Opens and reads the provided CSV file and maps its contents into an array of arrays.
        * The first row is treated as column names and stored separately.
        *
        * @method read_csv
        * @param {string} filename - The path to the CSV file.
        * @returns {Array<Array<string>>} An array of arrays representing the CSV data, with column names removed from the data array.
        * @throws {Error} If no file is provided, or if the file has an unsupported extension.
        * @example
        * const loader = new CsvDataHandler();
        * try {
        * const data = loader.read_csv('my_data.csv');
        * console.log(data); // [[value1, value2], [value3, value4]]
        * console.log(loader.columnNames); // ['header1', 'header2']
        * } catch (error) {
        * console.error(error.message);
        * }
        */
        read_csv(filename: string): void;

        /**
        * Converts all elements in every row of the provided data array to numerical values.
        * Ensure that all elements are numeric, otherwise, they will result in `NaN`.
        *
        * @method rowsToInt
        * @param {Array<Array<string>>} data - The extracted data from the CSV, where elements are strings.
        * @returns {Array<Array<number>>} An array of arrays with all elements converted to numbers.
        * @throws {Error} If no data is provided.
        * @example
        * const loader = new CsvDataHandler();
        * const stringData = [['1', '2'], ['3', '4']];
        * const numberData = loader.rowsToInt(stringData);
        * console.log(numberData); // [[1, 2], [3, 4]]
        */
        rowsToInt(data: any[]): number[][];

        /**
        * Selects a range of elements from each row of the provided array.
        *
        * @method getRowElements
        * @param {number} setRange - The number of elements to select from the beginning of each row.
        * @param {Array<Array<any>>} array - The data from which to extract elements.
        * @returns {Array<Array<any>>} An array of arrays containing the selected elements.
        * @throws {Error} If `setRange` is invalid or `array` is not provided.
        * @example
        * const loader = new CsvDataHandler();
        * const data = [[1, 2, 3], [4, 5, 6]];
        * const selected = loader.getRowElements(2, data);
        * console.log(selected); // [[1, 2], [4, 5]]
        */
        getRowElements(setRange: number, array: number[][]): number[];

        /**
        * Removes specified columns from the dataset and updates the column names.
        *
        * @method removeColumns
        * @param {string[]} fields - An array of column names to remove.
        * @param {Array<Array<any>>} data - The dataset from which to remove columns.
        * @returns {Array<Array<any>>} The modified dataset with the specified columns removed.
        * @throws {Error} If no fields are provided or data is missing, or if a specified column is not found.
        * @example
        * const loader = new CsvDataHandler();
        * loader.columnNames = ['A', 'B', 'C'];
        * const data = [['a1', 'b1', 'c1'], ['a2', 'b2', 'c2']];
        * const newData = loader.removeColumns(['B'], data);
        * console.log(newData); // [['a1', 'c1'], ['a2', 'c2']]
        * console.log(loader.columnNames); // ['A', 'C']
        */
        removeColumns(fields: any[], data: any[][]  ): void;

        /**
        * Extracts a column as a 1D array and removes that column from the dataset and column names.
        *
        * @method extractColumn
        * @param {string} columnName - The name of the column to extract.
        * @param {Array<Array<any>>} data - The dataset rows from which to extract the column.
        * @returns {Array<any>} A 1D array containing the extracted values.
        * @throws {Error} If `columnName` or `data` is missing, or if the specified column is not found.
        * @example
        * const loader = new CsvDataHandler();
        * loader.columnNames = ['A', 'B', 'C'];
        * const data = [['a1', 'b1', 'c1'], ['a2', 'b2', 'c2']];
        * const extracted = loader.extractColumn('B', data);
        * console.log(extracted); // ['b1', 'b2']
        * console.log(data); // [['a1', 'c1'], ['a2', 'c2']] (data is mutated)
        * console.log(loader.columnNames); // ['A', 'C']
        */
        extractColumn(columnName: string, data: any[][]): any[];

        /**
        * Normalizes the provided data using the specified method.
        * Available methods:
        * - 'MinMax': normalizes data using Min-Max scaling. (0-1 range)
        * 
        * @method normalize
        * @param {String} method - the normalization method to use.
        * @param {Array<Array<number>>} data - the data to be normalized.
        * @throws {Error} If no method or data is provided, or if the method is unsupported.
        * @returns {Array<Array<number>>} - normalized data.
        * @example
        * const loader = new CsvDataHandler();
        * const data = [[1, 2], [3, 4]];
        * const normalized = loader.normalize('MiMax', data);
        * console.log(normalized); // normalized data based on MinMax scaling;
        */
        normalize(method: string, data: number[][]): number[][];

        /**
        * 
        * Returns rows from row 1 to the specified range and removes the rest
        *
        * @method trimRows
        * @param {Number} range - range
        * @param {Array<Array<any>>} data - the extracted data
        * @returns {Array<Array<any>>} - trim dataset
        * @throws {Error} - if no parameters are passed
        *
        *
        *
        */
        trimRows(range: number, data: any[][]): any[][];

        /**
        * Displays the provided data in a tabular format, including column names.
        *
        * @method tabularize
        * @param {Array<Array<any>>} data - The data to display in a tabular format.
        * @throws {Error} If no data is provided.
        * @example
        * const loader = new CsvDataHandler();
        * loader.columnNames = ['Name', 'Age'];
        * const data = [['Alice', 30], ['Bob', 24]];
        * loader.tabularize(data);
        * // Expected output in console:
        * // Name    Age
        * // Alice   30
        * // Bob     24
        */
        tabularize(data: any[][]): void;

        /**
        * 
        * 
        * Export the loaded data to CSV.
        * @param {String} file_Name - name of your CSV file
        * @param {Array<Array<any>>} data
        *
        * 
        */
        exportCSV(file_Name: string, data: [][]): void;
    }

    /**
    * @class MinMaxScaler
    * Scales input features (array of arrays) to [0, 1] based on feature-wise min/max.
    * Requires fitting on training data first.
    */
    export class MinMaxScaler {
        /**
        * Calculates min and max for each feature from the input data.
        * @param {Array<Array<number>>} data - The training data (e.g., X_train).
        */
        fit(data: number[]): void;

        /**
        * Transforms the input data using the fitted min and max values.
        * @param {Array<Array<number>>} data - The data to transform (e.g., X_train, X_test).
        * @returns {Array<Array<number>>} The normalized data.
        */
        transform(data: number[]): number[];

        /**
        * Inverse transforms the normalized data back to original scale.
        * @param {Array<Array<number>>} data - The normalized data to inverse transform.
        * @returns {Array<Array<number>>} The data transformed back to original scale.
        */
        inverseTransform(data: number[]): number[];
    }

    export interface onChangeConfig {
        /** set the epoch when to change the optimizer automatically. */
        targetEpoch?: Number;
        /** Optimizer function to use. */
        optimizer?: (params: any) => Function;
    }

    export interface loadModelFunctionObject {
        /** Whether to output a confirmation log when a model loads successfully. Accepts a boolean; defaults to `true`. */
        showLog?: boolean;
        /** Lets you decide if you want to keep all the layers in your pretrained model unfreeze/trainable or freeze the parameters of all layers disabling them from learning. Freezing the loaded pretrained model locks the parameters during training and won't get updated, preserving the knowledge it is trained for while training on a new task for a new added layer. Note: if you freeze your model and train on different task and didn't at least change the output layer, expect the model won't learn.*/
        freezeWeights?: boolean;
    }

    export interface pluginFactoryObject {
        /** type of plugin. All plugins must have a type */
        type?: string;
        /** initialize the plugin visualizer. This can be a localhost web server, websocket server, etc. */
        initilaize?: () => void;
        /** broadcast data */
        visualize?: (...params: any) => void;
        /** Every visualizer plugins must have an functional `abort` function. The core engine might use this to stop any running services (like ocalhost web server, websocket server, etc) when an error occurred in the core itself.*/
        abort?: () => void;

        /** for upcoming plugins, it is encourage to understand how the core framework works under the hood and how built-in ones exposed their factory functions*/
    }

    export interface NeurexConfig {
        /** Learning rate for training. Default: 0.001 */
        learning_rate?: number;
        /** Optimizer function to use. */
        optimizer?: (params: any) => Function;
        /** Set a checkpoint per N epochs. Every N epochs will save the model. (example: if you enter 10, then every 10 epochs will save the model)*/
        checkpoint_per_epoch?: number;
        /** Learning rate scheduler function (`stepDecay()`, `exponentialDecay(), cosineAnnealing(), reduceOnPlateau()`)*/
        lr_scheduler?: (params: any) => Function;
        /** on change config to automate changing of optimizer mid-training.*/
        onChange_optimizer?: onChangeConfig;
        /** visualizer plugin array. Accepts plugin factory functions */
        visualizerPlugins?: pluginFactoryObject[];
        /** array of gradient normalizer functions. You can import built-in ones like `clipGradient()` from `gradientNormalizers` namespace.
         * @example
         * const { gradientNormalizers } = require("neurex");
         *
         *
         */
        gradient_normalizers?: Function[]
    }

    export interface updateParamsOptions {
        /** the size per batch */ 
        batchSize?: number;
        /** total training epoch  */
        totalEpoch?: number;
        /** previous epoch loss  */
        previousEpochLoss?: number;
        /** current epoch  */
        current_epoch?: number;
        /** training feature size  */
        trainingFeatureSize?: number;
        /** optimizer to use. Once set, it by will use the optimizer you've set in this option rather on the `configure()` */
        optimizer?: (params: any) => Function;
        /** learning rate value */
        learning_rate?: number
    }

    export interface traininngOptions {
        /** loss function to use */
        loss: () => Function;
        /** training epoch */
        epoch: number;
        /**  shuffles training data per epoch. Default value is `false`*/
        shuffle?: boolean,
        /** mini batch sizing */
        batchSize?: number,
        /** Accepts metric modules with an invokable `run()` function. Set `type` to "accuracy" for classification metrics to include accuracy in the loss visualizer. */
        metrics?: Function[]
    }

    export interface loss_func_returned_obj {
        /** name of the loss function */
        name: string;
        /** invokable `run` function that accepts object config.*/
        run: (data: {
            predictions: Float32Array,
            actuals: Number[],
            zs?: Float32Array,
            activationFunc?: string
        }) => {loss: number, outputLayerDelta: Float32Array}
    }

    /**
     * config object to calculate loss and produce the output layer delta.
     */
    export interface outputlayerDelta_obj_confg {
        /** loss function to use. Loss function modules are under the `losses` namesapce.*/
        loss: () => loss_func_returned_obj;
        /** Float32Array predicted vector values */
        predictions: Float32Array,
        /** actuals target values (labels) */
        actuals: Number[]
    }

    /**
     *
     * The core class of the framework. This class streamlines and orchestrates all operations of moving data from one layer to another,
     * model saving and loading. This is essentially the central controller of the Neurex neural network library.
     *
     *
     * @class Neurex
     * 
     */
    export class Neurex {
        /**
        * Allows configuration of your neural network's parameters. You may configure them optionally. Be careful of tweaking them as they will have an effect on your model's performance.
        * @param {NeurexConfig} configs Configuration options for the neural network.
        */
        
        configure(configs: NeurexConfig): void;

        /**
        * 
        * Shows the model architecture
        */
        modelSummary(): void;

        /**
        * Get the input shape. Works only after loading a model or after sequential building
        *
        * @returns tensor input shape as [H, W, C]
        */
        getTensorShape(): Number[];
        
        /**
         * @returns {Object} returns model metadata and the sequential model
         */
        get_model_config(): Object;

        /**
        * 
        * @param {Object} model sets the model config. 
        */
        set_model_config(model: object): void;

        /**
        * Get the input size
        * 
        * @returns the input size equivalent of number of features as innput
        */
        getInputSize(): Number;

        /**
        * @method get_miscellaneous_data
        * @returns {any} Saved miscellaneous data upon model saving
        */
        get_miscellaneous_data(): Object;
        
        /**
        * 
        * `saveModel()` allows you to save your model's architecture, weights, and biases, as well as other parameters. The model will be exported
        *  as a .nrx (neurex) model
        * @async
        * @param {string} modelName the filename of your model
        * @param {Object} miscellaneous data that can be included to be saved in the model. Note: This may increase the model file size when adding miscellaneous.
        *   
        */
        saveModel(modelName: string, miscellaneous: object): void;

        /**
        * The `loadSavedModel` method allows you to load the trained model. The model is typically in .nrx file format which contains the learned parameters of your trained model
        * @async
        * @param {String} model the trained model file name
        * @param {loadModelFunctionObject} options an object argument to pass to this function for loading model.
        */
        loadSavedModel(model: string, options: loadModelFunctionObject): void;

        /**
        * Removes the last layer of the model including it's initialzed or trained parameters and optimizer states. Useful for transfer learning
        * @throws {Error} - if there are no layers
        */
        pop(): void;

        /**
        * Appends a new layer to an existing model architecture. Upon appending a new layer will initiates untrained parameters.
        * @param {Object} layer_data - layer data returned from Layers class
        *
        * @example
        * // sample usage
        * nrx.add_layer(layer.connectedLayer("relu", 10));
        */
        add_layer(layer_data: Object): void;

        /**
        * 
        * The `sequentialBuild` is the high level API that groups a linear stack of layers into a `Model`.
        * @param {Array<Object>} model your model's structure in an array.
        * @example
        * import * as nrx from 'neurex';
        *
        * let model = new nrx.Neurex();
        * let layer = new nrx.Layers();
        *
        * model.sequentialBuild([
        *    layer.inputShape({features: 4}),
        *    layer.connectedLayer(3), //  layer size of 3, uses "relu" activation function as default
        *    layer.connectedLayer(3),
        *    layer.connectedLayer(2, "softmax")
        * ]);
        */
        sequentialBuild(model: object[]): void;

        /**
        * Trains the neural network using the provided training data, target values, number of epochs, and learning rate.
        * 
        * @async 
        * @method train starts the model training.
        * @param {Array<Array<number>>} trainX The input training data. Each element is an array representing a single sample's features.
        * @param {Array<Array<number>>} trainY The target values (ground truth) corresponding to each sample in trainX.
        * @param {traininngOptions} trainingOptions training option parameter
        * @throws {Error} Throws an error if any required parameter is missing.
        * @returns Progress of every epoch can be print in the console.
        * 
        * @example
        * // Example usage:
        * 
        * const {Neurex, Layers, losses} = require('neurex');
        * const model = new Neurex();
        * const layer = new Layers();
        *
        * model.sequentialBuild([
        *    layer.inputShape({features: 4}),
        *    layer.connectedLayer(3), //  layer size of 3, uses "relu" activation function as default
        *    layer.connectedLayer(3),
        *    layer.connectedLayer(2, "softmax")
        * ]);
        *
        * model.train(X_train, Y_train, {
        *    loss: losses.CategoricalCrossEntropy(),
        *    epoch: 1000,
        *    batchSize: 12,
        *    shuffle: true
        * });
        */
        train(trainX: number[][], trainY: number[], trainingOptions: traininngOptions): void;

        /**
        * Runs a forward pass to produce predictions
        * @async
        * @method predict
        * @param {Array} input - input data 
        * @returns Array of predictions
        * @throws Error when there's shape mismatch and no input data
        */
        predict(input: number[][]): number[];
        
        /**
        * The `setParams` uploads all parameters in the global store. This method must be called first before executing `forward()`, `backpropagation()`, and `updateParams()` when writing custom training loop.
        */
        setParams(): void;

        /**
         * 
         * The `releaseMem` is use to clear global store memory manually. This also calls a native function to clear compiled clKernels, clBuffers, clDevices, platforms, contexts, and queues. 
        */
        releaseMem(): void;

        /**
        * The `feedforward` moves input data throughout layers, transforming the initial input to be fed to the next layer until it reaches the last layer
        * @param {Float32Array} input input vector
        * @returns {{ predictions: Float32Array, activations: Float32Array[], zs: Float32Array[]}}
        */
        feedforward(input: Float32Array): {predictions: Float32Array, activations: Float32Array[], zs: Float32Array[]};

        /**
        * The `calculateLoss` calculates the error of the output layer predictions towards the actuals or target outputs.
        * @param {outputlayerDelta_obj_confg} options option object argument.
        * @returns {{loss: number, outputLayerDelta: Float32Array}}
        */
        calculateLoss(options: outputlayerDelta_obj_confg): {loss: number, outputLayerDelta: Float32Array};

        /**
        * The `backpropagation` performs the backpropagation loop, traversing the delta backward. Note: In order to properly accumulate gradients when writing custom training loop, you must implement mini-batch training to properly accumulate gradients across batches, otherwise the optimizer will update per sample.
        */
        backpropagation(): void;
        
        /**
        * Scaling gradients and paramters takes in this method. Note: If you're writing your custom training loop and implementing mini-batch training, you showld call this method outside your batch loop.
        * @param {updateParamsOptions} options update params options
        */
        updateParams(options: updateParamsOptions): void;

        /**
         * Resets gradient tesnors back to zeroes for the next accumulation cycle. Must be called after parameter updates to avoid continous gradient accumulation.
         */
        zeroGrads(): void;
    
        
    }

    /**
     * The `Layers` class acts as a factory for generating neural network layer configurations.
     * Instead of holding network state directly, it provides a suite of callable builder methods. 
     * Each method returns a structured configuration object containing the parameters, feedforward, 
     * and backpropagation logic for that specific layer type. 
     * These configurations are designed to be stacked sequentially inside an array and passed 
     * directly to `sequentialBuild()` to construct your model architecture.
     *
     * @class
     */
    export class Layers {
        /**
        * The inputShape() method allows you to get the shape of your input
        * @param {Object} shapeConfig - specify the number of features
        * @example
        * model.sequentialBuild([
            layer.inputShape({features: 4}),
            layer.connectedLayer(5),
            layer.connectedLayer(3, 'softmax');
        ]);
        */
        inputShape(shapeConfig: Object): Object;

        /**
         * The `reshape` changes the dimensions (shape) of the data passing through it without changing the data values. This acts as the `connector` to bridge data from different layers (e.g: from connected layer to convolutional layer). 
         * @param {*} targetShape specify the target shape for the data to be reshape. You can also pass a `string` reshape name like 'flatten'. Default is `[28, 28, 3]`
         * @returns {Object} The reshape layer object configuration
         */
        reshape(targetShape: number[]): object;

        /**
        * The `embeddingLayer` creates a lookup table for token encoding.
        * @param {Number} vocabSize The size of the vocabulary.
        * @param {Number} embeddingDim The size of the dense vector used to represent each token.
        * @param {Number} maxSequenceLength The length of the encoded token containing token IDs.
        * @returns {Object} The embedding layer object configuration
        */
        embeddingLayer(vocabSize: Number, embeddingDim: Number, maxSequenceLength: Number): Object;

        /**
         * Your classic sinusoidal positional encoding
         * @returns {Object}
         */
        sinusoidalEncoding(): object;

        /**
        * The `connectedLayer` allows you to build a layer with number of neurons and the activation function to use in a layer. Stacking more layers will build connected layers or multilayer perceptron
        * @param {Number} layer_size specify the number of neuron for this layer. Default is `5`
        * @param {String} activation specify the activation function for this layer (Available: sigmoid, relu, tanh, linear, softmax). Default is `relu`.
        * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
        * @throws {Error} When activation function is undefined (no activation is provided) or layer size is not provided or it's 0
        */
        connectedLayer(layer_size: number, activation: string, useBias: boolean): Object;

        /**
        * 
        * The `convolutionalLayer` allows you to add convolutional layers in your model architecture in sequential building. They perform feature extraction on a spatial data using a small patch or a `kernel`.
        * @param {Number} filters the number of filters for this convolutional layer. Produces the same number of output features
        * @param {Number} strides It determines how much the filter overlaps with the input as it slides across.
        * @param {Array<Number>} kernel_size the size of the kernel (or filter) that will slide and extracts input features
        * @param {String} activation_function the activation function to be use for this layer
        * @param {String} padding adds extra values (typically 0s) around the border of an input before applying a convolutional filter
        * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`. 
        * @returns {Object} The convolutional layer object configuration
        * @throws {Error} if any of the parameters are invalid.
        */
        convolutionalLayer(filters: Number, strides: Number, kernel_size: Number[], activation_function: String, padding: string, useBias: boolean): Object;

        /**
        * The `maxPooling` is use for downsampling operation that reduces the spatial dimensions of an input tensor by taking the maximum value over a defined sliding window
        * @param {Array<Number>} poolSize determines the pool size window. Default is `[2, 2]`
        * @param {Number} strides It determines how much the pool window slides across the input tensor. Default is `2`
        * @param {String} padding `same` or `valid`. Default is `valid`
        * @returns {Object} The max pooling layer configuration
        * @throws {Error} if any of the values are 0s or negative for the pool size and strides or the padding is invalid
        */
        maxPooling(poolSize: Number[], strides: Number, padding: String): Object;

        /**
         * The `recurrentCell` is the fundamental building block of a Recurrent Neural Network (RNN) designed to process sequential data. It maintains an internal `memory` by taking its output from the previous time step and feeding it back into itself alongside the new input.
         * @param {Number} units This is the number of hidden units (neurons) in the layer. It dictates the dimensionality of the layer's output space and its internal memory state. 
         * @param {String} activation_function The activation function applied to the internal hidden state. Default value is `tanh`.
         * @param {Boolean} return_sequence default value is `false`. If `false`, Outputs only the final hidden state vector at the very last time step. If set to `true`, Outputs the hidden state vector for every single time step in the sequence. Must be set to `true` if another RNN layer follows.
         * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`. 
         * @returns {Object} The Recurrent Cell configuration
         * @throws {Error} if internal initialization and computational process has an error.
         */
        recurrentCell(units: Number, activation_function: String, return_sequence: Boolean, useBias: boolean): Object;

        /**
        * 
        * The `transConv` (or transpose convolution) is a specialized convolutional layer that upsamples incoming tensor map, which does the opposite of the normal convolution
        * @param {Number} filters the number of filters for this convolutional layer. Produces the same number of output features
        * @param {Number} strides It determines how much the filter overlaps with the input as it slides across.
        * @param {Array<Number>} kernel_size the size of the kernel (or filter) that will slide and extracts input features
        * @param {String} activation_function the activation function to be use for this layer
        * @param {String} padding adds N amount of padding on all sides. Default is `same`
        * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`. 
        * @return {Object} transConv layer configs
        * @throws {Error} if any of the parameters are invalid.
        */
        transConvLayer(filters: Number, strides:Number, kernel_size: Number[], activation_function: String,  padding: String, useBias: boolean): Object;
        
        /**
        * The `simpleAttention` is the implementation of an attention layer in its simpliest and basic form. This layer creates a single-head Scaled Dot-Product Self-Attention layer inspired/based on the attention mechanism introduced by Vaswani et al. (2017).
        *
        * This layer projects an input sequence matrix X of shape `[1, 1, embedDim, seqLen]`
        * into Query (Q), Key (K), and Value (V) representations via learnable linear transformations. 
        * It computes attention weights using scaled dot-product attention:
        * 
        *   Attention(Q, K, V) = softmax( (Q * K^T) / sqrt(d_k) ) * V
        *
        * @param {Boolean} useCausalMasking A boolean indicating whether to apply a causal mask to prevent tokens from attending to future tokens . Default is `false`
        * @param {Boolean} useBias  Dictates whether linear projections for Q, K, and V initialize and apply additive bias parameters. Default is `true`.
        * @returns {Object} Layer configuration object for model architecture assembly, backpropagation, and execution.
        * 
        * @see {@link https://arxiv.org/abs/1706.03762 | Vaswani et al. (2017) - "Attention Is All You Need"}
        * 
        * @example
        * // Adding simple self-attention after an embedding layer:
        * model.sequentialBuild([
        *   layer.embeddingLayer(5000, 64, 128),
        *   layer.simpleAttention(),
        *   layer.connectedLayer(10, "softmax")
        * ]);
        */
        simpleAttention(useCausalMasking: boolean, useBias: boolean): object;

        /**
        * The `multiHeadAttention` is the advance and improved variant of the existing `simpleAttention`. It splits Query, Key, and Value projections into multiple independent attention heads.
        * @param {number} numHeads Total number of attention heads. Default is `8.`
        * @param {Boolean} useCausalMasking A boolean indicating whether to apply a causal mask to prevent tokens from attending to future tokens . Default is `false`
        * @param {boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`. 
        * @returns {object} multiHeadAttention config
        */
        multiHeadAttention(numHeads: number, useCausalMasking: boolean, useBias: boolean): object;

        /**
        * The `layerNorm` normalizes the activations of the previous layer for each individual sample independently.
        * @param {Number} epsilon Small epsilon constant to prevent division by zero. Default is 1e-5.
        * @returns {Object} LayerNorm configuration object
        */
        layerNorm(epsilon: number): object;
        
        /**
        * The `residualStart` allows you to start the residual connection. It will cache the input to be use by the `residualEnd`
        */
        residualStart(): object;

        /**
         * The `residualEnd` marks the end of the residual connection. It will add the cached input set by the `residualStart` with the output projected by earlier layers. Error will occur if the residual connection hasn't been started yet.
         * @throws Size mismatch between the stored input and the projected output of the previous layers.
        */
        residualEnd(): object;

        /**
         * A `positionalDense` works like the classic `connectedLayer`(dense) except it uses same weights across every feature per timesteps. Suppose you have an input vector
         * whose size is `featureSize * steps`, instead of passing the whole input to every weights, it takes the feature vector every steps and perform the operation similar of that
         * connected layer.
         * @param {Number} units output size per timestep. Default is `32`.
         * @param {String} activation_function specify the activation function for this layer (Available: sigmoid, relu, tanh, linear, softmax). Default is `relu`.
         * @param {Boolean} return_sequence default value is `true`. If `false`, outputs only the final timestep's output vector. If `true`, outputs every timestep's output vector.
         * @param {Boolean} useBias when set to `false`, the layer will not use bias and will skip bias initialization. Default value is `true`.
         * @returns {Object} `positional dense` layer config
         */
        positionalDense(units: number, activation_function: string, return_sequence?: boolean, useBias?: boolean): Object;
    }

    /**
     * built-in metric functions under `metrics` namespace. Consists of built-functions used for model evaluation like the `RegressionMetrics` and `ClassificationMetrics`
     */
    export namespace metrics {
        /**
        * Computes evaluation metrics for regression tasks given test features and labels.
        *
        * @function RegressionMetrics
        * @param {Array<Array<number>>} predictions The input features for the test set.
        * @param {Array<number>} actuals The true target values for the test set.
        * @param {Boolean} showOutputs shows the outputs. You can disable it by passing a boolean value. Default is `true`
        * @throws {Error} when textX and testY are not provided
        */
        export function RegressionMetrics(predictions: number[][], actuals: number[], showOutputs: Boolean): void;

        /**
        *
        * Computes evaluation metrics for classification tasks given predicted values and true labels.
        *
        * @function ClassificationMetrics
        * @param {Array<Array<number>>} predictions The predicted class labels or probabilities for the test set.
        * @param {Array<Array<number>>} actuals The true target class labels for the test set.
        * @param {string} classificationType binary, categorical, or sparse_categorical
        * @param {Array<any>} labels add labels that represents a class
        * @param {Boolean} showOutputs shows the misclassified outputs. You can disable it by passing a boolean value. Default is `true`
        */
        export function ClassificationMetrics(predictions: number[][], actuals: number[][], classificationType: string, labels: any[], showOutputs: Boolean): void;

        /**
         * `BinaryAccuracy` is a classification metric that measures how often predicted binary values match binary ground-truth labels (0 or 1), typically by thresholding predictions at 0.5.
         * @param {number} threshold threshold value for a predicted value to be counted as correct prediction. Default value is `0.5`.
         */
        export function BinaryAccuracy(threshold?: number): {
            type: string,
            /** invokable `run` function */
            run: (pred: Float32Array[], acts: Float32Array[]) => {asRawValue: Number, asString: string};
        };

        /**
         * `SparseCategoricalAccuracy` is a metric module that measures how often a model's predicted class matches integer-encoded ground-truth labels (y_true).
         * @param {Array<Number>} ignore_indexes is an array parameter that holds specific a target class value(s) to exclude from accuracy calculation.
         */
        export function SparseCategoricalAccuracy(ignore_indexes: number[]): {
            type: string,
            /** invokable `run` function */
            run: (pred: Float32Array[], acts: Float32Array[]) => {asRawValue: Number, asString: string};
        };

        /**
         * `CategoricalAccuracy` measures how often your model's predicted class matches one-hot encoded ground-truth labels (y_true).
         */
        export function CategoricalAccuracy(): {
            type: string,
            /** invokable `run` function */
            run: (pred: Float32Array[], acts: Float32Array[]) => {asRawValue: Number, asString: string};
        };

        /**
         * Computes the average of the squares of errors between ground truth (y_true) and predicted values (y_pred) across batches.
         */
        export function mse(): {
            type: string,
            /** invokable `run` function */
            run: (pred: Float32Array[], acts: Float32Array[]) => {asRawValue: Number, asString: string};
        };

        /**
         * Used primarily in regression tasks to measure the square root of the average squared differences between true (y_true) and predicted (y_pred) values.
         */
        export function rMSE(): {
            type: string,
            /** invokable `run` function */
            run: (pred: Float32Array[], acts: Float32Array[]) => {asRawValue: Number, asString: string};
        };
    }

    export interface tokenizerOption {
        /** minimum character length. If below threshold, it will automatically fills the needed amount with a `filler`*/
        minLen?: number | 10;
        /** the filler string is used to fill up the remaining tokens if the tokenized input is below the `minLen` threshold*/
        filler?: string;
    }

    export interface TokenizerTrainOptions {
        /** target vocabulary size, including `<PAD>` and `<UNK>`. Defaults to `8000` */
        vocabSize?: number;
    }

    /** options for `Tokenizer.encode()` */
    export interface TokenizerEncodeOptions {
        /** when provided, token IDs are truncated or padded to exactly this length */
        maxLength?: number;
        /** side where `<PAD>` tokens are added when the input is shorter than `maxLength`. Defaults to `"right"` */
        padding_position?: "left" | "right";
    }

    /** a tokenizer returned by `BPE_text_tokenizer()` */
    export interface Tokenizer {
        /** tokenizer algorithm used, currently always `"bpe"` */
        type: string;
        /** number of tokens in the vocabulary */
        vocabSize: number;
        /** learned vocabulary, indexed by token ID */
        vocab: string[];
        /** maps each token string to its token ID */
        word2id: { [token: string]: number };
        /** learned BPE merge rules, in rank order */
        merges: Array<[string, string]>;
        /** encodes text into token IDs, optionally padded/truncated to `maxLength` */
        encode(text: string, options?: TokenizerEncodeOptions): number[];
        /** decodes token IDs to text, ignoring `<PAD>` tokens */
        decode(token_array: number[], word2id: { [token: string]: number }): string;
    }

    export interface encodingOptions {
        /** tokenization strategy */
        tokenization_level: "word-level" | "sub-word-level";
        /** The length of the encoded token containing token IDs. */
        max_length: number;
        /** side where `<PAD>` tokens are added when the input is shorter than `maxLength`. Defaults to `"right" */
        padding_position?: "left" | "right"

    }

    /**
     * preprocessor functions namespace. Consists of built-in functions used for preprocessing data like `split_dataset`, `OneHotEncoded`, `IntegerLabeling`
     *  `BinaryLabeling`, `load_images_from_directory`, `load_single_image`, `load_multiple_images`, `tokenize`, `buildVocab`, `buildWord2Id`, `Encode`, and `trainTokenizer`
     */
    export namespace preprocessors {
        /**
        * Splits a dataset into training and testing sets.
        * @async
        * @param {Array<Array<number>>} X - array of features (input data)
        * @param {Array<number>} Y - array of labels (target data)
        * @param {number} split_ratio - the ratio for the test set (e.g., 0.2 for 20%)
        * @returns {object} {X_train, Y_train, X_test, Y_test}
        */
        export function split_dataset(X: number[][], Y: number[], split_ratio: number): {
            X_train: any[][], 
            Y_train: any[][], 
            X_test: any[][], 
            Y_test: any[][]
        };

        /**
        * Converts a column of categorical labels into one-hot encoded vectors.
        * @async
        * @function OneHotEncoded
        * @param {Array<Array<any>>} data - An array where each inner array represents a row and contains a single categorical label.
        * @returns {Array<Array<Number>>} Returns One-hot encoded labels, suitable for categorical classification.
        * @throws {Error} - Throws an error if no data is provided, or if any row is not a single-element array.
        */
        export function OneHotEncoded(data: any[][]): number[][];

        /**
        * Converts labels that cannot be converted to interger labels (example: words). If your labels already integer-labeled (ex: 0, 1, 2, 3, ...), no need to use this function
        * @async
        * @function IntegerLabeling
        * @param {Array<Array<any>>} data - column of your dataset that can be use as categorical labeling 
        * @returns {Array<Array<Number>>} returns Intger-encoded labels. Which can be use for categorical classification, particularly when calculating sparse_categorical_cross_entropy
        * @throws {Error} - when no data is provided
        */
        export function IntegerLabeling(data: any[][]): number[][];

        /**
        * Converts labels that cannot be converted to binary labels (example: words). If your labels already 0s and 1s, no need to use this function
        * @async
        * @function BinaryLabeling
        * @param {Array<Array<any>>} data - column of your dataset that can be use as binary labeling (0 or 1)
        * @returns {Array<Array<Number>>} returns labels which contains 1 vector labels of 1s and 0s. Can be use for Binary classifcation
        * @throws {Error} - when no data is provided or there are more than two classes
        */
        export function BinaryLabeling(data: any[][]): number[][];

        /**
        * The `load_images_from_directory` function is used to load images from the directory. The folders inside the target directory will represents as class names for the images inside. The first class being read will be the first class among all classes. Therefore, assign your data to it's correct class.
        * @async
        * @param {String} targetDir target directory of your image datasets. 
        * @param {Array<Number>} resize an array containing the values for resizing [H, W].
        * @param {String} pixelFormat grayscale, rgb, or rgba. "grayscale" - 1 channel, "rgb" - 3 channel, and "rgba" - 4 channels.
        * @param {String} label_mode specifies how the target labels are encoded and shaped. It lets you match your label format directly to your loss function. Mode: `binary`, `categorical`, `sparse`
        * @param {Number} limit_per_class limit the number of items per class
        * @returns {{ datasets: Float32Array[], targetY: number[][], labels: labels[][], classes: String[] }}
        */
        export function load_images_from_directory(targetDir: String, resize: number[], pixelFormat: String, label_mode: String, limit_per_class: number): { datasets: Float32Array[], targetY: number[][], labels: EncodedAudioChunkType[][], classes: String[]};

        /**
        * The `load_single_image` function allows you to load a single image by specifying it's path
        * @async
        * @param {String} file_path path to the image file
        * @param {Array<Number>} resize resize the image to [H, W]
        * @param {String} pixelFormat grayscale, rgb, or rgba.
        * @param {Boolean} showLog when set to `true`, it will show the output logs after an image is loaded. Default value is `false`
        * @returns {{datasets: Array<Float32Array>, shape: Array<Number>, filename: filename}}
        */
        export function load_single_image(file_path: String, resize: Number[], pixelFormat: String, showLog: Boolean): {datasets: Float32Array[], shape: number[], filename: string};

        /**
        * The `load_multiple_images` allows you to load a multiple images at once by specifying the folder that contains images
        * @async
        * @param {String} file_path path to the image file (can be nested anywhere)
        * @param {Array<Number>} resize resize the image to [H, W]
        * @param {String} pixelFormat grayscale, rgb, or rgba.
        * @returns {{datasets: Array<Float32Array>, paths: Array<String>, filenames: Array<String>}}
        */
        export function load_multiple_images(file_path: String, resize: Number[], pixelFormat: String): {datasets: Float32Array[], paths: string[], filenames: string[]};

        /**
        * @function tokenize allows you to tokenize a sentence
        * @param {String} sentence input sentence
        * @param {tokenizerOption} options options for tokenizing inputs
        * @returns {Array<String>} array of tokenized words 
        */
        export function tokenize(sentence: String, options: tokenizerOption): String[];

        /**
        * @function buildVocab - allows you to tokenized an entire corpus into tokens of words, symbols, numbers and removing duplicated words.
        * @param sentences an array of sentences or large corpus
        * @param tokenization_level tokenization strategy
        * @returns {Array<String>} an array of tokenized words
        */
        export function buildVocab(sentences: Array<String>, tokenization_level: "word-level" | "sub-word-level"): Array<String>;

        /**
        * @function buildWord2Id - this function assign unique token IDs to tokenized words. These token IDs will be use to `Encode` input tokenized words.
        * @param {Array<String>} vocab tokenized words
        * @returns {Object} an object containing key value pairs. Each key (words) has corresponding value (token ID)
        */
        export function buildWord2Id(vocab: String[]): Object;

        /**
        * @function Encode tokenize a sentence and assign token IDs returning an array of token IDs.
        * @param {String} sentence input sentence or prompt
        * @param {Object} buildWord2Id_output the output after calling `buildWord2Id()` function. This key-value object will be use to encode the input sentence and assign corresponding token IDs based on the words in `buildWord2Id_output`
        * @param {encodingOptions} options encoding option.
        * @returns {Array<Number>} an array of token IDs to be use for token embeddings in the embedding layer 
        */
        export function Encode(sentence: String, buildWord2Id_output: Object, options: encodingOptions): Array<Number>;

        /**
         * @function BPE_text_tokenizer is a subword tokenization method that builds a vocabulary by repeatedly merging the most frequent adjacent pairs of characters or bytes in a training corpus.
         * @param {String | Array<String>} corpus a sentence or an array of sentences
         * @param {TokenizerTrainOptions} options training options
         * @returns {Tokenizer} a trained tokenizer with an `encode(text, options)` method
         */
        export function BPE_text_tokenizer(corpus: string | string[], options?: TokenizerTrainOptions): Tokenizer;
    }

    /**
     * basic math functions namespace. Consists of `element_wise_mul`, `element_wise_sub`, `scaleDiff`, `relu`, `sigmoid`, `tanh`, `softmax`, `linear`, and `jaccard`.
     */
    export namespace math {
        /**
        * `element_wise_mul` is use to multiply elements inside both arrays. Requires both arrays has same length;
        * @param {Array<Number>} flat_arr_1 a flat array input
        * @param {Array<Number>} flat_arr_2  a flat array input
        * @returns {Float32Array} A flat array output after multiplying input_array_1[i] to the values of input_array_2[i]
        * @throws an error will occured if both array are not equal in length
        */
        export function element_wise_mul(flat_arr_1: Number[], flat_arr_2: Number[]): Float32Array;

        /**
        * `element_wise_sub` is use to subtract elements inside both arrays. Requires both arrays has same length;
        * @param {Array<Number>} flat_arr_1 a flat array input
        * @param {Array<Number>} flat_arr_2 a flat array input
        * @returns {Float32Array} A flat array output after subtracting input_array_1[i] to the values of input_array_2[i]
        * @throws an error will occured if both array are not equal in length
        */
        export function element_wise_sub(flat_arr_1: Number[], flat_arr_2: Number[]): Float32Array;

        /**
        * scaleDiff` is a function that takes 3 input arrays and perform subtraction of values from `arr1[i]` to `arr2[i]` then multiply to `arr3[i]`
        * @param arr1 a flat array input
        * @param arr2 a flat array input
        * @param arr3 a flat array input
        * @returns {Float32Array} A flat array output after performing `(arr1[i] - arr2[i]) * arr3[i]`
        * @throws an error will occured if both array are not equal in length
        */
        export function scaleDiff(arr1: Number[], arr2: Number[], arr3: Number[]): Float32Array;

        /**
        * `ReLu` (Rectified Linear Unit) is an activation function where all the values are passed the same and zeroed out negative values
        * @param {Float32Array} arr Float32Array values
        * @returns {Float32Array} relu output
        *
        */
        export function relu(arr: Float32Array): Float32Array;

        /**
        * `Sigmoid` is an activation function that squashes all values between 0 to 1. Ideal for binary classificaton tasks
        * @param {Float32Array} arr Float32Array values
        * @returns {Float32Array} sigmoid output
        */
        export function sigmoid(arr: Float32Array): Float32Array;

        /**
        * `Tanh` (hyperbolic tangent) is an activation function that squashes all values between -1 to 1. Ideal for binary classificaton tasks
        * @param {Float32Array} arr Float32Array values
        * @returns {Float32Array} tanh output
        *
        */
        export function tanh(arr: Float32Array): Float32Array;

        /**
        * The `softmax` function is a mathematical tool that converts a vector of raw, real-numbered scores (logits) into a probability distribution, with values between 0 and 1 that sum up to exactly 1. This activation function is primarily use in output layer.
        * @param {Float32Array} arr Float32Array values
        * @returns {Float32Array} softmax output
        *
        */
        export function softmax(arr: Float32Array): Float32Array;

        /**
        * The `linear` activation function outputs the same inputs directly without non-linear transformation. This means that whateveer being passed here, the same will be the output.
        * @param {Float32Array} arr Float32Array values
        * @returns {Float32Array} linear output
        */
        export function linear(arr: Float32Array): Float32Array;

        /**
         * The `jaccard` function is the actual implementation of the Jaccard Similarity operation. It takes two input arrays to find the similarity score by checking for similar elements on both arrays.
         * @param {Array<Any>} arr1 input array
         * @param {Array<Any>} arr2 input array
         * @returns {Number} calculated similarity score
         */
        export function jaccard(arr1: any[], arr2: any[]): Number;
    }

    /**
     * provides some predefined network templates which can be drop in the `sequentialBuild()`. The templates doesn't have input layer nor a predefined output layer so that you can add your own.
     * The templates returns an array of layer configuration objects.
     *
     * @example
     * const nrx = require('neurex');
     * const model = new nrx.Neurex();
     * 
     * model.sequentialBuild([
     *      layer.inputShape({features: 4}),
     *      nrx.templates.simpleNeuralNetwork(),
     *      layer.connectedLayer('linear', 1),
     * ]);
     * 
    */
    export namespace templates {
        /**
         * A simple neural network having 3 hidden connected layers, having 5 neurons each layer. All uses `relu` activation function
         */
        export function simpleNeuralNetwork(): object[];
    
        /**
         *  A simple CNN having a two convolutional layers each having different number of filters, same strides and kernel sizes. Both uses `same` padding and `relu` activation functions.
         * After each convolutional layers comes with max pooling layer having `2x2` pool sizes, 2 strides and uses `valid` padding. Then it uses 3 connected layers having a
         * "funnel" shape architecture 
         *
         * @param {Boolean} isHeadless if set to `true`, it will only return the extractor layers (convolution and max pooling layers). Default value is `false`
         */
        export function simpleCNN(isHeadless: Boolean): object[];

        /**
         * 
         * A deep convolutional neural network model consisting of 16 layers. This template allows to train VGG16 without manually placing the layers piece by piece in the `sequentialBuild()`
         */
        export function VGG16(): object[];

        /**
         * A lightweight, deep convolutional neural network model. This template allows you to use `LiteNet` architecture where you can drop in the `sequentialBuild()`
         */
        export function LiteNet(): object[];

        /**
         *  A vanilla recurrent neural network with 3 recurrent cells.
         * @param {Number} units_per_cell number of units per recurrent cells. Default is `32` 
         * @param {String} activation_function activation function to be used by recurrent cells. Default is `tanh`
         * 
         *
         */
        export function vanillaRNN(units_per_cell: Number, activation_function: String): object[];

        /**
        * Generates a Generative Pre-trained Transformer (GPT) style decoder-only architecture block boilerplate.
        * 
        * Includes causal multi-head self-attention with residual 
        * connections, layer normalization, and a feed-forward neural network.
        * 
        * @see {@link https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf|Improving Language Understanding by Generative Pre-Training (Radford et al., 2018)}
        * @see {@link https://arxiv.org/abs/1706.03762|Attention Is All You Need (Vaswani et al., 2017)}
        * 
        * @authors
        * Credits to the great mninds:
        * - **GPT Architecture Proponents (OpenAI):** Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever
        * - **Transformer Architecture Inventors:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin
        * 
        * @param {number} embedDim The hidden state/embedding dimension size (must be a positive integer).
        * @param {number} seqLen The maximum context length or sequence length (must be a positive integer).
        * @param {number} numHeads The number of attention heads for multi-head attention (must be a positive integer).
        * @param {boolean} autoReshape enables auto reshape after linear transformation if the output will be fed to the next transformer block. Default is `true`.
        * 
        * @returns {Array<Object>} An array representing the sequential layer configuration for the GPT architecture.
        * 
        * @throws {Error} Throws an error if any parameter is zero, negative, null, or undefined.
        */
        export function GPT_Block(embedDim: number, seqLen: number, numHeads: number,  autoReshape: boolean): object[];
    }

    /**
     * `gradientNormalizer` namespace composes of built-in gradient normalizers
     */
    export namespace gradientNormalizers {
        /**
         * The `clipGradient` is a training technique that caps the magnitude of gradients during backpropagation to prevent exploding gradients and stabilize deep learning models.
         * @param {Number} clip_norm_value_threshold  A clip norm value is a maximum threshold limit used in machine learning to prevent exploding gradients by scaling down oversized gradient vectors. Default is `5.0`
         */
        export function clipGradient(clip_norm_value_threshold: number): Function;
    }

    export interface ReduceOnPlateauConfig {
        /** Reduces the learning rate by multiplying it by this value. Default value is 0.5 */
        factor?: Number;
        /**Counts the number of epochs to wait with no improvement in the monitored metric before making a reduction. Default value is `5`*/
        patience?: Number;
        /** Sets a lower bound on the learning rate so it does not drop below this specific value. Default value is `1e-6`*/
        minLR?: Number;
    }

    /**
     * scheduler functions namespace. Consists of built-in learning rate schedulers like `stepDecay`, `exponentialDecay`, `cosineAnnealing`, and `reduceOnPlateau` 
     */
    export namespace schedulers {
        /**
        * The `stepDecay` reduces the learning rate by a fixed factor after a set number of epochs.
        * @param {Number} dropFactor A drop factor in a learning rate scheduler is the multiplier used to reduce the learning rate. Default is `0.5`
        * @param {Number} dropEvery dropEvery (or drop_every) is a custom parameter used in step-decay learning rate schedulers to define the number of epochs or steps that pass before the learning rate drops by a specific multi-factor value. Default is `10`.
        */
        export function stepDecay(dropFactor: Number, dropEvery: Number): Number;

        /**
        * The `exponentialDecay`multiplies the learning rate by a decay constant raised to the power of the epoch or step.
        * @param {Number} decayRate is a multiplier factor that scales down the learning rate at each step or epoch. Default is `0.96`
        */
        export function exponentialDecay(decayRate: Number): Number;

        /**
        * The `cosineAnnealing` follows the shape of a cosine function to lower the learning rate smoothly to a minimum value.
        * @param {Number} totalEpochs The total number of epochs or steps over which the learning rate should decay following a cosine schedule.
        * @param {Number} minLR The minimum learning rate to decay toward.
        */
        export function cosineAnnealing(totalEpochs: Number, minLR: Number): Number;
    
        /**
        * The `reduceOnPlateau` monitors a validation metric (like loss) and lowers the learning rate only when progress stops.
        * @param {ReduceOnPlateauConfig} config 
        */
        export function reduceOnPlateau(config: ReduceOnPlateauConfig): Number;
    }

    /**
     * optimizer functions namespace. Consists of built-in optimizers like `Adam`, `SGD`, and `RMSprop`
     */
    export namespace optimizers {
        /**
        * The `SGD` or `Stochastic Gradient Descent` a core machine learning algorithm that updates model weights using small data batches or single samples, controlled by a learning rate and optional momentum.
        * @param {Number} momentum This hyperparameter dictates how much of the past gradient step is carried over to the current update. Default value is `0.9`.
        */
        export function SGD(momentum: number): Function;

        /**
        * The `Adam` or `Adaptive Moment Estimation` optimizer is a popular algorithm used to train deep learning models. Note: tweaking this can heavily skew training behavior. 
        * @param {Number} beta1 The exponential decay rate for the moving average of past gradients (the first moment or mean). Default value is `0.9`.
        * @param {Number} beta2 The exponential decay rate for the moving average of squared past gradients (the second moment or uncentered variance). Default value is `0.999`.
        * @param {Number} epsilon  A tiny positive constant added to the denominator. Default value is `1e-8`.
        */
        export function Adam(beta1: Number, beta2: Number, epsilon: Number): Function;

        /**
        * The `RMSprop` or (Root Mean Square Propagation) is an adaptive learning rate optimization algorithm designed to speed up and stabilize the training of deep neural networks.
        * @param decayRate controls how fast the running average of past squared gradients forgets old information. Default value is `0.9`.
        * @param epsilon A tiny positive constant added to the denominator. Default value is `1e-8`.
        */
        export function RMSprop(decayRate: number, epsilon: number): Function;
    }

    export interface lossLandscapeOption {
        /** re-render the loss landscape every N epoch. */
        renderEveryTargetEpoch?: number;
        /** localhost port to start NodeJS server as a child process. */
        port?: number
    }

    /**
     * `applications` namespace.
     */
    export namespace applications {
        export namespace models {
            /** 
             * Loads a pretrained `LiteVGGNet` model 
             * @async
             * @param {boolean} freezeWeights boolean state that allows you to freeze pretrained parameters of the model.
            */
            export function LiteVGGNet(freezeWeights: boolean): Object;
        }

        export namespace visualizers {
            /**
            * The `lossVisualizer` is built in application for visualizing training progress. Keep track of loss and accuracy (if present) in a moving graph.
            * @param {Number} port localhost port to start NodeJS server as a child process.
            */
            export function lossVisualizer(port?: number): Object;

            /**
            * 
            * @param {Object} options config object
            */
            export function lossLandscapeVisualizer(options: lossLandscapeOption): Object;

            /**
            * a visualizer tool that visualize model architecture and parameters
            * @param {Number} port localhost port to start NodeJS server as a child process.
            */
            export function modelVisualizer(port?: number): Object;
        }
    }

    /**
     * The `datasets` namespace allows you to use functions that fetches dataset from an external source.
     */
    export namespace datasets {
        /**
         * Fetches the MNIST digits datasets. The training data is already formatted to `Float32Array` and labels to `one hot encoded`
         * @async
         * @returns {{ dataset: Float32Array[], labels: number[][] }}
         */
        export function mnist_digits(): { dataset: Float32Array[], labels: number[][]};

        /**
         * Fetches the housing dataset in a from JSON.
         */
        export function HousingDataset(): {dataset: Object}
    }

    export interface creationOptions {
        /** min value */
        min?: number;
        /** max value */
        max?: number;
        /** 
        * prefilled with: `randint`, `randfloat`, `zeroes`, `ones`, `rand_pos_int`, `rand_neg_int`, `rand_pos_float`, `rand_neg_float`, `randintf`, `rand_pos_intf`,`rand_neg_intf` 
        * If uses `xavier`, it generates a random number uniformly from the limit range computed using the values of `min` and `max`.
        */
        prefilledWith?: "randint" | "randfloat" | "zeroes" | "ones" | "rand_pos_int" | "rand_neg_int" | "rand_pos_float" | "rand_neg_float" | "randintf" | "rand_pos_intf" | "rand_neg_intf" | "xavier";
    }

    export namespace tensors {
        /**
         * A utility function use for creating tensor represented as flat `float32array` buffer
         * @param {Array<Number>} shape shape array representation
         * @param {creationOptions} options options used for creating a buffer
         * @returns {{shape: number[], data: Float32Array}}
         */
        export function createTensorBuffer(shape: number[], options?: creationOptions): { shape: number[], data: Float32Array};
    }

    /** namespace for utility functions */
    export namespace utils {
       /**
        * - Runs a quick detection test for GPU availability using OpenCL
        * 
        * Example output:
        * ```bash
        *   {
        *       ok: true,
        *       error: '',
        *       platformCount: 1,
        *       devices: [
        *           {
        *               gpu: 'Intel(R) UHD Graphics',
        *               vendor: 'Intel(R) Corporation',
        *               platform: 'Intel(R) OpenCL Graphics',
        *               driverVersion: '32.0.101.6127',
        *               openclVersion: 'OpenCL 3.0 NEO ',
        *               deviceType: 'gpu',
        *               globalMemBytes: 3378651136n,
        *               computeUnits: 32,
        *               maxClockMHz: 1250,
        *               hostUnifiedMemory: true
        *           }
        *       ]
        *   }
        *```
        */
        export function OpenCL_detectGPU(): object;

        /**
         * 
         * A utility function that allows you to explicitly modify a specific layer parameters.
         * @param weights float32array of weights
         * @param biases float32array of biases
         * @param modelID string identifier to which model parameter to update
         * @param layerID string identifier to whcih layer parameter to update
         * @param useBias boolean state if a layer to update the parameter uses biases
         */
        export function _UpdateWeightsAndBiases(weights: Float32Array, biases: Float32Array, modelID: string, layerID: string, useBias: boolean): void;

        /**
         * Copies accumulated gradients into the provided host arrays. On CPU, returns the arrays unchanged.
         */
        export function _ReadWeightAndBiasGradients(weightGrads: Float32Array, biasGrads: Float32Array, modelID: string, layerID: string, useBias: boolean): { weightGrads: Float32Array; biasGrads: Float32Array };
    }

    export type backendType = "cpu" | "pure-js" | "opencl"
    
    export namespace backend {
        /**
         * This function sets the compute backend. The backend you set will determine what will be use across training. 
         * @param {string} type sets the compute backend shared across all trainings. `cpu`, `pure-js`, `opencl`. Deault is `cpu`
         */
        export function setComputeBackend(type: backendType): void;
    }

    export namespace devices {
        /**
         * Performs a dedicated device detection in OpenCL. Returns a boolean value only. If returned `true`, then there's a dedicated compute device to offload calculation on, otherwise, returns `false` if none.
         * @returns {boolean}
         */
        export function OpenCLFindDedicatedDevice(): boolean;
    }

    /** contains loss function modules used to measure how far a model from its predictions towards target values */
    export namespace losses {
        /**
         * `Sparse Categorical Cross Entropy` is a multi-class classification loss function that expects integer class labels (like `0`, `1`, `2`) instead of one-hot encoded vectors (like `[1, 0, 0]`, `[0, 1, 0]`, `[0, 0, 1]`)
         * @function
         * @param {Array<Number>} ignore_indexes is an array parameter that holds specific a target class value(s) to exclude from loss and gradient calculations.
         * @param {Number} epsilon A tiny positive constant added to the denominator. Default value is `1e-15`.
         */
        export function SparseCategoricalCrossEntropy(ignore_indexes: number[], epsilon?: number): loss_func_returned_obj;

        /**
         * `Categorical Cross Entropy` is a loss function used for multi-class classification when labels are one-hot encoded. It measures how far your model's predicted class probabilities are from the true target distribution, penalizing low confidence on the right class.
         * @function
         * @param {Number} epsilon A tiny positive constant added to the denominator. Default value is `1e-15`.
         */
        export function CategoricalCrossEntropy(epsilon: number): loss_func_returned_obj;

        /**
         * `Binary Cross Entropy` —is a loss function for binary classification (targets of 0 or 1) that measures how far a model's predicted probabilities are from the actual labels. Lower values mean predictions match the true labels more closely.
         * @function
         * @param {Number} epsilon A tiny positive constant added to the denominator. Default value is `1e-15`.
         */
        export function BinaryCrossEntropy(epsilon: number): loss_func_returned_obj;

        /**
         * `Mean Squared Error` (MSE) measures the average of the squared differences between actual (observed) values and predicted values.
         * @function
         */
        export function MeanSquaredError(): loss_func_returned_obj;

        /**
         *  is the average of the absolute differences between actual values and predicted values. It measures how far off predictions are on average, using the exact same units as your target data.
         * @function
         */
        export function MeanAbsoluteError(): loss_func_returned_obj;
    }

    /** 
     * contains beta APIs available for use on release. APIs under this namespace are subject to changes and might be 
     * move to their appropriate namespaces once an API is stabilized. 
     */
    export namespace beta {
        /**
        * `exportToOnnx` allows you to export or convert neurex models to ONNX.  
        * @param {Object} model_config - the neurex model
        * @param {String} filename output filename (without extension - .onnx is appended). If filename is not provided, output filename will be `Model_<date-and-time>`
        */
        export function exportToOnnx(model_config: object, filename?: string): void;
    }

    /** contains APIs for exporting a model*/
    export namespace exporters {
        /**
        * Exports model to JSON
        * @param {Object} model_config - the neurex model
        * @param {String} filename output filename. If filename is not provided, output filename will be `Model_<date-and-time>`
        * @param {any} miscellaneous other data to be stored. Might cause the file to bloat.
        */
        export function exportToJSON(model_config: object, filename?: string, miscellaneous?: any): Promise<void>;
    }
}