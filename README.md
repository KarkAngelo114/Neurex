
![Alt text](https://res.cloudinary.com/ddgfmkjjm/image/upload/v1751615537/NodeJS-neurex_dky5vh.png)

[![NPM](https://nodei.co/npm/neurex.svg)](https://nodei.co/npm/neurex/)
[![NPM](https://nodei.co/npm/neurex.svg?style=shields&data=n,v,u,d)](https://nodei.co/npm/neurex/)


## How to get started

1. Ensure you have NodeJS installed on your machine. If you haven't installed it yet, download it here: https://nodejs.org/en/download
2. Create a new folder and navigate to your created folder in your terminal.
3. Once you're inside your project directory, install Neurex using this command:

```bash

npm install neurex

```

## Documentation
Checkout the documentation for full API reference, live demos, and some starter examples [here](https://neurex-documentation.vercel.app/).

# Neurex
Neurex is a dedicated, Javascript-based, deep learning framework for Node.js. It supports training on CPU and can also utilized GPU with the help of [OpenCL](https://github.com/KhronosGroup/OpenCL-Headers) if available. This library supports:

1. 🧠 Easy model building through sequential stacking ✅
2. 🛠️ Both CommonJS and ES module importing ✅
3. 🔃 Retraining and transfer learning ✅
4. ⚡ GPU acceleration for faster training ✅

This framework allows you to train different model architectures - from classic ANNs to state-of-the-art/modern deep learning model architectures like transformers, enabling you explore different architectures. 

## Why use Neurex
1. **Modular** - Built with a modular structure so you can easily extend.
2. **Simple To Use** - Has intuitive, organized high-level APIs for beginners to use without needing to learn low-level machinery of the library.
3. **Educational** - Good for experimenting or learning how to build Neural networks.
4. **Production-Ready** - Stable for production use and easy model loading and inferencing.


## Build your model sequentially
Use built-in layers from the `Layers` class to build your model.

```Javascript
const { Neurex, Layers } = require('neurex');

(async () => {
    const nrx = new Neurex();
    const layer = new Layers();

    // stack layers in sequential order
    nrx.sequentialBuild([
        layer.inputShape({ features: 3 }),
        layer.connectedLayer(5), // layer size: 5, activation: relu (by default)
        layer.connectedLayer(5), // layer size: 5, activation: relu (by default)
        layer.connectedLayer(5), // layer size: 5, activation: relu (by default)
        layer.connectedLayer(10, 'softmax')
    ]);
})();
```


### Built-in layers:
The `Layers` class acts as a factory for generating neural network layer configurations. Here are some layers that are avaulable to use:

connectedLayer(`layer_size: number, activation: string, useBias: boolean`)
- Allows you to build a layer with number of neurons and the activation function to use in a layer. Stacking more layers will build connected layers or multilayer perceptron

```JavaScript
layer.connectedLayer(5, 'tanh');
```

convolutionalLayer(`filters: number, strides: number, kernel_size: number[], activation_function: string, padding: string, useBias: boolean`)
-  Allows you to add convolutional layers in your model architecture in sequential building.
```JavaScript
layer.convolutionalLayer(12, 1, [3, 3], 'relu', 'same'); // or use 'valid'
```

embeddingLayer(`vocabSize: number, embeddingDim: number, maxSequenceLength: number`)
- Creates an embedding layer for token encoding.
```JavaScript
layer.embeddingLayer(5000, 50, 10)
```

maxPooling(`poolSize: number[], strides: number, padding: string`)
- is use for downsampling operation that reduces the spatial dimensions of an input tensor by taking the maximum value over a defined sliding window

```JavaScript
layer.maxPooling([2, 2], 2, 'same'); // or use 'valid'
```

recurrentCell(`units: Number, activation_function: string, return_sequence: boolean, useBias: boolean`)
- is the fundamental building block of a Recurrent Neural Network (RNN) designed to process sequential data. It maintains an internal `memory` by taking its output from the previous time step and feeding it back into itself alongside the new input.

```JavaScript
layer.recurrentCell(18, 'tanh', true); // or false if the next layer in the stack is not recurrent
```

reshape(`targetSize: number[]`);
- changes the dimensions (shape) of the data passing through it without changing the data values. This acts as the `connector` to bridge data from different layers (e.g: from connected layer to convolutional layer). 
```JavaScript
layer.reshape([28, 28, 1]);
```

transConvLayer(`filters: number, strides: number, kernel_size: number[], activation_function: string,  padding: string, useBias: boolean`)
- `transConv` (or transpose convolution) is a specialized convolutional layer that upsamples incoming tensor map, which does the opposite of the normal convolution
```JavaScript
layer.transConvLayer(3, 2, [3, 3], 'linear', 'same', false),
```

simpleAttention(`useCasualMasking: boolean, useBias: boolean`)
- `simpleAttention` is the implementation of an attention layer in its simpliest and basic form. This is just a single head scaled-dot product attention
```JavaScript
layer.simpleAttention(true, true)
```

multiHeadAttention(`numHeads: number, useCasualMasking: boolean, useBias: boolean`)
- `multiHeadAttention` is the advance and improved variant of the existing `simpleAttention`. It splits Query, Key, and Value projections into multiple independent attention heads.
```JavaScript
layer.multiHeadAttention(8, true, true)
```

layerNorm(`epsilon: number`)
- normalizes the activations of the previous layer for each individual sample independently.
```JavaScript
layer.layerNorm(1e-5) // default value is `1e-5`
```

sinusoidalEncoding()
- Your classic sinusoidal positional encoding
```JavaScript
layer.sinusoidalEncoding()
```

residualStart()
- The `residualStart` allows you to start the residual connection. It will cache the input to be use by the `residualEnd`
```JavaScript
layer.residualStart()
```

residualEnd()
- The `residualEnd` marks the end of the residual connection. It will add the cached input set by the `residualStart` with the output projected by earlier layers.
```JavaScript
layer.residualEnd()
```

For more info about layers, check the official [documentation](https://neurex-documentation.vercel.app/javascript-nodejs#layers).

### Setting compute backend
Choose the compute backend before running model computations. Backend selection is global to the Neurex module in the current Node.js process: it is shared by every model and training run, rather than configured separately on each model. Changing it affects subsequent computations across those models.

```JavaScript
const nrx = require('neurex');

nrx.backend.setComputeBackend("opencl");

```

If you do not call `setComputeBackend`, Neurex uses `cpu`. The available backends are:

| Backend | What it uses |
| :--- | :--- |
| `cpu` | Native C++ CPU implementation. This is the default and is a good general-purpose choice. |
| `pure-js` | JavaScript implementation. Use it when you specifically want to run without the native compute implementation; it may be slower. |
| `opencl` | OpenCL GPU compute. Requires a compatible OpenCL runtime and device. By default, Neurex looks for a dedicated GPU; selecting this backend fails if one cannot be found. OpenCL kernel initialization may fall back to native CPU computation if compilation fails. |
| `cuda` | Not supported yet. |

For example, select the backend once near application startup, before training or inference:

```JavaScript
const nrx = require('neurex');

nrx.backend.setComputeBackend('cpu'); // Optional: cpu is already the default.

const model = new nrx.Neurex();
// Configure and run your model...
```

Use the backend names exactly as shown in the table. Calling `setComputeBackend` with an unsupported value throws an error. Because the setting is shared, avoid selecting different backends for separate models in the same process when their computations may overlap.


## Sample usage - training a XOR 
Here's an example on how you can use `Neurex` to train on XOR problem.

```Javascript
import * as nrx from 'neurex';

const model = new nrx.Neurex();
const layer = new nrx.Layers();

(async () => {
    const trainX = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ]

    const trainY = [
        [0],
        [1],
        [1],
        [0]
    ];

    model.configure({
        optimizer: nrx.optimizers.Adam(), // use built-in optimizers or plug your own optimizer function here!
        learning_rate: 0.001, // learning rate value
    });


    // stack layers in sequential order
    model.sequentialBuild([
        layer.inputShape({ features:2 }),
        layer.connectedLayer(5), // layer size: 5, activation: relu (by default)
        layer.connectedLayer(5), // layer size: 5, activation: relu (by default)
        layer.connectedLayer(1, 'sigmoid')
    ]);


    // you can show the summary of your model by calling modelSummary()
    model.modelSummary();

    // train the model
    await model.train(trainX, trainY, 'binary_cross_entropy', 10000, 1);

    // save model
    await model.saveModel('model'); // this will be saved as model.nrx

    // predict
    const predictions = await model.predict(trainX);
    console.log(predictions); // predicted outputs are in float32array. You may convert it to normal JS array if you need
    /*
    * Example:
    * [
    *   Float32Array(1) [ 0.2107422947883606 ]
    * ]
    */
    
    for (let i = 0; i < trainY.length; i++) {
        console.log('Predicted:',[predictions[i][0] > 0.5 ? 1 : 0], 'Actuals:',trainY[i]);
    }
})();
```

## Write your own training loop (For Advance Users)
While `train()` existed as a high-level API for convenience, `Neurex` exposes low-level primitive APIs that you can be use for writing custom training loops, offering full control of how you will train your model.

```JavaScript

const nrx = require('neurex');

const model = new nrx.Neurex();
const layer = new nrx.Layers();

nrx.backend.setComputeBackend("cpu");

(async () => {

    /** ... data preparation, dataset splitting, model stacking and configuration ... */

    model.setParams(); // <- this is a MUST!

    let batchSize = 3;
    let totalEpoch = 10000;

    // epoch loop
    for (let epoch = 0; epoch < totalEpoch; epoch++) {
        let batchLoss = 0;

        // batch loop
        for (let batchStart = 0; batchStart < trainX.length; batchStart += batchSize) {

            // loop through datasets
            for (let j = batchStart; j < batchStart + batchSize && j < trainX.length; j++) {

                let input = trainX[j];
                let label = trainY[j];

                // run feedforward loop
                const { predictions } = model.feedforward(new Float32Array(input));

                // calculate loss
                const { loss } = model.getOutputLayerDelta({
                    loss: nrx.losses.BinaryCrossEntropy(),
                    predictions: predictions,
                    actuals: label
                });
                
                batchLoss += loss;

                // the backprop must be placed inside the mini-batch loop to properly accumulate gradients internally before returnig the accumulated gradients.
                model.backpropagation();

            }

            // updates the parameters for every layer.
            model.updateParams({ optimizer: nrx.optimizers.SGD(), batchSize: batchSize});

            // reset gradient tensors back to zeroes to avoid continous accumulation
            model.zeroGrads();
        }

        console.log(`Epoch ${epoch+1} finished... Loss: ${((batchLoss /= batchSize).toFixed(7))}`);
    }

    // await nrx.train(trainX, trainY, 'binary_cross_entropy', 10000, 12); // commented out to demonstrate custom training loop

    // predict
    const predictions = await model.predict(testX);

    console.log(predictions);
})();
```

_Note: When writing custom training loops, certain plugins like visualizer plugins won't work yet._

## Saving, loading, popping and adding new layers for transfer learning

Saving models is very straightforward. 

```JavaScript
const {Neurex, Layers} = require('neurex');

(async () => {
        
    const nrx = new Neurex();

    // ... data preprocessing, layer stacking, configurations, train()

    await nrx.saveModel()
})()
```

Your model will be saved in a binary file which can be use later on.

_Note: `nrx` (or neurex) models are exclusive model file format in `Neurex` only._

To load `.nrx` models, you can use `loadSavedModel()`. This will load and recontruct your trained model

```Javascript
const { Neurex, Layers } = require('neurex');

(async () => {
    const nrx = new Neurex();
    const layer = new Layers();

    await nrx.loadSavedModel("model.nrx", {
        freezeWeights: true // freeze all trained parameters on all trainable layers
    });

    nrx.modelSummary(); // prints the model summary
})();

```

To remove and add a new layer, use `pop()` and `add_layer()`. These methods are essentials if you do `transfer learning`

```Javascript
const { Neurex, Layers } = require('neurex');

(async () => {
    const nrx = new Neurex();
    const layer = new Layers();

    await nrx.loadSavedModel("model.nrx", {
        freezeWeights: true // freeze all trained parameters on all trainable layers
    });
    
    nrx.pop(); 

    // calling more pop() will remove every last layer
    // nrx.pop(); 
    // nrx.pop(); 
    // nrx.pop(); 
    nrx.add_layer(layer.connectedLayer(3,'softmax')) // append a new layer with untrained parameters

    nrx.modelSummary(); // prints the model summary
})();
```

You can now also export trained `nrx` models to ONNX to use it on any environment that supports ONNX runtime. This can be done easily using the `export_to_ONNX()` method in `Neurex`.

```JavaScript
nrx.export_to_ONNX("model"); // this will be saved as model.onnx
```

_Note: this is yet an experimental proof-of-concept showing that it is possible to export to ONNX. This **SHOULD NOT** be a replacement for the native neurex (`.nrx`) model as there are no method or functions yet to map back trained models from ONNX to Neurex model internal semantics._

## Use built-in templates

Want to train a model immediately? The `templates` module offers curated templates you can use which you can drop in to the `sequentialBuild()` method.

```Javascript

const { Neurex, Layers, templates, backend } = require('neurex');

backend.setComputeBackend("opencl");

(() => {
    const nrx = new Neurex();
    const layer = new Layers();

    nrx.sequentialBuild([
        layer.inputShape({features: 2}),
        // drop in a connected network having 3 hidden layers, 5 neurons each
        templates.simpleNeuralNetwork(),
        layer.connectedLayer(1, 'sigmoid')
    ])
})();
``` 

```Javascript
const { Neurex, Layers, templates, backend } = require('neurex');

backend.setComputeBackend("cpu");

(() => {
    const nrx = new Neurex();
    const layer = new Layers();

    nrx.sequentialBuild([
        layer.inputShape({features: 2}),
        // drop in a convolutional network. If "isHeadless" parameter is set to true, the funnel-shape connected layer will be removed. Default is `false`
        templates.simpleCNN(isHeadless = true),
        layer.recurrentCell(18, 'tanh', true),
        layer.recurrentCell(18, 'tanh', true),
        layer.recurrentCell(18, 'tanh'),
        layer.connectedLayer(1, 'sigmoid')
    ])
})();
``` 


```Javascript
const { Neurex, Layers, templates, backend } = require('neurex');

backend.setComputeBackend("cpu");

(() => {
    const nrx = new Neurex();
    const layer = new Layers();

    nrx.sequentialBuild([
        layer.embeddingLayer(5000, 50, 10),
        templates.vanillaRNN(18, 'relu'),
        layer.connectedLayer(1, 'sigmoid')
    ])
})();
```

Learn more about neural network templates [here](https://neurex-documentation.vercel.app/javascript-nodejs#templates).

# Experiment and plug your own optimizer and learning rate scheduler (in Development)
Thanks to the updated core engine and flexible API, you can now write and plug your own optimizer and learning rate scheduler!

```Javascript
const { Neurex } = require('neurex');

function MyOptimizer() {
    return function AwesomeOptimizer(data) {
        // destructure to extract the data use for computation
        // tip: log the whole data object to know what the engine gives you for optimizing params
        const { params, grads, state: state = {}, lr } = data; 
        

        // your actual implementation...


        // ALWAYS RETURN UPDATED PARAM AND STATE
        return {
            params: params,
            state: state,
        };
    };
}

function CustomScheduler() {
    return function scheduler(data) {
        // destructure to extract the data use for computation
        // tip: log the whole data object to know what the engine gives you for calculating new learning rate
        const {current_epoch, learning_rate, previousEpochLoss } = data;

        // your actual implementation...

        // ALWAYS RETURN NEWLY CALCULATED LEARNING RATE
        return updated_learning_rate;
    }
}


(() => {
    const nrx = new Neurex();

    nrx.configure({
        optimizer: MyOptimizer(),
        lr_scheduler: CustomScheduler(),
        /* other configs */
    });
})();
```

# Use pluggable monitoring tools (in Development)
Use monitoring tool plugins to monitor training in real-time!

```JavaScript
const { Neurex, Layers, lossVisualizer, modelVisualizer, lossLandscapeVisualizer } = require('neurex');

(async () => {
    const nrx = new Neurex();
    const layer = new Layers();
    
    nrx.sequentialBuild([
        layer.inputShape({height: 28, width: 28, depth: 1}),
        ...templates.simpleCNN(), // conv [3, 3] stride = 1 "same" -> maxPool [2, 2] stride = 2 "valid" -> conv [3, 3] stride = 1 "same" -> maxPool [2, 2] stride = 2 "valid" -> dense: 128 -> 64 -> 32
        layer.connectedLayer(10, 'softmax')
    ]);

    nrx.configure({
        /* ... other configs */
        visualizerPlugins: [
            modelVisualizer(),
            lossVisualizer(),
            lossLandscapeVisualizer()
        ]
    })

    await nrx.train(X, Y, 'categorical_cross_entropy', 1000, 12);

})()
```

![Dashboard](https://res.cloudinary.com/ddgfmkjjm/image/upload/v1787725595/Screenshot_2026-08-06_115813_ksqvw9.png)
![Dashboard](https://res.cloudinary.com/ddgfmkjjm/image/upload/v1785989320/Screenshot_2026-08-06_115739_fcrzv4.png)
![Dashboard](https://res.cloudinary.com/ddgfmkjjm/image/upload/v1785989320/Screenshot_2026-08-06_115828_tjt5zi.png)

# Test the Experimental Upcoming Updates 🔥
If you'd like to try the upcoming major updates before it is officially released on NPM, you can install the latest development version directly from GitHub.

## Install from GitHub

```bash
npm install git+https://github.com/KarkAngelo114/Neurex.git
```

## Notes

* APIs may change without notice
* Some features may be incomplete
* Documentation may lag behind implementation
* Expect frequent updates and fixes

This is mainly intended for:

* early adopters
* contributors
* testers
* developers who want access to the newest features

Feedback and bug reports are highly appreciated 🙌
