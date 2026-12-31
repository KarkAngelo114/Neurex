/**
 * Basic smoke tests for Neurex's main public API.
 *
 * Scope: the classes/methods shown in README.md (build, summary, configure,
 * feedforward/loss/backprop/update/zeroGrads, train, predict, save/load,
 * pop/add_layer). Not a numerical-correctness or performance suite.
 */

const fs = require('fs');
const os = require('os');
const path = require('path');

const nrx = require('../../index.js');
const { Neurex, Layers, losses, optimizers } = nrx;

// Small 3 -> 5 -> 2 MLP used by most tests.
function buildMLP() {
    const model = new Neurex();
    const layer = new Layers();

    model.sequentialBuild([
        layer.inputShape({ features: 3 }),
        layer.connectedLayer(5, 'relu'),
        layer.connectedLayer(2, 'softmax')
    ]);

    // Initializes the compute bindings so these tests do not depend on another
    // test having called configure()/setParams() first.
    model.configure({});

    return { model, layer };
}

// Native ops return Float32Arrays created outside Jest's VM realm, so
// `instanceof` is unreliable here; the internal brand check is not.
function isFloat32Array(value) {
    return Object.prototype.toString.call(value) === '[object Float32Array]';
}

// Keep the noisy training/model summary output out of the Jest report.
function silenceConsole() {
    const spies = [
        jest.spyOn(console, 'log').mockImplementation(() => {}),
        jest.spyOn(console, 'warn').mockImplementation(() => {}),
        jest.spyOn(process.stdout, 'write').mockImplementation(() => true)
    ];
    return () => spies.forEach((spy) => spy.mockRestore());
}

describe('public namespace', () => {
    test('exports the documented constructors and modules', () => {
        expect(typeof nrx.Neurex).toBe('function');
        expect(typeof nrx.Layers).toBe('function');
        expect(typeof nrx.losses.BinaryCrossEntropy).toBe('function');
        expect(typeof nrx.optimizers.SGD).toBe('function');
        expect(typeof nrx.backend.setComputeBackend).toBe('function');
    });
});

describe('Layers factory', () => {
    const layer = new Layers();

    test('inputShape() returns an Input Layer with the expected shape', () => {
        const input = layer.inputShape({ features: 3 });
        expect(input.layer_name).toBe('Input Layer');
        expect(input.layer_size).toBe(3);
        expect(input.input_shape).toEqual([1, 1, 3, 1]);
    });

    test('connectedLayer() returns a configured layer with all five hooks', () => {
        const connected = layer.connectedLayer(7, 'tanh', false);
        expect(connected.layer_name).toBe('Connected Layer');
        expect(connected.layer_size).toBe(7);
        expect(connected.activation_function.name.toLowerCase()).toContain('tanh');
        expect(connected.useBias).toBe(false);

        for (const hook of ['initParams', 'feedforward', 'projectDeltaBackward', 'applyDerivativeAndComputeGradients']) {
            expect(typeof connected[hook]).toBe('function');
        }
    });

    test('connectedLayer() rejects an unsupported activation', () => {
        expect(() => layer.connectedLayer(3, 'not-an-activation')).toThrow();
    });

    test('connectedLayer() rejects a non-positive layer size', () => {
        expect(() => layer.connectedLayer(0)).toThrow();
    });
});

describe('sequentialBuild()', () => {
    test('strips the input layer and initializes parameters', () => {
        const { model } = buildMLP();

        expect(model.num_layers).toBe(2);
        expect(model.input_size).toBe(3);
        expect(model.input_shape).toEqual([1, 1, 3, 1]);
        expect(model.hasBuilt).toBe(true);
        expect(typeof model.modelID).toBe('string');

        const [hidden, output] = model.layers;
        expect(isFloat32Array(hidden.weights)).toBe(true);
        expect(hidden.weights.length).toBe(3 * 5);
        expect(hidden.biases.length).toBe(5);
        expect(output.weights.length).toBe(5 * 2);
        expect(output.outputShape).toEqual([1, 1, 2]);
    });

    test('exposes input metadata through getTensorShape()/getInputSize()', () => {
        const { model } = buildMLP();
        expect(model.getTensorShape()).toEqual([1, 1, 3, 1]);
        expect(model.getInputSize()).toBe(3);
    });

    test('throws when no layers are supplied', () => {
        expect(() => new Neurex().sequentialBuild([])).toThrow();
    });

    test('does not rebuild when layers already exist', () => {
        const { model } = buildMLP();
        model.sequentialBuild([new Layers().connectedLayer(4)]);
        expect(model.num_layers).toBe(2);
    });
});

describe('configure()', () => {
    test('stores learning rate, optimizer and scheduler', () => {
        const model = new Neurex();
        const optimizer = optimizers.Adam();
        const scheduler = (data) => data.learning_rate;

        model.configure({ learning_rate: 0.05, optimizer, lr_scheduler: scheduler });

        expect(model.learning_rate).toBe(0.05);
        expect(model.initial_learning_rate).toBe(0.05);
        expect(model.optimizer).toBe(optimizer);
        expect(model.lr_scheduler).toBe(scheduler);
        expect(model.hasInitializedNativeBindings).toBe(true);
    });
});

describe('manual training primitives', () => {
    test('feedforward() returns predictions, activations and z values', () => {
        const { model } = buildMLP();
        const result = model.feedforward(new Float32Array([0.2, 0.5, 0.1]));

        expect(isFloat32Array(result.predictions)).toBe(true);
        expect(result.predictions.length).toBe(2);
        expect(result.activations.length).toBe(model.num_layers + 1);
        expect(result.zs.length).toBe(model.num_layers);
    });

    test('calculateLoss() returns a finite loss and an output delta', () => {
        const { model } = buildMLP();
        const { predictions } = model.feedforward(new Float32Array([0.2, 0.5, 0.1]));

        const result = model.calculateLoss({
            loss: losses.BinaryCrossEntropy(),
            predictions,
            actuals: new Float32Array([0, 1])
        });

        expect(Number.isFinite(result.loss)).toBe(true);
        expect(isFloat32Array(result.outputLayerDelta)).toBe(true);
        expect(result.outputLayerDelta.length).toBe(2);
    });

    test('calculateLoss() marks ignored sparse targets to skip optimizer updates', () => {
        const { model } = buildMLP();
        const { predictions } = model.feedforward(new Float32Array([0.2, 0.5, 0.1]));

        const result = model.calculateLoss({
            loss: losses.SparseCategoricalCrossEntropy([100]),
            predictions,
            actuals: [100]
        });

        expect(result.loss).toBe(0);
        expect(result.skipUpdate).toBe(true);
        expect(Array.from(result.outputLayerDelta)).toEqual([0, 0]);
    });

    test('calculateLoss() rejects a non-object loss config', () => {
        const { model } = buildMLP();
        const { predictions } = model.feedforward(new Float32Array([0.2, 0.5, 0.1]));

        expect(() => model.calculateLoss({
            loss: 'binary_cross_entropy',
            predictions,
            actuals: new Float32Array([0, 1])
        })).toThrow();
    });

    test('backpropagation() accumulates gradients and updateParams() changes weights', () => {
        const { model } = buildMLP();
        const { predictions } = model.feedforward(new Float32Array([0.2, 0.5, 0.1]));
        model.calculateLoss({ loss: losses.BinaryCrossEntropy(), predictions, actuals: new Float32Array([1, 0]) });
        model.backpropagation();

        const hidden = model.layers[0];
        expect(isFloat32Array(hidden.weightGrads)).toBe(true);
        expect(hidden.weightGrads.some((value) => value !== 0)).toBe(true);

        const before = Float32Array.from(hidden.weights);
        model.updateParams({ batchSize: 1 });
        expect(Array.from(hidden.weights)).not.toEqual(Array.from(before));
    });

    test('zeroGrads() resets accumulated gradients', () => {
        const { model } = buildMLP();
        const { predictions } = model.feedforward(new Float32Array([0.2, 0.5, 0.1]));
        model.calculateLoss({ loss: losses.BinaryCrossEntropy(), predictions, actuals: new Float32Array([1, 0]) });
        model.backpropagation();

        model.zeroGrads();

        for (const layer of model.layers) {
            expect(layer.weightGrads.every((value) => value === 0)).toBe(true);
        }
    });

    test('setParams() completes without throwing', () => {
        const restore = silenceConsole();

        try {
            const { model } = buildMLP();
            expect(() => model.setParams()).not.toThrow();
        } finally {
            restore();
        }
    });
});

describe('train()', () => {
    test('only dispatches accuracy for classification metrics', async () => {
        const restore = silenceConsole();
        const setTimeoutSpy = jest.spyOn(global, 'setTimeout').mockImplementation((callback) => {
            callback();
            return 0;
        });

        try {
            const runWithMetric = async (metric) => {
                const { model } = buildMLP();
                const visualize = jest.fn();
                model.visualizers = [{
                    initialize: jest.fn(),
                    visualize,
                    abort: jest.fn()
                }];

                await model.train([[0.2, 0.5, 0.1]], [[1, 0]], {
                    loss: losses.CategoricalCrossEntropy(),
                    epoch: 1,
                    metrics: [metric]
                });

                return visualize.mock.calls.map(([payload]) => payload);
            };

            const regressionPayloads = await runWithMetric(nrx.metrics.mse());
            expect(regressionPayloads).toHaveLength(2);
            expect(regressionPayloads[0]).not.toHaveProperty('accuracy');
            expect(regressionPayloads[1]).not.toHaveProperty('accuracy');

            const accuracyPayloads = await runWithMetric(nrx.metrics.CategoricalAccuracy());
            expect(accuracyPayloads).toHaveLength(2);
            expect(accuracyPayloads[0].accuracy).toBe(0);
            expect(accuracyPayloads[1].accuracy).toEqual(expect.any(Number));
        } finally {
            setTimeoutSpy.mockRestore();
            restore();
        }
    });

    test('does not update parameters for a batch containing only ignored sparse targets', async () => {
        const restore = silenceConsole();

        try {
            const { model } = buildMLP();
            const before = Float32Array.from(model.layers[0].weights);
            const updateParams = jest.spyOn(model, 'updateParams');

            await model.train(
                [[0.2, 0.5, 0.1]],
                [[100]],
                { loss: losses.SparseCategoricalCrossEntropy([100]), epoch: 1 }
            );

            expect(updateParams).not.toHaveBeenCalled();
            expect(Array.from(model.layers[0].weights)).toEqual(Array.from(before));
        } finally {
            restore();
        }
    });

    test('runs a short training loop and learns a monotonic relationship', async () => {
        const restore = silenceConsole();

        try {
            // Sigmoid output keeps predictions in [0, 1]; a 1-feature regression
            // signal is enough to check that parameters move in the right direction.
            const model = new Neurex();
            const layer = new Layers();

            model.sequentialBuild([
                layer.inputShape({ features: 1 }),
                layer.connectedLayer(4, 'relu'),
                layer.connectedLayer(1, 'sigmoid')
            ]);

            model.configure({ optimizer: optimizers.SGD(), learning_rate: 0.1 });

            const before = Float32Array.from(model.layers[0].weights);

            await model.train([[0], [0.25], [0.75], [1]], [[0], [0], [1], [1]], {
                loss: losses.BinaryCrossEntropy(),
                epoch: 60,
                batchSize: 2,
                shuffle: false
            });

            expect(Array.from(model.layers[0].weights)).not.toEqual(Array.from(before));

            const predictions = await model.predict([[0], [1]]);
            expect(Number.isFinite(predictions[0][0])).toBe(true);
            expect(predictions[0][0]).toBeGreaterThanOrEqual(0);
            expect(predictions[1][0]).toBeLessThanOrEqual(1);
            // The learned function should rank the larger input higher.
            expect(predictions[1][0]).toBeGreaterThan(predictions[0][0]);
        } finally {
            restore();
        }
    });
});

describe('predict()', () => {
    test('returns one Float32Array per input sample', async () => {
        const restore = silenceConsole();

        try {
            const { model } = buildMLP();
            const predictions = await model.predict([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]);

            expect(predictions).toHaveLength(2);
            expect(isFloat32Array(predictions[0])).toBe(true);
            expect(predictions[0].length).toBe(2);
        } finally {
            restore();
        }
    });

    test('throws on an input shape mismatch', async () => {
        const restore = silenceConsole();

        try {
            const { model } = buildMLP();
            await expect(model.predict([[1, 2]])).rejects.toThrow('ERR_SHAPE_MISMATCH');
        } finally {
            restore();
        }
    });
});

describe('modelSummary()', () => {
    test('prints a summary for a built model', () => {
        const restore = silenceConsole();
        const logSpy = console.log;

        try {
            const { model } = buildMLP();
            expect(() => model.modelSummary()).not.toThrow();

            const printed = logSpy.mock.calls.map((call) => call.join(' '));
            expect(printed.some((line) => line.includes('Model Summary'))).toBe(true);
        } finally {
            restore();
        }
    });

    test('throws when there is no model', () => {
        const restore = silenceConsole();

        try {
            expect(() => new Neurex().modelSummary()).toThrow();
        } finally {
            restore();
        }
    });
});

describe('saveModel()/loadSavedModel()', () => {
    let tempDir;
    let originalCwd;

    beforeAll(() => {
        originalCwd = process.cwd();
        tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'neurex-test-'));
        process.chdir(tempDir);
    });

    afterAll(() => {
        process.chdir(originalCwd);
        fs.rmSync(tempDir, { recursive: true, force: true });
    });

    test('saves a NRX4 file and reloads it with matching weights', async () => {
        const restore = silenceConsole();

        try {
            const { model } = buildMLP();
            const originalWeights = Float32Array.from(model.layers[0].weights);

            model.saveModel('roundtrip');

            const savedPath = path.join(tempDir, 'roundtrip.nrx');
            expect(fs.existsSync(savedPath)).toBe(true);
            expect(fs.readFileSync(savedPath).slice(0, 4).toString('utf-8')).toBe('NRX4');

            const loaded = new Neurex();
            await loaded.loadSavedModel('roundtrip.nrx', { freezeWeights: true });

            expect(loaded.num_layers).toBe(2);
            expect(loaded.input_size).toBe(3);
            expect(loaded.layers[0].weights).toEqual(originalWeights);
            expect(loaded.layers[0].freezeWeights).toBe(true);
        } finally {
            restore();
        }
    });

    test('saves only parametric layers and preserves weights when biases are absent', async () => {
        const restore = silenceConsole();

        try {
            const model = new Neurex();
            const layer = new Layers();

            model.sequentialBuild([
                layer.inputShape({ features: 3 }),
                layer.connectedLayer(4, 'relu', false),
                layer.reshape([1, 1, 4]),
                layer.connectedLayer(2, 'softmax')
            ]);
            model.configure({});

            const originalWeights = model.layers
                .filter(layerData => layerData.isParametric)
                .map(layerData => Float32Array.from(layerData.weights));

            model.saveModel('parameter-layer-order');

            const loaded = new Neurex();
            await loaded.loadSavedModel('parameter-layer-order.nrx', { freezeWeights: true });

            const loadedParametricLayers = loaded.layers.filter(layerData => layerData.isParametric);
            expect(loadedParametricLayers).toHaveLength(2);
            expect(loadedParametricLayers[0].weights).toEqual(originalWeights[0]);
            expect(loadedParametricLayers[1].weights).toEqual(originalWeights[1]);
        } finally {
            restore();
        }
    });

    test('loadSavedModel accepts an absolute model path', async () => {
        const restore = silenceConsole();

        try {
            const { model } = buildMLP();
            model.saveModel('absolute-path');

            const loaded = new Neurex();
            await loaded.loadSavedModel(path.join(tempDir, 'absolute-path.nrx'), { freezeWeights: true });

            expect(loaded.num_layers).toBe(2);
        } finally {
            restore();
        }
    });

    test('loadSavedModel reports the resolved path when a model file is missing', async () => {
        const restore = silenceConsole();

        try {
            const missingPath = path.join(tempDir, 'missing-model.nrx');

            await expect(new Neurex().loadSavedModel(missingPath)).rejects.toThrow(
                `Model file not found: ${missingPath}`
            );
        } finally {
            restore();
        }
    });

    test('saveModel() stores miscellaneous data that get_miscellaneous_data() returns', async () => {
        const restore = silenceConsole();

        try {
            const { model } = buildMLP();
            const metadata = { author: 'test-suite', task: 'smoke' };

            model.saveModel('with-metadata', metadata);

            const loaded = new Neurex();
            await loaded.loadSavedModel('with-metadata.nrx');

            expect(loaded.get_miscellaneous_data()).toEqual(metadata);
        } finally {
            restore();
        }
    });
});

describe('pop()/add_layer()', () => {
    test('pop() removes the last layer and add_layer() appends a new one', () => {
        const restore = silenceConsole();

        try {
            const { model, layer } = buildMLP();

            model.pop();
            expect(model.num_layers).toBe(1);
            expect(model.layers).toHaveLength(1);

            model.add_layer(layer.connectedLayer(3, 'softmax'));
            expect(model.num_layers).toBe(2);
            expect(model.layers[model.layers.length - 1].layer_size).toBe(3);
        } finally {
            restore();
        }
    });

    test('pop() on an empty model throws', () => {
        expect(() => new Neurex().pop()).toThrow();
    });
});

describe('model config and metadata', () => {
    test('get_model_config() returns version, ids, shapes and layers', () => {
        const { model } = buildMLP();
        const config = model.get_model_config();

        expect(typeof config.neurex_version).toBe('string');
        expect(config.modelID).toBe(model.modelID);
        expect(config.input_shape).toEqual([1, 1, 3, 1]);
        expect(config.input_size).toBe(3);
        expect(config.output_shape).toEqual([1, 1, 2]);
        expect(config.output_size).toBe(2);
        expect(config.model).toBe(model.layers);
    });

    test('set_model_config() restores a model config on a new instance', () => {
        const restore = silenceConsole();

        try {
            const { model } = buildMLP();
            const config = model.get_model_config();

            const restored = new Neurex();
            restored.set_model_config(config);

            expect(restored.modelID).toBe(model.modelID);
            expect(restored.num_layers).toBe(2);
            expect(restored.getInputSize()).toBe(3);
            expect(restored.getTensorShape()).toEqual([1, 1, 3, 1]);

            const { predictions } = restored.feedforward(new Float32Array([0.1, 0.2, 0.3]));
            expect(predictions.length).toBe(2);
        } finally {
            restore();
        }
    });

    test('configure() rejects a negative checkpoint interval', () => {
        const restore = silenceConsole();

        try {
            expect(() => new Neurex().configure({ checkpoint_per_epoch: -1 })).toThrow();
        } finally {
            restore();
        }
    });
});

describe('releaseMem()', () => {
    test('releases model memory without throwing', () => {
        const restore = silenceConsole();

        try {
            const { model } = buildMLP();
            expect(() => model.releaseMem()).not.toThrow();
        } finally {
            restore();
        }
    });
});
