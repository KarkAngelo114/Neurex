/**
 * Public `optimizers` namespace: factories must return callable optimizers
 * that the training loop can use to update model parameters.
 */

const nrx = require('../../index.js');
const { Neurex, Layers, optimizers, losses } = nrx;
const { silenceConsole } = require('../helpers/testUtils');

/**
 * Builds a tiny dense network and produces one set of gradients for it.
 * @returns {Neurex}
 */
function buildModelWithGradients() {
    const model = new Neurex();
    const layer = new Layers();

    model.sequentialBuild([
        layer.inputShape({ features: 3 }),
        // tanh keeps every hidden unit's derivative non-zero, so this test
        // checks the optimizer rather than whether random ReLU units are dead.
        layer.connectedLayer(4, 'tanh'),
        layer.connectedLayer(2, 'softmax')
    ]);

    model.configure({});
    model.setParams();

    const { predictions } = model.feedforward(new Float32Array([0.2, 0.4, 0.6]));
    model.calculateLoss({
        loss: losses.CategoricalCrossEntropy(),
        predictions,
        actuals: [1, 0]
    });
    model.backpropagation();

    return model;
}

describe('optimizer factories', () => {
    test.each([
        ['SGD', () => optimizers.SGD(), 'SGD'],
        ['Adam', () => optimizers.Adam(), 'Adam'],
        ['RMSprop', () => optimizers.RMSprop(), 'RMSprop']
    ])('%s() returns a callable optimizer', (_label, factory, fnName) => {
        const optimizer = factory();

        expect(typeof optimizer).toBe('function');
        expect(optimizer.name).toBe(fnName);
    });

    test.each([
        ['SGD', () => optimizers.SGD()],
        ['Adam', () => optimizers.Adam()],
        ['RMSprop', () => optimizers.RMSprop()]
    ])('%s updates model weights through updateParams()', (_label, factory) => {
        const restore = silenceConsole();

        try {
            const model = buildModelWithGradients();
            const before = Float32Array.from(model.layers[0].weights);

            model.updateParams({ optimizer: factory(), learning_rate: 0.01, batchSize: 1 });

            expect(Array.from(model.layers[0].weights)).not.toEqual(Array.from(before));
        } finally {
            restore();
        }
    });
});

describe('optimizer validation', () => {
    test('SGD throws when weights and gradients differ in length', () => {
        const restore = silenceConsole();

        try {
            const optimizer = optimizers.SGD();
            const layerData = { weightGrads: new Float32Array(0), biasGrads: new Float32Array(0), useBias: false };

            expect(() => optimizer({
                weights: new Float32Array([1]),
                biases: new Float32Array(0),
                layerData,
                learning_rate: 0.1,
                batchSize: 1,
                modelID: 'test-model',
                layerID: 'test-layer'
            })).toThrow();
        } finally {
            restore();
        }
    });
});
