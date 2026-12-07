/**
 * Public `Layers` factory and model-build coverage for every layer type
 * documented in index.d.ts.
 */

const nrx = require('../../index.js');
const { Neurex, Layers } = nrx;
const { isFloat32Array, silenceConsole } = require('../helpers/testUtils');

const layer = new Layers();

/**
 * Builds a model and initializes the native bindings, matching the documented
 * sequentialBuild() workflow.
 * @param {Array<Object>} stack layer configurations
 * @returns {Neurex}
 */
function buildModel(stack) {
    const model = new Neurex();
    model.sequentialBuild(stack);
    model.configure({});
    return model;
}

describe('Layers.inputShape()', () => {
    test('accepts a feature count', () => {
        const input = layer.inputShape({ features: 4 });
        expect(input.layer_name).toBe('Input Layer');
        expect(input.layer_size).toBe(4);
        expect(input.input_shape).toEqual([1, 1, 4, 1]);
    });

    test('accepts a feature size and sequence length', () => {
        const input = layer.inputShape({ featureSize: 4, sequenceLength: 6 });
        expect(input.layer_size).toBe(24);
        expect(input.input_shape).toEqual([1, 1, 4, 6]);
    });

    test('accepts height, width and depth', () => {
        const input = layer.inputShape({ height: 8, width: 8, depth: 3 });
        expect(input.layer_size).toBe(192);
        expect(input.input_shape).toEqual([8, 8, 3]);
    });
});

describe('Layers factory return values', () => {
    test('reshape() returns a non-parametric Reshape layer', () => {
        const reshape = layer.reshape([2, 2, 1]);
        expect(reshape.layer_name).toBe('Reshape');
        expect(reshape.targetShape).toEqual([2, 2, 1]);
        expect(reshape.isParametric).toBe(false);
        expect(typeof reshape.feedforward).toBe('function');
    });

    test('reshape() rejects non-positive dimensions', () => {
        expect(() => layer.reshape([0, 2, 1])).toThrow();
    });

    test('embeddingLayer() stores vocabulary, dimension and sequence length', () => {
        const embedding = layer.embeddingLayer(50, 8, 6);
        expect(embedding.layer_name).toBe('Embedding Layer');
        expect(embedding.vocabSize).toBe(50);
        expect(embedding.embeddingDim).toBe(8);
        expect(embedding.maxSequenceLength).toBe(6);
        expect(embedding.useBias).toBe(false);
    });

    test('embeddingLayer() rejects non-positive values', () => {
        expect(() => layer.embeddingLayer(0, 8, 6)).toThrow();
    });

    test('sinusoidalEncoding() returns a non-parametric sequential layer', () => {
        const encoding = layer.sinusoidalEncoding();
        expect(encoding.layer_name).toBe('Sinusoidal Encoding');
        expect(encoding.isParametric).toBe(false);
    });

    test('connectedLayer() supports every documented activation', () => {
        for (const activation of ['sigmoid', 'relu', 'tanh', 'linear', 'softmax']) {
            const connected = layer.connectedLayer(4, activation);
            expect(connected.activation_function.name.toLowerCase()).toContain(activation);
            expect(typeof connected.derivative_activation_function).toBe('function');
        }
    });

    test('convolutionalLayer() normalizes padding and keeps its options', () => {
        const conv = layer.convolutionalLayer(8, 2, [3, 3], 'relu', 'SAME', false);
        expect(conv.layer_name).toBe('Convolutional Layer');
        expect(conv.filters).toBe(8);
        expect(conv.strides).toBe(2);
        expect(conv.kernel_size).toEqual([3, 3]);
        expect(conv.padding).toBe('same');
        expect(conv.useBias).toBe(false);
    });

    test('convolutionalLayer() rejects invalid arguments', () => {
        expect(() => layer.convolutionalLayer(0)).toThrow();
        expect(() => layer.convolutionalLayer(2, 0)).toThrow();
        expect(() => layer.convolutionalLayer(2, 1, [0, 3])).toThrow();
        expect(() => layer.convolutionalLayer(2, 1, [3, 3], 'relu', 'full')).toThrow();
    });

    test('maxPooling() returns spatial pooling config', () => {
        const pool = layer.maxPooling([2, 2], 2, 'valid');
        expect(pool.layer_name).toBe('Max Pooling');
        expect(pool.poolSize).toEqual([2, 2]);
        expect(pool.strides).toBe(2);
        expect(pool.padding).toBe('valid');
    });

    test('maxPooling() rejects invalid arguments', () => {
        expect(() => layer.maxPooling([0, 2])).toThrow();
        expect(() => layer.maxPooling([2, 2], 0)).toThrow();
        expect(() => layer.maxPooling([2, 2], 2, 'full')).toThrow();
    });

    test('recurrentCell() stores units and sequence behavior', () => {
        const rnn = layer.recurrentCell(16, 'tanh', true, false);
        expect(rnn.layer_name).toBe('Recurrent Cell');
        expect(rnn.units).toBe(16);
        expect(rnn.return_sequence).toBe(true);
        expect(rnn.useBias).toBe(false);
    });

    test('recurrentCell() rejects an unsupported activation', () => {
        expect(() => layer.recurrentCell(4, 'swish')).toThrow();
    });

    test('transConvLayer() returns a Trans Convolution config', () => {
        const transConv = layer.transConvLayer(4, 2, [3, 3], 'relu', 'valid');
        expect(transConv.layer_name).toBe('Trans Convolution');
        expect(transConv.filters).toBe(4);
        expect(transConv.strides).toBe(2);
        expect(transConv.padding).toBe('valid');
    });

    test('transConvLayer() rejects invalid arguments', () => {
        expect(() => layer.transConvLayer(0)).toThrow();
        expect(() => layer.transConvLayer(1, 1, [3, 3], 'relu', 'full')).toThrow();
    });

    test('simpleAttention() stores masking and bias options', () => {
        const attention = layer.simpleAttention(true, false);
        expect(attention.layer_name).toBe('Simple Attention');
        expect(attention.useCausalMasking).toBe(true);
        expect(attention.useBias).toBe(false);
    });

    test('multiHeadAttention() stores its head count', () => {
        const attention = layer.multiHeadAttention(4, true, false);
        expect(attention.layer_name).toBe('Multi Head Attention');
        expect(attention.numHeads).toBe(4);
        expect(attention.useCausalMasking).toBe(true);
        expect(attention.useBias).toBe(false);
    });

    test('multiHeadAttention() rejects a non-positive head count', () => {
        expect(() => layer.multiHeadAttention(0)).toThrow();
    });

    test('layerNorm() stores epsilon', () => {
        const norm = layer.layerNorm(1e-3);
        expect(norm.layer_name).toBe('Layer Normalization');
        expect(norm.eps).toBe(1e-3);
    });

    test('residualStart()/residualEnd() are non-parametric markers', () => {
        expect(layer.residualStart().endConnection).toBe(false);
        expect(layer.residualEnd().endConnection).toBe(true);
        expect(layer.residualStart().isParametric).toBe(false);
    });
});

describe('model builds for every layer type', () => {
    test('convolution, pooling and reshape stack builds and runs', () => {
        const restore = silenceConsole();

        try {
            const model = buildModel([
                layer.inputShape({ features: 8 }),
                layer.connectedLayer(8, 'relu'),
                layer.reshape([2, 2, 2]),
                layer.convolutionalLayer(3, 1, [3, 3], 'relu', 'same'),
                layer.maxPooling([2, 2], 2, 'valid'),
                layer.reshape('flatten'),
                layer.connectedLayer(2, 'softmax')
            ]);

            expect(model.num_layers).toBe(6);
            expect(model.layers[2].outputShape).toEqual([2, 2, 3]);

            const { predictions } = model.feedforward(new Float32Array(8).fill(0.5));
            expect(predictions.length).toBe(2);
        } finally {
            restore();
        }
    });

    test('embedding + sinusoidal encoding + simple attention builds and runs', () => {
        const restore = silenceConsole();

        try {
            const model = buildModel([
                layer.embeddingLayer(20, 4, 3),
                layer.sinusoidalEncoding(),
                layer.simpleAttention(),
                layer.connectedLayer(2, 'softmax')
            ]);

            expect(model.getInputSize()).toBe(3);
            expect(model.getTensorShape()).toEqual([1, 1, 3]);

            const { predictions } = model.feedforward(new Float32Array([1, 2, 3]));
            expect(predictions.length).toBe(2);
            expect(isFloat32Array(predictions)).toBe(true);
        } finally {
            restore();
        }
    });

    test('multi-head attention builds and runs after an embedding layer', () => {
        const restore = silenceConsole();

        try {
            const model = buildModel([
                layer.embeddingLayer(20, 4, 2),
                layer.multiHeadAttention(2, true, false),
                layer.connectedLayer(2, 'softmax')
            ]);

            expect(model.layers[1].numHeads).toBe(2);
            const { predictions } = model.feedforward(new Float32Array([1, 2]));
            expect(predictions.length).toBe(2);
        } finally {
            restore();
        }
    });

    test('recurrent cells build and run a sequence', () => {
        const restore = silenceConsole();

        try {
            const model = buildModel([
                layer.inputShape({ featureSize: 3, sequenceLength: 4 }),
                layer.recurrentCell(5, 'tanh', true),
                layer.recurrentCell(5, 'tanh', false),
                layer.connectedLayer(2, 'softmax')
            ]);

            expect(model.getInputSize()).toBe(12);
            const { predictions } = model.feedforward(new Float32Array(12).fill(0.25));
            expect(predictions.length).toBe(2);
        } finally {
            restore();
        }
    });

    test('transposed convolution + pooling builds and runs', () => {
        const restore = silenceConsole();

        try {
            const model = buildModel([
                layer.inputShape({ height: 4, width: 4, depth: 1 }),
                layer.transConvLayer(2, 2, [3, 3], 'relu', 'same'),
                layer.maxPooling([2, 2], 2, 'valid'),
                layer.reshape('flatten'),
                layer.connectedLayer(2, 'softmax')
            ]);

            expect(model.layers[0].outputShape).toEqual([8, 8, 2]);

            const { predictions } = model.feedforward(new Float32Array(16).fill(0.5));
            expect(predictions.length).toBe(2);
        } finally {
            restore();
        }
    });

    test('residual block builds and runs', () => {
        const restore = silenceConsole();

        try {
            const model = buildModel([
                layer.inputShape({ features: 4 }),
                layer.residualStart(),
                layer.connectedLayer(4, 'relu'),
                layer.residualEnd(),
                layer.layerNorm(),
                layer.connectedLayer(2, 'softmax')
            ]);

            const { predictions } = model.feedforward(new Float32Array([0.1, 0.2, 0.3, 0.4]));
            expect(predictions.length).toBe(2);
        } finally {
            restore();
        }
    });
});
