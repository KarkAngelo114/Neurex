/**
 * Public `templates` namespace. Templates return plain arrays of layer
 * configurations, so most checks are structural; the shorter ones are also
 * built into real models to prove they plug into sequentialBuild().
 */

const nrx = require('../../index.js');
const { Neurex, Layers } = nrx;
const { silenceConsole } = require('../helpers/testUtils');

const templates = nrx.templates;

describe('template shapes', () => {
    test('simpleNeuralNetwork() returns three connected layers', () => {
        const layers = templates.simpleNeuralNetwork();

        expect(layers).toHaveLength(3);
        expect(layers.every((layer) => layer.layer_name === 'Connected Layer')).toBe(true);
        expect(layers.every((layer) => layer.layer_size === 5)).toBe(true);
    });

    test('simpleCNN() returns four extractor layers, a flatten reshape and three dense layers', () => {
        const full = templates.simpleCNN();
        const headless = templates.simpleCNN(true);

        expect(full).toHaveLength(8);
        expect(headless).toHaveLength(4);
        expect(full.filter((layer) => layer.layer_name === 'Convolutional Layer')).toHaveLength(2);
        expect(full.filter((layer) => layer.layer_name === 'Max Pooling')).toHaveLength(2);
        expect(full.filter((layer) => layer.layer_name === 'Reshape')).toHaveLength(1);
    });

    test('VGG16() returns the expected 20-layer configuration', () => {
        const layers = templates.VGG16();

        expect(layers).toHaveLength(20);
        expect(layers.filter((layer) => layer.layer_name === 'Convolutional Layer')).toHaveLength(13);
        expect(layers.filter((layer) => layer.layer_name === 'Max Pooling')).toHaveLength(5);
    });

    test('vanillaRNN() returns three recurrent cells', () => {
        const layers = templates.vanillaRNN(16, 'relu');

        expect(layers).toHaveLength(3);
        expect(layers.every((layer) => layer.layer_name === 'Recurrent Cell')).toBe(true);
        expect(layers[0].units).toBe(16);
        expect(layers[0].return_sequence).toBe(true);
        expect(layers[2].return_sequence).toBe(false);
    });

    test('GPT_Block() returns an attention/residual/norm block', () => {
        const withReshape = templates.GPT_Block(4, 3, 2);
        const withoutReshape = templates.GPT_Block(4, 3, 2, false);

        expect(withReshape).toHaveLength(10);
        expect(withoutReshape).toHaveLength(9);
        expect(withReshape.at(-1).layer_name).toBe('Reshape');
        expect(withReshape.filter((layer) => layer.layer_name === 'Multi Head Attention')).toHaveLength(1);
        expect(withReshape.filter((layer) => layer.layer_name === 'Residual Start')).toHaveLength(2);
    });

    test('GPT_Block() rejects invalid dimensions', () => {
        expect(() => templates.GPT_Block(0, 3, 2)).toThrow();
        expect(() => templates.GPT_Block(4, -1, 2)).toThrow();
        expect(() => templates.GPT_Block(4, 3, 0)).toThrow();
    });

    test('LiteNet() exists internally but is not exported from the package root', () => {
        // index.d.ts declares templates.LiteNet(); index.js omits it. Logged
        // as an API-surface defect in TEST_REPORT.txt.
        const internalTemplates = require('../../applications/templates');

        expect(typeof internalTemplates.LiteNet).toBe('function');
        expect(templates.LiteNet).toBeUndefined();
    });
});

describe('templates in sequentialBuild()', () => {
    test('simpleNeuralNetwork() can be built and used for prediction', () => {
        const restore = silenceConsole();

        try {
            const layer = new Layers();
            const model = new Neurex();

            model.sequentialBuild([
                layer.inputShape({ features: 3 }),
                templates.simpleNeuralNetwork(),
                layer.connectedLayer(2, 'softmax')
            ]);
            model.configure({});

            expect(model.num_layers).toBe(4);

            const { predictions } = model.feedforward(new Float32Array([0.1, 0.2, 0.3]));
            expect(predictions.length).toBe(2);
        } finally {
            restore();
        }
    });

    test('simpleCNN() can be built on a small image and used for prediction', () => {
        const restore = silenceConsole();

        try {
            const layer = new Layers();
            const model = new Neurex();

            model.sequentialBuild([
                layer.inputShape({ height: 8, width: 8, depth: 1 }),
                templates.simpleCNN(true),
                layer.reshape('flatten'),
                layer.connectedLayer(2, 'softmax')
            ]);
            model.configure({});

            const { predictions } = model.feedforward(new Float32Array(64).fill(0.5));
            expect(predictions.length).toBe(2);
        } finally {
            restore();
        }
    });
});
