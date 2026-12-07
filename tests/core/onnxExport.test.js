/**
 * Public `Neurex.export_to_ONNX()` coverage: supported dense export and the
 * documented rejection for layers without an ONNX translator.
 */

const fs = require('fs');
const path = require('path');

const nrx = require('../../index.js');
const { Neurex, Layers } = nrx;
const { inTempDir, silenceConsole } = require('../helpers/testUtils');

describe('export_to_ONNX()', () => {
    test('writes a .onnx file for a supported dense model', async () => {
        await inTempDir(async (dir) => {
            const restore = silenceConsole();

            try {
                const layer = new Layers();
                const model = new Neurex();

                model.sequentialBuild([
                    layer.inputShape({ features: 3 }),
                    layer.connectedLayer(4, 'relu'),
                    layer.connectedLayer(2, 'softmax')
                ]);
                model.configure({});

                await model.export_to_ONNX('dense-model');

                const onnxPath = path.join(dir, 'dense-model.onnx');
                expect(fs.existsSync(onnxPath)).toBe(true);
                expect(fs.statSync(onnxPath).size).toBeGreaterThan(0);
            } finally {
                restore();
            }
        });
    });

    test('rejects when the model contains a layer without an ONNX translator', async () => {
        await inTempDir(async () => {
            const restore = silenceConsole();

            try {
                const layer = new Layers();
                const model = new Neurex();

                model.sequentialBuild([
                    layer.inputShape({ features: 6 }),
                    layer.recurrentCell(4, 'tanh', false),
                    layer.connectedLayer(2, 'softmax')
                ]);
                model.configure({});

                await expect(model.export_to_ONNX('rnn-model'))
                    .rejects.toThrow(/not supported yet/);
            } finally {
                restore();
            }
        });
    });

    test('rejects when the model has no layers', async () => {
        await expect(new Neurex().export_to_ONNX('empty')).rejects.toThrow(/no layers/);
    });
});
