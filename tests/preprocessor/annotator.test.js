/**
 * Public `Annotator` coverage.
 *
 * The config/init surface is tested directly. The end-to-end image
 * classification path currently depends on `Neurex.get_task_type()`, which is
 * not implemented by the core class (see TEST_REPORT.txt), so that test
 * documents the current rejection rather than a working workflow.
 */

const fs = require('fs');
const os = require('os');
const path = require('path');

const nrx = require('../../index.js');
const { Annotator, Neurex, Layers } = nrx;
const { silenceConsole } = require('../helpers/testUtils');

describe('Annotator.configure()', () => {
    test('stores every documented option', () => {
        const annotator = new Annotator();
        annotator.configure({
            model_path: 'model.nrx',
            target_directory_path: 'images',
            classes: ['cat', 'dog'],
            CSV_file_name: 'labels.csv'
        });

        expect(annotator.model_path).toBe('model.nrx');
        expect(annotator.target_directory_path).toBe('images');
        expect(annotator.classes).toEqual(['cat', 'dog']);
        expect(annotator.CSV_file_name).toBe('labels.csv');
    });
});

describe('Annotator.init()', () => {
    test('throws when no model path was configured', () => {
        const restore = silenceConsole();

        try {
            expect(() => new Annotator().init()).toThrow(/No loaded model yet/);
        } finally {
            restore();
        }
    });

    test('loads a saved model into its internal Neurex instance', async () => {
        const restore = silenceConsole();
        const previousCwd = process.cwd();
        const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'neurex-annotator-'));

        try {
            process.chdir(tempDir);

            const model = new Neurex();
            const layer = new Layers();
            model.sequentialBuild([
                layer.inputShape({ features: 4 }),
                layer.connectedLayer(2, 'softmax')
            ]);
            model.saveModel('annotator-model');

            const annotator = new Annotator();
            annotator.configure({ model_path: 'annotator-model.nrx' });
            annotator.init();

            expect(annotator.neurex_instance).toBeInstanceOf(Neurex);
            expect(annotator.neurex_instance.num_layers).toBe(1);
        } finally {
            process.chdir(previousCwd);
            fs.rmSync(tempDir, { recursive: true, force: true });
            restore();
        }
    });
});

describe('Annotator classification methods', () => {
    test('imageClassifier() currently rejects because Neurex.get_task_type() is missing', async () => {
        const restore = silenceConsole();
        const previousCwd = process.cwd();
        const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'neurex-annotator-'));

        try {
            process.chdir(tempDir);

            const model = new Neurex();
            const layer = new Layers();
            model.sequentialBuild([
                layer.inputShape({ features: 4 }),
                layer.connectedLayer(2, 'softmax')
            ]);
            model.saveModel('annotator-model');

            const annotator = new Annotator();
            annotator.configure({ model_path: 'annotator-model.nrx', target_directory_path: tempDir });
            annotator.init();

            await expect(annotator.imageClassifier()).rejects.toThrow(TypeError);
        } finally {
            process.chdir(previousCwd);
            fs.rmSync(tempDir, { recursive: true, force: true });
            restore();
        }
    });

    test('image_classify() rejects when classification was never prepared', async () => {
        const restore = silenceConsole();

        try {
            await expect(new Annotator().image_classify()).rejects.toThrow();
        } finally {
            restore();
        }
    });
});
