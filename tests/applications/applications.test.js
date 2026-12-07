/**
 * Public `applications` and `datasets` namespaces: model/visualizer factory
 * contracts and the MNIST fetcher (with `fetch` mocked so the suite is
 * offline-safe).
 */

const nrx = require('../../index.js');
const { isFloat32Array, silenceConsole } = require('../helpers/testUtils');

const { LiteVGGNet } = nrx.applications.models;
const { lossVisualizer, lossLandscapeVisualizer, modelVisualizer } = nrx.applications.visualizers;
const { mnist_digits } = nrx.datasets;

describe('applications.models', () => {
    test('LiteVGGNet() is exposed as an async factory', () => {
        expect(typeof LiteVGGNet).toBe('function');
        // Not invoked: it loads a hard-coded "./neurex/..." path and the core
        // loader calls process.exit(1) on failure, which would kill Jest.
        // Path defect logged in TEST_REPORT.txt.
    });
});

describe('applications.visualizers', () => {
    test.each([
        ['lossVisualizer', lossVisualizer],
        ['lossLandscapeVisualizer', lossLandscapeVisualizer],
        ['modelVisualizer', modelVisualizer]
    ])('%s() returns a plugin object with the documented hooks', (_name, factory) => {
        const plugin = factory();

        expect(plugin.type).toBe('visualizers');
        expect(typeof plugin.initialize).toBe('function');
        expect(typeof plugin.visualize).toBe('function');
        expect(typeof plugin.abort).toBe('function');
    });

    test('abort() before initialize() resolves without starting a server', async () => {
        await expect(lossVisualizer().abort()).resolves.toBeUndefined();
    });

    test('lossVisualizer() starts a worker server, accepts data and shuts down', async () => {
        const restore = silenceConsole();
        const plugin = lossVisualizer();

        try {
            await plugin.initialize();
            expect(() => plugin.visualize({ epoch: 1, loss: 0.5 })).not.toThrow();
            await plugin.abort();
        } finally {
            restore();
        }
    }, 30000);
});

describe('datasets.mnist_digits()', () => {
    afterEach(() => {
        jest.restoreAllMocks();
    });

    test('maps fetched records into Float32Array samples and labels', async () => {
        const restore = silenceConsole();

        try {
            jest.spyOn(global, 'fetch').mockResolvedValueOnce({
                status: 200,
                headers: { get: () => '32' },
                json: async () => [
                    { data: [0.1, 0.2], label: [1, 0] },
                    { data: [0.3, 0.4], label: [0, 1] }
                ]
            });

            const result = await mnist_digits();

            expect(result.dataset).toHaveLength(2);
            expect(isFloat32Array(result.dataset[0])).toBe(true);
            expect(Array.from(result.dataset[1])).toEqual([
                expect.closeTo(0.3, 6),
                expect.closeTo(0.4, 6)
            ]);
            expect(result.labels).toEqual([[1, 0], [0, 1]]);
        } finally {
            restore();
        }
    });

    test('rejects when the source responds with an error status', async () => {
        const restore = silenceConsole();

        try {
            jest.spyOn(global, 'fetch').mockResolvedValueOnce({
                status: 404,
                headers: { get: () => '0' },
                json: async () => null
            });

            await expect(mnist_digits()).rejects.toThrow('ERR_FAILED_TO_FETCH');
        } finally {
            restore();
        }
    });
});
