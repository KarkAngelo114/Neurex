/**
 * Public `losses` namespace: each documented factory must return a
 * `{ name, run() }` object whose `run()` produces a loss and an output delta.
 */

const nrx = require('../../index.js');
const { losses } = nrx;
const { isFloat32Array } = require('../helpers/testUtils');

beforeAll(() => {
    nrx.utils.init();
});

describe('loss factory contracts', () => {
    test.each([
        ['SparseCategoricalCrossEntropy', losses.SparseCategoricalCrossEntropy()],
        ['CategoricalCrossEntropy', losses.CategoricalCrossEntropy()],
        ['BinaryCrossEntropy', losses.BinaryCrossEntropy()],
        ['MSE', losses.MeanSquaredError()]
    ])('%s() returns a named loss object with a callable run()', (name, loss) => {
        expect(loss.name).toBe(name);
        expect(typeof loss.run).toBe('function');
    });
});

describe('SparseCategoricalCrossEntropy', () => {
    test('computes -log(p) for the target index', () => {
        const loss = losses.SparseCategoricalCrossEntropy();
        const result = loss.run({
            predictions: new Float32Array([0.7, 0.2, 0.1]),
            actuals: [0]
        });

        expect(result.loss).toBeCloseTo(-Math.log(0.7), 5);
        expect(isFloat32Array(result.output)).toBe(true);
        expect(result.output.length).toBe(3);
    });

    test('honours ignore_index', () => {
        const loss = losses.SparseCategoricalCrossEntropy([1]);
        const result = loss.run({
            predictions: new Float32Array([0.8, 0.2]),
            actuals: [0, 1]
        });

        expect(result.loss).toBeCloseTo(-Math.log(0.8), 5);
        expect(Array.from(result.output)).toEqual([
            expect.closeTo(-0.2, 5),
            expect.closeTo(0.2, 5)
        ]);
    });

    test('returns zero loss and delta when every target is ignored', () => {
        const loss = losses.SparseCategoricalCrossEntropy([100]);
        const result = loss.run({
            predictions: new Float32Array([0.8, 0.2]),
            actuals: [100]
        });

        expect(result.loss).toBe(0);
        expect(Array.from(result.output)).toEqual([0, 0]);
        expect(result.skipUpdate).toBe(true);
    });

    test('rejects a negative target index', () => {
        const loss = losses.SparseCategoricalCrossEntropy();

        expect(() => loss.run({
            predictions: new Float32Array([0.5, 0.5]),
            actuals: [-1]
        })).toThrow();
    });

    test('rejects an index equal to the prediction length before changing predictions', () => {
        const loss = losses.SparseCategoricalCrossEntropy();
        const predictions = new Float32Array([0.5, 0.5]);

        expect(() => loss.run({
            predictions,
            actuals: [0, 2]
        })).toThrow('ERR_TENSOR_SHAPE_INCOMPATIBLE');
        expect(Array.from(predictions)).toEqual([0.5, 0.5]);
    });
});

describe('CategoricalCrossEntropy', () => {
    test('computes cross-entropy for one-hot targets', () => {
        const loss = losses.CategoricalCrossEntropy();
        const result = loss.run({
            predictions: new Float32Array([0.7, 0.2, 0.1]),
            actuals: [1, 0, 0]
        });

        expect(result.loss).toBeCloseTo(-Math.log(0.7), 5);
        // The delta is prediction - target, not the raw predictions.
        expect(Array.from(result.output)).toEqual([
            expect.closeTo(-0.3, 5),
            expect.closeTo(0.2, 5),
            expect.closeTo(0.1, 5)
        ]);
    });

    test('rejects mismatched prediction and target lengths', () => {
        const loss = losses.CategoricalCrossEntropy();

        expect(() => loss.run({
            predictions: new Float32Array([0.5, 0.5]),
            actuals: [1]
        })).toThrow();
    });
});

describe('BinaryCrossEntropy', () => {
    test('computes binary cross-entropy', () => {
        const loss = losses.BinaryCrossEntropy();
        const result = loss.run({
            predictions: new Float32Array([0.8, 0.2]),
            actuals: [1, 0]
        });

        expect(result.loss).toBeCloseTo(-Math.log(0.8), 5);
        expect(result.output.length).toBe(2);
    });

    test('rejects mismatched lengths', () => {
        const loss = losses.BinaryCrossEntropy();

        expect(() => loss.run({
            predictions: new Float32Array([0.5]),
            actuals: [1, 0]
        })).toThrow();
    });
});

describe('MeanSquaredError', () => {
    test('computes MSE and a linear delta', () => {
        const loss = losses.MeanSquaredError();
        const result = loss.run({
            predictions: new Float32Array([1, 2]),
            actuals: [0, 0],
            activationFunc: 'linear'
        });

        expect(result.loss).toBeCloseTo(2.5, 6);
        expect(Array.from(result.output)).toEqual([expect.closeTo(1, 6), expect.closeTo(2, 6)]);
    });

    test('applies an activation derivative when one is supplied', () => {
        const loss = losses.MeanSquaredError();
        const result = loss.run({
            predictions: new Float32Array([1, -1]),
            actuals: [0, 0],
            activationFunc: 'relu',
            zs: new Float32Array([1, -1])
        });

        // d/dz is 1 for the positive unit and 0 for the negative one.
        expect(result.output[0]).toBeCloseTo(1, 6);
        expect(result.output[1]).toBeCloseTo(0, 6);
    });

    test('rejects mismatched lengths', () => {
        const loss = losses.MeanSquaredError();

        expect(() => loss.run({
            predictions: new Float32Array([1]),
            actuals: [0, 1]
        })).toThrow();
    });
});
