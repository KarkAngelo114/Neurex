/**
 * Public `gradientNormalizers.clipGradient()` coverage. The factory returns a
 * `normalize(data)` function used by the training loop. `normalize()` accepts
 * `{ weightGrads, biasGrads, useBias, layerID, modelID }` and returns clipped
 * copies of the weight and bias gradients.
 */

const nrx = require('../../index.js');
const { clipGradient } = nrx.gradientNormalizers;

beforeAll(() => {
    nrx.utils.init();
});

/**
 * Wraps raw weight gradients in the object shape the training engine passes
 * to `normalize()`.
 */
function makeData(weightGrads, biasGrads = new Float32Array(0), useBias = false) {
    return {
        weightGrads,
        biasGrads,
        useBias,
        layerID: 'test-layer',
        modelID: 'test-model'
    };
}

describe('clipGradient()', () => {
    test('returns a normalize function', () => {
        const normalize = clipGradient(1.0);

        expect(typeof normalize).toBe('function');
        expect(normalize.name).toBe('normalize');
    });

    test('scales gradients whose L2 norm exceeds the threshold', () => {
        const normalize = clipGradient(1.0);
        const gradients = new Float32Array([3, 4]); // norm = 5

        const clipped = normalize(makeData(gradients));

        expect(Math.hypot(...clipped.weightGrads)).toBeCloseTo(1.0, 5);
    });

    test('leaves gradients below the threshold unchanged', () => {
        const normalize = clipGradient(10);
        const gradients = new Float32Array([1, 2, 2]);

        const clipped = normalize(makeData(gradients));

        expect(Array.from(clipped.weightGrads)).toEqual(Array.from(gradients));
    });

    test('defaults to a threshold of 5.0', () => {
        const normalize = clipGradient();
        const gradients = new Float32Array([6, 8]); // norm = 10

        expect(Math.hypot(...normalize(makeData(gradients)).weightGrads)).toBeCloseTo(5.0, 5);
    });
});
