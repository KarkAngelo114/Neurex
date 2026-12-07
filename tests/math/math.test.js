/**
 * Public `math` namespace: element-wise helpers, activations and Jaccard
 * similarity.
 */

const nrx = require('../../index.js');
const { math } = nrx;
const { isFloat32Array } = require('../helpers/testUtils');

beforeAll(() => {
    // Activations in this namespace are pure JS, but initializing the bindings
    // keeps this suite consistent with the documented setup workflow.
    nrx.utils.init();
});

describe('element-wise helpers', () => {
    test('element_wise_mul() multiplies matching positions', () => {
        const result = math.element_wise_mul([1, 2, 3], [4, 5, 6]);

        expect(isFloat32Array(result)).toBe(true);
        expect(Array.from(result)).toEqual([4, 10, 18]);
    });

    test('element_wise_mul() does not validate lengths (documented to throw)', () => {
        // Characterizes current behavior; logged in TEST_REPORT.txt.
        // Missing operands become NaN instead of raising an error.
        expect(Array.from(math.element_wise_mul([1, 2, 3], [4]))).toEqual([4, NaN, NaN]);
    });

    test('element_wise_sub() subtracts matching positions', () => {
        expect(Array.from(math.element_wise_sub([5, 5, 5], [1, 2, 3]))).toEqual([4, 3, 2]);
    });

    test('scaleDiff() computes (a - b) * c * 2 / length', () => {
        const result = math.scaleDiff([1, 1], [0, 0], [1, 1]);

        expect(Array.from(result)).toEqual([1, 1]);
    });
});

describe('activation functions', () => {
    test('relu() zeroes negative values', () => {
        expect(Array.from(math.relu(new Float32Array([-2, -0.5, 0, 1.5])))).toEqual([0, 0, 0, 1.5]);
    });

    test('sigmoid() squashes values into (0, 1)', () => {
        const output = math.sigmoid(new Float32Array([-10, 0, 10]));

        expect(output[0]).toBeGreaterThan(0);
        expect(output[0]).toBeLessThan(0.5);
        expect(output[1]).toBeCloseTo(0.5);
        expect(output[2]).toBeGreaterThan(0.5);
    });

    test('tanh() squashes values into (-1, 1)', () => {
        expect(Array.from(math.tanh(new Float32Array([0])))).toEqual([0]);
    });

    test('softmax() produces a probability distribution', () => {
        const output = math.softmax(new Float32Array([1, 2, 3]));

        const sum = Array.from(output).reduce((a, b) => a + b, 0);
        expect(sum).toBeCloseTo(1);
        expect(output[2]).toBeGreaterThan(output[0]);
    });

    test('linear() returns its input unchanged', () => {
        const input = new Float32Array([1, 2, 3]);
        expect(math.linear(input)).toBe(input);
    });
});

describe('jaccard()', () => {
    test('returns the intersection-over-union score', () => {
        expect(math.jaccard([1, 2, 3], [2, 3, 4])).toBe(0.5);
    });

    test('returns 1 for identical sets', () => {
        expect(math.jaccard(['a', 'b'], ['a', 'b'])).toBe(1);
    });

    test('returns 0 for disjoint sets', () => {
        expect(math.jaccard([1], [2])).toBe(0);
    });

    test('returns 0 for two empty sets', () => {
        expect(math.jaccard([], [])).toBe(0);
    });
});
