/**
 * Public `tensors.createTensorBuffer()` coverage for every documented
 * initialization strategy plus validation errors.
 */

const nrx = require('../../index.js');
const { createTensorBuffer } = nrx.tensors;
const { isFloat32Array } = require('../helpers/testUtils');

const RANDOM_TYPES = [
    'randint',
    'randfloat',
    'rand_pos_int',
    'rand_neg_int',
    'rand_pos_float',
    'rand_neg_float',
    'randintf',
    'rand_pos_intf',
    'rand_neg_intf'
];

describe('createTensorBuffer()', () => {
    test('defaults to a zero-filled buffer', () => {
        const tensor = createTensorBuffer([2, 3]);

        expect(tensor.shape).toEqual([2, 3]);
        expect(isFloat32Array(tensor.data)).toBe(true);
        expect(tensor.data.length).toBe(6);
        expect(Array.from(tensor.data)).toEqual([0, 0, 0, 0, 0, 0]);
    });

    test('creates a ones buffer', () => {
        const tensor = createTensorBuffer([4], { prefilledWith: 'ones' });

        expect(Array.from(tensor.data)).toEqual([1, 1, 1, 1]);
    });

    test('creates an xavier buffer inside the computed limit', () => {
        const min = 4;
        const max = 16;
        const tensor = createTensorBuffer([64], { prefilledWith: 'xavier', min, max });
        const limit = Math.sqrt(2 / (min + max));

        expect(tensor.data.every((value) => Math.abs(value) <= limit)).toBe(true);
        expect(tensor.data.some((value) => value !== 0)).toBe(true);
    });

    test.each(RANDOM_TYPES)('%s produces a finite buffer of the requested size', (type) => {
        const tensor = createTensorBuffer([10], { prefilledWith: type, min: 1, max: 5 });

        expect(tensor.data.length).toBe(10);
        expect(Array.from(tensor.data).every(Number.isFinite)).toBe(true);
    });

    test('rand_pos_* strategies never return negative values', () => {
        for (const type of ['rand_pos_int', 'rand_pos_float', 'rand_pos_intf']) {
            const tensor = createTensorBuffer([32], { prefilledWith: type, min: -10, max: 10 });
            expect(tensor.data.every((value) => value >= 0)).toBe(true);
        }
    });

    test('rand_neg_* strategies never return positive values', () => {
        for (const type of ['rand_neg_int', 'rand_neg_float', 'rand_neg_intf']) {
            const tensor = createTensorBuffer([32], { prefilledWith: type, min: -10, max: 10 });
            expect(tensor.data.every((value) => value <= 0)).toBe(true);
        }
    });

    test('rejects an invalid shape', () => {
        expect(() => createTensorBuffer([2, 0])).toThrow();
        expect(() => createTensorBuffer('2,3')).toThrow();
    });

    test('rejects an unknown initialization strategy', () => {
        expect(() => createTensorBuffer([2], { prefilledWith: 'magic' })).toThrow();
    });

    test('rejects an inverted random range', () => {
        expect(() => createTensorBuffer([2], { prefilledWith: 'randint', min: 5, max: 1 })).toThrow();
    });
});
