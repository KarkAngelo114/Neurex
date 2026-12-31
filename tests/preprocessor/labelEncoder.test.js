/**
 * Public label-encoding utilities exposed under the `preprocessors` namespace.
 * All three helpers are async.
 */

const nrx = require('../../index.js');
const { OneHotEncoded, IntegerLabeling, BinaryLabeling } = nrx.preprocessors;

describe('OneHotEncoded()', () => {
    test('encodes string labels as one-hot vectors', async () => {
        await expect(OneHotEncoded([['cat'], ['dog'], ['cat'], ['bird']]))
            .resolves.toEqual([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]);
    });

    test('encodes numeric labels', async () => {
        // Class order follows first appearance: 0, then 2, then 1.
        await expect(OneHotEncoded([[0], [2], [1]]))
            .resolves.toEqual([[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    });

    test('rejects missing data', async () => {
        await expect(OneHotEncoded()).rejects.toThrow();
    });

    test('rejects rows that are not single-element arrays', async () => {
        await expect(OneHotEncoded([['a', 'b']])).rejects.toThrow(/exactly one element/);
    });
});

describe('IntegerLabeling()', () => {
    test('maps each unique label to an integer index', async () => {
        await expect(IntegerLabeling([['cat'], ['dog'], ['cat'], ['bird']]))
            .resolves.toEqual([[0], [1], [0], [2]]);
    });

    test('rejects missing data', async () => {
        await expect(IntegerLabeling()).rejects.toThrow();
    });
});

describe('BinaryLabeling()', () => {
    test('maps two classes to 0 and 1 (case-insensitively)', async () => {
        await expect(BinaryLabeling([['Yes'], ['no'], ['YES'], ['no']]))
            .resolves.toEqual([[0], [1], [0], [1]]);
    });

    test('rejects more than two classes', async () => {
        await expect(BinaryLabeling([['a'], ['b'], ['c']])).rejects.toThrow(/exactly two classes/);
    });

    test('rejects non-string labels because it calls toLowerCase()', async () => {
        // Characterizes current behavior; flagged in TEST_REPORT.txt.
        await expect(BinaryLabeling([[0], [1]])).rejects.toThrow(TypeError);
    });

    test('rejects malformed rows', async () => {
        await expect(BinaryLabeling([['a', 'b']])).rejects.toThrow();
    });
});
