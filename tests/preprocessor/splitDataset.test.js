/**
 * Public `split_dataset()` coverage. The helper shuffles before splitting, so
 * assertions check counts and sample integrity rather than exact ordering.
 */

const nrx = require('../../index.js');
const { split_dataset } = nrx.preprocessors;

describe('split_dataset()', () => {
    test('splits samples into train/test partitions at the requested ratio', async () => {
        const X = [[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]];
        const Y = [[0], [1], [0], [1], [0], [1], [0], [1], [0], [1]];

        const { X_train, Y_train, X_test, Y_test } = await split_dataset(X, Y, 0.2);

        expect(X_test).toHaveLength(2);
        expect(Y_test).toHaveLength(2);
        expect(X_train).toHaveLength(8);
        expect(Y_train).toHaveLength(8);
        expect(X_train.length + X_test.length).toBe(X.length);
    });

    test('keeps each feature row paired with its label after shuffling', async () => {
        const X = Array.from({ length: 20 }, (_, i) => [i, i * 2]);
        const Y = Array.from({ length: 20 }, (_, i) => [i]);

        const { X_train, Y_train, X_test, Y_test } = await split_dataset(X, Y, 0.25);

        for (const [features, label] of [...X_train.map((x, i) => [x, Y_train[i]]), ...X_test.map((x, i) => [x, Y_test[i]])]) {
            expect(features).toEqual([label[0], label[0] * 2]);
        }
    });

    test('rejects features and labels with different lengths', async () => {
        await expect(split_dataset([[1], [2]], [[0]], 0.5)).rejects.toThrow(/same number of samples/);
    });
});
