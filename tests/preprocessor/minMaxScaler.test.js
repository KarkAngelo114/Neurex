/**
 * Public `MinMaxScaler` coverage: fitting, forward transform and inverse.
 */

const nrx = require('../../index.js');
const { MinMaxScaler } = nrx;

describe('MinMaxScaler', () => {
    test('fits feature-wise min/max for 2D data', () => {
        const scaler = new MinMaxScaler();
        scaler.fit([[1, 10], [3, 20], [5, 30]]);

        expect(scaler.getMinMax()).toEqual({ min: [1, 10], max: [5, 30] });
    });

    test('transforms 2D data into [0, 1] per feature', () => {
        const scaler = new MinMaxScaler();
        const data = [[1, 10], [3, 20], [5, 30]];

        scaler.fit(data);

        expect(scaler.transform(data)).toEqual([[0, 0], [0.5, 0.5], [1, 1]]);
    });

    test('transforms 1D data', () => {
        const scaler = new MinMaxScaler();
        scaler.fit([0, 5, 10]);

        expect(scaler.transform([0, 5, 10])).toEqual([0, 0.5, 1]);
    });

    test('inverseTransform() restores the original scale', () => {
        const scaler = new MinMaxScaler();
        const data = [[1, 10], [3, 20], [5, 30]];

        scaler.fit(data);
        const roundTrip = scaler.inverseTransform(scaler.transform(data));

        expect(roundTrip).toEqual(data);
    });

    test('a constant feature scales to zero instead of dividing by zero', () => {
        const scaler = new MinMaxScaler();
        scaler.fit([[2, 1], [2, 3]]);

        expect(scaler.transform([[2, 1], [2, 3]])).toEqual([[0, 0], [0, 1]]);
    });

    test('transform() before fit() throws', () => {
        expect(() => new MinMaxScaler().transform([[1, 2]])).toThrow(/fitted/);
    });

    test('fit() rejects empty input', () => {
        expect(() => new MinMaxScaler().fit([])).toThrow();
    });
});
