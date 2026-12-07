/**
 * Public `schedulers` namespace. Each factory returns a function that maps
 * training metadata to a learning rate.
 */

const nrx = require('../../index.js');
const { schedulers } = nrx;

describe('stepDecay()', () => {
    test('drops by the factor every N epochs', () => {
        const schedule = schedulers.stepDecay(0.5, 10);

        expect(schedule({ current_epoch: 0, initial_learning_rate: 0.1 })).toBe(0.1);
        expect(schedule({ current_epoch: 10, initial_learning_rate: 0.1 })).toBe(0.05);
        expect(schedule({ current_epoch: 20, initial_learning_rate: 0.1 })).toBe(0.025);
    });

    test('uses documented defaults', () => {
        const schedule = schedulers.stepDecay();

        expect(schedule({ current_epoch: 10, initial_learning_rate: 1 })).toBe(0.5);
    });
});

describe('exponentialDecay()', () => {
    test('multiplies the initial rate by decayRate^epoch', () => {
        const schedule = schedulers.exponentialDecay(0.5);

        expect(schedule({ current_epoch: 0, initial_learning_rate: 1 })).toBe(1);
        expect(schedule({ current_epoch: 3, initial_learning_rate: 1 })).toBeCloseTo(0.125);
    });
});

describe('cosineAnnealing()', () => {
    test('starts at the initial rate and reaches minLR halfway', () => {
        const schedule = schedulers.cosineAnnealing(100, 0.01);

        expect(schedule({ current_epoch: 0, initial_learning_rate: 1 })).toBeCloseTo(1);
        expect(schedule({ current_epoch: 100, initial_learning_rate: 1 })).toBeCloseTo(0.01);
    });
});

describe('reduceOnPlateau()', () => {
    test('keeps the rate while the loss improves', () => {
        const schedule = schedulers.reduceOnPlateau({ patience: 2, factor: 0.5 });

        expect(schedule({ previousEpochLoss: 10, current_epoch: 1, learning_rate: 0.1 })).toBe(0.1);
        expect(schedule({ previousEpochLoss: 5, current_epoch: 2, learning_rate: 0.1 })).toBe(0.1);
    });

    test('reduces after patience epochs without improvement', () => {
        const schedule = schedulers.reduceOnPlateau({ patience: 2, factor: 0.5, minLR: 0 });

        expect(schedule({ previousEpochLoss: 1, current_epoch: 1, learning_rate: 0.1 })).toBe(0.1);
        schedule({ previousEpochLoss: 1, current_epoch: 2, learning_rate: 0.1 });
        schedule({ previousEpochLoss: 1, current_epoch: 3, learning_rate: 0.1 });
        expect(schedule({ previousEpochLoss: 1, current_epoch: 4, learning_rate: 0.1 })).toBe(0.05);
    });
});
