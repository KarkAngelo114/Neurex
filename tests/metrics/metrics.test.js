/**
 * Public `metrics` namespace: RegressionMetrics() and ClassificationMetrics().
 * Both functions print a report; tests assert they run and log the expected
 * section headers for each classification mode.
 */

const nrx = require('../../index.js');
const { RegressionMetrics, ClassificationMetrics } = nrx.metrics;
const { silenceConsole } = require('../helpers/testUtils');

/** @returns {string[]} console.log call arguments flattened into text */
function printedLines() {
    return console.log.mock.calls.map((call) => call.join(' '));
}

describe('RegressionMetrics()', () => {
    test('prints MSE, MAE, r2 and rMSE', () => {
        const restore = silenceConsole();

        try {
            RegressionMetrics([[1], [2], [3]], [[1], [2], [4]], true);

            const output = printedLines().join('\n');
            expect(output).toContain('Evaluation Metrics');
            expect(output).toContain('MSE');
            expect(output).toContain('r2');
        } finally {
            restore();
        }
    });

    test('does not print per-sample predictions when showOutputs is false', () => {
        const restore = silenceConsole();

        try {
            RegressionMetrics([[1]], [[1]], false);

            expect(printedLines().some((line) => line.includes('Predicted:'))).toBe(false);
        } finally {
            restore();
        }
    });

    test('consumes length and shape mismatches without throwing', () => {
        const restore = silenceConsole();

        try {
            expect(() => RegressionMetrics([[1]], [[1], [2]], true)).not.toThrow();
            expect(() => RegressionMetrics([[1, 2]], [[1]], true)).not.toThrow();
        } finally {
            restore();
        }
    });
});

describe('ClassificationMetrics()', () => {
    test('reports binary classification accuracy', () => {
        const restore = silenceConsole();

        try {
            ClassificationMetrics(
                [[0.9], [0.2], [0.8]],
                [[1], [0], [1]],
                'binary',
                ['negative', 'positive']
            );

            const output = printedLines().join('\n');
            expect(output).toContain('Accuracy: 100.00%');
            expect(output).toContain('Classification Report');
        } finally {
            restore();
        }
    });

    test('reports categorical (one-hot) classification', () => {
        const restore = silenceConsole();

        try {
            ClassificationMetrics(
                [[0.1, 0.9], [0.8, 0.2]],
                [[0, 1], [1, 0]],
                'categorical'
            );

            expect(printedLines().join('\n')).toContain('Accuracy: 100.00%');
        } finally {
            restore();
        }
    });

    test('reports sparse categorical classification', () => {
        const restore = silenceConsole();

        try {
            ClassificationMetrics(
                [[0.1, 0.9], [0.8, 0.2]],
                [[1], [0]],
                'sparse_categorical'
            );

            expect(printedLines().join('\n')).toContain('Accuracy: 100.00%');
        } finally {
            restore();
        }
    });

    test('consumes an unsupported classification type without throwing', () => {
        const restore = silenceConsole();

        try {
            expect(() => ClassificationMetrics([[0.5]], [[1]], 'unknown')).not.toThrow();
        } finally {
            restore();
        }
    });
});
