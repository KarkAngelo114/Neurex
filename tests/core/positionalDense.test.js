const { positionalDenseBackward } = require('../../core/bindings/float32Ops');
const positionalDense = require('../../layers/layer_functions/positionalDense');
const nrx = require('../../index.js');
const { Neurex } = nrx;

// Bindings must be initialized before calling layer operations directly.
nrx.utils.init();

describe('positionalDenseBackward()', () => {
    test('projects deltas and accumulates shared gradients across timesteps', () => {
        const result = positionalDenseBackward(
            new Float32Array([1, 2, 3, 4]),
            new Float32Array([0, 0, 0, 0]),
            new Float32Array([0, 0, 0, 0]),
            new Float32Array([1, 2, 3, 4]),
            new Float32Array([1, 2, -1, 3]),
            new Float32Array(4),
            new Float32Array(2),
            [2, 2],
            2,
            'linear',
            true
        );

        expect(Array.from(result.delta)).toEqual([5, 5, 11, 9]);
        expect(Array.from(result.weightGrads)).toEqual([10, 14, 14, 20]);
        expect(Array.from(result.biasGrads)).toEqual([4, 6]);
    });

    test('applies the softmax Jacobian at each timestep before projection', () => {
        const result = positionalDenseBackward(
            new Float32Array([3]),
            new Float32Array([0.75, 0.25]),
            new Float32Array([0, 0]),
            new Float32Array([1, 0]),
            new Float32Array([2, -1]),
            new Float32Array(2),
            new Float32Array(2),
            [1, 2],
            1,
            'softmax'
        );

        expect(Array.from(result.delta)).toEqual([0.5625]);
        expect(Array.from(result.weightGrads)).toEqual([0.5625, -0.5625]);
        expect(Array.from(result.biasGrads)).toEqual([0.1875, -0.1875]);
    });

    test('layer backward path uses the combined operation and passes projected deltas through', () => {
        const layerData = {
            layer_name: 'Positional Dense',
            units: 2,
            useBias: false,
            activation_function: { name: 'linear' },
            layerID: 'positional-dense-test',
            projectDeltaBackward: positionalDense.projectDeltaBackward,
            applyDerivativeAndComputeGradients: positionalDense.applyDerivativeAndComputeGradients
        };
        const parameters = positionalDense.initParams(4, [1, 1, 2, 2], layerData);
        Object.assign(layerData, parameters, { weightShape: parameters.paramShape });
        layerData.weights.set([1, 2, -1, 3]);
        layerData.biases.fill(0);

        const input = new Float32Array([1, 2, 3, 4]);
        positionalDense.feedforward({ input, layerData });

        const incomingDelta = new Float32Array([1, 2, 3, 4]);
        const receivedDelta = jest.fn(({ delta }) => delta);
        const model = new Neurex();
        model.num_layers = 2;
        model.layers = [
            { output_shape: [1, 1, 4, 2], applyDerivativeAndComputeGradients: receivedDelta },
            layerData
        ];
        model.outputLayerDelta = incomingDelta;
        model.backpropagation();

        expect(Array.from(receivedDelta.mock.calls[0][0].delta)).toEqual([5, 5, 11, 9]);
        expect(Array.from(layerData.weightGrads)).toEqual([10, 14, 14, 20]);
        expect(Array.from(layerData.biasGrads)).toEqual([4, 6]);
    });
});
