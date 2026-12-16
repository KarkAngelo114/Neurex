const {sparse_categorical_cross_entropy, element_wise_sub, mse, element_wise_mul, drelu, dsigmoid, dtanh, dlinear, dsoftmax, mae, softmax} = require('../core/bindings/entry');
const { categorical_cross_entropy } = require('../core/bindings');
const errFlags = require("../err_flags");
const { createTensorBuffer } = require('../utils/utils');
const UUID = require('crypto');

const SparseCategoricalCrossEntropy = (ignore_indexes = [],  epsilon = 1e-15) => {
    if (!Array.isArray(ignore_indexes)) {
        console.error(`[ERROR] "ignore_indexes" parameter is a type of "${typeof ignore_indexes}". Expects "array".`);
        throw new TypeError(errFlags.VALUE_TYPE_ERR);
    }

    return {
        name: "SparseCategoricalCrossEntropy",
        ignore_indexes: ignore_indexes,
        run: (data) => {
            const preds = data.predictions; // predictions
            const indexes = data.actuals; // index are the target labels
            const validIndexes = [];

            for (const index of indexes) {
                if (ignore_indexes.includes(index)) {
                    continue;
                }

                if (!Number.isInteger(index)) {
                    throw new Error(errFlags.ERR_TENSOR_SHAPE_INCOMPATIBLE);
                }

                if (index < 0) {
                    console.error("The indexes array has a negative number");
                    throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
                }

                if (index >= preds.length) {
                    console.error("[Error] A target index must be smaller than the prediction vector length. Check how many classes you have and the output size of your model.");
                    console.log(`Vector size: ${preds.length} but an index value "${index}" was found.`);
                    throw new Error(errFlags.ERR_TENSOR_SHAPE_INCOMPATIBLE);
                }

                validIndexes.push(index);
            }

            if (validIndexes.length === 0) {
                return {
                    output: new Float32Array(preds.length),
                    loss: 0,
                    skipUpdate: true
                };
            }

            const loss = sparse_categorical_cross_entropy(preds, validIndexes, epsilon, ignore_indexes);

            for (const index of validIndexes) {
                preds[index] -= 1;
            }

            if (Number.isNaN(loss)) {
                console.error("\n[ERROR] Loss calculation resulted in NaN.");
                throw new Error(errFlags.NAN_ERR);
            }

            if (preds.some(v => Number.isNaN(v))) {
                console.error("NaN is detect in the delta vector");
                throw new Error(errFlags.NAN_ERR);
            }

            return {
                output: preds,
                loss
            }
        }
    }
}

const CategoricalCrossEntropy = (epsilon = 1e-15) => {
    return {
        name:"CategoricalCrossEntropy",
        run: (data) => {
            const pred = data.predictions;
            const acts = data.actuals;
            const modelID = data?.modelID || UUID.randomUUID();

            if (pred.length != acts.length) {
                console.error(`[ERROR] Array size of ${pred.length} is not compatible with array size of ${acts.length}. When using categorical cross entropy, ensure buffer sizes of target values are match with what your model is expect to produce. `);
                throw new Error(errFlags.SHAPE_ERR)
            }

            const output = element_wise_sub(pred, acts, modelID, "categorical_cross_entropy_loss");

            const loss = categorical_cross_entropy(pred, acts, epsilon);

            return {
                output: output,
                loss: loss
            }

        }
    }
}

const BinaryCrossEntropy = (epsilon = 1e-15) => {
    return {
        name:"BinaryCrossEntropy",
        run: (data) => {
            const pred = data.predictions;
            const acts = data.actuals;
            const modelID = data?.modelID || UUID.randomUUID();

            if (pred.length != acts.length) {
                console.error(`[ERROR] Array size of ${pred.length} is not compatible with array size of ${acts.length}. When using binary cross entropy, ensure buffer sizes of target values are match with what your model is expect to produce. `);
                throw new Error(errFlags.SHAPE_ERR);
            }


            const output = element_wise_sub(pred, acts, modelID, "categorical_cross_entropy_loss");

            const loss = categorical_cross_entropy(pred, acts, epsilon);

            return {
                output: output,
                loss: loss
            }
        }
    }
}

const MeanSquaredError = () => {
    return {
        name: "MSE",
        run: (data) => {
            const pred = data.predictions;
            const acts = data.actuals;
            const activationFunc = data.activationFunc;
            const modelID = data?.modelID || UUID.randomUUID();
            const zs = data.zs;
            let output = new Float32Array(pred.length);

            if (pred.length != acts.length) {
                console.error(`[ERROR] Array size of ${pred.length} is not compatible with array size of ${acts.length}. When using MSE, ensure buffer sizes of target values are match with what your model is expect to produce. `);
                throw new Error(errFlags.SHAPE_ERR)
            }


            const derivatives = {
                "relu": drelu,
                "sigmoid": dsigmoid,
                "tanh": dtanh,
                "linear":dlinear,
            }

            /**
             * 
             * For MSE, dL/dpred[i] is 2 / n * (pred[i] - act[i]).
             */

            const loss = mse(pred, acts);

            //first: (pred[i] - act[i])
            let partial = element_wise_sub(pred, acts, modelID, "mse-partial-vector");

            // then:  2 / N (partial[i])
            for (let i = 0; i < partial.length; i++) {
                partial[i] *= 2 / pred.length;
            }


            if (!activationFunc || activationFunc === "linear") {
                
                const d_z = createTensorBuffer([pred.length], {prefilledWith:"ones"}).data;

                output = element_wise_mul(partial, d_z, modelID, 'mse-final-delta');
            }
            else {

                if (activationFunc.toLowerCase() === 'softmax') {
                    output = dsoftmax(pred, partial);
                }
                else {
                    const d_z = derivatives[activationFunc.toLowerCase()](zs, modelID, "mse-derivative");
                    output = element_wise_mul(partial, d_z, modelID, 'mse-final-delta');
                }

            }

            return {
                output: output,
                loss: loss
            }

        }
    }
}

const MeanAbsoluteError = () => {
    return {
        name: "MAE",
        run: (data) => {
            const pred = data.predictions;
            const acts = data.actuals;
            const activationFunc = data.activationFunc;
            const modelID = data?.modelID || UUID.randomUUID();
            const zs = data.zs;
            let output = new Float32Array(pred.length);

            if (pred.length != acts.length) {
                console.error(`[ERROR] Array size of ${pred.length} is not compatible with array size of ${acts.length}. When using MAE, ensure buffer sizes of target values match what your model is expected to produce. `);
                throw new Error(errFlags.SHAPE_ERR)
            }


            const derivatives = {
                "relu": drelu,
                "sigmoid": dsigmoid,
                "tanh": dtanh,
                "linear":dlinear,
            }

            const loss = mae(pred, acts);

            //first: (pred[i] - act[i])
            const partial = element_wise_sub(pred, acts, modelID, "mae-partial-vector");
            const activation = (activationFunc || "linear").toLowerCase();
            const upstream = new Float32Array(partial.length);

            // d(MAE)/d(pred[i]) = sign(pred[i] - actual[i]) / N.
            for (let i = 0; i < partial.length; i++) {
                upstream[i] = (partial[i] === 0 ? 0 : Math.sign(partial[i])) / pred.length;
            }

            if (activation === "softmax") {
                // dsoftmax applies the softmax Jacobian to this upstream gradient.
                output = dsoftmax(pred, upstream);
            } else {
                const derivative = derivatives[activation](zs, modelID, "mae-derivative");
                for (let i = 0; i < derivative.length; i++) {
                    output[i] = upstream[i] * derivative[i];
                }
            }

            return {
                output: output,
                loss: loss
            }

        }
    }
}

module.exports = {
    SparseCategoricalCrossEntropy,
    CategoricalCrossEntropy,
    BinaryCrossEntropy,
    MeanSquaredError,
    MeanAbsoluteError,
}