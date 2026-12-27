const color = require('../color-code');
const errFlags = require("../err_flags");

function SparseCategoricalAccuracy(ignore_indexes = []) {
    if (!Array.isArray(ignore_indexes)) {
        console.error(`[ERROR] "ignore_indexes" parameter is a type of "${typeof ignore_indexes}". Expects "array".`);
        throw new TypeError(errFlags.VALUE_TYPE_ERR);
    }

    return {
        /** returns the accuracy */
        type: "accuracy",
        run: (pred, acts) => {
            let correct = 0;
            let evaluatedPredictions = 0;

            if (Math.max(...acts) > pred.length) {
                console.error("[Error] A target index must be smaller than the prediction vector length. Check how many classes you have and the output size of your model.");
                console.log(`Vector size: ${preds.length} but an index value "${index}" was found.`);
                throw new Error(errFlags.ERR_TENSOR_SHAPE_INCOMPATIBLE);
            }


            for (let i = 0; i < acts.length; i++) {
                const predictedClass = pred[i].indexOf(Math.max(...pred[i]));
                const actualLabels = Array.isArray(acts[i]) ? acts[i] : [acts[i]];
                const validLabels = actualLabels.filter(label => !ignore_indexes.includes(label));

                // Skip samples whose labels are all ignored.
                if (validLabels.length === 0) continue;

                if (validLabels.includes(predictedClass)) correct++;
                evaluatedPredictions++;
            }

            let accuracy = evaluatedPredictions == 0 ? 0 : (correct / evaluatedPredictions) * 100;

            let accuracyColor = accuracy > 90 ? color.green :
                                accuracy > 85 ? color.lime :
                                accuracy >= 75 ? color.yellow :
                                accuracy >= 60 ? color.orange : color.red;

            return {
                asRawValue: accuracy,
                asString: `[Accuracy]:${accuracyColor} ${accuracy.toFixed(2)}% ${color.reset}`
            };
        }
    }
}

module.exports = SparseCategoricalAccuracy;