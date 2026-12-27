const { ifOneHotEndcoded } = require('../utils');
const errFlags = require('../err_flags');
const color = require('../color-code');

function CategoricalAccuracy() {
    return {
        type:"accuracy",
        run: (pred, acts) => {

            const isOneHotEncoded = ifOneHotEndcoded(acts);
            if (!isOneHotEncoded) {
                console.error(`[ERROR] Target labels are not one-hot encoded`);
                throw new Error(errFlags.LABEL_MODE_ERR);
            }

            let correct = 0;
            let evaluatedPredictions = 0;

            for (let i = 0; i < pred.length; i++) {

                if (pred[i].length != acts[i].length) {
                    console.error(`[ERROR] Array size of ${pred.length} is not compatible with array size of ${acts.length}.`);
                    throw new Error(errFlags.ERR_TENSOR_SHAPE_INCOMPATIBLE);
                }

                let p = pred[i].indexOf(Math.max(...pred[i]));
                let a = acts[i].indexOf(1);

                if (p == a) correct++;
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


module.exports = CategoricalAccuracy;