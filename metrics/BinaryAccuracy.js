const color = require('../color-code');



function BinaryAccuracy(threshold = 0.5) {
    return {
        /** returns the accuracy */
        type: "accuarcy",
        run: (pred, acts) => {
            let correct = 0;
            let evaluatedPredictions = 0;


            for (let i = 0; i < pred.length; i++) {
                let p = pred[i][0] > threshold ? 1 : 0;
                let a = acts[i][0];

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

module.exports = BinaryAccuracy;