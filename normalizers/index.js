// each gradient normalizer function must have an exposed `normalize()` function to be called by the training engine


const { gradientClipping } = require("../core/bindings/entry")

const clipGradient = (clip_norm_value_threshold = 5.0) => {
    return function normalize(data) {

        const wg = data.weightGrads;
        const bg = data.biasGrads;
        const layerID = data.layerID;
        const modelID = data.modelID;
        const useBias = data.useBias;

        const {weightGrads, biasGrads} = gradientClipping(wg, bg, clip_norm_value_threshold, useBias, modelID, layerID);

        return {
            weightGrads: weightGrads,
            biasGrads: biasGrads
        }
    }
}


module.exports = {
    clipGradient
}