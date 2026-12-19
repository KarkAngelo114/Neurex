const fs = require('fs').promises;
const path = require('path');
const errFlags = require('../../../err_flags');
const { green, reset } = require('../../../color-code');

const exportToJSON = async (model_config, filename = `Model_${new Date().toISOString().replace(/[:.]/g, '-')}`, miscellaneous = null) => {

    if (typeof model_config !== "object") {
        console.error('[ERROR] `model_config` is not a type of valid `object`');
        throw new Error(errFlags.VALUE_TYPE_ERR);
    }

    if (!model_config) {
        console.log(`[ERROR] failed to export. Expects model config, receives none.`);
        throw new Error(errFlags.ERR_MODEL_EXPORT);
    }

    const model = model_config.model;
    const weights = [];
    const biases = [];

    const layers = model.map(layer => ({
        layer_name: layer.layer_name,
        activation_function_name: layer?.activation_function ? layer?.activation_function?.name : null,
        derivative_activation_function_name: layer?.derivative_activation_function ? layer?.derivative_activation_function?.name : null,
        layer_size: layer?.layer_size || null,
        padding: layer?.padding || null,
        filters: layer?.filters || 0,
        strides: layer?.strides || 0,
        kernel_size: layer?.kernel_size || [],
        weightShape: layer?.weightShape || [],
        inputShape: layer?.inputShape || [],
        targetShape: layer?.targetShape || [],
        outputShape: layer?.outputShape || [],
        poolSize: layer?.poolSize || [],
        embeddingDim: layer?.embeddingDim || layer?.embedDim || 0,
        vocabSize: layer.vocabSize || 0,
        maxSequenceLength: layer?.maxSequenceLength || layer?.seqLen || 0,
        units: layer?.units || 0,
        return_sequence: layer?.return_sequence || false,
        dkRoot: layer?.dkRoot || 0,
        useBias: layer?.useBias ?? true,
        headDim: layer?.headDim || 0,
        numHeads: layer?.numHeads || 0,
        shapeType: layer?.shapeType || null,
        eps: layer?.eps || 0,
        useCausalMasking: layer?.useCausalMasking || false,
        isParametric: layer?.isParametric,
        layerID: layer?.layerID
    }));

    model.forEach(layer => {
        if (layer.isParametric) {
            weights.push(Array.from(layer.weights));
            biases.push(Array.from(layer.biases));
        }
    })

    
    const output = {
        num_layers: model.length,
        input_shape: model_config?.input_shape || null,
        output_shape: model_config.output_shape || null,
        input_size: model_config?.input_size || null,
        output_size: model_config?.output_size || null,
        layers: layers,
        weights: weights,
        biases: biases,
    }

    if (miscellaneous) output.miscellaneous = miscellaneous;

    const dir = process.cwd();
    const outputPath = path.join(dir, `${filename}.json`);
    await fs.writeFile(outputPath, JSON.stringify(output, null, 2));

    console.log(`${green}[SUCCESS]${reset} Model saved as ${filename}.json`);


}

module.exports = {
    exportToJSON
}