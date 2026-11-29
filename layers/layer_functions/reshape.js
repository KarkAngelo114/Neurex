
const initParams = (_, shape, layer_data) => {
    try {
        const string_shape_name = ["flatten"];
        let targetShape;
        let updatedSize;
        if (typeof layer_data.targetShape === "string") {
            if (string_shape_name.includes(layer_data.targetShape.toLowerCase())) {
                switch (layer_data.targetShape.toLowerCase()) {
                    case "flatten":
                        targetShape = [1, 1, shape.reduce((a, b) => a * b, 1)];
                        updatedSize = shape.reduce((acc, val) => acc * val , 1);
                        break;
                    default:
                        break;
                }
            }
            else {
                console.error(`reshape type string ${layer_data.targetShape} is not valid.`);
                throw new Error('RESHAPE ERROR');
            }
        }
        else {
            targetShape = layer_data.targetShape;
            updatedSize = shape.reduce((acc, val) => acc * val , 1);
            const incomingSize = shape.reduce((acc, val) => acc * val , 1);

            if (incomingSize != updatedSize) {
                console.error(`[RESHAPE ERROR]------ Incoming shape must match reshape target shape. Expected shape: ${targetShape} or ${updatedSize} | Incoming shape: ${shape} or ${incomingSize}`);
                throw new Error('RESHAPE ERROR');
            }
        }
        

        return {
            updatedSize: updatedSize,
            updatedShape: targetShape,
            weights: [],
            biases: [],
            weightGrads: [],
            biasGrads: [],
            inputShape: shape,
            outputShape: targetShape,
            paramShape: [],
        }
    }
    catch (error) {
        console.log(error);
        process.exit(1)
    }
}

const feedforward = (data) => {
    return {
        outputs: data.input,
        z_values: data.input,
    }
}

const applyDerivativeAndComputeGradients = (data) => {
    return data.delta;
}


module.exports = {
    initParams,
    feedforward,
    applyDerivativeAndComputeGradients
}