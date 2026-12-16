import { COLORS } from "../constants.js";
import { allocateZ, createCube, createSlidingWindow, addParameterStats } from "../helpers.js";

const DESCRIPTIONS = {
    "Convolutional Layer": "Allows you to add convolutional layers <br/> in your model architecture in sequential building.",
    "Trans Convolution": "transConv (or transpose convolution) is a <br/> specialized convolutional layer that upsamples incoming tensor <br/>map, which does the opposite of the normal convolution",
    "Max Pooling": "is use for downsampling operation that reduces the spatial <br/> dimensions of an input tensor by taking the maximum <br/> value over a defined sliding window",
};

// Renders Convolutional Layer, Max Pooling and Trans Convolution blocks.
export function renderSpatial(layer, state) {
    const { modelGroup, animatedLayers } = state;
    const [iH, iW, iD] = layer.inputShape;

    const visualWidth = Math.min(iW, 224);
    const visualHeight = Math.min(iH, 224);
    const visualDepth = Math.max(Math.min(iD, 512), 4);

    const spatialLayerName = layer.layer_name;

    const cube = createCube({
        height: visualHeight,
        width: visualWidth,
        depth: visualDepth,
        color:
            spatialLayerName === "Convolutional Layer"
                ? COLORS.conv
                : spatialLayerName === "Trans Convolution"
                ? COLORS.transConv
                : COLORS.maxPool,
        outlineColor:
            spatialLayerName === "Convolutional Layer"
                ? COLORS.convOutline
                : spatialLayerName === "Trans Convolution"
                ? COLORS.transConvOutline
                : COLORS.maxPoolOutline,
        opacity: 0.3,
    });

    // Determine kernel / pool dimensions & strides
    let windowWidth;
    let windowHeight;
    if (spatialLayerName === "Convolutional Layer" || spatialLayerName === "Trans Convolution") {
        const k = layer.kernel_size || layer.kernelSize || [3, 3];
        windowWidth = Array.isArray(k) ? k[1] : k;
        windowHeight = Array.isArray(k) ? k[0] : k;
    } else {
        const p = layer.poolSize || layer.pool_size || [2, 2];
        windowWidth = Array.isArray(p) ? p[1] : p;
        windowHeight = Array.isArray(p) ? p[0] : p;
    }

    const stride = layer.strides; // an integer (eg. 1, 2, 4, and so on)

    const centerZ = allocateZ(state, visualDepth);
    cube.position.set(0, 0, centerZ);

    // Add sliding window indicator
    const windowMesh = createSlidingWindow(windowWidth, windowHeight, visualDepth, COLORS.slidingWindow);
    cube.add(windowMesh);

    animatedLayers.push({
        parentCube: cube,
        windowMesh,
        boundsW: visualWidth,
        boundsH: visualHeight,
        winW: windowWidth,
        winH: windowHeight,
        strideX: stride,
        strideY: stride,
    });

    modelGroup.add(cube);

    const layerData = {
        name: spatialLayerName,
        inputShape: layer.inputShape || `Size: ${layer.layer_size}`,
        desc: DESCRIPTIONS[spatialLayerName],
        outputShape: layer.outputShape,
    };

    addParameterStats(layer, layerData);
    cube.userData = layerData;

    return cube;
}
