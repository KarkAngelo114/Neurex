import * as THREE from "three";
import { BASE_GAP } from "./constants.js";
import { createDataFlowParticles } from "./dataFlow.js";
import { addHeatmap } from "./helpers.js";

import { renderSpatial } from "./layers/spatial.js";
import { renderReshape } from "./layers/reshape.js";
import { renderConnected } from "./layers/connected.js";
import { renderPositionalDense } from "./layers/positionalDense.js";
import { renderEmbedding } from "./layers/embedding.js";
import { renderRecurrent } from "./layers/recurrent.js";
import { renderAttention } from "./layers/attention.js";
import { renderLayerNorm } from "./layers/layerNorm.js";
import { renderResidualStart, renderResidualEnd } from "./layers/residual.js";

// Maps layer_name to its visual renderer.
const LAYER_RENDERERS = {
    "Convolutional Layer": renderSpatial,
    "Max Pooling": renderSpatial,
    "Trans Convolution": renderSpatial,
    "Reshape": renderReshape,
    "Connected Layer": renderConnected,
    "Positional Dense": renderPositionalDense,
    "Embedding Layer": renderEmbedding,
    "Recurrent Cell": renderRecurrent,
    "Simple Attention": renderAttention,
    "Multi Head Attention": renderAttention,
    "Layer Normalization": renderLayerNorm,
    "Residual Start": renderResidualStart,
    "Residual End": renderResidualEnd,
};

// Clears the scene and renders every layer in the model in order.
export function renderModel(layerData, { modelGroup, gridHelper, controls, enableHeatmaps }) {
    modelGroup.traverse(object => {
        if (object.userData?.heatmapTexture) {
            object.userData.heatmapTexture.dispose();
            object.userData.heatmapGeometry?.dispose();
            object.userData.heatmapMaterial?.dispose();
        }
    });
    modelGroup.clear();

    const animatedLayers = [];
    const state = {
        index: 0,
        currentZ: 0,
        baseGap: BASE_GAP,
        modelGroup,
        animatedLayers,
        residualStack: [],
    };
    const heatmapLayerIndices = layerData
        .map((layer, index) => ({ layer, index }))
        .filter(({ layer }) =>
            LAYER_RENDERERS[layer.layer_name] &&
            layer.layer_name !== "Reshape" &&
            layer.layer_name !== "Residual Start" &&
            layer.layer_name !== "Residual End" &&
            layer.layer_name !== "Sinusoidal Encoding"
        )
        .map(({ index }) => index);
    const lastHeatmapLayerIndex = heatmapLayerIndices[heatmapLayerIndices.length - 1];

    layerData.forEach((layer, index) => {
        const renderer = LAYER_RENDERERS[layer.layer_name];
        if (!renderer) return;

        state.index = index;
        const shapeDimensions = [...(layer.inputShape || []), ...(layer.outputShape || [])]
            .filter(value => Number.isFinite(value) && value > 0);
        state.currentFootprint = Math.min(224, Math.max(0, ...shapeDimensions));

        const layerMesh = renderer(layer, state);
        if ( enableHeatmaps && layerMesh && heatmapLayerIndices.includes(index)) {
            
            const incomingValues = layer.cache?.input ?? layerData[index - 1]?.cache?.layer_output;
            const inputHeatmap = addHeatmap(layerMesh, layer, incomingValues, "input");
            if (inputHeatmap) modelGroup.add(inputHeatmap);

            if (index === lastHeatmapLayerIndex) {
                const outputHeatmap = addHeatmap(layerMesh, layer, layer.cache?.layer_output, "output");
                if (outputHeatmap) modelGroup.add(outputHeatmap);
            }
        }
    });

    // Position the grid floor below the tallest input shape.
    let maxHeight = 0;
    layerData.forEach(l => {
        if (l.inputShape) maxHeight = Math.max(maxHeight, l.inputShape[0] || 0);
    });
    gridHelper.position.y = -Math.max(20, maxHeight / 2 + 10);

    // Generate new connection particles
    const dataFlowGroup = createDataFlowParticles(animatedLayers);
    modelGroup.add(dataFlowGroup);

    const box = new THREE.Box3().setFromObject(modelGroup);
    const center = new THREE.Vector3();
    box.getCenter(center);

    controls.target.copy(center);
    controls.update();

    return { animatedLayers, dataFlowGroup };
}
