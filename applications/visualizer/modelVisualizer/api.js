import * as THREE from "three";
import { createSceneController } from "./visualizer/scene.js";
import { renderModel } from "./visualizer/modelRenderer.js";
import { updateAnimations } from "./visualizer/animations.js";
import { updateDataFlowParticles } from "./visualizer/dataFlow.js";
import { updateHud, listLayers, formatTooltip, createPointerController } from "./visualizer/ui.js";

const ws = new WebSocket(`ws://${location.host}`);
const viewer = document.getElementById("renderer");
const tooltip = document.getElementById("tooltip");
const list = document.getElementById("list");
const gridButton = document.getElementById("gridControllerButton");
const heatMapButton = document.getElementById("OutputHeatMapControllerButton");

const sceneController = createSceneController(viewer, gridButton);
const pointer = createPointerController(viewer, tooltip);

const clock = new THREE.Clock();
const raycaster = new THREE.Raycaster();

let animatedLayers = [];
let dataFlowGroup = null;
let hoveredObject = null;
let originalEmissive = null;
let isHeatmapEnabled = false;
let data;

function renderCurrentModel() {
    if (!data?.layers) return;

    const result = renderModel(data.layers, {
        modelGroup: sceneController.modelGroup,
        gridHelper: sceneController.gridHelper,
        controls: sceneController.controls,
        enableOutputLayerAsHeatMap: isHeatmapEnabled
    });

    animatedLayers = result.animatedLayers;
    dataFlowGroup = result.dataFlowGroup;
}

// Handles incoming model data from the visualizer worker.
ws.onmessage = event => {
    const wsData = JSON.parse(event.data);
    data = wsData.type === "HISTORICAL_DATA" ? wsData.payload.at(-1) : wsData;

    if (!data?.layers) return;

    updateHud(data);
    listLayers(data.layers, list);
    renderCurrentModel();
};

// Highlights the hovered layer and shows its tooltip.
function updateHover() {
    raycaster.setFromCamera(pointer.mouse, sceneController.camera);
    const intersects = raycaster.intersectObjects(sceneController.modelGroup.children, false);

    if (intersects.length > 0) {
        const object = intersects[0].object;

        if (hoveredObject !== object) {
            if (hoveredObject && originalEmissive !== null && hoveredObject.material?.emissive) {
                hoveredObject.material.emissive.setHex(originalEmissive);
            }
            hoveredObject = object;
            const emissive = hoveredObject.material?.emissive;
            originalEmissive = emissive ? emissive.getHex() : null;
            if (emissive) emissive.setHex(0x555555);
            document.body.style.cursor = "pointer";

            if (object.userData && object.userData.name) {
                tooltip.innerHTML = formatTooltip(object);
                tooltip.style.display = "block";
            }
        }
    } else if (hoveredObject) {
        if (originalEmissive !== null && hoveredObject.material?.emissive) {
            hoveredObject.material.emissive.setHex(originalEmissive);
        }
        hoveredObject = null;
        originalEmissive = null;
        document.body.style.cursor = "default";
        tooltip.style.display = "none";
    }
}

function animate() {
    requestAnimationFrame(animate);

    const elapsedTime = clock.getElapsedTime();

    updateAnimations(animatedLayers, elapsedTime);
    updateHover();

    if (dataFlowGroup) {
        updateDataFlowParticles(dataFlowGroup, elapsedTime);
    }

    sceneController.render();
}

function toggleHeatmaps() {
    isHeatmapEnabled = !isHeatmapEnabled;
    heatMapButton.textContent = isHeatmapEnabled ? "Disable Heatmaps" : "Enable Heatmaps";
    renderCurrentModel();
}


window.addEventListener("resize", () => sceneController.resize());
window.gridDisplayController = sceneController.toggleGrid;
window.heatmapDisplayController = toggleHeatmaps;

animate();
