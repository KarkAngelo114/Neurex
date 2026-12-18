import * as THREE from "three";
import { FontLoader } from "three/addons/loaders/FontLoader.js";
import { TextGeometry } from "three/addons/geometries/TextGeometry.js";
import {
    HEATMAP_LAYER_CLEARANCE,
    LAYER_GAP_PER_SIZE_UNIT,
    MAX_LAYER_GAP_CLEARANCE,
} from "./constants.js";

const fontLoader = new FontLoader();
const reshapeFont = fontLoader.loadAsync(
    "https://cdn.jsdelivr.net/npm/three@0.180.0/examples/fonts/helvetiker_regular.typeface.json"
);

// Returns the Z position for the next layer and advances state.currentZ.
// Matches the original layout: layers sit at depth/2 from their gap boundary.
export function allocateZ(state, depth = 0) {
    if (state.index > 0) state.currentZ += depth / 2;
    else state.currentZ = depth / 2;

    const centerZ = state.currentZ;
    const footprintClearance = Math.min((state.currentFootprint || 0) * LAYER_GAP_PER_SIZE_UNIT, MAX_LAYER_GAP_CLEARANCE);

    state.currentZ += depth / 2 + state.baseGap + footprintClearance;
    return centerZ;
}

// Creates a box mesh with an optional outline wireframe.
export const createCube = ({ width = 1, height = 1, depth = 1, color = 0x4f8cff, opacity = 0.8, outlineColor = null } = {}) => {
    const maxHeight = height > 2000 ? 2000 : height;
    const maxWidth = width > 2000 ? 2000 : width;
    const maxDepth = depth > 2000 ? 2000 : depth;

    const geometry = new THREE.BoxGeometry(maxWidth, maxHeight, maxDepth);
    const material = new THREE.MeshStandardMaterial({
        color,
        transparent: opacity < 1,
        opacity,
    });

    const mesh = new THREE.Mesh(geometry, material);

    if (outlineColor !== null) {
        const edges = new THREE.EdgesGeometry(geometry);
        const lineMaterial = new THREE.LineBasicMaterial({ color: outlineColor });
        const wireframe = new THREE.LineSegments(edges, lineMaterial);
        mesh.add(wireframe);
    }

    return mesh;
};

// Warm color scale from dark (<= 0) to light (>= 1).
const WARM_SCALE = [
    [45, 12, 14],    // 0.00: darkest warm (deep brown-red)
    [120, 24, 16],   // 0.25: dark red
    [196, 65, 18],   // 0.50: red-orange
    [244, 140, 34],  // 0.75: orange
    [255, 244, 196], // 1.00: light warm cream
];

// Maps a normalized value in [0, 1] to a warm RGB color.
function warmColor(value) {
    const t = Number.isFinite(value) ? clamp(value, 0, 1) : 0;
    const scaled = t * (WARM_SCALE.length - 1);
    const segment = Math.min(WARM_SCALE.length - 2, Math.floor(scaled));
    const blend = scaled - segment;
    const start = WARM_SCALE[segment];
    const end = WARM_SCALE[segment + 1];

    return [
        start[0] + (end[0] - start[0]) * blend,
        start[1] + (end[1] - start[1]) * blend,
        start[2] + (end[2] - start[2]) * blend,
    ];
}

// Adds a shape-aware input or output plane beside the layer.
export function addHeatmap(layerMesh, layer, values, kind) {
    if (!values || typeof values.length !== "number" || values.length === 0) return;

    let dimensions = kind === "input" ? layer.inputShape : layer.outputShape;
    const shapeIsValid =
        Array.isArray(dimensions) &&
        dimensions.length > 0 &&
        dimensions.every(value => Number.isInteger(value) && value > 0) &&
        dimensions.reduce((product, value) => product * value, 1) === values.length;

    if (!shapeIsValid) {
        const fallbackColumns = Math.ceil(Math.sqrt(values.length));
        dimensions = [Math.ceil(values.length / fallbackColumns), fallbackColumns];
    } else {
        dimensions = dimensions.slice();
    }

    while (dimensions.length > 2 && dimensions[0] === 1) dimensions.shift();

    let rows;
    let columns;
    let channelCount = 1;
    let channelsFirst = false;

    if (dimensions.length === 3) {
        [rows, columns, channelCount] = dimensions;
    } else if (dimensions.length > 3) {
        rows = dimensions[dimensions.length - 2];
        columns = dimensions[dimensions.length - 1];
        channelCount = dimensions.slice(0, -2).reduce((product, value) => product * value, 1);
        channelsFirst = true;
    } else if (dimensions.length === 2) {
        [rows, columns] = dimensions;
    } else {
        rows = 1;
        columns = dimensions[0] || 1;
    }

    const heatmapValues = new Float32Array(rows * columns);
    let minValue = Infinity;
    let maxValue = -Infinity;

    for (let y = 0; y < rows; y++) {
        for (let x = 0; x < columns; x++) {
            let sum = 0;
            let count = 0;
            for (let channel = 0; channel < channelCount; channel++) {
                const index = channelsFirst
                    ? (channel * rows + y) * columns + x
                    : (y * columns + x) * channelCount + channel;
                const value = Number(values[index]);
                if (!Number.isFinite(value)) continue;
                sum += value;
                count++;
            }

            const value = count > 0 ? sum / count : NaN;
            heatmapValues[y * columns + x] = value;
            if (Number.isFinite(value)) {
                minValue = Math.min(minValue, value);
                maxValue = Math.max(maxValue, value);
            }
        }
    }

    const textureWidth = Math.min(columns, 256);
    const textureHeight = Math.min(rows, 256);
    const pixels = new Uint8Array(textureWidth * textureHeight * 4);

    for (let y = 0; y < textureHeight; y++) {
        const sourceY = Math.min(rows - 1, Math.floor(y * rows / textureHeight));
        for (let x = 0; x < textureWidth; x++) {
            const mappedX = Math.min(columns - 1, Math.floor(x * columns / textureWidth));
            const sourceX = columns - 1 - mappedX;
            const heatmapValue = heatmapValues[sourceY * columns + sourceX];
            const normalizedValue =
                Number.isFinite(heatmapValue) && maxValue > minValue
                    ? (heatmapValue - minValue) / (maxValue - minValue)
                    : 0.5;
            const [red, green, blue] = warmColor(normalizedValue);
            const pixelIndex = (y * textureWidth + x) * 4;

            pixels[pixelIndex] = Math.round(red);
            pixels[pixelIndex + 1] = Math.round(green);
            pixels[pixelIndex + 2] = Math.round(blue);
            pixels[pixelIndex + 3] = 255;
        }
    }

    const texture = new THREE.DataTexture(pixels, textureWidth, textureHeight, THREE.RGBAFormat);
    texture.magFilter = THREE.NearestFilter;
    texture.minFilter = THREE.NearestFilter;
    texture.flipY = true;
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.needsUpdate = true;

    const planeWidth = Math.min(columns, 224);
    const planeHeight = Math.min(rows, 224);
    const planeGeometry = new THREE.PlaneGeometry(planeWidth, planeHeight);
    const material = new THREE.MeshBasicMaterial({
        map: texture,
        side: THREE.DoubleSide,
    });

    const heatmap = new THREE.Mesh(planeGeometry, material);
    const layerBounds = new THREE.Box3().setFromObject(layerMesh);
    heatmap.position.z = kind === "input"
        ? layerBounds.min.z - HEATMAP_LAYER_CLEARANCE
        : layerBounds.max.z + HEATMAP_LAYER_CLEARANCE;
    heatmap.renderOrder = 1;
    heatmap.userData = {
        ...layerMesh.userData,
        name: `${layerMesh.userData.name || layer.layer_name} ${kind === "input" ? "Input" : "Output"} Heatmap`,
        heatmapTexture: texture,
        heatmapGeometry: planeGeometry,
        heatmapMaterial: material,
    };

    return heatmap;
}

// Creates the wireframe box used as a sliding window indicator.
export function createSlidingWindow(width, height, depth, color) {
    const geom = new THREE.BoxGeometry(width, height, depth);
    const edges = new THREE.EdgesGeometry(geom);
    const lineMat = new THREE.LineBasicMaterial({ color, linewidth: 2 });
    const wireframe = new THREE.LineSegments(edges, lineMat);

    const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.25 });
    const fill = new THREE.Mesh(geom, mat);
    wireframe.add(fill);

    return wireframe;
}

// Adds a text label on top of a reshape block.
export async function addEngravedLabel(parent, label, surfaceWidth, surfaceDepth) {
    const font = await reshapeFont;
    const fontSize = Math.min(surfaceWidth / (label.length * 1.8), surfaceDepth * 0.45);
    const textGeometry = new TextGeometry(label, {
        font,
        size: fontSize,
        depth: 0.04,
        curveSegments: 4,
        bevelEnabled: true,
        bevelThickness: 0.15,
        bevelSize: 0.01,
        bevelSegments: 2,
    });

    textGeometry.computeBoundingBox();
    const textWidth = textGeometry.boundingBox.max.x - textGeometry.boundingBox.min.x;
    textGeometry.translate(-textWidth / 2, 0, -fontSize / 2);
    textGeometry.rotateX(-Math.PI / 2);

    const engravedText = new THREE.Mesh(
        textGeometry,
        new THREE.MeshStandardMaterial({
            color: 0xffff0,
            roughness: 0.9,
            metalness: 0.1,
        })
    );
    engravedText.position.y = 1;
    engravedText.position.z = 0;
    engravedText.userData = parent.userData;
    parent.add(engravedText);
}

// Adds L1 parameter stats to a layer's tooltip data when the layer has weights.
export function addParameterStats(layer, layerData) {
    if (!layer.weights?.length) return;

    layerData.weight_L1 = globalThis.L1_Mean(layer.weights);
    layerData.bias_L1 = globalThis.L1_Mean(layer.biases);
}

// Clamps a number between min and max.
export function clamp(value, min, max) {
    return Math.min(Math.max(value, min), max);
}
