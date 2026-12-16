import * as THREE from "three";
import { FontLoader } from "three/addons/loaders/FontLoader.js";
import { TextGeometry } from "three/addons/geometries/TextGeometry.js";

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
    state.currentZ += depth / 2 + state.baseGap;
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

// Maps a fixed value in [0, 1] to a warm RGB color.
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

// Adds value-colored output textures to both ends of a rendered layer.
// Values <= 0 use the darkest warm color and values >= 1 use the lightest.
export function addOutputHeatmap(layerMesh, layer) {
    const output = layer.cache?.layer_output;
    if (!output || typeof output.length !== "number" || output.length === 0) return;

    const values = output;
    const dimensions = (layer.outputShape || []).filter(value => Number.isInteger(value) && value > 1);
    let columns;
    let rows;

    if (dimensions.length >= 3 && dimensions.reduce((product, value) => product * value, 1) === values.length) {
        rows = dimensions[0];
        columns = dimensions.slice(1).reduce((product, value) => product * value, 1);
    } else if (dimensions.length === 2 && dimensions[0] * dimensions[1] === values.length) {
        [columns, rows] = dimensions;
    } else if (dimensions.length === 1 && dimensions[0] === values.length) {
        columns = dimensions[0];
        rows = 1;
    } else {
        columns = Math.ceil(Math.sqrt(values.length));
        rows = Math.ceil(values.length / columns);
    }

    const textureWidth = Math.min(columns, 256);
    const textureHeight = Math.min(rows, 256);
    const pixels = new Uint8Array(textureWidth * textureHeight * 4);

    for (let y = 0; y < textureHeight; y++) {
        const sourceY = Math.min(rows - 1, Math.floor(y * rows / textureHeight));
        for (let x = 0; x < textureWidth; x++) {
            const sourceX = Math.min(columns - 1, Math.floor(x * columns / textureWidth));
            const value = Number(values[sourceY * columns + sourceX]);
            const [red, green, blue] = warmColor(value);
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
    texture.needsUpdate = true;

    const cubeGeometry = layerMesh.geometry.parameters;
    const planeGeometry = new THREE.PlaneGeometry(cubeGeometry.width, cubeGeometry.height);
    const material = new THREE.MeshBasicMaterial({
        map: texture,
        transparent: true,
        opacity: 0.9,
        side: THREE.DoubleSide,
        depthWrite: false,
    });

    // Draw on both Z faces so the heatmap is visible from either side.
    const frontHeatmap = new THREE.Mesh(planeGeometry, material);
    frontHeatmap.position.z = -cubeGeometry.depth / 2 - 0.05;
    frontHeatmap.renderOrder = 1;
    frontHeatmap.userData.outputHeatmapTexture = texture;
    frontHeatmap.userData.outputHeatmapGeometry = planeGeometry;
    frontHeatmap.userData.outputHeatmapMaterial = material;
    layerMesh.add(frontHeatmap);

    const backHeatmap = new THREE.Mesh(planeGeometry, material);
    backHeatmap.position.z = cubeGeometry.depth / 2 + 0.05;
    backHeatmap.renderOrder = 1;
    layerMesh.add(backHeatmap);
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
