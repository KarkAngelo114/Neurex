import * as THREE from "three";
import { COLORS } from "./constants.js";

// Builds the paper-style residual connection: it leaves the start point,
// runs along the side of the model, then re-enters at the end point.
export function createResidualConnection({ startZ, level = 0 }, endZ) {
    const group = new THREE.Group();
    const color = COLORS.residual; // mossy green
    const material = new THREE.MeshBasicMaterial({ color });

    // Push the path outward on +X so it clears the layer blocks.
    const offsetX = 20 + level * 6;
    const zSpan = Math.max(endZ - startZ, 0.1);
    const zTurn = Math.min(0.8, Math.max(0.15, zSpan / 4));

    // Rounded path: out from start, along Z, then back inward at end.
    const points = [
        new THREE.Vector3(0, 0, startZ),
        new THREE.Vector3(offsetX * 0.5, 0, startZ),
        new THREE.Vector3(offsetX, 0, startZ + zTurn),
        new THREE.Vector3(offsetX, 0, (startZ + endZ) / 2),
        new THREE.Vector3(offsetX, 0, endZ - zTurn),
        new THREE.Vector3(offsetX * 0.5, 0, endZ),
        new THREE.Vector3(0, 0, endZ),
    ];
    const curve = new THREE.CatmullRomCurve3(points, false, "catmullrom", 0.5);
    const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 96, 0.25, 8, false), material);
    group.add(tube);

    // Junction nodes at the start and end connection points.
    const nodeGeo = new THREE.SphereGeometry(0.75, 12, 12);
    const startNode = new THREE.Mesh(nodeGeo, material);
    startNode.position.set(0, 0, startZ);
    group.add(startNode);

    const endNode = new THREE.Mesh(nodeGeo, material);
    endNode.position.set(0, 0, endZ);
    group.add(endNode);

    // Arrowhead protruding outward from the start point (+X).
    const arrowGeo = new THREE.ConeGeometry(0.6, 1.8, 10);
    const startArrow = new THREE.Mesh(arrowGeo, material);
    startArrow.rotation.z = -Math.PI / 2; // point along +X
    startArrow.position.set(Math.min(6, offsetX * 0.4), 0, startZ);
    group.add(startArrow);

    // Arrowhead pointing inward into the ending connection (-X).
    const endArrow = new THREE.Mesh(arrowGeo, material);
    endArrow.rotation.z = Math.PI / 2; // point along -X
    endArrow.position.set(2.4, 0, endZ);
    group.add(endArrow);

    return group;
}
