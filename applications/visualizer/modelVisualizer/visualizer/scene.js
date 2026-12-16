import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// Sets up the Three.js scene, camera, renderer, controls, lights and grid.
export function createSceneController(viewer, gridButton) {
    let height = viewer.clientHeight;
    let width = viewer.clientWidth;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(60, width / height, 0.5, 1000);

    const modelGroup = new THREE.Group();
    scene.add(modelGroup);

    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(window.devicePixelRatio);
    viewer.appendChild(renderer.domElement);

    camera.position.set(-50, 20, -50);
    camera.lookAt(0, 0, 0);

    const ambient = new THREE.AmbientLight(0xffffff, 1);
    scene.add(ambient);

    const sun = new THREE.DirectionalLight(0xffffff, 2);
    sun.position.set(5, 5, 5);
    scene.add(sun);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 2, 0);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    const gridHelper = new THREE.GridHelper(5000, 500);
    gridHelper.position.y = -20;

    let gridVisible = true;
    scene.add(gridHelper);
    gridButton.innerText = "Disable Grid";

    function toggleGrid() {
        gridVisible = !gridVisible;
        if (gridVisible) {
            scene.add(gridHelper);
            gridButton.innerText = "Disable Grid";
        } else {
            scene.remove(gridHelper);
            gridButton.innerText = "Enable Grid";
        }
    }

    function resize() {
        const w = viewer.clientWidth;
        const h = viewer.clientHeight;
        renderer.setSize(w, h);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
    }

    function render() {
        renderer.render(scene, camera);
        controls.update();
    }

    return { scene, camera, renderer, controls, modelGroup, gridHelper, toggleGrid, resize, render };
}
