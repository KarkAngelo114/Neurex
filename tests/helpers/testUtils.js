/**
 * Shared helpers for the public-API test suites.
 *
 * Nothing in this file is a test suite; Jest only collects files matching
 * `*.test.js`, so keeping helpers here avoids treating them as tests.
 */

const fs = require('fs');
const os = require('os');
const path = require('path');

/**
 * Native bindings allocate their arrays outside Jest's VM realm, so
 * `instanceof Float32Array` is unreliable inside tests. This brand check uses
 * the object's internal class tag instead.
 */
function isFloat32Array(value) {
    return Object.prototype.toString.call(value) === '[object Float32Array]';
}

/**
 * Silences the engine's console output (training logs, summaries, expected
 * error messages) for the duration of one test.
 * @returns {Function} restore function; always call it in a `finally` block.
 */
function silenceConsole() {
    const spies = [
        jest.spyOn(console, 'log').mockImplementation(() => {}),
        jest.spyOn(console, 'warn').mockImplementation(() => {}),
        jest.spyOn(console, 'error').mockImplementation(() => {}),
        jest.spyOn(process.stdout, 'write').mockImplementation(() => true)
    ];

    return () => spies.forEach((spy) => spy.mockRestore());
}

/**
 * Runs `fn` with the process cwd pointed at a fresh temporary directory. Model
 * save/load, CSV export, image loading and ONNX export all resolve paths
 * against `process.cwd()`, so tests isolate their file writes this way.
 * @param {(dir: string) => any} fn callback receiving the temp directory path
 */
async function inTempDir(fn) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'neurex-test-'));
    const previousCwd = process.cwd();

    process.chdir(dir);
    try {
        return await fn(dir);
    } finally {
        process.chdir(previousCwd);
        fs.rmSync(dir, { recursive: true, force: true });
    }
}

module.exports = {
    isFloat32Array,
    silenceConsole,
    inTempDir
};
