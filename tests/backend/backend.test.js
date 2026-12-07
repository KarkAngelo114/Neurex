/**
 * Public compute-backend and device-detection APIs:
 * backend.setComputeBackend(), devices.OpenCLFindDedicatedDevice() and
 * utils.OpenCL_detectGPU().
 */

const nrx = require('../../index.js');
const { setComputeBackend } = nrx.backend;
const { OpenCLFindDedicatedDevice } = nrx.devices;
const { OpenCL_detectGPU } = nrx.utils;
const { silenceConsole } = require('../helpers/testUtils');

describe('backend.setComputeBackend()', () => {
    afterEach(() => {
        // Leave the process on the default backend so later suites are unaffected.
        const restore = silenceConsole();
        try {
            setComputeBackend('cpu');
        } catch (_) {
            // The default must always be accepted; a failure here is not under test.
        } finally {
            restore();
        }
    });

    test.each(['cpu', 'pure-js', 'CPU', 'Pure-JS'])('accepts %s', (backend) => {
        const restore = silenceConsole();

        try {
            expect(() => setComputeBackend(backend)).not.toThrow();
        } finally {
            restore();
        }
    });

    test('rejects an unsupported backend name', () => {
        const restore = silenceConsole();

        try {
            expect(() => setComputeBackend('cuda')).toThrow();
        } finally {
            restore();
        }
    });

    test('rejects an empty backend name', () => {
        const restore = silenceConsole();

        try {
            expect(() => setComputeBackend('')).toThrow();
        } finally {
            restore();
        }
    });

    test('rejects a non-string backend value', () => {
        const restore = silenceConsole();

        try {
            expect(() => setComputeBackend(42)).toThrow();
        } finally {
            restore();
        }
    });
});

describe('device detection', () => {
    test('OpenCL_detectGPU() returns an object with an ok flag', () => {
        const result = OpenCL_detectGPU();

        expect(typeof result).toBe('object');
        expect(result).not.toBeNull();
        expect(typeof result.ok).toBe('boolean');
        if (result.ok) {
            expect(Array.isArray(result.devices)).toBe(true);
        }
    });

    test('OpenCLFindDedicatedDevice() returns a boolean without throwing', () => {
        const restore = silenceConsole();

        try {
            expect(typeof OpenCLFindDedicatedDevice()).toBe('boolean');
        } finally {
            restore();
        }
    });
});
