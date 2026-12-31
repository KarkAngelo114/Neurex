/**
 * Public image-loading utilities. Fixtures are generated on the fly with
 * sharp so the suite does not depend on binary test assets.
 */

const fs = require('fs');
const path = require('path');
const sharp = require('sharp');

const nrx = require('../../index.js');
const {
    load_single_image,
    load_multiple_images,
    load_images_from_directory
} = nrx.preprocessors;
const { inTempDir, isFloat32Array, silenceConsole } = require('../helpers/testUtils');

/**
 * Writes a solid-colour PNG of the given size.
 * @param {string} filePath destination path
 * @param {number} size edge length in pixels
 */
async function writeFixtureImage(filePath, size = 4) {
    await sharp({
        create: {
            width: size,
            height: size,
            channels: 3,
            background: { r: 255, g: 0, b: 0 }
        }
    }).png().toFile(filePath);
}

describe('load_single_image()', () => {
    test('loads, resizes and normalizes one image', async () => {
        await inTempDir(async (dir) => {
            const restore = silenceConsole();

            try {
                const imagePath = path.join(dir, 'red.png');
                await writeFixtureImage(imagePath);

                const result = await load_single_image(imagePath, [4, 4], 'rgb');

                expect(result.datasets).toHaveLength(1);
                expect(isFloat32Array(result.datasets[0])).toBe(true);
                expect(result.shape).toEqual([4, 4, 3]);
                expect(result.datasets[0]).toHaveLength(4 * 4 * 3);
                expect(result.filename).toBe('red');
                expect(Math.max(...result.datasets[0])).toBeLessThanOrEqual(1);
            } finally {
                restore();
            }
        });
    });

    test('supports grayscale output', async () => {
        await inTempDir(async (dir) => {
            const restore = silenceConsole();

            try {
                const imagePath = path.join(dir, 'red.png');
                await writeFixtureImage(imagePath);

                const result = await load_single_image(imagePath, [2, 2], 'grayscale');

                expect(result.shape).toEqual([2, 2, 1]);
                expect(result.datasets[0]).toHaveLength(4);
            } finally {
                restore();
            }
        });
    });
});

describe('load_multiple_images()', () => {
    test('loads every image in a folder and reports paths and names', async () => {
        await inTempDir(async (dir) => {
            const restore = silenceConsole();

            try {
                await writeFixtureImage(path.join(dir, 'first.png'), 3);
                await writeFixtureImage(path.join(dir, 'second.png'), 3);

                const result = await load_multiple_images(dir, [3, 3], 'grayscale');

                expect(result.datasets).toHaveLength(2);
                expect(result.filenames.sort()).toEqual(['first', 'second']);
                expect(result.paths).toHaveLength(2);
                expect(result.datasets.every(isFloat32Array)).toBe(true);
            } finally {
                restore();
            }
        });
    });
});

describe('load_images_from_directory()', () => {
    test('infers class names from subfolders and one-hot encodes labels', async () => {
        await inTempDir(async (dir) => {
            const restore = silenceConsole();

            try {
                fs.mkdirSync(path.join(dir, 'cats'));
                fs.mkdirSync(path.join(dir, 'dogs'));
                await writeFixtureImage(path.join(dir, 'cats', 'cat1.png'));
                await writeFixtureImage(path.join(dir, 'dogs', 'dog1.png'));

                const result = await load_images_from_directory(
                    dir, [4, 4], 'grayscale', 'categorical', 10
                );

                expect(result.classes.sort()).toEqual(['cats', 'dogs']);
                expect(result.datasets).toHaveLength(2);
                expect(result.labels).toHaveLength(2);
                expect(result.targetY).toHaveLength(2);
                expect(result.targetY[0]).toHaveLength(2);
            } finally {
                restore();
            }
        });
    });

    test('supports sparse label mode', async () => {
        await inTempDir(async (dir) => {
            const restore = silenceConsole();

            try {
                fs.mkdirSync(path.join(dir, 'a'));
                fs.mkdirSync(path.join(dir, 'b'));
                await writeFixtureImage(path.join(dir, 'a', 'one.png'));
                await writeFixtureImage(path.join(dir, 'b', 'two.png'));

                const result = await load_images_from_directory(dir, [2, 2], 'grayscale', 'sparse', 10);

                expect(result.targetY.flat().every((value) => value === 0 || value === 1)).toBe(true);
            } finally {
                restore();
            }
        });
    });

    test('respects limit_per_class', async () => {
        await inTempDir(async (dir) => {
            const restore = silenceConsole();

            try {
                fs.mkdirSync(path.join(dir, 'a'));
                fs.mkdirSync(path.join(dir, 'b'));
                await writeFixtureImage(path.join(dir, 'a', 'one.png'));
                await writeFixtureImage(path.join(dir, 'a', 'two.png'));
                await writeFixtureImage(path.join(dir, 'b', 'three.png'));

                const result = await load_images_from_directory(dir, [2, 2], 'grayscale', 'categorical', 1);

                expect(result.datasets).toHaveLength(2);
            } finally {
                restore();
            }
        });
    });

    test('rejects a missing label mode before touching the filesystem', async () => {
        // The default limit_per_class of 0 is also logged as a defect: the
        // loader breaks before reading any image when it is left at 0.
        await expect(load_images_from_directory('unused', [2, 2], 'grayscale'))
            .rejects.toThrow();
    });

    test('rejects an unsupported label mode', async () => {
        await expect(load_images_from_directory('unused', [2, 2], 'grayscale', 'onehot'))
            .rejects.toThrow();
    });
});
