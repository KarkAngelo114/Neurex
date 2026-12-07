/**
 * Public `CsvDataHandler` coverage: file reading, column operations,
 * normalization, trimming, display and export.
 */

const fs = require('fs');
const path = require('path');

const nrx = require('../../index.js');
const { CsvDataHandler } = nrx;
const { inTempDir, silenceConsole } = require('../helpers/testUtils');

const CSV_CONTENT = 'name,age,score\nAlice,30,0.5\nBob,24,0.9\n';

describe('CsvDataHandler.read_csv()', () => {
    test('reads rows and separates column names', async () => {
        await inTempDir(async () => {
            fs.writeFileSync('people.csv', CSV_CONTENT);
            const loader = new CsvDataHandler();

            const data = loader.read_csv('people.csv');

            expect(data).toEqual([['Alice', '30', '0.5'], ['Bob', '24', '0.9']]);
            expect(loader.columnNames).toEqual(['name', 'age', 'score']);
            expect(loader.fileName).toBe('people.csv');
        });
    });

    test('throws when no filename is given', () => {
        expect(() => new CsvDataHandler().read_csv()).toThrow();
    });

    test('throws for a non-csv extension', async () => {
        await inTempDir(async () => {
            fs.writeFileSync('data.txt', 'a,b\n1,2');
            expect(() => new CsvDataHandler().read_csv('data.txt')).toThrow(/Unsupported file extension/);
        });
    });

    test('throws a readable error when the file is missing', async () => {
        await inTempDir(async () => {
            expect(() => new CsvDataHandler().read_csv('missing.csv')).toThrow(/File not found/);
        });
    });

    test('returns an empty array for a whitespace-only file', async () => {
        await inTempDir(async () => {
            fs.writeFileSync('empty.csv', '\n  \n');
            const loader = new CsvDataHandler();

            expect(loader.read_csv('empty.csv')).toEqual([]);
            expect(loader.columnNames).toEqual([]);
        });
    });
});

describe('CsvDataHandler data helpers', () => {
    test('rowsToInt() converts every cell to a number', () => {
        const loader = new CsvDataHandler();
        expect(loader.rowsToInt([['1', '2'], ['3.5', '4']])).toEqual([[1, 2], [3.5, 4]]);
    });

    test('rowsToInt() throws without data', () => {
        expect(() => new CsvDataHandler().rowsToInt()).toThrow();
    });

    test('getRowElements() keeps the first N cells of each row', () => {
        const loader = new CsvDataHandler();
        expect(loader.getRowElements(2, [[1, 2, 3], [4, 5, 6]])).toEqual([[1, 2], [4, 5]]);
    });

    test('getRowElements() rejects an invalid range', () => {
        const loader = new CsvDataHandler();
        expect(() => loader.getRowElements(-1, [[1]])).toThrow();
        expect(() => loader.getRowElements('2', [[1]])).toThrow();
    });

    test('trimRows() keeps only the requested leading rows', () => {
        const loader = new CsvDataHandler();
        // The implementation does not validate its arguments (the doc says it throws).
        expect(loader.trimRows(2, [[1], [2], [3]])).toEqual([[1], [2]]);
    });

    test('removeColumns() drops named columns and updates columnNames', () => {
        const loader = new CsvDataHandler();
        loader.columnNames = ['A', 'B', 'C'];

        const result = loader.removeColumns(['B'], [['a1', 'b1', 'c1'], ['a2', 'b2', 'c2']]);

        expect(result).toEqual([['a1', 'c1'], ['a2', 'c2']]);
        expect(loader.columnNames).toEqual(['A', 'C']);
    });

    test('removeColumns() throws for an unknown column', () => {
        const loader = new CsvDataHandler();
        loader.columnNames = ['A'];
        expect(() => loader.removeColumns(['Z'], [['a']])).toThrow(/not found/);
    });

    test('extractColumn() returns a nested column array and mutates the rows', () => {
        const loader = new CsvDataHandler();
        loader.columnNames = ['A', 'B', 'C'];
        const rows = [['a1', 'b1', 'c1'], ['a2', 'b2', 'c2']];

        const extracted = loader.extractColumn('B', rows);

        // index.d.ts documents a flat array, but the implementation returns
        // one single-element array per row. Logged in TEST_REPORT.txt.
        expect(extracted).toEqual([['b1'], ['b2']]);
        expect(rows).toEqual([['a1', 'c1'], ['a2', 'c2']]);
        expect(loader.columnNames).toEqual(['A', 'C']);
    });

    test('extractColumn() throws for an unknown column', () => {
        const loader = new CsvDataHandler();
        loader.columnNames = ['A'];
        expect(() => loader.extractColumn('B', [['a']])).toThrow(/not found/);
    });

    test('normalize() MinMax-scales numeric data', () => {
        const loader = new CsvDataHandler();
        const normalized = loader.normalize('MinMax', [[1, 2], [3, 4]]);

        expect(normalized).toEqual([[0, 0], [1, 1]]);
    });

    test('normalize() swallows an unsupported method and returns undefined', () => {
        const restore = silenceConsole();

        try {
            expect(new CsvDataHandler().normalize('ZScore', [[1]])).toBeUndefined();
        } finally {
            restore();
        }
    });
});

describe('CsvDataHandler output helpers', () => {
    test('tabularize() prints headers and rows', () => {
        const restore = silenceConsole();

        try {
            const loader = new CsvDataHandler();
            loader.columnNames = ['Name', 'Age'];

            expect(() => loader.tabularize([['Alice', 30], ['Bob', 24]])).not.toThrow();
            expect(console.log).toHaveBeenCalled();
        } finally {
            restore();
        }
    });

    test('tabularize() throws without data', () => {
        expect(() => new CsvDataHandler().tabularize([])).toThrow();
    });

    test('exportCSV() writes a header row plus escaped data', async () => {
        await inTempDir(async (dir) => {
            const restore = silenceConsole();

            try {
                const loader = new CsvDataHandler();
                loader.columnNames = ['name', 'note'];

                loader.exportCSV('exported', [['Alice', 'hello, world'], ['Bob', 'ok']]);

                const written = fs.readFileSync(path.join(dir, 'exported.csv'), 'utf-8');
                expect(written.split('\n')[0]).toBe('name,note');
                expect(written).toContain('"hello, world"');
            } finally {
                restore();
            }
        });
    });
});
