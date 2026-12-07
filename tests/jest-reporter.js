const path = require('path');
const ExcelJS = require('exceljs');

class JestExcelReporter {
    /**
     * Jest 30 calls reporters with (testContexts, aggregatedResults); older
     * versions passed the aggregated result first. Accept both shapes.
     */
    async onRunComplete(testContexts, aggregatedResults) {
        const results = aggregatedResults?.testResults ? aggregatedResults : testContexts;
        const workbook = new ExcelJS.Workbook();

        const worksheet = workbook.addWorksheet('Test Results');

        // Define Excel columns
        worksheet.columns = [
            { header: 'Test ID', key: 'test_id', width: 15 },
            { header: 'Suite', key: 'suite', width: 30 },
            { header: 'Test Description', key: 'description', width: 55 },
            {header: 'Expected Result', key: 'expected', width: 40}, // expected outcome
            {header: 'Resulted outcome', key: 'outcome', width: 40}, // what the resulted outcome produced during test
            { header: 'Remark', key: 'remark', width: 18 },
        ];

        let testCounter = 1;

        // Collect all test results
        for (const suite of results.testResults) {
            const suiteName = suite.testFilePath.split(/[\\/]/).pop();

            for (const test of suite.testResults) {
                const status = test.status.toUpperCase();

                const row = worksheet.addRow({
                    test_id: `TC-${String(testCounter)}-${suiteName}`,
                    suite: suiteName,
                    description: test.fullName,
                    expected: test?.expected || "N/A",
                    outcome: test?.outcome || "N/A",
                    remark: status,
                });

                // Color-code test results
                const remarkCell = row.getCell('remark');

                if (test.status === 'passed') {
                    remarkCell.fill = {
                        type: 'pattern',
                        pattern: 'solid',
                        fgColor: { argb: 'FFC6EFCE' },
                    };

                    remarkCell.font = {
                        color: { argb: 'FF006100' },
                        bold: true,
                    };
                } else if (test.status === 'failed') {
                    remarkCell.fill = {
                        type: 'pattern',
                        pattern: 'solid',
                        fgColor: { argb: 'FFFFC7CE' },
                    };

                    remarkCell.font = {
                        color: { argb: 'FF9C0006' },
                        bold: true,
                    };
                } else {
                    remarkCell.fill = {
                        type: 'pattern',
                        pattern: 'solid',
                        fgColor: { argb: 'FFFFEB9C' },
                    };
                }

                testCounter++;
            }
        }

        // Format header
        worksheet.getRow(1).font = {
            bold: true,
            color: { argb: 'FFFFFFFF' },
        };

        worksheet.getRow(1).fill = {
            type: 'pattern',
            pattern: 'solid',
            fgColor: { argb: 'FF4472C4' },
        };

        // Add borders
        worksheet.eachRow((row) => {
            row.eachCell((cell) => {
                cell.border = {
                    top: { style: 'thin' },
                    left: { style: 'thin' },
                    bottom: { style: 'thin' },
                    right: { style: 'thin' },
                };
            });
        });

        // Generate the Excel report next to this reporter, inside tests/.
        await workbook.xlsx.writeFile(path.join(__dirname, 'jest-test-results.xlsx'));

        console.log('Excel test report generated successfully!');
    }
}

module.exports = JestExcelReporter;