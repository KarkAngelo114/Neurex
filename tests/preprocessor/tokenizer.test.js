/**
 * Public tokenizer utilities: tokenize(), buildVocab(), buildWord2Id() and
 * Encode().
 */

const nrx = require('../../index.js');
const { tokenize, buildVocab, buildWord2Id, Encode, BPE_text_tokenizer } = nrx.preprocessors;

describe('tokenize()', () => {
    test('lowercases and separates words and punctuation', () => {
        expect(tokenize('Hello, World!')).toEqual(['hello', ',', 'world', '!']);
    });

    test('keeps numeric tokens and apostrophes inside words', () => {
        expect(tokenize("It's 2026")).toEqual(["it's", '2026']);
    });

    test('pads to the minimum length when options are provided', () => {
        const tokens = tokenize('hi', { minLen: 5, filler: '<PAD>' });

        expect(tokens).toHaveLength(5);
        expect(tokens.filter((token) => token === '<PAD>')).toHaveLength(4);
    });

    test('uses default filler and minLen when omitted', () => {
        const tokens = tokenize('hi', {});

        expect(tokens).toHaveLength(10);
        expect(tokens.slice(1)).toEqual(Array(9).fill('<NONE>'));
    });
});

describe('buildVocab()', () => {
    test('deduplicates tokens across a corpus', () => {
        // flatMap passes its index as the tokenizer's options argument, so each
        // sentence is padded to 10 tokens before the vocabulary is built.
        // Characterized here; logged in TEST_REPORT.txt.
        expect(buildVocab(['hello world', 'world of code']))
            .toEqual(['<PAD>', '<UNK>', 'hello', 'world', 'of', 'code', '<NONE>']);
    });

    test('accepts a single sentence', () => {
        expect(buildVocab('one two two')).toEqual(['<PAD>', '<UNK>', 'one', 'two']);
    });
});

describe('buildWord2Id()', () => {
    test('reserves <PAD> and <UNK> before assigning token IDs', () => {
        const vocab = buildVocab('hello world');
        const word2id = buildWord2Id(vocab);

        expect(word2id).toEqual({ '<PAD>': 0, '<UNK>': 1, hello: 2, world: 3 });
    });

    test('keeps special token IDs when the vocabulary already contains them', () => {
        const word2id = buildWord2Id(['<PAD>', '<UNK>', 'hello']);

        expect(word2id).toEqual({ '<PAD>': 0, '<UNK>': 1, hello: 2 });
    });

    test('keeps special token IDs when they appear again later in the vocabulary', () => {
        const word2id = buildWord2Id(['hello', '<PAD>', '<UNK>']);

        expect(word2id).toEqual({ '<PAD>': 0, '<UNK>': 1, hello: 2 });
    });
});

describe('Encode()', () => {
    const word2id = buildWord2Id(['hello', 'world']);

    test('maps known tokens to IDs and pads to max_length', () => {
        expect(Encode('hello world', word2id, 5)).toEqual([2, 3, 0, 0, 0]);
    });

    test('uses <UNK> for unknown tokens', () => {
        expect(Encode('hello unknown', word2id, 2)).toEqual([2, 1]);
    });

    test('truncates sequences longer than max_length', () => {
        expect(Encode('hello world hello', word2id, 2)).toEqual([2, 3]);
    });

    test('uses the vocabulary <PAD> ID for tokens and generated padding', () => {
        const customWord2Id = { '<PAD>': 3, '<UNK>': 1 };

        expect(Encode('<PAD>', customWord2Id, 2)).toEqual([3, 3]);
        expect(Encode('<PAD>', customWord2Id, {
            max_length: 2,
            tokenization_level: 'sub-word-level'
        })).toEqual([3, 3]);
    });
});

describe('BPE_text_tokenizer()', () => {
    test('decodes token IDs to strings and ignores padding', () => {
        const tokenizer = BPE_text_tokenizer('hello world', { vocabSize: 100 });
        const tokenIds = tokenizer.encode('hello world', { maxLength: 4 });

        expect(tokenizer.decode(tokenIds, tokenizer.word2id)).toBe('hello world');
    });

    test('reports token IDs that are not in the vocabulary', () => {
        const tokenizer = BPE_text_tokenizer('hello world', { vocabSize: 100 });

        expect(() => tokenizer.decode([999], tokenizer.word2id))
            .toThrow('INVALID_TOKEN_ID: 999');
    });
});
