// Marks the last symbol of a word so BPE can learn suffixes (e.g. "ing</w>").
const BPE_END_OF_WORD = "</w>";
const BPE_SPECIAL_TOKENS = ["<PAD>", "<UNK>"];
// NUL keeps pair keys unambiguous (symbols themselves never contain NUL).
const BPE_PAIR_SEPARATOR = "\u0000";

const tokenize = (sentence, options) => {
    const tokenize = sentence.toLowerCase().match(/<\/?[\p{L}][\p{L}\p{N}-]*>|[\p{L}]+(?:'[\p{L}]+)*|\p{N}+|[^\p{L}\p{N}\s]/gu) || [];
    
    // if user wants to automatically pad the tokenized words
    if (options) {
        const minLength = options?.minLen || 10;
        const filler = options?.filler || "<NONE>";

        if (tokenize.length < minLength) {
            const neededPad = Math.abs(tokenize.length - minLength);
            for (let i = 0; i < neededPad; i++) {
                tokenize.push(filler); // raw token strings with filler
            }
        }
    }

    return tokenize;
};

function splitBySyllables(sentence) {
    // Regex to approximate English syllables
    const syllableRegex = /[^aeiouy]*[aeiouy]+(?:[^aeiouy]*$|[^aeiouy](?=[^aeiouy]))?/gi;

    return sentence.toLowerCase().trim().split(/\s+/).flatMap(token => {
        // 1. Separate leading punctuation, core word, and trailing punctuation
        const match = token.match(/^([^\w]*)(.*?)([^\w]*)$/);
        if (!match) return [token];

        const [, leadingPunct, word, trailingPunct] = match;
        if (!word) return [token]; // Token was only punctuation (e.g., "—")

        // 2. Break the clean word into syllables
        const syllables = word.match(syllableRegex) || [word];

        // 3. Reattach punctuation to the first and last syllables
        syllables[0] = leadingPunct + syllables[0];
        syllables[syllables.length - 1] += trailingPunct;

        return syllables;
    });
}

const buildVocab = (sentences, tokenization_level = "word-level") => {
    const SPECIAL_TOKENS = ["<PAD>", "<UNK>"];

    if (tokenization_level.toLowerCase() === "word-level") {
        const data = Array.isArray(sentences)
            ? sentences
            : [sentences];

        return [...SPECIAL_TOKENS, ...new Set(data.flatMap(tokenize))];
    }
    else if (tokenization_level.toLowerCase() === "sub-word-level") {
        const data = Array.isArray(sentences)
            ? sentences
            : [sentences];

        return [...SPECIAL_TOKENS, ...new Set(data.flatMap(splitBySyllables))];
    }
    else {
        console.error("[ERROR] Unknown tokenization strategy: ",tokenization_level);
        throw new Error("UNKOWN_TOKENIZATION_STRATEGY");
    }
    
};

const buildWord2Id = (vocab) => {
    const SPECIAL_TOKENS = ["<PAD>", "<UNK>"];
    return Object.fromEntries(
        [...new Set([...SPECIAL_TOKENS, ...vocab])].map((word, i) => [word, i])
    );
};

// Encode now just uses the pre-built word2id
const Encode = (sentence, word2id, options) => {
    const encodeOptions = typeof options === "number" ? { max_length: options } : (options || {});
    const max_length = encodeOptions?.max_length;
    const padding_position = encodeOptions.padding_position || "right"; // default is right
    const tokenization_level = encodeOptions.tokenization_level || "word-level"
    const padId = word2id["<PAD>"] ?? 0;
    const getTokenId = (token) => {
        const specialToken = token.toUpperCase();
        const vocabToken = BPE_SPECIAL_TOKENS.includes(specialToken) ? specialToken : token;
        return word2id[vocabToken] ?? word2id["<UNK>"];
    };

    let token_array;

    if (tokenization_level.toLowerCase() === "word-level") {
        token_array = tokenize(sentence).map(getTokenId);
    }
    else if (tokenization_level.toLowerCase() === "sub-word-level") {
        token_array = splitBySyllables(sentence).map(getTokenId);
    }
    else {
        console.error("[ERROR] Unknown tokenization strategy: ",tokenization_level);
        throw new Error("UNKOWN_TOKENIZATION_STRATEGY");
    }

    // sentences has different lengths, so we either pad (append 0s) or truncate the encoded input sentence
    
    // this block ensures to pad the input if it's less than the given max length
    if (max_length != undefined) {
        if (token_array.length < max_length) {
            const needed_length = max_length - token_array.length;
            const pad = new Array(needed_length).fill(padId);

            if (padding_position.toLowerCase() === "left") {
                token_array = [...pad, ...token_array];
            }
            else {
                token_array = [...token_array, ...pad];
            }
            
        }
        // this block is for truncating if the tokenize input is longer than the set maximumn length
        else if (token_array.length > max_length) {
            token_array.length = max_length;
        }
    }
   

    return token_array;
};


/**
 * Byte-Pair Encoding (`BPE`) is a subword tokenization algorithm that builds a vocabulary by repeatedly merging the most frequent adjacent pairs of characters or bytes in a text corpus
 *
 * @param {string|string[]} corpus A sentence or an array of sentences.
 * @param {{ type?: string, vocabSize?: number }} [options]
 * @returns {{ type: string, vocabSize: number, vocab: string[], word2id: Object, merges: Array<[string, string]>, encode: Function, decode: Function }}
 */
const BPE_text_tokenizer = (corpus, options = {}) => {
    const requestedVocabSize = Number.isInteger(options.vocabSize) ? options.vocabSize : 8000;

    if (requestedVocabSize < BPE_SPECIAL_TOKENS.length + 1) {
        throw new Error("INVALID_VOCAB_SIZE: vocabSize must be at least 3");
    }
    if (typeof corpus !== "string" && !Array.isArray(corpus)) {
        throw new Error("INVALID_CORPUS: expected a string or an array of strings");
    }

    // "low" -> ["l", "o", "w</w>"]
    const splitWordIntoSymbols = (word) => {
        const symbols = Array.from(word);
        if (symbols.length > 0) {
            symbols[symbols.length - 1] += BPE_END_OF_WORD;
        }
        return symbols;
    };

    // Counts adjacent symbol pairs across every word, weighted by word frequency.
    const countBpePairs = (wordFrequencies) => {
        const pairCounts = new Map();

        for (const [symbols, frequency] of wordFrequencies) {
            for (let i = 0; i < symbols.length - 1; i++) {
                const pairKey = symbols[i] + BPE_PAIR_SEPARATOR + symbols[i + 1];
                pairCounts.set(pairKey, (pairCounts.get(pairKey) || 0) + frequency);
            }
        }

        return pairCounts;
    };

    // Replaces every occurrence of `left` + `right` in `symbols` with the merged
    // symbol. Mutates the array in place (its reference is the Map key).
    const applyBpeMerge = (symbols, left, right) => {
        let i = 0;
        while (i < symbols.length - 1) {
            if (symbols[i] === left && symbols[i + 1] === right) {
                symbols.splice(i, 2, left + right);
                // Stay at `i`: the merged symbol may pair with the next one.
            } else {
                i++;
            }
        }
    };

    // Tokenize the corpus with the existing word tokenizer and count words.
    const sentences = Array.isArray(corpus) ? corpus : [corpus];
    const wordTokenCounts = new Map();

    for (const sentence of sentences) {
        for (const token of tokenize(String(sentence))) {
            wordTokenCounts.set(token, (wordTokenCounts.get(token) || 0) + 1);
        }
    }

    if (wordTokenCounts.size === 0) {
        throw new Error("EMPTY_CORPUS: no tokens were found in the corpus");
    }

    // Each unique word is stored as its current symbols + corpus frequency.
    const wordFrequencies = new Map();
    for (const [token, frequency] of wordTokenCounts) {
        wordFrequencies.set(splitWordIntoSymbols(token), frequency);
    }

    // Start the vocabulary with special tokens and every character in the corpus.
    const vocabulary = new Set(BPE_SPECIAL_TOKENS);
    for (const symbols of wordFrequencies.keys()) {
        for (const symbol of symbols) {
            vocabulary.add(symbol);
        }
    }

    // clean token string for decoding. Removes any token attached to a word token when training BPE vocabulary
    const clean = (string) => string.replace(/<\/w>$/, "");

    // final clean ensuring punctuation is properly set (e.g: The decoded text is "How are you ?". It should be: "How are you?")
    const setPunctuations = (string) => string.trim().replace(/\s+/g, " ").replace(/\s+((?![\p{Ps}\p{Pi}])\p{P})/gu, "$1");

    const merges = [];

    // Learn merges until the vocabulary reaches the requested size.
    while (vocabulary.size < requestedVocabSize) {
        const pairCounts = countBpePairs(wordFrequencies);

        let bestPairKey = null;
        let bestPairCount = 0;

        for (const [pairKey, count] of pairCounts) {
            if (count > bestPairCount) {
                bestPairCount = count;
                bestPairKey = pairKey;
            }
        }

        if (bestPairKey === null) {
            break; // No adjacent pairs remain (all words are single symbols).
        }

        const [left, right] = bestPairKey.split(BPE_PAIR_SEPARATOR);
        merges.push([left, right]);
        vocabulary.add(left + right);

        for (const symbols of wordFrequencies.keys()) {
            applyBpeMerge(symbols, left, right);
        }
    }

    const vocab = [...vocabulary];
    const word2id = Object.fromEntries(vocab.map((token, index) => [token, index]));
    const padId = word2id["<PAD>"];
    const unkId = word2id["<UNK>"];

    // Applies the learned merges, in rank order, to a single word.
    const encodeWord = (word) => {
        const symbols = splitWordIntoSymbols(word);

        for (const [left, right] of merges) {
            applyBpeMerge(symbols, left, right);
        }

        return symbols.map((symbol) => (word2id[symbol] ?? unkId));
    };

    /**
     * Encodes text into token IDs.
     *
     * @param {string} text Input sentence or prompt.
     * @param {{ maxLength?: number, padding_position?: "left"|"right" }} [encodeOptions]
     * @returns {number[]} Token IDs. When `maxLength` is given, the result is
     * truncated to it and padded with `<PAD>` (id 0) to reach that length.
     */
    const encode = (text, encodeOptions = {}) => {
        const maxLength = encodeOptions.maxLength;
        const paddingPosition = (encodeOptions.padding_position || "right").toLowerCase();

        let ids = tokenize(String(text)).flatMap(encodeWord);

        if (Number.isInteger(maxLength) && maxLength > 0) {
            if (ids.length > maxLength) {
                ids = ids.slice(0, maxLength);
            } else if (ids.length < maxLength) {
                const padding = new Array(maxLength - ids.length).fill(padId);
                ids = paddingPosition === "left" ? [...padding, ...ids] : [...ids, ...padding];
            }
        }

        return ids;
    };

    const decode = (array_tokens, word2id) => {
        let decoded_text = "";
        const id_to_token = Object.fromEntries(
            Object.entries(word2id).map(([token, token_id]) => [token_id, token])
        );

        for (const token_id of array_tokens) {
            const token_string = id_to_token[token_id];
            if (token_string === undefined) {
                throw new Error(`INVALID_TOKEN_ID: ${token_id}`);
            }
            if (token_string !== "<PAD>") {
                decoded_text += ` ${clean(token_string)}`;
            }
        }


        return setPunctuations(decoded_text);
    }

    return {
        vocabSize: vocab.length,
        vocab,
        word2id,
        merges,
        encode,
        decode
    };
};

module.exports = {
    tokenize,
    buildVocab,
    buildWord2Id,
    Encode,
    BPE_text_tokenizer
}