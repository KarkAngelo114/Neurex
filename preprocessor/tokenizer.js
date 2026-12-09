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

    if (tokenization_level.toLowerCase() === "word-level") {
        const data = Array.isArray(sentences)
            ? sentences
            : [sentences];

        return [...new Set(data.flatMap(tokenize))];
    }
    else if (tokenization_level.toLowerCase() === "sub-word-level") {
        const data = Array.isArray(sentences)
            ? sentences
            : [sentences];

        return [...new Set(data.flatMap(splitBySyllables))];
    }
    else {
        console.error("[ERROR] Unknown tokenization strategy: ",tokenization_level);
        throw new Error("UNKOWN_TOKENIZATION_STRATEGY");
    }
    
};


const buildWord2Id = (vocab) => {
    const SPECIAL_TOKENS = ["<PAD>", "<UNK>"];
    return Object.fromEntries(
        [...SPECIAL_TOKENS, ...vocab].map((word, i) => [word, i])
    );
};

// Encode now just uses the pre-built word2id
const Encode = (sentence, word2id, options) => {
    const max_length = options?.max_length || 10;
    const padding_position = options?.padding_position || "right"; // default is right
    const tokenization_level = options?.tokenization_level || "word-level"

    let token_array;

    if (tokenization_level.toLowerCase() === "word-level") {
        token_array = tokenize(sentence).map(word => word2id[word] ?? word2id["<UNK>"]);
    }
    else if (tokenization_level.toLowerCase() === "sub-word-level") {
        token_array = splitBySyllables(sentence).map(word => word2id[word] ?? word2id["<UNK>"]);
    }
    else {
        console.error("[ERROR] Unknown tokenization strategy: ",tokenization_level);
        throw new Error("UNKOWN_TOKENIZATION_STRATEGY");
    }

    // sentences has different lengths, so we either pad (append 0s) or truncate the encoded input sentence
    
    // this block ensures to pad the input if it's less than the given max length
    if (token_array.length < max_length) {
        const needed_length = max_length - token_array.length;
        const pad = new Array(needed_length).fill(0);

        if (padding_position.tolowerCase() === "left") {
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

    return token_array;
};

module.exports = {
    tokenize,
    buildVocab,
    buildWord2Id,
    Encode
}