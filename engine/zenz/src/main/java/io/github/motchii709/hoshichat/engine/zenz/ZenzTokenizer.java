package io.github.motchii709.hoshichat.engine.zenz;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.google.gson.JsonSyntaxException;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.Reader;
import java.io.StringReader;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Pure Java GPT-2 byte-level BPE tokenizer compatible with {@code zenz-v3.5-xsmall}.
 *
 * <p>Notes specific to {@code zenz-v3.5-xsmall}:
 * <ul>
 *   <li>24 byte values (including ASCII space {@code 0x20}, LF {@code 0x0A}, CR {@code 0x0D})
 *       have no single-byte token and map to {@code [UNK]=0}. Call {@link #preprocess(String)}
 *       (also applied automatically by {@link #buildPrompt(String, String)}) before encoding.</li>
 *   <li>PUA prompt delimiters {@code U+EE00}, {@code U+EE01}, {@code U+EE02} are not added tokens;
 *       they encode as 3 byte tokens ({@code [172, 120, 202/203/204]} in the shipped vocabulary).</li>
 * </ul>
 */
public final class ZenzTokenizer {
    public static final char PROMPT_START = '\uEE00';
    public static final char OUTPUT_START = '\uEE01';
    public static final char LEFT_CONTEXT_START = '\uEE02';

    public static final int DEFAULT_UNK_TOKEN_ID = 0;
    public static final int DEFAULT_PAD_TOKEN_ID = 1;
    public static final int DEFAULT_BOS_TOKEN_ID = 2;
    public static final int DEFAULT_EOS_TOKEN_ID = 3;

    public static final int DEFAULT_MAX_POSITION_EMBEDDINGS = ZenzConfig.DEFAULT_MAX_POSITION_EMBEDDINGS;
    public static final int DEFAULT_RESERVED_OUTPUT_TOKENS = 64;

    private static final int HIRAGANA_START = 0x3041; // ぁ
    private static final int HIRAGANA_END = 0x3096;   // ゖ
    private static final int KATAKANA_OFFSET = 0x60;  // 0x30A1 - 0x3041

    private static final Set<String> SPECIAL_TOKENS = Set.of("[UNK]", "[PAD]", "<s>", "</s>");

    private static final char[] BYTE_TO_UNICODE = buildByteToUnicode();
    private static final int[] UNICODE_TO_BYTE = buildUnicodeToByte(BYTE_TO_UNICODE);

    // Standard GPT-2 pre-tokenization pattern with Unicode character classes.
    private static final Pattern PRE_TOKEN_PATTERN = Pattern.compile(
            "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
            Pattern.UNICODE_CHARACTER_CLASS
    );

    private final Map<String, Integer> encoder;
    private final String[] decoder;
    private final boolean[] specialTokenFlags;
    private final Map<TokenPair, Integer> bpeRanks;
    private final int unkTokenId;
    private final int maxPositionEmbeddings;
    private final int reservedOutputTokens;

    private record TokenPair(String first, String second) {
    }

    private ZenzTokenizer(
            Map<String, Integer> encoder,
            String[] decoder,
            boolean[] specialTokenFlags,
            Map<TokenPair, Integer> bpeRanks,
            int unkTokenId,
            int maxPositionEmbeddings,
            int reservedOutputTokens
    ) {
        if (maxPositionEmbeddings <= 0) {
            throw new IllegalArgumentException("maxPositionEmbeddings must be positive, got " + maxPositionEmbeddings);
        }
        if (reservedOutputTokens < 0 || reservedOutputTokens >= maxPositionEmbeddings) {
            throw new IllegalArgumentException(
                    "reservedOutputTokens (" + reservedOutputTokens + ") must be in [0, " + maxPositionEmbeddings + ")"
            );
        }
        this.encoder = Collections.unmodifiableMap(encoder);
        this.decoder = decoder;
        this.specialTokenFlags = specialTokenFlags;
        this.bpeRanks = Collections.unmodifiableMap(bpeRanks);
        this.unkTokenId = unkTokenId;
        this.maxPositionEmbeddings = maxPositionEmbeddings;
        this.reservedOutputTokens = reservedOutputTokens;
    }

    public static ZenzTokenizer load(Path vocabPath, Path mergesPath) throws IOException {
        return load(vocabPath, mergesPath, DEFAULT_MAX_POSITION_EMBEDDINGS, DEFAULT_RESERVED_OUTPUT_TOKENS);
    }

    public static ZenzTokenizer load(
            Path vocabPath,
            Path mergesPath,
            int maxPositionEmbeddings,
            int reservedOutputTokens
    ) throws IOException {
        Objects.requireNonNull(vocabPath, "vocabPath");
        Objects.requireNonNull(mergesPath, "mergesPath");
        try (Reader vocabReader = Files.newBufferedReader(vocabPath, StandardCharsets.UTF_8);
             Reader mergesReader = Files.newBufferedReader(mergesPath, StandardCharsets.UTF_8)) {
            return fromReaders(vocabReader, mergesReader, maxPositionEmbeddings, reservedOutputTokens);
        }
    }

    public static ZenzTokenizer fromStrings(String vocabJson, String mergesTxt) throws IOException {
        return fromStrings(vocabJson, mergesTxt, DEFAULT_MAX_POSITION_EMBEDDINGS, DEFAULT_RESERVED_OUTPUT_TOKENS);
    }

    public static ZenzTokenizer fromStrings(
            String vocabJson,
            String mergesTxt,
            int maxPositionEmbeddings,
            int reservedOutputTokens
    ) throws IOException {
        Objects.requireNonNull(vocabJson, "vocabJson");
        Objects.requireNonNull(mergesTxt, "mergesTxt");
        return fromReaders(
                new StringReader(vocabJson),
                new StringReader(mergesTxt),
                maxPositionEmbeddings,
                reservedOutputTokens
        );
    }

    public static ZenzTokenizer fromReaders(Reader vocabReader, Reader mergesReader) throws IOException {
        return fromReaders(vocabReader, mergesReader, DEFAULT_MAX_POSITION_EMBEDDINGS, DEFAULT_RESERVED_OUTPUT_TOKENS);
    }

    public static ZenzTokenizer fromReaders(
            Reader vocabReader,
            Reader mergesReader,
            int maxPositionEmbeddings,
            int reservedOutputTokens
    ) throws IOException {
        Objects.requireNonNull(vocabReader, "vocabReader");
        Objects.requireNonNull(mergesReader, "mergesReader");

        Map<String, Integer> encoder = parseVocab(vocabReader);
        if (encoder.isEmpty()) {
            throw new IllegalArgumentException("vocab.json is empty");
        }

        int maxId = -1;
        for (int id : encoder.values()) {
            if (id < 0) {
                throw new IllegalArgumentException("Negative token id in vocab.json: " + id);
            }
            if (id > maxId) {
                maxId = id;
            }
        }

        String[] decoder = new String[maxId + 1];
        boolean[] specialTokenFlags = new boolean[maxId + 1];
        for (Map.Entry<String, Integer> entry : encoder.entrySet()) {
            int id = entry.getValue();
            String token = entry.getKey();
            if (decoder[id] != null) {
                throw new IllegalArgumentException(
                        "Duplicate token id " + id + " in vocab.json for '" + decoder[id] + "' and '" + token + "'"
                );
            }
            decoder[id] = token;
            specialTokenFlags[id] = SPECIAL_TOKENS.contains(token);
        }

        Map<TokenPair, Integer> bpeRanks = parseMerges(mergesReader);
        int unkTokenId = encoder.getOrDefault("[UNK]", DEFAULT_UNK_TOKEN_ID);
        return new ZenzTokenizer(
                encoder,
                decoder,
                specialTokenFlags,
                bpeRanks,
                unkTokenId,
                maxPositionEmbeddings,
                reservedOutputTokens
        );
    }

    /**
     * Replaces ASCII space ({@code 0x20}) with full-width space ({@code U+3000})
     * and strips CR ({@code \r}) and LF ({@code \n}) characters.
     */
    public static String preprocess(String text) {
        if (text == null || text.isEmpty()) {
            return "";
        }
        StringBuilder sb = new StringBuilder(text.length());
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c == '\r' || c == '\n') {
                continue;
            }
            if (c == ' ') {
                sb.append('\u3000');
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    /**
     * Converts full-width hiragana ({@code U+3041..U+3096}) to full-width katakana ({@code U+30A1..U+30F6}).
     */
    public static String hiraganaToKatakana(String text) {
        if (text == null || text.isEmpty()) {
            return "";
        }
        StringBuilder sb = new StringBuilder(text.length());
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c >= HIRAGANA_START && c <= HIRAGANA_END) {
                sb.append((char) (c + KATAKANA_OFFSET));
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    /**
     * Builds {@code \uEE02<leftContext>\uEE00<katakanaReading>\uEE01} (omitting the {@code \uEE02}
     * block when {@code leftContext} is empty after preprocessing), trimming {@code leftContext}
     * from the left so the encoded prompt fits within {@code maxPositionEmbeddings - reservedOutputTokens}.
     */
    public String buildPrompt(String readingHiragana, String leftContext) {
        return buildPrompt(readingHiragana, leftContext, maxPromptTokens());
    }

    /**
     * Same as {@link #buildPrompt(String, String)} with an explicit maximum prompt token budget.
     */
    public String buildPrompt(String readingHiragana, String leftContext, int maxPromptTokens) {
        if (maxPromptTokens <= 0) {
            throw new IllegalArgumentException("maxPromptTokens must be positive, got " + maxPromptTokens);
        }
        String normalizedReading = hiraganaToKatakana(preprocess(readingHiragana));
        String normalizedContext = preprocess(leftContext);
        String basePrompt = PROMPT_START + normalizedReading + OUTPUT_START;
        if (normalizedContext.isEmpty()) {
            return basePrompt;
        }

        String fullPrompt = LEFT_CONTEXT_START + normalizedContext + basePrompt;
        if (encode(fullPrompt).length <= maxPromptTokens) {
            return fullPrompt;
        }

        if (encode(basePrompt).length >= maxPromptTokens) {
            return basePrompt;
        }

        // Collect code-point start offsets so trimming never splits surrogate pairs.
        int[] cpOffsets = codePointOffsets(normalizedContext);
        int lo = 1;
        int hi = cpOffsets.length - 1;
        int bestStartIdx = cpOffsets.length;
        while (lo <= hi) {
            int mid = (lo + hi) >>> 1;
            String candidate = LEFT_CONTEXT_START + normalizedContext.substring(cpOffsets[mid]) + basePrompt;
            if (encode(candidate).length <= maxPromptTokens) {
                bestStartIdx = mid;
                hi = mid - 1;
            } else {
                lo = mid + 1;
            }
        }
        if (bestStartIdx >= cpOffsets.length) {
            return basePrompt;
        }
        return LEFT_CONTEXT_START + normalizedContext.substring(cpOffsets[bestStartIdx]) + basePrompt;
    }

    /**
     * Encodes raw text into token IDs using GPT-2 byte-level BPE.
     *
     * <p>Does not perform space/newline preprocessing or hiragana-to-katakana conversion;
     * callers encoding user text directly should call {@link #preprocess(String)} first.
     */
    public int[] encode(String text) {
        Objects.requireNonNull(text, "text");
        if (text.isEmpty()) {
            return new int[0];
        }
        List<Integer> ids = new ArrayList<>();
        Matcher matcher = PRE_TOKEN_PATTERN.matcher(text);
        while (matcher.find()) {
            String piece = matcher.group();
            byte[] utf8 = piece.getBytes(StandardCharsets.UTF_8);
            String mapped = bytesToUnicodeString(utf8);
            List<String> mergedTokens = applyBpe(mapped);
            for (String token : mergedTokens) {
                Integer id = encoder.get(token);
                ids.add(id != null ? id : unkTokenId);
            }
        }
        int[] result = new int[ids.size()];
        for (int i = 0; i < ids.size(); i++) {
            result[i] = ids.get(i);
        }
        return result;
    }

    /**
     * Decodes token IDs back to UTF-8 text, replacing invalid byte sequences with U+FFFD.
     */
    public String decode(int[] tokenIds) {
        return decode(tokenIds, false);
    }

    /**
     * Decodes token IDs back to UTF-8 text, optionally skipping known special tokens.
     */
    public String decode(int[] tokenIds, boolean skipSpecialTokens) {
        Objects.requireNonNull(tokenIds, "tokenIds");
        if (tokenIds.length == 0) {
            return "";
        }
        StringBuilder out = new StringBuilder();
        ByteArrayOutputStream pendingBytes = new ByteArrayOutputStream();
        for (int id : tokenIds) {
            if (id < 0 || id >= decoder.length || decoder[id] == null) {
                throw new IllegalArgumentException("Unknown token id: " + id);
            }
            String token = decoder[id];
            if (specialTokenFlags[id]) {
                flushPendingBytes(pendingBytes, out);
                if (!skipSpecialTokens) {
                    out.append(token);
                }
                continue;
            }
            boolean allByteChars = true;
            for (int i = 0; i < token.length(); i++) {
                char c = token.charAt(i);
                if (c >= UNICODE_TO_BYTE.length || UNICODE_TO_BYTE[c] < 0) {
                    allByteChars = false;
                    break;
                }
            }
            if (allByteChars) {
                for (int i = 0; i < token.length(); i++) {
                    pendingBytes.write(UNICODE_TO_BYTE[token.charAt(i)]);
                }
            } else {
                flushPendingBytes(pendingBytes, out);
                out.append(token);
            }
        }
        flushPendingBytes(pendingBytes, out);
        return out.toString();
    }

    public int vocabSize() {
        return encoder.size();
    }

    public int unkTokenId() {
        return unkTokenId;
    }

    public int maxPositionEmbeddings() {
        return maxPositionEmbeddings;
    }

    public int reservedOutputTokens() {
        return reservedOutputTokens;
    }

    public int maxPromptTokens() {
        return maxPositionEmbeddings - reservedOutputTokens;
    }

    /**
     * Exposes the standard GPT-2 byte-to-unicode character mapping table (copy).
     */
    static char[] byteToUnicodeTable() {
        return BYTE_TO_UNICODE.clone();
    }

    private List<String> applyBpe(String mappedToken) {
        int len = mappedToken.length();
        if (len <= 1) {
            return len == 0 ? List.of() : List.of(mappedToken);
        }
        List<String> word = new ArrayList<>(len);
        for (int i = 0; i < len; i++) {
            word.add(String.valueOf(mappedToken.charAt(i)));
        }

        while (word.size() > 1) {
            int bestRank = Integer.MAX_VALUE;
            String bestFirst = null;
            String bestSecond = null;

            for (int i = 0; i < word.size() - 1; i++) {
                String first = word.get(i);
                String second = word.get(i + 1);
                Integer rank = bpeRanks.get(new TokenPair(first, second));
                if (rank != null && rank < bestRank) {
                    bestRank = rank;
                    bestFirst = first;
                    bestSecond = second;
                }
            }
            if (bestFirst == null) {
                break;
            }

            List<String> merged = new ArrayList<>(word.size());
            int i = 0;
            while (i < word.size()) {
                if (i < word.size() - 1
                        && word.get(i).equals(bestFirst)
                        && word.get(i + 1).equals(bestSecond)) {
                    merged.add(bestFirst + bestSecond);
                    i += 2;
                } else {
                    merged.add(word.get(i));
                    i += 1;
                }
            }
            word = merged;
        }
        return word;
    }

    private static String bytesToUnicodeString(byte[] bytes) {
        char[] chars = new char[bytes.length];
        for (int i = 0; i < bytes.length; i++) {
            chars[i] = BYTE_TO_UNICODE[bytes[i] & 0xFF];
        }
        return new String(chars);
    }

    private static void flushPendingBytes(ByteArrayOutputStream pendingBytes, StringBuilder out) {
        if (pendingBytes.size() == 0) {
            return;
        }
        byte[] bytes = pendingBytes.toByteArray();
        pendingBytes.reset();
        out.append(decodeUtf8Replace(bytes));
    }

    private static String decodeUtf8Replace(byte[] bytes) {
        CharsetDecoder utf8Decoder = StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPLACE)
                .onUnmappableCharacter(CodingErrorAction.REPLACE);
        try {
            return utf8Decoder.decode(ByteBuffer.wrap(bytes)).toString();
        } catch (CharacterCodingException e) {
            return new String(bytes, StandardCharsets.UTF_8);
        }
    }

    private static int[] codePointOffsets(String text) {
        int count = text.codePointCount(0, text.length());
        int[] offsets = new int[count];
        int charIndex = 0;
        for (int i = 0; i < count; i++) {
            offsets[i] = charIndex;
            charIndex += Character.charCount(text.codePointAt(charIndex));
        }
        return offsets;
    }

    private static Map<String, Integer> parseVocab(Reader vocabReader) {
        final JsonElement root;
        try {
            root = JsonParser.parseReader(vocabReader);
        } catch (JsonSyntaxException e) {
            throw new IllegalArgumentException("Malformed vocab.json", e);
        }
        if (root == null || !root.isJsonObject()) {
            throw new IllegalArgumentException("vocab.json root must be a JSON object");
        }
        JsonObject obj = root.getAsJsonObject();
        Map<String, Integer> encoder = new HashMap<>(obj.size() * 2);
        for (Map.Entry<String, JsonElement> entry : obj.entrySet()) {
            JsonElement value = entry.getValue();
            if (!value.isJsonPrimitive() || !value.getAsJsonPrimitive().isNumber()) {
                throw new IllegalArgumentException("vocab.json value for '" + entry.getKey() + "' must be an integer");
            }
            encoder.put(entry.getKey(), value.getAsInt());
        }
        return encoder;
    }

    private static Map<TokenPair, Integer> parseMerges(Reader mergesReader) throws IOException {
        Map<TokenPair, Integer> ranks = new HashMap<>();
        BufferedReader buffered = mergesReader instanceof BufferedReader br
                ? br
                : new BufferedReader(mergesReader);
        int rank = 0;
        String line;
        while ((line = buffered.readLine()) != null) {
            if (line.isBlank() || line.startsWith("#")) {
                continue;
            }
            String[] parts = line.split("\\s+");
            if (parts.length != 2) {
                throw new IllegalArgumentException("Malformed merges.txt rule at rank " + rank + ": '" + line + "'");
            }
            TokenPair pair = new TokenPair(parts[0], parts[1]);
            if (ranks.putIfAbsent(pair, rank) == null) {
                rank++;
            }
        }
        return ranks;
    }

    private static char[] buildByteToUnicode() {
        boolean[] isDirect = new boolean[256];
        for (int b = '!'; b <= '~'; b++) {
            isDirect[b] = true;
        }
        for (int b = 0xA1; b <= 0xAC; b++) {
            isDirect[b] = true;
        }
        for (int b = 0xAE; b <= 0xFF; b++) {
            isDirect[b] = true;
        }
        char[] table = new char[256];
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (isDirect[b]) {
                table[b] = (char) b;
            } else {
                table[b] = (char) (256 + n);
                n++;
            }
        }
        return table;
    }

    private static int[] buildUnicodeToByte(char[] byteToUnicode) {
        int maxChar = 0;
        for (char c : byteToUnicode) {
            if (c > maxChar) {
                maxChar = c;
            }
        }
        int[] reverse = new int[maxChar + 1];
        Arrays.fill(reverse, -1);
        for (int b = 0; b < byteToUnicode.length; b++) {
            reverse[byteToUnicode[b]] = b;
        }
        return reverse;
    }
}
