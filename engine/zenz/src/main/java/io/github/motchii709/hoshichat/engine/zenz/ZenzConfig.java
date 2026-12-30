package io.github.motchii709.hoshichat.engine.zenz;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.google.gson.JsonSyntaxException;

import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Parsed and validated configuration for {@code zenz_hc4} ({@code zenz-v3.5-xsmall}).
 */
public final class ZenzConfig {
    public static final String EXPECTED_MODEL_TYPE = "zenz_hc4";

    public static final int DEFAULT_VOCAB_SIZE = 6000;
    public static final int DEFAULT_HIDDEN_SIZE = 256;
    public static final int DEFAULT_INTERMEDIATE_SIZE = 512;
    public static final int DEFAULT_NUM_HIDDEN_LAYERS = 8;
    public static final int DEFAULT_NUM_ATTENTION_HEADS = 8;
    public static final int DEFAULT_NUM_KEY_VALUE_HEADS = 2;
    public static final int DEFAULT_HEAD_DIM = 32;
    public static final int DEFAULT_NUM_STREAMS = 4;
    public static final int DEFAULT_MAX_POSITION_EMBEDDINGS = 256;
    public static final List<Integer> DEFAULT_MOE_LAYERS = List.of(3, 5, 7);
    public static final int DEFAULT_NUM_LOCAL_EXPERTS = 8;
    public static final int DEFAULT_NUM_EXPERTS_PER_TOK = 1;
    public static final List<Integer> DEFAULT_ENGRAM_SCALES_BY_ORDER = List.of(4, 16, 16);
    public static final int DEFAULT_ENGRAM_BUCKET_SCALE = 0;
    public static final int DEFAULT_BOS_TOKEN_ID = 2;
    public static final int DEFAULT_EOS_TOKEN_ID = 3;
    public static final int DEFAULT_PAD_TOKEN_ID = 1;
    public static final String DEFAULT_DTYPE = "bfloat16";

    private static final int ENGRAM_BASE_ROWS_ORDER_2 = 32768;
    private static final int ENGRAM_BASE_ROWS_ORDER_3 = 32768;
    private static final int ENGRAM_BASE_ROWS_ORDER_4 = 16384;

    private final String modelType;
    private final int vocabSize;
    private final int hiddenSize;
    private final int intermediateSize;
    private final int numHiddenLayers;
    private final int numAttentionHeads;
    private final int numKeyValueHeads;
    private final int headDim;
    private final int numStreams;
    private final int maxPositionEmbeddings;
    private final List<Integer> moeLayers;
    private final Set<Integer> moeLayerSet;
    private final int numLocalExperts;
    private final int numExpertsPerTok;
    private final List<Integer> engramScalesByOrder;
    private final int engramBucketScale;
    private final int bosTokenId;
    private final int eosTokenId;
    private final int padTokenId;
    private final String dtype;
    private final boolean tieWordEmbeddings;
    private final boolean useCache;

    public ZenzConfig(
            String modelType,
            int vocabSize,
            int hiddenSize,
            int intermediateSize,
            int numHiddenLayers,
            int numAttentionHeads,
            int numKeyValueHeads,
            int headDim,
            int numStreams,
            int maxPositionEmbeddings,
            List<Integer> moeLayers,
            int numLocalExperts,
            int numExpertsPerTok,
            List<Integer> engramScalesByOrder,
            int engramBucketScale,
            int bosTokenId,
            int eosTokenId,
            int padTokenId,
            String dtype,
            boolean tieWordEmbeddings,
            boolean useCache
    ) {
        if (!EXPECTED_MODEL_TYPE.equals(modelType)) {
            throw new IllegalArgumentException(
                    "Unsupported zenz model_type: '" + modelType + "' (expected '" + EXPECTED_MODEL_TYPE + "')"
            );
        }
        requirePositive(vocabSize, "vocab_size");
        requirePositive(hiddenSize, "hidden_size");
        requirePositive(intermediateSize, "intermediate_size");
        requirePositive(numHiddenLayers, "num_hidden_layers");
        requirePositive(numAttentionHeads, "num_attention_heads");
        requirePositive(numKeyValueHeads, "num_key_value_heads");
        requirePositive(headDim, "head_dim");
        requirePositive(numStreams, "num_streams");
        requirePositive(maxPositionEmbeddings, "max_position_embeddings");
        requirePositive(numLocalExperts, "num_local_experts");
        requirePositive(numExpertsPerTok, "num_experts_per_tok");

        if (headDim % 2 != 0) {
            throw new IllegalArgumentException("head_dim must be even, got " + headDim);
        }
        if (hiddenSize != numAttentionHeads * headDim) {
            throw new IllegalArgumentException(
                    "hidden_size (" + hiddenSize + ") must equal num_attention_heads * head_dim ("
                            + (numAttentionHeads * headDim) + ")"
            );
        }
        if (numAttentionHeads % numKeyValueHeads != 0) {
            throw new IllegalArgumentException(
                    "num_attention_heads (" + numAttentionHeads + ") must be divisible by num_key_value_heads ("
                            + numKeyValueHeads + ")"
            );
        }
        if (numExpertsPerTok > numLocalExperts) {
            throw new IllegalArgumentException(
                    "num_experts_per_tok (" + numExpertsPerTok + ") must not exceed num_local_experts ("
                            + numLocalExperts + ")"
            );
        }

        Objects.requireNonNull(moeLayers, "moe_layers");
        List<Integer> moeCopy = new ArrayList<>(moeLayers.size());
        Set<Integer> moeSet = new HashSet<>();
        for (Integer layer : moeLayers) {
            if (layer == null || layer < 0 || layer >= numHiddenLayers) {
                throw new IllegalArgumentException(
                        "moe_layers entry out of range [0, " + numHiddenLayers + "): " + layer
                );
            }
            if (moeSet.add(layer)) {
                moeCopy.add(layer);
            }
        }

        Objects.requireNonNull(engramScalesByOrder, "engram_scales_by_order");
        if (engramScalesByOrder.size() != 3) {
            throw new IllegalArgumentException(
                    "engram_scales_by_order must have exactly 3 entries, got " + engramScalesByOrder.size()
            );
        }
        List<Integer> scalesCopy = new ArrayList<>(3);
        for (int i = 0; i < 3; i++) {
            Integer scale = engramScalesByOrder.get(i);
            if (scale == null || scale <= 0 || !isPowerOfTwo(scale)) {
                throw new IllegalArgumentException(
                        "engram_scales_by_order[" + i + "] must be a positive power of two, got " + scale
                );
            }
            scalesCopy.add(scale);
        }

        validateTokenId(bosTokenId, vocabSize, "bos_token_id");
        validateTokenId(eosTokenId, vocabSize, "eos_token_id");
        validateTokenId(padTokenId, vocabSize, "pad_token_id");

        this.modelType = modelType;
        this.vocabSize = vocabSize;
        this.hiddenSize = hiddenSize;
        this.intermediateSize = intermediateSize;
        this.numHiddenLayers = numHiddenLayers;
        this.numAttentionHeads = numAttentionHeads;
        this.numKeyValueHeads = numKeyValueHeads;
        this.headDim = headDim;
        this.numStreams = numStreams;
        this.maxPositionEmbeddings = maxPositionEmbeddings;
        this.moeLayers = Collections.unmodifiableList(moeCopy);
        this.moeLayerSet = Collections.unmodifiableSet(moeSet);
        this.numLocalExperts = numLocalExperts;
        this.numExpertsPerTok = numExpertsPerTok;
        this.engramScalesByOrder = Collections.unmodifiableList(scalesCopy);
        this.engramBucketScale = engramBucketScale;
        this.bosTokenId = bosTokenId;
        this.eosTokenId = eosTokenId;
        this.padTokenId = padTokenId;
        this.dtype = dtype == null || dtype.isBlank() ? DEFAULT_DTYPE : dtype;
        this.tieWordEmbeddings = tieWordEmbeddings;
        this.useCache = useCache;
    }

    public static ZenzConfig fromPath(Path configPath) throws IOException {
        Objects.requireNonNull(configPath, "configPath");
        try (Reader reader = Files.newBufferedReader(configPath, StandardCharsets.UTF_8)) {
            return fromReader(reader);
        }
    }

    public static ZenzConfig fromReader(Reader reader) throws IOException {
        Objects.requireNonNull(reader, "reader");
        final JsonElement root;
        try {
            root = JsonParser.parseReader(reader);
        } catch (JsonSyntaxException e) {
            throw new IllegalArgumentException("Malformed zenz config.json", e);
        }
        return fromJsonElement(root);
    }

    public static ZenzConfig fromJson(String json) {
        Objects.requireNonNull(json, "json");
        final JsonElement root;
        try {
            root = JsonParser.parseString(json);
        } catch (JsonSyntaxException e) {
            throw new IllegalArgumentException("Malformed zenz config.json", e);
        }
        return fromJsonElement(root);
    }

    private static ZenzConfig fromJsonElement(JsonElement root) {
        if (root == null || !root.isJsonObject()) {
            throw new IllegalArgumentException("zenz config.json root must be a JSON object");
        }
        JsonObject obj = root.getAsJsonObject();
        String modelType = getRequiredString(obj, "model_type");
        if (!EXPECTED_MODEL_TYPE.equals(modelType)) {
            throw new IllegalArgumentException(
                    "Unsupported zenz model_type: '" + modelType + "' (expected '" + EXPECTED_MODEL_TYPE + "')"
            );
        }

        return new ZenzConfig(
                modelType,
                getInt(obj, "vocab_size", DEFAULT_VOCAB_SIZE),
                getInt(obj, "hidden_size", DEFAULT_HIDDEN_SIZE),
                getInt(obj, "intermediate_size", DEFAULT_INTERMEDIATE_SIZE),
                getInt(obj, "num_hidden_layers", DEFAULT_NUM_HIDDEN_LAYERS),
                getInt(obj, "num_attention_heads", DEFAULT_NUM_ATTENTION_HEADS),
                getInt(obj, "num_key_value_heads", DEFAULT_NUM_KEY_VALUE_HEADS),
                getInt(obj, "head_dim", DEFAULT_HEAD_DIM),
                getInt(obj, "num_streams", DEFAULT_NUM_STREAMS),
                getInt(obj, "max_position_embeddings", DEFAULT_MAX_POSITION_EMBEDDINGS),
                getIntList(obj, "moe_layers", DEFAULT_MOE_LAYERS),
                getInt(obj, "num_local_experts", DEFAULT_NUM_LOCAL_EXPERTS),
                getInt(obj, "num_experts_per_tok", DEFAULT_NUM_EXPERTS_PER_TOK),
                getIntList(obj, "engram_scales_by_order", DEFAULT_ENGRAM_SCALES_BY_ORDER),
                getInt(obj, "engram_bucket_scale", DEFAULT_ENGRAM_BUCKET_SCALE),
                getInt(obj, "bos_token_id", DEFAULT_BOS_TOKEN_ID),
                getInt(obj, "eos_token_id", DEFAULT_EOS_TOKEN_ID),
                getInt(obj, "pad_token_id", DEFAULT_PAD_TOKEN_ID),
                getString(obj, "dtype", DEFAULT_DTYPE),
                getBoolean(obj, "tie_word_embeddings", false),
                getBoolean(obj, "use_cache", false)
        );
    }

    public String modelType() {
        return modelType;
    }

    public int vocabSize() {
        return vocabSize;
    }

    public int hiddenSize() {
        return hiddenSize;
    }

    public int intermediateSize() {
        return intermediateSize;
    }

    public int numHiddenLayers() {
        return numHiddenLayers;
    }

    public int numAttentionHeads() {
        return numAttentionHeads;
    }

    public int numKeyValueHeads() {
        return numKeyValueHeads;
    }

    public int headDim() {
        return headDim;
    }

    public int kvHiddenSize() {
        return numKeyValueHeads * headDim;
    }

    public int numStreams() {
        return numStreams;
    }

    public int maxPositionEmbeddings() {
        return maxPositionEmbeddings;
    }

    public List<Integer> moeLayers() {
        return moeLayers;
    }

    public boolean isMoeLayer(int layerIndex) {
        return moeLayerSet.contains(layerIndex);
    }

    public int numLocalExperts() {
        return numLocalExperts;
    }

    public int numExpertsPerTok() {
        return numExpertsPerTok;
    }

    public List<Integer> engramScalesByOrder() {
        return engramScalesByOrder;
    }

    public int engramBucketScale() {
        return engramBucketScale;
    }

    /**
     * Returns the row count for engram lookup table {@code orderIndex}:
     * {@code 0 -> table2 (32768 * scale)}, {@code 1 -> table3 (32768 * scale)}, {@code 2 -> table4 (16384 * scale)}.
     */
    public int engramTableRows(int orderIndex) {
        return switch (orderIndex) {
            case 0 -> Math.multiplyExact(ENGRAM_BASE_ROWS_ORDER_2, engramScalesByOrder.get(0));
            case 1 -> Math.multiplyExact(ENGRAM_BASE_ROWS_ORDER_3, engramScalesByOrder.get(1));
            case 2 -> Math.multiplyExact(ENGRAM_BASE_ROWS_ORDER_4, engramScalesByOrder.get(2));
            default -> throw new IllegalArgumentException("Engram order index must be 0, 1, or 2; got " + orderIndex);
        };
    }

    public int bosTokenId() {
        return bosTokenId;
    }

    public int eosTokenId() {
        return eosTokenId;
    }

    public int padTokenId() {
        return padTokenId;
    }

    public String dtype() {
        return dtype;
    }

    public boolean tieWordEmbeddings() {
        return tieWordEmbeddings;
    }

    public boolean useCache() {
        return useCache;
    }

    private static void requirePositive(int value, String fieldName) {
        if (value <= 0) {
            throw new IllegalArgumentException(fieldName + " must be positive, got " + value);
        }
    }

    private static void validateTokenId(int tokenId, int vocabSize, String fieldName) {
        if (tokenId < 0 || tokenId >= vocabSize) {
            throw new IllegalArgumentException(
                    fieldName + " (" + tokenId + ") out of range [0, " + vocabSize + ")"
            );
        }
    }

    private static boolean isPowerOfTwo(int value) {
        return (value & (value - 1)) == 0;
    }

    private static String getRequiredString(JsonObject obj, String key) {
        if (!obj.has(key) || obj.get(key).isJsonNull()) {
            throw new IllegalArgumentException("Missing required field '" + key + "' in zenz config.json");
        }
        JsonElement el = obj.get(key);
        if (!el.isJsonPrimitive() || !el.getAsJsonPrimitive().isString()) {
            throw new IllegalArgumentException("Field '" + key + "' must be a string in zenz config.json");
        }
        return el.getAsString();
    }

    private static String getString(JsonObject obj, String key, String defaultValue) {
        if (!obj.has(key) || obj.get(key).isJsonNull()) {
            return defaultValue;
        }
        return obj.get(key).getAsString();
    }

    private static int getInt(JsonObject obj, String key, int defaultValue) {
        if (!obj.has(key) || obj.get(key).isJsonNull()) {
            return defaultValue;
        }
        JsonElement el = obj.get(key);
        if (!el.isJsonPrimitive() || !el.getAsJsonPrimitive().isNumber()) {
            throw new IllegalArgumentException("Field '" + key + "' must be an integer in zenz config.json");
        }
        return el.getAsInt();
    }

    private static boolean getBoolean(JsonObject obj, String key, boolean defaultValue) {
        if (!obj.has(key) || obj.get(key).isJsonNull()) {
            return defaultValue;
        }
        JsonElement el = obj.get(key);
        if (!el.isJsonPrimitive() || !el.getAsJsonPrimitive().isBoolean()) {
            throw new IllegalArgumentException("Field '" + key + "' must be a boolean in zenz config.json");
        }
        return el.getAsBoolean();
    }

    private static List<Integer> getIntList(JsonObject obj, String key, List<Integer> defaultValue) {
        if (!obj.has(key) || obj.get(key).isJsonNull()) {
            return defaultValue;
        }
        JsonElement el = obj.get(key);
        if (!el.isJsonArray()) {
            throw new IllegalArgumentException("Field '" + key + "' must be an array in zenz config.json");
        }
        JsonArray arr = el.getAsJsonArray();
        List<Integer> values = new ArrayList<>(arr.size());
        for (JsonElement item : arr) {
            if (!item.isJsonPrimitive() || !item.getAsJsonPrimitive().isNumber()) {
                throw new IllegalArgumentException("Field '" + key + "' elements must be integers in zenz config.json");
            }
            values.add(item.getAsInt());
        }
        return values;
    }

    @Override
    public String toString() {
        return "ZenzConfig{modelType='" + modelType
                + "', vocabSize=" + vocabSize
                + ", hiddenSize=" + hiddenSize
                + ", numHiddenLayers=" + numHiddenLayers
                + ", numStreams=" + numStreams
                + ", moeLayers=" + moeLayers
                + ", engramScalesByOrder=" + engramScalesByOrder
                + ", maxPositionEmbeddings=" + maxPositionEmbeddings
                + '}';
    }
}
