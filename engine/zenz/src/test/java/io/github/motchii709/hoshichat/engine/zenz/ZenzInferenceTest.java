package io.github.motchii709.hoshichat.engine.zenz;

import com.google.gson.Gson;
import io.github.motchii709.hoshichat.engine.api.ConversionRequest;
import io.github.motchii709.hoshichat.engine.api.ConversionResult;
import io.github.motchii709.hoshichat.engine.safetensors.HalfFloat;
import io.github.motchii709.hoshichat.engine.safetensors.Q8Matrix;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ZenzInferenceTest {
    private static final int VOCAB_SIZE = 257; // 4 special + 253 byte tokens (omitting 0x0A, 0x0D, 0x20)
    private static final int HIDDEN_SIZE = 16;
    private static final int INTERMEDIATE_SIZE = 32;
    private static final int NUM_LAYERS = 8;
    private static final int NUM_HEADS = 4;
    private static final int NUM_KV_HEADS = 2;
    private static final int HEAD_DIM = 4;
    private static final int NUM_STREAMS = 4;
    private static final int MAX_POS = 128;
    private static final List<Integer> MOE_LAYERS = List.of(3, 5, 7);
    private static final int NUM_EXPERTS = 8;

    private static final int ID_EE = 172;
    private static final int ID_B8 = 120;
    private static final int ID_80 = 202;
    private static final int ID_81 = 203;
    private static final int ID_82 = 204;

    @TempDir
    Path tempDir;

    @Test
    void kvCacheMatchesFullNoCacheAcrossAllPositionsIncludingEe01Marker() throws IOException {
        Path modelDir = writeSyntheticModel(tempDir.resolve("random_model"), new Random(42L), false);

        try (ZenzModelBundle bundle = ZenzModelBundle.open(modelDir)) {
            ZenzWeights weights = ZenzWeights.load(bundle);
            ZenzForward forward = new ZenzForward(weights, bundle.engramHash());
            ZenzKvCache cache = new ZenzKvCache(bundle.config());
            ZenzForward.Scratch scratch = forward.createScratch();

            int[] seq = {
                    ID_EE, ID_B8, ID_82, 50, 51,       // \uEE02 + context
                    ID_EE, ID_B8, ID_80, 60, 61, 62,   // \uEE00 + reading
                    ID_EE, ID_B8, ID_81,               // \uEE01 marker
                    70, 71, 72, 73                     // output tokens
            };

            // Verify computeSlotAt matches computeSlots at every position.
            ZenzEngramHash.EngramSlots fullSlots = bundle.engramHash().computeSlots(seq);
            int[] single = new int[3];
            for (int t = 0; t < seq.length; t++) {
                bundle.engramHash().computeSlotAt(seq, t, single);
                assertEquals(fullSlots.slot2()[t], single[0], "slot2 mismatch at t=" + t);
                assertEquals(fullSlots.slot3()[t], single[1], "slot3 mismatch at t=" + t);
                assertEquals(fullSlots.slot4()[t], single[2], "slot4 mismatch at t=" + t);
            }

            float[][] expectedAll = forward.forwardFullNoCacheAllPositions(seq);
            float[] actualLogits = new float[VOCAB_SIZE];
            cache.reset();

            float maxDiff = 0.0f;
            for (int t = 0; t < seq.length; t++) {
                forward.forwardToken(seq[t], cache, actualLogits, scratch);
                assertEquals(t + 1, cache.length());
                for (int v = 0; v < VOCAB_SIZE; v++) {
                    assertTrue(Float.isFinite(actualLogits[v]), "Non-finite logit at t=" + t + ", v=" + v);
                    float diff = Math.abs(expectedAll[t][v] - actualLogits[v]);
                    if (diff > maxDiff) {
                        maxDiff = diff;
                    }
                }
            }
            assertTrue(maxDiff < 1e-4f, "Expected KV-cache vs full parity < 1e-4f, got maxDiff=" + maxDiff);

            // Also verify prefill() produces identical final logits as token-by-token stepping.
            float[] prefillLogits = new float[VOCAB_SIZE];
            forward.prefill(seq, cache, prefillLogits, scratch);
            for (int v = 0; v < VOCAB_SIZE; v++) {
                assertTrue(Math.abs(actualLogits[v] - prefillLogits[v]) < 1e-5f);
            }
        }
    }

    @Test
    void engramSkipsEe01MarkerDuringForwardPass() throws IOException {
        Path modelDir = writeSyntheticModel(tempDir.resolve("engram_model"), new Random(99L), false);

        try (ZenzModelBundle bundle = ZenzModelBundle.open(modelDir)) {
            ZenzWeights weights = ZenzWeights.load(bundle);
            // Make tokens 42 and 95 share the exact same embedding so only layer 1 Engram can distinguish them.
            float[] embed = dequantizeAllRows(weights.embedTokens());
            System.arraycopy(embed, 42 * HIDDEN_SIZE, embed, 95 * HIDDEN_SIZE, HIDDEN_SIZE);
            weights.setEmbedTokens(Q8Matrix.quantizeFromFloat(embed, VOCAB_SIZE, HIDDEN_SIZE));

            int[] seqA = {40, 41, 42, ID_EE, ID_B8, ID_81, 80};
            int[] seqB = {40, 41, 95, ID_EE, ID_B8, ID_81, 80};
            int[] slotsA = new int[3];
            int[] slotsB = new int[3];
            bundle.engramHash().computeSlotAt(seqA, 6, slotsA);
            bundle.engramHash().computeSlotAt(seqB, 6, slotsB);
            assertFalse(Arrays.equals(slotsA, slotsB), "Expected Engram slots at t=6 to skip U+EE01");

            // With Engram value zeroed, identical embeddings must produce identical logits.
            Q8Matrix savedEngramValue = weights.engramValue();
            int memDim = weights.engramMemDim();
            weights.setEngramValue(Q8Matrix.quantizeFromFloat(new float[HIDDEN_SIZE * memDim], HIDDEN_SIZE, memDim));
            ZenzForward forward = new ZenzForward(weights, bundle.engramHash());
            float[] baseA = forward.forwardFullNoCache(seqA);
            float[] baseB = forward.forwardFullNoCache(seqB);
            float baseDiff = 0.0f;
            for (int v = 0; v < VOCAB_SIZE; v++) {
                baseDiff = Math.max(baseDiff, Math.abs(baseA[v] - baseB[v]));
            }
            assertEquals(0.0f, baseDiff, 0.0f, "With Engram zeroed, identical embeddings must give identical logits");

            // With Engram restored, token ID change before U+EE01 must propagate through layer 1 to final logits.
            weights.setEngramValue(savedEngramValue);
            float[] logitsA = forward.forwardFullNoCache(seqA);
            float[] logitsB = forward.forwardFullNoCache(seqB);

            float maxDiff = 0.0f;
            for (int v = 0; v < VOCAB_SIZE; v++) {
                maxDiff = Math.max(maxDiff, Math.abs(logitsA[v] - logitsB[v]));
            }
            assertTrue(maxDiff > 1e-4f, "Expected reading change before U+EE01 to affect post-marker logits, got " + maxDiff);
        }
    }

    @Test
    void top1MoeSelectsArgmaxExpertAndScalesBySoftmaxProbability() throws IOException {
        Path modelDir = writeSyntheticModel(tempDir.resolve("moe_model"), new Random(7L), true);
        ZenzConfig config = ZenzConfig.fromPath(modelDir.resolve(ZenzModelBundle.CONFIG_FILE));

        try (ZenzModelBundle bundle = ZenzModelBundle.open(modelDir)) {
            ZenzWeights weights = ZenzWeights.load(bundle);

            // Configure identity residual + final norm = 1 so MoE layer 3 sees a clean constant vector.
            int chosenExpert = 5;
            ZenzWeights.LayerWeights moeLayer = weights.layer(3);
            Arrays.fill(moeLayer.postAttentionLayernorm, 1.0f);
            // ffn router bias = 0 -> write = 2 * sigmoid(0) = 1.0, read = uniform softmax = 0.25.
            Arrays.fill(moeLayer.ffnRouter.weight, 0.0f);
            Arrays.fill(moeLayer.ffnRouter.bias, 0.0f);

            // Input residual = all 1s -> post_attention_layernorm(mean) = all 1s.
            Arrays.fill(weights.finalNorm(), 1.0f);

            // Route to chosenExpert with router logit = 2.0 vs others = 0.0.
            // (dot of [2/H, ...] with [1, ...] = 2.0f)
            Arrays.fill(moeLayer.moeMlp.routerWeight, 0.0f);
            float routerEntry = 2.0f / HIDDEN_SIZE;
            for (int d = 0; d < HIDDEN_SIZE; d++) {
                moeLayer.moeMlp.routerWeight[chosenExpert * HIDDEN_SIZE + d] = routerEntry;
            }

            // All experts output 0 except chosenExpert, which produces a positive SwiGLU contribution.
            Q8Matrix zeroGateUp = Q8Matrix.quantizeFromFloat(
                    new float[INTERMEDIATE_SIZE * HIDDEN_SIZE], INTERMEDIATE_SIZE, HIDDEN_SIZE
            );
            Q8Matrix zeroDown = Q8Matrix.quantizeFromFloat(
                    new float[HIDDEN_SIZE * INTERMEDIATE_SIZE], HIDDEN_SIZE, INTERMEDIATE_SIZE
            );
            for (int e = 0; e < NUM_EXPERTS; e++) {
                ZenzWeights.DenseMlpWeights ex = moeLayer.moeMlp.experts[e];
                ex.gateProj = zeroGateUp;
                ex.upProj = zeroGateUp;
                ex.downProj = zeroDown;
            }
            ZenzWeights.DenseMlpWeights active = moeLayer.moeMlp.experts[chosenExpert];
            // gate = 1.0, up = 1.0 -> inner = silu(1.0) * 1.0; down sums into dim 0 only.
            float[] activeGateUp = new float[INTERMEDIATE_SIZE * HIDDEN_SIZE];
            float invH = 1.0f / HIDDEN_SIZE;
            for (int d = 0; d < HIDDEN_SIZE; d++) {
                activeGateUp[d] = invH;
            }
            float[] activeDown = new float[HIDDEN_SIZE * INTERMEDIATE_SIZE];
            activeDown[0] = 1.0f;
            active.gateProj = Q8Matrix.quantizeFromFloat(activeGateUp, INTERMEDIATE_SIZE, HIDDEN_SIZE);
            active.upProj = Q8Matrix.quantizeFromFloat(activeGateUp, INTERMEDIATE_SIZE, HIDDEN_SIZE);
            active.downProj = Q8Matrix.quantizeFromFloat(activeDown, HIDDEN_SIZE, INTERMEDIATE_SIZE);

            // Embed dim 0 differentiated so logit[1] - logit[0] directly measures finalNormed[0] with zero Q8 row skew.
            float[] embed = new float[VOCAB_SIZE * HIDDEN_SIZE];
            for (int t = 2; t < VOCAB_SIZE; t++) {
                Arrays.fill(embed, t * HIDDEN_SIZE, (t + 1) * HIDDEN_SIZE, 1.0f);
            }
            embed[0] = 1.0f; // token 0: [1, 0, ..., 0]
            embed[1 * HIDDEN_SIZE] = 2.0f; // token 1: [2, 0, ..., 0]
            weights.setEmbedTokens(Q8Matrix.quantizeFromFloat(embed, VOCAB_SIZE, HIDDEN_SIZE));

            ZenzForward forward = new ZenzForward(weights, bundle.engramHash());
            float[] logits = forward.forwardFullNoCache(new int[]{10});

            double expectedProb = Math.exp(2.0) / (Math.exp(2.0) + (NUM_EXPERTS - 1));
            double expectedSilu = 1.0 / (1.0 + Math.exp(-1.0));
            double expectedDelta = expectedProb * expectedSilu;

            // Expected residual = all 1s except dim 0 = 1 + expectedDelta.
            double sumSq = Math.pow(1.0 + expectedDelta, 2) + (HIDDEN_SIZE - 1);
            double invRms = 1.0 / Math.sqrt(sumSq / HIDDEN_SIZE + ZenzForward.RMS_NORM_EPS);
            double expectedLogitDiff = (1.0 + expectedDelta) * invRms;

            float actualLogitDiff = logits[1] - logits[0];
            assertEquals(expectedLogitDiff, actualLogitDiff, 2e-2, "MoE Top-1 softmax scaling mismatch (Q8 tol)");
            assertNotEquals(0.0f, actualLogitDiff);
            assertEquals(8, config.numLocalExperts());
        }
    }

    @Test
    void endToEndEngineConvertReturnsNonFallbackCandidateAndResetsCache() throws IOException {
        Path modelDir = writeSyntheticModel(tempDir.resolve("e2e_model"), new Random(123L), true);

        ZenzModelBundle bundle = ZenzModelBundle.open(modelDir);
        ZenzWeights weights = ZenzWeights.load(bundle);
        Arrays.fill(weights.finalNorm(), 1.0f);

        // Identity layers: make prompt tokens positive, EOS (3) negative, and 'A' (65) uniquely highest.
        int tokenA = tokenIdForAscii(bundle.tokenizer(), 'A');
        float[] embed = new float[VOCAB_SIZE * HIDDEN_SIZE];
        for (int t = 0; t < VOCAB_SIZE; t++) {
            float val = (t == 3) ? -1.0f : (t == tokenA ? 2.0f : 0.5f);
            Arrays.fill(embed, t * HIDDEN_SIZE, (t + 1) * HIDDEN_SIZE, val);
        }
        weights.setEmbedTokens(Q8Matrix.quantizeFromFloat(embed, VOCAB_SIZE, HIDDEN_SIZE));

        ZenzConversionEngine engine = new ZenzConversionEngine("zenz-synthetic", bundle, weights);
        assertFalse(bundle.isOpen(), "SafeTensorsFile bundle must be closed immediately after loading weights");
        assertTrue(engine.weights().estimatedWeightMemoryBytes() > 0L);
        try {
            assertTrue(engine.isReady());
            assertEquals("zenz", engine.engineId());
            assertEquals("zenz-synthetic", engine.modelId());

            ConversionResult first = engine.convert(ConversionRequest.simple("ab"));
            assertFalse(first.fallbackUsed());
            assertEquals("zenz", first.engineId());
            assertEquals(1, first.candidates().size());
            assertTrue(first.topText().isPresent());
            assertTrue(first.topText().get().startsWith("AAA"), "Expected 'AAA...' got: " + first.topText().get());

            // Second call must reuse/reset KV cache cleanly and match identically.
            ConversionResult second = engine.convert(ConversionRequest.simple("ab"));
            assertFalse(second.fallbackUsed());
            assertEquals(first.topText(), second.topText());
        } finally {
            engine.close();
        }

        assertFalse(engine.isReady());
        ConversionResult afterClose = engine.convert(ConversionRequest.simple("ab"));
        assertTrue(afterClose.fallbackUsed());
    }

    private static float[] dequantizeAllRows(Q8Matrix matrix) {
        int rows = matrix.rows();
        int cols = matrix.cols();
        float[] out = new float[rows * cols];
        for (int r = 0; r < rows; r++) {
            matrix.dequantizeRow(r, out, r * cols);
        }
        return out;
    }

    private static int tokenIdForAscii(ZenzTokenizer tokenizer, char ch) {
        int[] ids = tokenizer.encode(String.valueOf(ch));
        assertEquals(1, ids.length);
        return ids[0];
    }

    private static Path writeSyntheticModel(Path dir, Random rng, boolean zeroWeights) throws IOException {
        Files.createDirectories(dir);

        String configJson = """
                {
                  "model_type": "zenz_hc4",
                  "vocab_size": %d,
                  "hidden_size": %d,
                  "intermediate_size": %d,
                  "num_hidden_layers": %d,
                  "num_attention_heads": %d,
                  "num_key_value_heads": %d,
                  "head_dim": %d,
                  "num_streams": %d,
                  "max_position_embeddings": %d,
                  "moe_layers": [3, 5, 7],
                  "num_local_experts": %d,
                  "num_experts_per_tok": 1,
                  "engram_scales_by_order": [1, 1, 1],
                  "engram_bucket_scale": 0,
                  "bos_token_id": 2,
                  "eos_token_id": 3,
                  "pad_token_id": 1,
                  "dtype": "bfloat16",
                  "tie_word_embeddings": false,
                  "use_cache": false
                }
                """.formatted(
                VOCAB_SIZE, HIDDEN_SIZE, INTERMEDIATE_SIZE, NUM_LAYERS,
                NUM_HEADS, NUM_KV_HEADS, HEAD_DIM, NUM_STREAMS, MAX_POS, NUM_EXPERTS
        );
        Files.writeString(dir.resolve(ZenzModelBundle.CONFIG_FILE), configJson, StandardCharsets.UTF_8);
        Files.writeString(dir.resolve(ZenzModelBundle.VOCAB_FILE), buildFullByteVocabJson(), StandardCharsets.UTF_8);
        Files.writeString(dir.resolve(ZenzModelBundle.MERGES_FILE), "#version: 0.2\n", StandardCharsets.UTF_8);

        ZenzConfig config = ZenzConfig.fromJson(configJson);
        writeSyntheticSafeTensors(dir.resolve(ZenzModelBundle.WEIGHTS_FILE), config, rng, zeroWeights);
        return dir;
    }

    private static String buildFullByteVocabJson() {
        char[] b2u = ZenzTokenizer.byteToUnicodeTable();
        Map<String, Integer> vocab = new LinkedHashMap<>();
        vocab.put("[UNK]", 0);
        vocab.put("[PAD]", 1);
        vocab.put("<s>", 2);
        vocab.put("</s>", 3);

        Map<Integer, Integer> pinned = Map.of(
                0xB8, ID_B8,
                0xEE, ID_EE,
                0x80, ID_80,
                0x81, ID_81,
                0x82, ID_82
        );
        Set<Integer> pinnedIds = Set.copyOf(pinned.values());
        Set<Integer> omitted = Set.of(0x0A, 0x0D, 0x20);

        for (Map.Entry<Integer, Integer> e : pinned.entrySet()) {
            vocab.put(String.valueOf(b2u[e.getKey()]), e.getValue());
        }
        int nextId = 4;
        for (int b = 0; b < 256; b++) {
            if (omitted.contains(b) || pinned.containsKey(b)) {
                continue;
            }
            while (pinnedIds.contains(nextId)) {
                nextId++;
            }
            vocab.put(String.valueOf(b2u[b]), nextId++);
        }
        assertEquals(VOCAB_SIZE, vocab.size());
        return new Gson().toJson(vocab);
    }

    private static void writeSyntheticSafeTensors(Path path, ZenzConfig config, Random rng, boolean zeroWeights)
            throws IOException {
        Map<String, Object> header = new LinkedHashMap<>();
        ByteArrayOutputStream payload = new ByteArrayOutputStream();

        long vocab = config.vocabSize();
        long hidden = config.hiddenSize();
        long inter = config.intermediateSize();
        long kvHidden = config.kvHiddenSize();
        long headDim = config.headDim();
        long halfHeadDim = headDim / 2;
        long engramMemDim = headDim + halfHeadDim + halfHeadDim;
        long streams = config.numStreams();
        long gateOut = streams * 2;
        long routerIn = streams * hidden;
        long numExperts = config.numLocalExperts();

        addBf16Tensor(header, payload, "embed_tokens.weight", new long[]{vocab, hidden}, rng, zeroWeights, 0.2f);
        addBf16Tensor(header, payload, "engram.table2", new long[]{config.engramTableRows(0), headDim}, rng, zeroWeights, 0.2f);
        addBf16Tensor(header, payload, "engram.table3", new long[]{config.engramTableRows(1), halfHeadDim}, rng, zeroWeights, 0.2f);
        addBf16Tensor(header, payload, "engram.table4", new long[]{config.engramTableRows(2), halfHeadDim}, rng, zeroWeights, 0.2f);
        addBf16Tensor(header, payload, "engram.value", new long[]{hidden, engramMemDim}, rng, zeroWeights, 0.2f);
        addBf16Tensor(header, payload, "engram.query", new long[]{headDim, hidden}, rng, zeroWeights, 0.2f);
        addBf16Tensor(header, payload, "engram.key", new long[]{headDim, engramMemDim}, rng, zeroWeights, 0.2f);

        for (int i = 0; i < config.numHiddenLayers(); i++) {
            String prefix = "layers." + i + ".";
            addBf16Tensor(header, payload, prefix + "self_attn.q_proj.weight", new long[]{hidden, hidden}, rng, zeroWeights, 0.15f);
            addBf16Tensor(header, payload, prefix + "self_attn.k_proj.weight", new long[]{kvHidden, hidden}, rng, zeroWeights, 0.15f);
            addBf16Tensor(header, payload, prefix + "self_attn.v_proj.weight", new long[]{kvHidden, hidden}, rng, zeroWeights, 0.15f);
            addBf16Tensor(header, payload, prefix + "self_attn.o_proj.weight", new long[]{hidden, hidden}, rng, zeroWeights, 0.15f);
            addBf16Tensor(header, payload, prefix + "attn.router.weight", new long[]{gateOut, routerIn}, rng, zeroWeights, 0.1f);
            addBf16Tensor(header, payload, prefix + "attn.router.bias", new long[]{gateOut}, rng, zeroWeights, 0.2f);
            addBf16Tensor(header, payload, prefix + "ffn.router.weight", new long[]{gateOut, routerIn}, rng, zeroWeights, 0.1f);
            addBf16Tensor(header, payload, prefix + "ffn.router.bias", new long[]{gateOut}, rng, zeroWeights, 0.2f);
            addBf16OnesTensor(header, payload, prefix + "input_layernorm.weight", new long[]{hidden});
            addBf16OnesTensor(header, payload, prefix + "post_attention_layernorm.weight", new long[]{hidden});

            if (config.isMoeLayer(i)) {
                addBf16Tensor(header, payload, prefix + "mlp.router.weight", new long[]{numExperts, hidden}, rng, zeroWeights, 0.2f);
                for (int e = 0; e < config.numLocalExperts(); e++) {
                    String ep = prefix + "mlp.experts." + e + ".";
                    addBf16Tensor(header, payload, ep + "gate_proj.weight", new long[]{inter, hidden}, rng, zeroWeights, 0.15f);
                    addBf16Tensor(header, payload, ep + "up_proj.weight", new long[]{inter, hidden}, rng, zeroWeights, 0.15f);
                    addBf16Tensor(header, payload, ep + "down_proj.weight", new long[]{hidden, inter}, rng, zeroWeights, 0.15f);
                }
            } else {
                addBf16Tensor(header, payload, prefix + "mlp.gate_proj.weight", new long[]{inter, hidden}, rng, zeroWeights, 0.15f);
                addBf16Tensor(header, payload, prefix + "mlp.up_proj.weight", new long[]{inter, hidden}, rng, zeroWeights, 0.15f);
                addBf16Tensor(header, payload, prefix + "mlp.down_proj.weight", new long[]{hidden, inter}, rng, zeroWeights, 0.15f);
            }
        }
        addBf16OnesTensor(header, payload, "norm.weight", new long[]{hidden});

        byte[] headerBytes = new Gson().toJson(header).getBytes(StandardCharsets.UTF_8);
        byte[] dataBytes = payload.toByteArray();
        ByteBuffer fileBuf = ByteBuffer.allocate(8 + headerBytes.length + dataBytes.length)
                .order(ByteOrder.LITTLE_ENDIAN);
        fileBuf.putLong(headerBytes.length);
        fileBuf.put(headerBytes);
        fileBuf.put(dataBytes);
        Files.write(path, fileBuf.array());
    }

    private static void addBf16Tensor(
            Map<String, Object> header,
            ByteArrayOutputStream payload,
            String name,
            long[] shape,
            Random rng,
            boolean zero,
            float scale
    ) throws IOException {
        long count = 1L;
        for (long d : shape) {
            count *= d;
        }
        byte[] bytes = new byte[(int) (count * 2L)];
        if (!zero) {
            ByteBuffer buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < count; i++) {
                float val = (float) (rng.nextGaussian() * scale);
                buf.putShort(HalfFloat.floatToBf16(val));
            }
        }
        appendTensor(header, payload, name, shape, bytes);
    }

    private static void addBf16OnesTensor(
            Map<String, Object> header,
            ByteArrayOutputStream payload,
            String name,
            long[] shape
    ) throws IOException {
        long count = 1L;
        for (long d : shape) {
            count *= d;
        }
        short one = HalfFloat.floatToBf16(1.0f);
        byte[] bytes = new byte[(int) (count * 2L)];
        ByteBuffer buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < count; i++) {
            buf.putShort(one);
        }
        appendTensor(header, payload, name, shape, bytes);
    }

    private static void appendTensor(
            Map<String, Object> header,
            ByteArrayOutputStream payload,
            String name,
            long[] shape,
            byte[] bytes
    ) throws IOException {
        long start = payload.size();
        payload.write(bytes);
        long end = payload.size();
        Map<String, Object> entry = new LinkedHashMap<>();
        entry.put("dtype", "BF16");
        entry.put("shape", shape);
        entry.put("data_offsets", new long[]{start, end});
        header.put(name, entry);
    }
}
