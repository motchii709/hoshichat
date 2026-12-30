package io.github.motchii709.hoshichat.engine.mitsume.lm;

import com.google.gson.Gson;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConfig;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeVocab;
import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;
import io.github.motchii709.hoshichat.engine.safetensors.HalfFloat;
import io.github.motchii709.hoshichat.engine.safetensors.SafeTensorsFile;
import io.github.motchii709.hoshichat.engine.safetensors.TensorOpsProvider;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CharLmRunnerTest {
    private static final Gson GSON = new Gson();

    @TempDir
    Path tempDir;

    @Test
    void loadsAndRunsTinyNanoDecoupledModel() throws IOException {
        // Plain vocab.json (no embedded specials): 8 chars -> outputVocabSize = 5 + 8 = 13
        MitsumeVocab vocab = MitsumeVocab.parse("[\"か\",\"ん\",\"じ\",\"漢\",\"字\",\"感\",\"変\",\"換\"]");
        int dModel = 8;
        int heads = 4;
        int kvHeads = 2;
        int headDim = dModel / heads;
        int qkvOut = (heads + 2 * kvHeads) * headDim;
        int embCutoff = 6;
        int embRows = 16; // padded >= 13
        int tailDim = 4;
        int[] uniqueFfnDims = {12, 10, 12, 8};

        String cfgJson = """
                {
                  "model": "mitsume-v1-nano",
                  "pruner": {
                    "layers": 1, "heads": 2, "d_model": 8, "rank": 2, "max_tokens": 32,
                    "bos": [0.0, 0.0], "eos": [0.0, 0.0]
                  },
                  "lm": {
                    "shared": {
                      "name": "lm.shared",
                      "arch": "apex_v7_decoupled_fwd",
                      "d_model": 8,
                      "layers": 4,
                      "heads": 4,
                      "kv_heads": 2,
                      "ffn": 12,
                      "attn_map": [0, 1, 0, 1],
                      "ffn_map": [0, 1, 2, 3],
                      "unique_ffn_dims": [12, 10, 12, 8],
                      "emb_cutoff": 6,
                      "tail_dim": 4,
                      "vocab_size": 13,
                      "shared_bidir": false,
                      "max_context": 16,
                      "exact_pruner_weight": 0.45
                    }
                  }
                }
                """;
        MitsumeConfig cfg = MitsumeConfig.parse(cfgJson);

        Random rng = new Random(42L);
        SafeTensorsBuilder st = new SafeTensorsBuilder();
        float[] headEmb = randFloats(rng, embCutoff * dModel, 0.2f);
        float[] tailEmb = randFloats(rng, (embRows - embCutoff) * tailDim, 0.2f);
        float[] tailProj = randFloats(rng, dModel * tailDim, 0.2f);
        st.addF16("lm.shared.emb_head.weight", new long[]{embCutoff, dModel}, headEmb);
        st.addF16("lm.shared.emb_tail.weight", new long[]{embRows - embCutoff, tailDim}, tailEmb);
        st.addF16("lm.shared.emb_tail_proj.weight", new long[]{dModel, tailDim}, tailProj);
        st.addF16("lm.shared.norm.weight", new long[]{dModel}, ones(dModel));

        // 2 shared attentions (attns.0, attns.1)
        for (int a = 0; a < 2; a++) {
            st.addF16("lm.shared.attns." + a + ".qkv.weight", new long[]{qkvOut, dModel},
                    randFloats(rng, qkvOut * dModel, 0.15f));
            st.addF16("lm.shared.attns." + a + ".proj.weight", new long[]{dModel, dModel},
                    randFloats(rng, dModel * dModel, 0.15f));
        }
        // 4 independent layers for norms + heterogeneous SwiGLU FFNs
        for (int l = 0; l < 4; l++) {
            st.addF16("lm.shared.layers." + l + ".ln1.weight", new long[]{dModel}, ones(dModel));
            st.addF16("lm.shared.layers." + l + ".ln2.weight", new long[]{dModel}, ones(dModel));
            int f = uniqueFfnDims[l];
            st.addF16("lm.shared.ffns." + l + ".fc_gate.weight", new long[]{f, dModel},
                    randFloats(rng, f * dModel, 0.15f));
            st.addF16("lm.shared.ffns." + l + ".fc_up.weight", new long[]{f, dModel},
                    randFloats(rng, f * dModel, 0.15f));
            st.addF16("lm.shared.ffns." + l + ".fc_down.weight", new long[]{dModel, f},
                    randFloats(rng, dModel * f, 0.15f));
        }

        Path path = tempDir.resolve("nano.safetensors");
        st.write(path);

        try (SafeTensorsFile sf = SafeTensorsFile.open(path)) {
            CharLmRunner runner = CharLmRunner.load(sf, cfg, vocab);
            assertFalse(runner.hasReverse());
            assertNull(runner.revWeights());
            assertTrue(runner.fwdWeights().useRmsNorm());
            assertTrue(runner.fwdWeights().isSwiGlu());
            assertEquals(13, runner.fwdWeights().outputVocabSize());
            assertEquals(16, runner.fwdWeights().embRows());
            assertEquals(2, runner.fwdWeights().kvHeads());
            for (int l = 0; l < 4; l++) {
                assertEquals(uniqueFfnDims[l], runner.fwdWeights().blocks()[l].ffnDim());
            }

            assertTrue(runner.fwdWeights().isTwoBandEmbedding());
            assertNull(runner.fwdWeights().embWeight());
            assertEquals(embCutoff, runner.fwdWeights().embCutoff());
            assertEquals(tailDim, runner.fwdWeights().tailDim());

            // Verify attn_map=[0,1,0,1] deduplicates shared Q8Matrix instances across layers
            CharLmWeights.LayerWeights[] blocks = runner.fwdWeights().blocks();
            assertSame(blocks[0].qkvWeight(), blocks[2].qkvWeight());
            assertSame(blocks[0].projWeight(), blocks[2].projWeight());
            assertSame(blocks[1].qkvWeight(), blocks[3].qkvWeight());
            assertSame(blocks[1].projWeight(), blocks[3].projWeight());
            assertNotSame(blocks[0].qkvWeight(), blocks[1].qkvWeight());
            assertNotSame(blocks[0].fc1Weight(), blocks[2].fc1Weight());

            // estimatedWeightMemoryBytes() must deduplicate shared attention matrices
            long naiveLayerBytes = 0L;
            for (CharLmWeights.LayerWeights b : blocks) {
                naiveLayerBytes += b.qkvWeight().memoryBytes() + b.projWeight().memoryBytes()
                        + b.fcGateWeight().memoryBytes() + b.fc1Weight().memoryBytes() + b.fc2Weight().memoryBytes();
            }
            long expectedLayerBytes = naiveLayerBytes
                    - blocks[0].qkvWeight().memoryBytes() - blocks[0].projWeight().memoryBytes()
                    - blocks[1].qkvWeight().memoryBytes() - blocks[1].projWeight().memoryBytes();
            long embBytes = runner.fwdWeights().embHead().memoryBytes()
                    + runner.fwdWeights().embTail().memoryBytes()
                    + runner.fwdWeights().embTailProj().memoryBytes()
                    + runner.fwdWeights().embTailProjT().memoryBytes();
            long normBytes = (dModel + 4L * 2L * dModel) * Float.BYTES;
            assertEquals(expectedLayerBytes + embBytes + normBytes, runner.fwdWeights().estimatedWeightMemoryBytes());
            assertTrue(runner.fwdWeights().estimatedWeightMemoryBytes() < naiveLayerBytes + embBytes + normBytes);

            // Check 2-band adaptive lookupEmbeddingRow matches tail @ tail_proj^T (within Q8 tolerance)
            float[] lookedUp = new float[dModel];
            runner.fwdWeights().lookupEmbeddingRow(embCutoff, lookedUp, 0, new float[tailDim], TensorOpsProvider.get());
            for (int d = 0; d < dModel; d++) {
                double expected = 0.0;
                for (int k = 0; k < tailDim; k++) {
                    expected += (double) HalfFloat.fp16ToFloat(HalfFloat.floatToFp16(tailEmb[k]))
                            * (double) HalfFloat.fp16ToFloat(HalfFloat.floatToFp16(tailProj[d * tailDim + k]));
                }
                assertEquals((float) expected, lookedUp[d], 0.02f);
            }

            LatticeEdge[] edges = {
                    new LatticeEdge(0, 3, "漢字", 1000, 0, 0, 0, 1.0f),
                    new LatticeEdge(0, 3, "感じ", 1200, 0, 0, 0, 0.8f),
                    new LatticeEdge(3, 7, "変換", 1000, 0, 0, 0, 1.0f)
            };
            float[] attn = {0.6f, 0.4f, 1.0f};
            double[] pos = DagLmPlan.expectedPositions(edges, attn, 7);
            DagLmPlan.ForwardPlan fplan = DagLmPlan.buildForward(vocab, "か", 16, edges, attn, 7, pos);
            float[] fOut = runner.evalDagForward(fplan);
            assertEquals(fplan.qRows().length, fOut.length);
            for (float lp : fOut) {
                assertTrue(Float.isFinite(lp) && lp <= 1e-4f, "Expected finite log-prob <= 0, got " + lp);
            }
            DagPotentials pot = fplan.reduce(fOut);
            assertTrue(Float.isFinite(pot.bos()[0]) && Float.isFinite(pot.bos()[1]));

            // Exact forward sequence scoring matches batched Prefix-Trie evaluation
            float s1 = runner.scoreExactSequence("か", "漢字変換");
            float s2 = runner.scoreExactSequence("か", "感じ変換");
            assertTrue(Float.isFinite(s1) && s1 <= 1e-4f);
            assertTrue(Float.isFinite(s2) && s2 <= 1e-4f);
            DagLmPlan.ExactForwardPlan ef = DagLmPlan.buildExactForward(
                    runner.vocabAdapter(), "か", 16, List.of("漢字変換", "感じ変換"));
            float[] batched = runner.evalExactForward(ef);
            assertEquals(s1, batched[0], 1e-3f);
            assertEquals(s2, batched[1], 1e-3f);

            // Multi-threaded runner produces identical outputs to single-threaded runner
            CharLmRunner threaded = CharLmRunner.load(sf, cfg, vocab, 4);
            assertEquals(4, threaded.threads());
            float[] fOutThreaded = threaded.evalDagForward(fplan);
            for (int i = 0; i < fOut.length; i++) {
                assertEquals(fOut[i], fOutThreaded[i], 1e-5f);
            }

            // Duplicate qRows batching matches evaluating each target token individually
            int[] dupRows = {0, 0, 0, 2, 2};
            int[] dupToks = {
                    runner.vocabAdapter().tokenId('漢'),
                    runner.vocabAdapter().tokenId('字'),
                    runner.vocabAdapter().tokenId('変'),
                    runner.vocabAdapter().tokenId('感'),
                    runner.vocabAdapter().eosId()
            };
            DagLmPlan.ForwardPlan dupPlan = new DagLmPlan.ForwardPlan(
                    fplan.prefixIds(), fplan.dagToks(), fplan.dagPos(),
                    fplan.maskRows(), fplan.maskCols(), fplan.mask(),
                    dupRows, dupToks, 3, new int[]{-1, -1, -1}, new int[]{-1, -1, -1},
                    new int[3], new int[3], new int[0], new int[0], new int[0]);
            float[] dupOut = runner.evalDagForward(dupPlan);
            for (int i = 0; i < dupRows.length; i++) {
                DagLmPlan.ForwardPlan singlePlan = new DagLmPlan.ForwardPlan(
                        fplan.prefixIds(), fplan.dagToks(), fplan.dagPos(),
                        fplan.maskRows(), fplan.maskCols(), fplan.mask(),
                        new int[]{dupRows[i]}, new int[]{dupToks[i]}, 3,
                        new int[]{-1, -1, -1}, new int[]{-1, -1, -1},
                        new int[3], new int[3], new int[0], new int[0], new int[0]);
                assertEquals(runner.evalDagForward(singlePlan)[0], dupOut[i], 1e-4f);
            }
        }
    }

    @Test
    void loadsAndRunsTinyXsmallSharedBidirModel() throws IOException {
        MitsumeVocab vocab = MitsumeVocab.parse("[\"か\",\"ん\",\"じ\",\"漢\",\"字\",\"感\"]");
        int dModel = 8;
        int heads = 2;
        int ffn = 16;
        int revBos = 11; // 5 specials + 6 chars = 11
        int embRows = 16; // padded >= revBos + 1

        String cfgJson = """
                {
                  "model": "mitsume-v1-xsmall",
                  "pruner": {
                    "layers": 1, "heads": 2, "d_model": 8, "rank": 2, "max_tokens": 32,
                    "bos": [0.0, 0.0], "eos": [0.0, 0.0]
                  },
                  "lm": {
                    "shared": {
                      "name": "lm.shared",
                      "d_model": 8,
                      "layers": 2,
                      "heads": 2,
                      "ffn": 16,
                      "vocab_size": 12,
                      "rev_bos": 11,
                      "max_context": 16,
                      "rev_max_context": 8,
                      "weight": 0.25,
                      "rev_ctx_weight": 0.85,
                      "gate": 2.5,
                      "crf_weight": 0.75
                    }
                  }
                }
                """;
        MitsumeConfig cfg = MitsumeConfig.parse(cfgJson);

        Random rng = new Random(123L);
        SafeTensorsBuilder st = new SafeTensorsBuilder();
        addStandardBlockModel(st, "lm.shared.", rng, dModel, heads, 2, ffn, embRows);
        Path path = tempDir.resolve("xsmall.safetensors");
        st.write(path);

        try (SafeTensorsFile sf = SafeTensorsFile.open(path)) {
            CharLmRunner runner = CharLmRunner.load(sf, cfg, vocab);
            assertTrue(runner.hasReverse());
            assertSame(runner.fwdWeights(), runner.revWeights());
            assertFalse(runner.fwdWeights().useRmsNorm());
            assertFalse(runner.fwdWeights().isSwiGlu());
            assertEquals(revBos, runner.revBos());
            assertEquals(11, runner.fwdWeights().outputVocabSize());
            assertTrue(runner.fwdWeights().embWeight() != null);
            assertFalse(runner.fwdWeights().isTwoBandEmbedding());
            assertEquals(runner.fwdWeights().embWeight().memoryBytes()
                    + runner.fwdWeights().blocks()[0].qkvWeight().memoryBytes()
                    + runner.fwdWeights().blocks()[0].projWeight().memoryBytes()
                    + runner.fwdWeights().blocks()[0].fc1Weight().memoryBytes()
                    + runner.fwdWeights().blocks()[0].fc2Weight().memoryBytes()
                    + runner.fwdWeights().blocks()[1].qkvWeight().memoryBytes()
                    + runner.fwdWeights().blocks()[1].projWeight().memoryBytes()
                    + runner.fwdWeights().blocks()[1].fc1Weight().memoryBytes()
                    + runner.fwdWeights().blocks()[1].fc2Weight().memoryBytes()
                    + (2L * dModel + 2L * 4L * dModel) * Float.BYTES,
                    runner.fwdWeights().estimatedWeightMemoryBytes());

            LatticeEdge[] edges = {
                    new LatticeEdge(0, 3, "漢字", 1000, 0, 0, 0, 1.0f),
                    new LatticeEdge(0, 3, "感じ", 1100, 0, 0, 0, 0.9f)
            };
            float[] attn = {0.55f, 0.45f};
            double[] pos = DagLmPlan.expectedPositions(edges, attn, 3);

            DagLmPlan.ForwardPlan fplan = DagLmPlan.buildForward(vocab, "か", 16, edges, attn, 3, pos);
            float[] fOut = runner.evalDagForward(fplan);
            for (float lp : fOut) {
                assertTrue(Float.isFinite(lp) && lp <= 1e-4f);
            }

            DagLmPlan.ReversePlan rplan = DagLmPlan.buildReverse(vocab, runner.revBos(), edges, attn, 3, pos);
            float[] rOut = runner.evalDagReverse(rplan);
            assertEquals(rplan.qRows().length, rOut.length);
            for (float lp : rOut) {
                assertTrue(Float.isFinite(lp) && lp <= 1e-4f);
            }

            // Batched exact reverse trie matches single-sequence scoring
            DagLmPlan.ExactReversePlan erBatch = DagLmPlan.buildExactReverse(
                    runner.vocabAdapter(), "か", 8, revBos, List.of("漢字", "感じ"));
            float[][] rBatch = runner.evalExactReverse(erBatch);
            for (int i = 0; i < 2; i++) {
                String cand = i == 0 ? "漢字" : "感じ";
                float single = runner.scoreExactReverseSequence("か", cand);
                assertTrue(Float.isFinite(rBatch[0][i]) && rBatch[0][i] <= 1e-4f);
                assertTrue(Float.isFinite(rBatch[1][i]) && rBatch[1][i] <= 1e-4f);
                assertEquals(single, rBatch[0][i] + rBatch[1][i], 1e-3f);
            }

            // Deduplicated qRows batching matches individual single-query evaluation
            int[] dupRows = {0, 0, 1, 1, 1};
            int[] dupToks = {
                    runner.vocabAdapter().tokenId('漢'),
                    runner.vocabAdapter().tokenId('感'),
                    runner.vocabAdapter().tokenId('字'),
                    runner.vocabAdapter().tokenId('じ'),
                    runner.vocabAdapter().eosId()
            };
            DagLmPlan.ForwardPlan dupPlan = new DagLmPlan.ForwardPlan(
                    fplan.prefixIds(), fplan.dagToks(), fplan.dagPos(),
                    fplan.maskRows(), fplan.maskCols(), fplan.mask(),
                    dupRows, dupToks, 2, new int[]{-1, -1}, new int[]{-1, -1},
                    new int[2], new int[2], new int[0], new int[0], new int[0]);
            float[] dupOut = runner.evalDagForward(dupPlan);
            for (int i = 0; i < dupRows.length; i++) {
                DagLmPlan.ForwardPlan singlePlan = new DagLmPlan.ForwardPlan(
                        fplan.prefixIds(), fplan.dagToks(), fplan.dagPos(),
                        fplan.maskRows(), fplan.maskCols(), fplan.mask(),
                        new int[]{dupRows[i]}, new int[]{dupToks[i]}, 2,
                        new int[]{-1, -1}, new int[]{-1, -1},
                        new int[2], new int[2], new int[0], new int[0], new int[0]);
                assertEquals(runner.evalDagForward(singlePlan)[0], dupOut[i], 1e-4f);
            }
        }
    }

    @Test
    void loadsMediumSplitFwdRevAndNullLm() throws IOException {
        MitsumeVocab vocab = MitsumeVocab.parse("[\"あ\",\"い\",\"う\",\"漢\"]");
        String cfgJson = """
                {
                  "model": "mitsume-v1-medium",
                  "pruner": {
                    "layers": 1, "heads": 2, "d_model": 8, "rank": 2, "max_tokens": 32,
                    "bos": [0.0, 0.0], "eos": [0.0, 0.0]
                  },
                  "lm": {
                    "fwd": { "name": "lm.fwd", "d_model": 8, "layers": 1, "heads": 2, "ffn": 16, "vocab_size": 9, "max_context": 16 },
                    "rev": { "name": "lm.rev", "d_model": 8, "layers": 1, "heads": 2, "ffn": 16, "vocab_size": 9, "max_context": 8, "reverse": true }
                  }
                }
                """;
        Random rng = new Random(7L);
        SafeTensorsBuilder st = new SafeTensorsBuilder();
        addStandardBlockModel(st, "lm.fwd.", rng, 8, 2, 1, 16, 12);
        addStandardBlockModel(st, "lm.rev.", rng, 8, 2, 1, 16, 12);
        Path path = tempDir.resolve("medium.safetensors");
        st.write(path);

        try (SafeTensorsFile sf = SafeTensorsFile.open(path)) {
            CharLmRunner runner = CharLmRunner.load(sf, MitsumeConfig.parse(cfgJson), vocab);
            assertTrue(runner.hasReverse());
            assertNotSame(runner.fwdWeights(), runner.revWeights());
            assertTrue(Float.isFinite(runner.scoreExactSequence("あ", "漢")));
            assertTrue(Float.isFinite(runner.scoreExactReverseSequence("あ", "漢")));

            MitsumeConfig noLm = MitsumeConfig.parse("""
                    {
                      "model": "mitsume-v1-pruner-only",
                      "pruner": { "layers": 1, "heads": 2, "d_model": 8, "rank": 2, "max_tokens": 32 }
                    }
                    """);
            assertNull(CharLmRunner.load(sf, noLm, vocab));
        }
    }

    @Test
    void dagLmPlanBuildsPrefixTrieMaskAndDetectsEarlyExitAndBridge() throws IOException {
        MitsumeVocab vocab = MitsumeVocab.parse("[\"か\",\"ん\",\"じ\",\"漢\",\"字\",\"感\"]");
        LatticeEdge[] single = {
                new LatticeEdge(0, 2, "漢字", 1000, 0, 0, 0, 1.0f),
                new LatticeEdge(2, 4, "感じ", 1000, 0, 0, 0, 1.0f)
        };
        assertTrue(DagLmPlan.canEarlyExit(single, new float[]{0.99f, 0.99f}, 4));
        assertArrayEquals(new double[]{0.0, 1.0, 2.0, 3.0, 4.0},
                DagLmPlan.expectedPositions(single, new float[]{0.99f, 0.99f}, 4));

        // Shared leading Kanji '漢' between edges 0 and 1 should merge into a single trie node
        LatticeEdge[] branch = {
                new LatticeEdge(0, 3, "漢字", 1000, 0, 0, 0, 1.0f),
                new LatticeEdge(0, 3, "漢感", 1200, 0, 0, 0, 0.8f),
                new LatticeEdge(3, 4, "か", 500, 0, 0, 0, 1.0f)
        };
        float[] attn = {0.6f, 0.4f, 1.0f};
        assertFalse(DagLmPlan.canEarlyExit(branch, attn, 4));
        DagLmPlan.ForwardPlan fplan = DagLmPlan.buildForward(
                vocab, "あ", 16, branch, attn, 4, DagLmPlan.expectedPositions(branch, attn, 4));
        // Prefix = [BOS, UNK('あ'), SEP] (3 tokens); DAG trie = ['漢', '字', '感', 'か'] (4 tokens)
        assertEquals(3, fplan.prefixIds().length);
        assertEquals(DagLmPlan.BOS, fplan.prefixIds()[0]);
        assertEquals(DagLmPlan.UNK, fplan.prefixIds()[1]);
        assertEquals(DagLmPlan.SEP, fplan.prefixIds()[2]);
        assertEquals(4, fplan.dagToks().length);

        // Node 'か' (global row 3 + 3 = 6) attends to merged '漢' (col 3) with log(1.0)=0?
        // '漢' is owned by both edges ending at 3, so sum = 0.6 + 0.4 = 1.0 -> log(1.0) = 0.0
        int cols = fplan.maskCols();
        assertEquals(0.0f, fplan.mask()[6 * cols + 3], 1e-5f);
        // Node 'か' attends to '字' (col 4, weight 0.6) with log(0.6)
        assertEquals((float) Math.log(0.6f), fplan.mask()[6 * cols + 4], 1e-5f);
        // Node '字' (row 4) cannot attend to '感' (col 5)
        assertEquals(Float.NEGATIVE_INFINITY, fplan.mask()[4 * cols + 5]);

        // Unanimous bridge prefix
        LatticeEdge[] withBridge = {
                new LatticeEdge(0, 1, "か", 100, 0, 0, 0, 1.0f),
                new LatticeEdge(1, 3, "漢字", 1000, 0, 0, 0, 1.0f),
                new LatticeEdge(1, 3, "感じ", 1100, 0, 0, 0, 0.9f)
        };
        DagLmPlan.BridgePrefix bridge = DagLmPlan.findUnanimousBridgePrefix(withBridge, 3);
        assertEquals(1, bridge.cutPos());
        assertEquals("か", bridge.surface());
        assertArrayEquals(new int[]{0}, bridge.edgeIndices());
    }

    private static void addStandardBlockModel(
            SafeTensorsBuilder st, String pfx, Random rng, int dModel, int heads, int layers, int ffn, int embRows) {
        st.addF16(pfx + "emb.weight", new long[]{embRows, dModel}, randFloats(rng, embRows * dModel, 0.2f));
        st.addF16(pfx + "norm.weight", new long[]{dModel}, ones(dModel));
        st.addF16(pfx + "norm.bias", new long[]{dModel}, new float[dModel]);
        int qkvOut = 3 * dModel;
        for (int l = 0; l < layers; l++) {
            String bp = pfx + "blocks." + l + ".";
            st.addF16(bp + "ln1.weight", new long[]{dModel}, ones(dModel));
            st.addF16(bp + "ln1.bias", new long[]{dModel}, new float[dModel]);
            st.addF16(bp + "ln2.weight", new long[]{dModel}, ones(dModel));
            st.addF16(bp + "ln2.bias", new long[]{dModel}, new float[dModel]);
            st.addF16(bp + "qkv.weight", new long[]{qkvOut, dModel}, randFloats(rng, qkvOut * dModel, 0.15f));
            st.addF16(bp + "proj.weight", new long[]{dModel, dModel}, randFloats(rng, dModel * dModel, 0.15f));
            st.addF16(bp + "fc1.weight", new long[]{ffn, dModel}, randFloats(rng, ffn * dModel, 0.15f));
            st.addF16(bp + "fc2.weight", new long[]{dModel, ffn}, randFloats(rng, dModel * ffn, 0.15f));
        }
    }

    private static float[] randFloats(Random rng, int n, float scale) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = (rng.nextFloat() * 2.0f - 1.0f) * scale;
        }
        return out;
    }

    private static float[] ones(int n) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = 1.0f;
        }
        return out;
    }

    private static final class SafeTensorsBuilder {
        private final Map<String, Object> header = new LinkedHashMap<>();
        private final ByteArrayOutputStream data = new ByteArrayOutputStream();

        void addF16(String name, long[] shape, float[] values) {
            long start = data.size();
            ByteBuffer bb = ByteBuffer.allocate(values.length * 2).order(ByteOrder.LITTLE_ENDIAN);
            for (float v : values) {
                bb.putShort(HalfFloat.floatToFp16(v));
            }
            data.writeBytes(bb.array());
            long end = data.size();
            Map<String, Object> entry = new LinkedHashMap<>();
            entry.put("dtype", "F16");
            entry.put("shape", shape);
            entry.put("data_offsets", new long[]{start, end});
            header.put(name, entry);
        }

        void write(Path path) throws IOException {
            byte[] hdrBytes = GSON.toJson(header).getBytes(StandardCharsets.UTF_8);
            byte[] payload = data.toByteArray();
            ByteBuffer out = ByteBuffer.allocate(8 + hdrBytes.length + payload.length).order(ByteOrder.LITTLE_ENDIAN);
            out.putLong(hdrBytes.length);
            out.put(hdrBytes);
            out.put(payload);
            Files.write(path, out.array());
        }
    }
}
