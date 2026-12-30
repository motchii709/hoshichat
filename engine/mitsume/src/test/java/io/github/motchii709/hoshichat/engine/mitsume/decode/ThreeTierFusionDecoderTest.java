package io.github.motchii709.hoshichat.engine.mitsume.decode;

import io.github.motchii709.hoshichat.engine.api.ConversionCandidate;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeVocab;
import io.github.motchii709.hoshichat.engine.mitsume.lm.CharLmBackend;
import io.github.motchii709.hoshichat.engine.mitsume.lm.DagLmPlan;
import io.github.motchii709.hoshichat.engine.mitsume.lm.DagPotentials;
import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunedDag;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ThreeTierFusionDecoderTest {

    @Test
    void prunerOnlyFallbackAndDeduplicationMatchBruteForceOptimality() throws IOException {
        MitsumeVocab vocab = MitsumeVocab.parse("[\"あ\",\"い\",\"う\",\"漢\",\"字\",\"感\",\"じ\"]");
        // Two distinct segmentations spell "あい": edge 0 ("あい") vs edges 1+2 ("あ"+"い").
        LatticeEdge[] edges = {
                new LatticeEdge(0, 2, "あい", 100, 0, 0, 0, 1.0f),   // single edge "あい"
                new LatticeEdge(0, 1, "あ", 200, 0, 0, 0, 0.2f),     // split "あ"
                new LatticeEdge(1, 2, "い", 200, 0, 0, 0, 0.3f),     // split "い"
                new LatticeEdge(0, 2, "漢字", 300, 0, 0, 0, 0.5f)    // "漢字"
        };
        int rank = 2;
        float[] phi = {1.0f, 0.2f, 0.3f, 0.5f};
        float[] left = {
                0.5f, -0.5f,
                1.0f, 0.0f,
                0.0f, 1.0f,
                0.2f, 0.4f
        };
        float[] right = {
                0.5f, 0.5f,
                0.2f, 0.8f,
                2.0f, 0.0f,
                0.1f, 0.3f
        };
        float[] bos = {1.0f, 0.0f};
        float[] eos = {0.0f, 1.0f};
        float[] marginals = {0.4f, 0.2f, 0.2f, 0.4f};

        PrunedDag dag = new PrunedDag("あい", 2, edges, marginals, marginals, phi, left, right, rank, bos, eos);
        ThreeTierFusionDecoder decoder = new ThreeTierFusionDecoder(null, vocab, ThreeTierConfig.defaults());

        List<ConversionCandidate> cands = decoder.decode(dag, 10);
        // Must deduplicate "あい" (only 2 unique texts: "あい" and "漢字")
        assertEquals(2, cands.size());
        Set<String> texts = new HashSet<>();
        for (ConversionCandidate c : cands) {
            assertTrue(texts.add(c.text()));
        }

        double scale = 1.0 / Math.sqrt(rank);
        double scoreSplitAi = decoder.crfPathScore(dag, new int[]{1, 2});
        double scoreSingleAi = decoder.crfPathScore(dag, new int[]{0});
        double scoreKanji = decoder.crfPathScore(dag, new int[]{3});
        double expectedSplit = dot(right, 1, bos, rank) * scale + 0.2
                + dot(left, 1, right, 2, rank) * scale + 0.3
                + dot(left, 2, eos, rank) * scale;
        assertEquals(expectedSplit, scoreSplitAi, 1e-6);

        double bestAi = Math.max(scoreSplitAi, scoreSingleAi);
        assertTrue(bestAi > scoreKanji);
        assertEquals("あい", cands.get(0).text());
        assertEquals((float) bestAi, cands.get(0).score(), 1e-5f);
        assertEquals("漢字", cands.get(1).text());
        assertEquals((float) scoreKanji, cands.get(1).score(), 1e-5f);
    }

    @Test
    void fuseDagLmComputesExactScoresAndMarginals() throws IOException {
        MitsumeVocab vocab = MitsumeVocab.parse("[\"漢\",\"字\",\"感\",\"変\",\"換\"]");
        LatticeEdge[] edges = {
                new LatticeEdge(0, 2, "漢字", 100, 0, 0, 0, 1.0f),
                new LatticeEdge(0, 2, "漢感", 200, 0, 0, 0, 0.5f),
                new LatticeEdge(2, 4, "変換", 100, 0, 0, 0, 0.8f),
                new LatticeEdge(2, 4, "換変", 300, 0, 0, 0, 0.2f)
        };
        int rank = 2;
        float[] phi = {1.0f, 0.5f, 0.8f, 0.2f};
        float[] left = {1.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f, -0.5f, 0.5f};
        float[] right = {0.5f, 0.5f, 0.2f, 0.8f, 1.0f, 0.0f, 0.0f, 1.0f};
        float[] bos = {0.5f, -0.5f};
        float[] eos = {0.3f, 0.7f};
        float[] m = {0.5f, 0.5f, 0.5f, 0.5f};
        PrunedDag dag = new PrunedDag("abcd", 4, edges, m, m, phi, left, right, rank, bos, eos);

        DagPotentials lmPot = new DagPotentials(
                new float[]{-1.0f, -2.0f, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY},
                new float[]{-0.5f, -0.8f, -0.3f, -1.2f},
                new float[]{Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, -0.2f, -0.4f},
                new int[]{0, 0, 1, 1},
                new int[]{2, 3, 2, 3},
                new float[]{-0.1f, -1.5f, -0.9f, -0.2f});

        float pw = 0.25f;
        ThreeTierFusionDecoder decoder = new ThreeTierFusionDecoder(null, vocab, ThreeTierConfig.defaults());
        ThreeTierFusionDecoder.FuseResult res = decoder.fuseDagLm(dag, lmPot, pw, 10);

        assertEquals(4, res.candidates().size());
        // Marginal sum at position 0->2 and 2->4 must each equal 1.0
        assertEquals(1.0f, res.marginals()[0] + res.marginals()[1], 1e-5f);
        assertEquals(1.0f, res.marginals()[2] + res.marginals()[3], 1e-5f);

        // Verify top path matches brute-force max over all 4 combinations
        int[][] allPaths = {{0, 2}, {0, 3}, {1, 2}, {1, 3}};
        double bestBrute = Double.NEGATIVE_INFINITY;
        String bestText = "";
        for (int[] p : allPaths) {
            int a = p[0];
            int b = p[1];
            double lmTr = lmPot.transScore()[a * 2 + (b - 2)];
            double s = lmPot.bos()[a] + lmPot.unary()[a] + lmTr + lmPot.unary()[b] + lmPot.eos()[b]
                    + pw * decoder.crfPathScore(dag, p);
            if (s > bestBrute) {
                bestBrute = s;
                bestText = edges[a].surface() + edges[b].surface();
            }
        }
        assertEquals(bestText, res.candidates().get(0).text());
        assertEquals(bestBrute, res.candidates().get(0).score(), 1e-5);
    }

    @Test
    void nanoTier3UsesExactForwardPlus045Crf() throws IOException {
        MitsumeVocab vocab = MitsumeVocab.parse("[\"漢\",\"字\",\"感\",\"じ\"]");
        LatticeEdge[] edges = {
                new LatticeEdge(0, 3, "漢字", 100, 0, 0, 0, 2.0f),
                new LatticeEdge(0, 3, "感じ", 200, 0, 0, 0, 1.0f)
        };
        float[] phi = {2.0f, 1.0f};
        float[] left = {0.0f, 0.0f};
        float[] right = {0.0f, 0.0f};
        float[] bos = {0.0f};
        float[] eos = {0.0f};
        float[] m = {0.55f, 0.45f};
        PrunedDag dag = new PrunedDag("かんじ", 3, edges, m, m, phi, left, right, 1, bos, eos);

        // In DAG scoring, "感じ" edges slightly ahead (margin < verifyGate),
        // while Tier 3 exact forward gives "漢字"=-1.0, "感じ"=-1.2.
        // With nano exactPrunerWeight=0.45:
        //   漢字: -1.0 + 0.45 * 2.0 = -0.10
        //   感じ: -1.2 + 0.45 * 1.0 = -0.75
        StubLm lm = new StubLm(
                false,
                Map.of("漢字", -1.1f, "感じ", -0.5f),
                Map.of(),
                Map.of("漢字", -1.0f, "感じ", -1.2f),
                Map.of(),
                Map.of(),
                vocab);

        ThreeTierConfig nanoCfg = new ThreeTierConfig(
                0.25f, 0.75f, 0.45f, 2.5f, 4.0f, 0.15f, 0.45f, 6.0f, 5);
        ThreeTierFusionDecoder decoder = new ThreeTierFusionDecoder(lm, vocab, nanoCfg);
        List<ConversionCandidate> out = decoder.decode(dag, "", 5);

        assertEquals(1, lm.fwdDagCalls);
        assertEquals(0, lm.revDagCalls);
        assertEquals(1, lm.exactFwdCalls);
        assertEquals(0, lm.exactRevCalls);

        assertEquals("漢字", out.get(0).text());
        assertEquals(-0.10f, out.get(0).score(), 1e-5f);
        assertEquals("感じ", out.get(1).text());
        assertEquals(-0.75f, out.get(1).score(), 1e-5f);
    }

    @Test
    void xsmallTier123TriggersRevAndExactAndRespectsRevGate() throws IOException {
        MitsumeVocab vocab = MitsumeVocab.parse("[\"漢\",\"字\",\"感\",\"じ\"]");
        LatticeEdge[] edges = {
                new LatticeEdge(0, 3, "漢字", 100, 0, 0, 0, 1.0f),
                new LatticeEdge(0, 3, "感じ", 100, 0, 0, 0, 1.0f)
        };
        float[] m = {0.5f, 0.5f};
        PrunedDag dag = new PrunedDag(
                "かんじ", 3, edges, m, m, new float[]{1.0f, 1.0f},
                new float[]{0.0f, 0.0f}, new float[]{0.0f, 0.0f}, 1, new float[]{0.0f}, new float[]{0.0f});

        // Case A: small forward margin triggers Tier 2 (rev) AND Tier 3 (exact fwd + rev).
        // Empty context => eff_rw = max(0.25, 0.55) = 0.55!
        StubLm tightLm = new StubLm(
                true,
                Map.of("漢字", -1.0f, "感じ", -1.5f),
                Map.of("漢字", -2.0f, "感じ", -0.2f),
                Map.of("漢字", -1.5f, "感じ", -1.0f),
                Map.of("漢字", -1.0f, "感じ", -0.2f),
                Map.of("漢字", -0.1f, "感じ", -0.4f),
                vocab);
        ThreeTierConfig xsmallCfg = new ThreeTierConfig(
                0.25f, 0.85f, 0.75f, 2.5f, 4.0f, 0.15f, null, 6.0f, 5);
        ThreeTierFusionDecoder tightDecoder = new ThreeTierFusionDecoder(tightLm, vocab, xsmallCfg);
        List<ConversionCandidate> out = tightDecoder.decode(dag, "", 5);

        assertEquals(1, tightLm.fwdDagCalls);
        assertEquals(1, tightLm.revDagCalls);
        assertEquals(1, tightLm.exactFwdCalls);
        assertEquals(1, tightLm.exactRevCalls);

        // Verify exact formula with eff_rw = 0.55, rc = 0.85, priorWeight = 0.15
        double biKanji = (-1.0 + 0.55 * -2.0) + 0.75 * 1.0;
        double biKanjiAlt = (-1.5 + 0.55 * -0.2) + 0.75 * 1.0;
        double basePrior = Math.max(biKanji, biKanjiAlt);
        double expKanji = -1.5 + 0.55 * -1.0 + 0.85 * -0.1 + 0.15 * (biKanji - basePrior);
        double expKanjiAlt = -1.0 + 0.55 * -0.2 + 0.85 * -0.4 + 0.15 * (biKanjiAlt - basePrior);

        assertEquals("感じ", out.get(0).text());
        assertEquals((float) expKanjiAlt, out.get(0).score(), 1e-4f);
        assertEquals("漢字", out.get(1).text());
        assertEquals((float) expKanji, out.get(1).score(), 1e-4f);

        // Case B: wide forward margin (>= revGate=2.5) skips Tier 2 AND Tier 3!
        StubLm wideLm = new StubLm(
                true,
                Map.of("漢字", -0.5f, "感じ", -5.0f),
                Map.of("漢字", -1.0f, "感じ", -1.0f),
                Map.of("漢字", -1.0f, "感じ", -1.0f),
                Map.of("漢字", -1.0f, "感じ", -1.0f),
                Map.of("漢字", 0.0f, "感じ", 0.0f),
                vocab);
        ThreeTierFusionDecoder wideDecoder = new ThreeTierFusionDecoder(wideLm, vocab, xsmallCfg);
        List<ConversionCandidate> wideOut = wideDecoder.decode(dag, "あ", 5);

        assertEquals(1, wideLm.fwdDagCalls);
        assertEquals(0, wideLm.revDagCalls);
        assertEquals(0, wideLm.exactFwdCalls);
        assertEquals(0, wideLm.exactRevCalls);
        assertEquals("漢字", wideOut.get(0).text());
    }

    private static double dot(float[] a, int rowA, float[] b, int len) {
        double sum = 0.0;
        for (int i = 0; i < len; i++) {
            sum += (double) a[rowA * len + i] * (double) b[i];
        }
        return sum;
    }

    private static double dot(float[] a, int rowA, float[] b, int rowB, int len) {
        double sum = 0.0;
        for (int i = 0; i < len; i++) {
            sum += (double) a[rowA * len + i] * (double) b[rowB * len + i];
        }
        return sum;
    }

    /** Deterministic stub CharLM backend keyed by candidate surface text. */
    private static final class StubLm implements CharLmBackend {
        final boolean bidir;
        final Map<String, Float> fwdDag;
        final Map<String, Float> revDag;
        final Map<String, Float> exactFwd;
        final Map<String, Float> exactRevOut;
        final Map<String, Float> exactRevCtx;
        final DagLmPlan.VocabAdapter adapter;
        int fwdDagCalls;
        int revDagCalls;
        int exactFwdCalls;
        int exactRevCalls;

        StubLm(
                boolean bidir,
                Map<String, Float> fwdDag,
                Map<String, Float> revDag,
                Map<String, Float> exactFwd,
                Map<String, Float> exactRevOut,
                Map<String, Float> exactRevCtx,
                MitsumeVocab vocab) {
            this.bidir = bidir;
            this.fwdDag = new HashMap<>(fwdDag);
            this.revDag = new HashMap<>(revDag);
            this.exactFwd = new HashMap<>(exactFwd);
            this.exactRevOut = new HashMap<>(exactRevOut);
            this.exactRevCtx = new HashMap<>(exactRevCtx);
            this.adapter = new DagLmPlan.VocabAdapter(vocab);
        }

        @Override
        public boolean hasReverse() {
            return bidir;
        }

        @Override
        public int maxContext() {
            return 120;
        }

        @Override
        public int revMaxContext() {
            return 32;
        }

        @Override
        public int revBos() {
            return adapter.outputVocabSize();
        }

        @Override
        public float[] evalDagForward(DagLmPlan.ForwardPlan plan) {
            fwdDagCalls++;
            float[] out = new float[plan.qRows().length];
            int kanjiZi = adapter.tokenId('字');
            int kanJi = adapter.tokenId('じ');
            for (int i = 0; i < out.length; i++) {
                int tok = plan.qToks()[i];
                if (tok == kanjiZi) {
                    out[i] = fwdDag.getOrDefault("漢字", 0.0f);
                } else if (tok == kanJi) {
                    out[i] = fwdDag.getOrDefault("感じ", 0.0f);
                }
            }
            return out;
        }

        @Override
        public float[] evalDagReverse(DagLmPlan.ReversePlan plan) {
            revDagCalls++;
            float[] out = new float[plan.qRows().length];
            int kanjiKan = adapter.tokenId('漢');
            int kanFeel = adapter.tokenId('感');
            for (int i = 0; i < out.length; i++) {
                int tok = plan.qToks()[i];
                if (tok == kanjiKan) {
                    out[i] = revDag.getOrDefault("漢字", 0.0f);
                } else if (tok == kanFeel) {
                    out[i] = revDag.getOrDefault("感じ", 0.0f);
                }
            }
            return out;
        }

        @Override
        public float[] evalExactForward(DagLmPlan.ExactForwardPlan plan) {
            exactFwdCalls++;
            float[] out = new float[plan.nCands()];
            int maxC = plan.maxC();
            for (int r = 0; r < plan.nCands(); r++) {
                String text = decodeRow(plan.targets(), r * maxC, maxC, false);
                out[r] = exactFwd.getOrDefault(text, 0.0f);
            }
            return out;
        }

        @Override
        public float[][] evalExactReverse(DagLmPlan.ExactReversePlan plan) {
            exactRevCalls++;
            float[] ro = new float[plan.nCands()];
            float[] rc = new float[plan.nCands()];
            int seqLen = plan.seqLen();
            for (int r = 0; r < plan.nCands(); r++) {
                String text = decodeRow(plan.targets(), r * seqLen, seqLen, true);
                ro[r] = exactRevOut.getOrDefault(text, 0.0f);
                rc[r] = exactRevCtx.getOrDefault(text, 0.0f);
            }
            return new float[][]{ro, rc};
        }

        private String decodeRow(int[] arr, int off, int len, boolean reverse) {
            StringBuilder sb = new StringBuilder();
            for (int t = 0; t < len; t++) {
                int tok = arr[off + t];
                if (tok == adapter.eosId() || tok == adapter.sepId() || tok == adapter.padId()) {
                    break;
                }
                if (tok == adapter.tokenId('漢')) {
                    sb.append('漢');
                } else if (tok == adapter.tokenId('字')) {
                    sb.append('字');
                } else if (tok == adapter.tokenId('感')) {
                    sb.append('感');
                } else if (tok == adapter.tokenId('じ')) {
                    sb.append('じ');
                }
            }
            return reverse ? sb.reverse().toString() : sb.toString();
        }
    }
}
