package io.github.motchii709.hoshichat.engine.mitsume.crf;

import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunerScores;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SemiMarkovCrfTest {

    private static LatticeEdge edge(int s, int e, String surf) {
        return new LatticeEdge(s, e, surf, 0, 0, -1, 1, 0.0f);
    }

    @Test
    void marginalsSumToOneAtEveryCutAndZeroForUnreachableEdges() {
        // Reading length 3: 6 edges covering [0, 3)
        //   0: [0,1)   1: [0,2)   2: [1,2)   3: [1,3)   4: [2,3)   5: [0,3)
        LatticeEdge[] edges = {
                edge(0, 1, "a"),
                edge(0, 2, "ab"),
                edge(1, 2, "b"),
                edge(1, 3, "bc"),
                edge(2, 3, "c"),
                edge(0, 3, "abc")
        };
        float[] phi = {0.5f, -0.2f, 0.1f, 0.3f, -0.4f, -1.0f};
        float[] lp = new float[12];
        float[] rp = new float[12];
        for (int i = 0; i < 12; i++) {
            lp[i] = ((i * 7 % 5) - 2.0f) * 0.3f;
            rp[i] = ((i * 3 % 4) - 1.5f) * 0.4f;
        }
        float[] bos = {0.2f, -0.1f};
        float[] eos = {0.3f, 0.05f};
        PrunerScores scores = new PrunerScores(phi, lp, rp, 2, bos, eos);

        float[] m = SemiMarkovCrf.marginals(scores, edges, 3);
        int[] starts = {0, 0, 1, 1, 2, 0};
        int[] ends = {1, 2, 2, 3, 3, 3};
        float[] cover = SemiMarkovCrf.coverage(m, starts, ends, 3);
        for (int pos = 0; pos < 3; pos++) {
            float sum = 0.0f;
            for (int e = 0; e < edges.length; e++) {
                sum += cover[pos * edges.length + e];
            }
            assertEquals(1.0f, sum, 1e-5f, "marginal sum at position " + pos);
        }
        assertEquals(0.0f, cover[2 * edges.length]); // edge 0 ends at 1
        assertEquals(m[5], cover[2 * edges.length + 5], 1e-7f); // edge 5 covers 0..3

        // Verify unreachable edge gets marginal 0 and regret +Infinity
        LatticeEdge[] withDead = {
                edge(0, 2, "ok"),
                edge(0, 1, "dead") // nothing starts at 1
        };
        PrunerScores deadScores = new PrunerScores(
                new float[]{1.0f, 5.0f},
                new float[4], new float[4], 2, new float[2], new float[2]);
        float[] md = SemiMarkovCrf.marginals(deadScores, withDead, 2);
        assertEquals(1.0f, md[0], 1e-6f);
        assertEquals(0.0f, md[1], 1e-6f);

        float[] reg = SemiMarkovCrf.maxMarginalRegret(deadScores, withDead, 2);
        assertEquals(0.0f, reg[0], 1e-6f);
        assertTrue(Float.isInfinite(reg[1]) && reg[1] > 0.0f);
    }

    @Test
    void temperatureSofteningReducesPeakConfidence() {
        LatticeEdge[] edges = {
                edge(0, 1, "A"),
                edge(0, 1, "B"),
                edge(1, 2, "C"),
                edge(1, 2, "D")
        };
        PrunerScores scores = new PrunerScores(
                new float[]{4.0f, 0.0f, 3.0f, 0.0f},
                new float[8], new float[8], 2, new float[2], new float[2]);

        SemiMarkovCrf.DualMarginals dual = SemiMarkovCrf.dualMarginals(scores, edges, 2, 1.35f, 1.0f);
        float[] soft = dual.pruneMarginals();
        float[] sharp = dual.attnMarginals();

        assertTrue(soft[0] < sharp[0], "T=1.35 must soften dominant edge probability");
        assertTrue(soft[1] > sharp[1], "T=1.35 must raise competing edge probability");
        assertEquals(1.0f, soft[0] + soft[1], 1e-5f);
        assertEquals(1.0f, soft[2] + soft[3], 1e-5f);
        assertEquals(1.0f, sharp[0] + sharp[1], 1e-5f);
        assertEquals(1.0f, sharp[2] + sharp[3], 1e-5f);
    }

    @Test
    void viterbiAndKBestMatchExactBruteForceOrder() {
        // Complete lattice over 0..2 with 3 total paths:
        //   Path A: [0 -> 2] (edge 2)
        //   Path B: [0 -> 1] (edge 0) + [1 -> 2] (edge 1)
        //   Path C: [0 -> 1] (edge 0) + [1 -> 2] (edge 3)
        LatticeEdge[] edges = {
                edge(0, 1, "x"),
                edge(1, 2, "y1"),
                edge(0, 2, "z"),
                edge(1, 2, "y2")
        };
        float[] phi = {1.0f, 2.0f, 3.5f, 0.5f};
        // rank=1 so scale = 1.0
        float[] lp = {2.0f, 0.0f, 0.0f, 0.0f};
        float[] rp = {0.0f, 1.0f, 0.0f, 0.5f};
        float[] bos = {0.0f};
        float[] eos = {0.0f};
        // Path B: 1.0 + 2.0 + (2.0 * 1.0) = 5.0
        // Path A: 3.5
        // Path C: 1.0 + 0.5 + (2.0 * 0.5) = 2.5
        PrunerScores scores = new PrunerScores(phi, lp, rp, 1, bos, eos);

        SemiMarkovCrf.PathResult best = SemiMarkovCrf.viterbi1Best(scores, edges, 2);
        assertEquals(5.0f, best.score(), 1e-5f);
        assertArrayEquals(new int[]{0, 1}, best.edgeIndices());

        List<SemiMarkovCrf.PathResult> kbest = SemiMarkovCrf.kBestPaths(scores, edges, 2, 5);
        assertEquals(3, kbest.size());
        assertArrayEquals(new int[]{0, 1}, kbest.get(0).edgeIndices());
        assertEquals(5.0f, kbest.get(0).score(), 1e-5f);
        assertArrayEquals(new int[]{2}, kbest.get(1).edgeIndices());
        assertEquals(3.5f, kbest.get(1).score(), 1e-5f);
        assertArrayEquals(new int[]{0, 3}, kbest.get(2).edgeIndices());
        assertEquals(2.5f, kbest.get(2).score(), 1e-5f);

        float[] regret = SemiMarkovCrf.maxMarginalRegret(scores, edges, 2);
        assertEquals(0.0f, regret[0], 1e-5f);
        assertEquals(0.0f, regret[1], 1e-5f);
        assertEquals(1.5f, regret[2], 1e-5f);
        assertEquals(2.5f, regret[3], 1e-5f);
    }

    @Test
    void handlesExtremeScoresWithoutOverflowOrNaN() {
        LatticeEdge[] edges = {
                edge(0, 1, "big"),
                edge(0, 1, "small")
        };
        PrunerScores scores = new PrunerScores(
                new float[]{500.0f, 499.0f},
                new float[2], new float[2], 1, new float[1], new float[1]);
        float[] m = SemiMarkovCrf.marginals(scores, edges, 1);
        float expected0 = (float) (Math.exp(1.0) / (Math.exp(1.0) + 1.0));
        assertEquals(expected0, m[0], 1e-5f);
        assertEquals(1.0f - expected0, m[1], 1e-5f);
        assertTrue(Float.isFinite(m[0]) && Float.isFinite(m[1]));
    }
}
