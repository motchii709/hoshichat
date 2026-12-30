package io.github.motchii709.hoshichat.engine.mitsume.pruner;

import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConfig;
import io.github.motchii709.hoshichat.engine.mitsume.lattice.MitsumeConstants;
import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunedDag;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunerScores;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DagPrunerTest {

    private static LatticeEdge edge(int s, int e, String surf, int flags) {
        return new LatticeEdge(s, e, surf, 0, 0, -1, flags, 0.0f);
    }

    @Test
    void protectsBestPathAndCompetingHomophonesAndDropsDeadEnds() {
        // Span [0,2): 0=効果(best), 1=硬貨(m=0.0002<tau), 2=高価(m=0.0001), 3=降下(tiny)
        // Span [2,3): 4=を(best)
        // Dead-end edge 5 on [0,1) with no continuation from 1 -> dropped
        LatticeEdge[] edges = {
                edge(0, 2, "効果", MitsumeConstants.KIND_DICT),
                edge(0, 2, "硬貨", MitsumeConstants.KIND_DICT),
                edge(0, 2, "高価", MitsumeConstants.KIND_DICT),
                edge(0, 2, "降下", MitsumeConstants.KIND_DICT),
                edge(2, 3, "を", MitsumeConstants.KIND_DICT),
                edge(0, 1, "こ", MitsumeConstants.KIND_PASS)
        };
        float[] phi = {8.0f, 2.0f, 1.5f, -10.0f, 5.0f, 1.0f};
        PrunerScores scores = new PrunerScores(phi, new float[12], new float[12], 2, new float[2], new float[2]);
        float[] marginals = {0.9996f, 0.0002f, 0.0001f, 1e-7f, 1.0f, 0.5f};
        float[] attn = {0.95f, 0.03f, 0.02f, 0.0f, 1.0f, 0.5f};
        int[] bestPath = {0, 4};

        MitsumeConfig.PruneConfig cfg = new MitsumeConfig.PruneConfig(1.35f, 0.002f, 7.5f, 4, 1e-5f, 2.25f);
        PrunedDag dag = DagPruner.pruneWithPrecomputed(
                "こうかを", 3, edges, scores, marginals, attn, null, bestPath, new int[0], cfg);

        Set<String> surfaces = Arrays.stream(dag.edges()).map(LatticeEdge::surface).collect(Collectors.toSet());
        assertEquals(Set.of("効果", "硬貨", "高価", "を"), surfaces);
        assertFalse(surfaces.contains("降下"));
        assertFalse(surfaces.contains("こ"));
        assertEquals(4, dag.phi().length);
        assertEquals(4, dag.pruneMarginals().length);
        assertEquals(4, dag.attnMarginals().length);
        assertEquals(8.0f, dag.edges()[0].prunerPhi(), 1e-6f);
    }

    @Test
    void alternativeSpanProtectionRescuesCompoundSplitAndHomophone() {
        LatticeEdge[] edges = {
                edge(0, 3, "最終日", MitsumeConstants.KIND_DICT),
                edge(0, 2, "最終", MitsumeConstants.KIND_DICT),
                edge(0, 2, "採集", MitsumeConstants.KIND_DICT),
                edge(2, 3, "日", MitsumeConstants.KIND_DICT)
        };
        float[] phi = {-1.7f, -2.6f, -5.1f, -4.2f};
        PrunerScores scores = new PrunerScores(phi, new float[8], new float[8], 2, new float[2], new float[2]);
        float[] marginals = {0.97f, 0.028f, 0.0006f, 0.027f};
        float[] attn = {0.993f, 0.007f, 0.0001f, 0.007f};
        float[] regret = {0.0f, 4.9f, 11.0f, 4.9f};

        PrunedDag dag = DagPruner.pruneWithPrecomputed(
                "さいしゅうび", 3, edges, scores, marginals, attn, regret,
                new int[]{0}, new int[0], MitsumeConfig.PruneConfig.defaults());

        List<String> surfaces = Arrays.stream(dag.edges()).map(LatticeEdge::surface).toList();
        assertEquals(List.of("最終日", "最終", "採集", "日"), surfaces);
    }

    @Test
    void enforcesMaxEpcCapWhileProtectingBestPathAndUserDict() {
        int n = 10;
        // Build 1-best chain across 0..10 (10 edges) + 1 user edge [0,2) + 30 noisy extra edges on [0,10)
        LatticeEdge[] edges = new LatticeEdge[41];
        float[] phi = new float[41];
        for (int i = 0; i < n; i++) {
            edges[i] = edge(i, i + 1, "b" + i, MitsumeConstants.KIND_DICT);
            phi[i] = 5.0f;
        }
        edges[10] = edge(0, 2, "USER", MitsumeConstants.KIND_DICT | MitsumeConstants.FLAG_OVERLAY_USER);
        phi[10] = -1.0f;
        for (int i = 0; i < 30; i++) {
            edges[11 + i] = edge(i % 5, (i % 5) + 3, "noise" + i, MitsumeConstants.KIND_DICT);
            phi[11 + i] = 0.0f;
        }
        PrunerScores scores = new PrunerScores(phi, new float[41], new float[41], 1, new float[1], new float[1]);
        MitsumeConfig.PruneConfig cfg = new MitsumeConfig.PruneConfig(1.35f, 0.001f, 100.0f, 1, 1e-5f, 1.2f);
        PrunedDag dag = DagPruner.prune("あいうえおかきくけこ", n, edges, scores, cfg, new int[0]);

        assertTrue(dag.edges().length < edges.length, "max_epc cap should reduce edge count");
        Set<String> kept = Arrays.stream(dag.edges()).map(LatticeEdge::surface).collect(Collectors.toSet());
        for (int i = 0; i < n; i++) {
            assertTrue(kept.contains("b" + i), "best path edge must survive");
        }
        assertTrue(kept.contains("USER"), "userDict overlay edge must survive");

        // Verify 0 -> n connectedness
        boolean[] fwd = new boolean[n + 1];
        boolean[] bwd = new boolean[n + 1];
        fwd[0] = true;
        bwd[n] = true;
        for (int p = 0; p < n; p++) {
            if (fwd[p]) {
                for (LatticeEdge e : dag.edges()) {
                    if (e.start() == p) {
                        fwd[e.end()] = true;
                    }
                }
            }
        }
        for (int p = n; p >= 1; p--) {
            if (bwd[p]) {
                for (LatticeEdge e : dag.edges()) {
                    if (e.end() == p) {
                        bwd[e.start()] = true;
                    }
                }
            }
        }
        assertTrue(fwd[n]);
        for (LatticeEdge e : dag.edges()) {
            assertTrue(fwd[e.start()] && bwd[e.end()], "edge must lie on a 0->n path: " + e);
        }
    }
}
