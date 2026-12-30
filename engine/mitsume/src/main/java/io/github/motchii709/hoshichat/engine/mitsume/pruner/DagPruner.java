package io.github.motchii709.hoshichat.engine.mitsume.pruner;

import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConfig;
import io.github.motchii709.hoshichat.engine.mitsume.crf.SemiMarkovCrf;
import io.github.motchii709.hoshichat.engine.mitsume.lattice.MitsumeConstants;
import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunedDag;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunerScores;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Decoupled-temperature, homophone-safe connected DAG pruner matching upstream
 * {@code mitsume-core/src/prune.rs::prune_dag_homophone_safe_with_protected}.
 */
public final class DagPruner {
    public static final float ATTN_TEMP = 1.0f;

    private DagPruner() {
    }

    /**
     * Prunes a scored lattice using {@link MitsumeConfig.PruneConfig#defaults()}
     * ({@code T_prune = 1.35f}, {@code minHomM = 1e-5f}).
     */
    public static PrunedDag prune(String reading, int readingLength, LatticeEdge[] edges, PrunerScores scores) {
        return prune(reading, readingLength, edges, scores, MitsumeConfig.PruneConfig.defaults(), new int[0]);
    }

    /**
     * Prunes a scored lattice, automatically protecting the 1-best path, any dynamic
     * {@code userDict} / {@code serverDict} edges, and any caller-supplied {@code extraProtected} indices.
     */
    public static PrunedDag prune(
            String reading,
            int readingLength,
            LatticeEdge[] edges,
            PrunerScores scores,
            MitsumeConfig.PruneConfig config,
            int[] extraProtected) {
        Objects.requireNonNull(reading, "reading");
        Objects.requireNonNull(edges, "edges");
        Objects.requireNonNull(scores, "scores");
        Objects.requireNonNull(config, "config");

        int eCount = edges.length;
        int n = readingLength;
        if (eCount == 0 || n <= 0) {
            return new PrunedDag(
                    reading, n, new LatticeEdge[0], new float[0], new float[0],
                    new float[0], new float[0], new float[0], scores.rank(),
                    scores.bos().clone(), scores.eos().clone());
        }

        SemiMarkovCrf.DualMarginals dual = SemiMarkovCrf.dualMarginals(
                scores, edges, n, config.temp(), ATTN_TEMP);
        SemiMarkovCrf.PathResult best = SemiMarkovCrf.viterbi1Best(scores, edges, n);
        float[] regret = SemiMarkovCrf.maxMarginalRegret(scores, edges, n);

        // Automatically protect user/server overlay edges in addition to caller-supplied extras.
        List<Integer> protectedList = new ArrayList<>();
        if (extraProtected != null) {
            for (int idx : extraProtected) {
                protectedList.add(idx);
            }
        }
        for (int i = 0; i < eCount; i++) {
            if ((edges[i].flags() & (MitsumeConstants.FLAG_OVERLAY_USER
                    | MitsumeConstants.FLAG_OVERLAY_SERVER)) != 0) {
                protectedList.add(i);
            }
        }
        int[] mergedProtected = new int[protectedList.size()];
        for (int i = 0; i < protectedList.size(); i++) {
            mergedProtected[i] = protectedList.get(i);
        }

        return pruneWithPrecomputed(
                reading, n, edges, scores, dual.pruneMarginals(), dual.attnMarginals(),
                regret, best.edgeIndices(), mergedProtected, config);
    }

    /**
     * Core pruning routine matching {@code prune_dag_homophone_safe_with_protected} verbatim,
     * exposed for deterministic unit testing with precomputed marginals and regrets.
     */
    public static PrunedDag pruneWithPrecomputed(
            String reading,
            int n,
            LatticeEdge[] edges,
            PrunerScores scores,
            float[] marginals,
            float[] attnMarginals,
            float[] regret,
            int[] bestPath,
            int[] extraProtected,
            MitsumeConfig.PruneConfig config) {
        int eCount = edges.length;
        int rank = scores.rank();
        if (eCount == 0 || n <= 0) {
            return new PrunedDag(
                    reading, n, new LatticeEdge[0], new float[0], new float[0],
                    new float[0], new float[0], new float[0], rank,
                    scores.bos().clone(), scores.eos().clone());
        }

        float[] phi = scores.phi();
        boolean hasRegret = regret != null && regret.length == eCount;
        boolean[] keep = new boolean[eCount];
        boolean[] isProtected = new boolean[eCount];

        Map<Long, List<Integer>> bestSpans = new HashMap<>(Math.max(4, bestPath.length * 2));
        Map<Long, List<Integer>> alternativeSpans = new HashMap<>();

        for (int bi : bestPath) {
            if (bi >= 0 && bi < eCount) {
                keep[bi] = true;
                isProtected[bi] = true;
                bestSpans.computeIfAbsent(spanKey(edges[bi].start(), edges[bi].end()), k -> new ArrayList<>());
            }
        }
        if (extraProtected != null) {
            for (int ei : extraProtected) {
                if (ei >= 0 && ei < eCount) {
                    keep[ei] = true;
                    isProtected[ei] = true;
                }
            }
        }

        // 1. Softened marginal threshold + exact max-marginal regret threshold
        for (int i = 0; i < eCount; i++) {
            if (marginals[i] >= config.tau() || (hasRegret && regret[i] <= config.maxRegret())) {
                keep[i] = true;
            }
            long key = spanKey(edges[i].start(), edges[i].end());
            List<Integer> bestList = bestSpans.get(key);
            if (bestList != null) {
                bestList.add(i);
            } else if (hasRegret && (keep[i] || regret[i] <= 12.0f)) {
                alternativeSpans.computeIfAbsent(key, k -> new ArrayList<>()).add(i);
            }
        }

        // 2. Span-wise Top-K homophone protection on every 1-best span
        int extraPerSpan = Math.max(0, config.kHom() - 1);
        if (extraPerSpan > 0) {
            List<Integer> ranked = new ArrayList<>();
            for (int bi : bestPath) {
                if (bi < 0 || bi >= eCount) {
                    continue;
                }
                List<Integer> cands = bestSpans.get(spanKey(edges[bi].start(), edges[bi].end()));
                if (cands == null || cands.size() <= 1) {
                    continue;
                }
                float bestPhi = phi[bi];
                int spanLen = Math.max(0, edges[bi].end() - edges[bi].start());
                float bestAttn = attnMarginals[bi];
                boolean bestIsHira = MitsumeConstants.isPureHiragana(edges[bi].surface());

                // Skip forced homophone expansion only for confident 1-char hiragana particles.
                if (bestIsHira && spanLen == 1 && bestAttn >= 0.985f) {
                    continue;
                }

                ranked.clear();
                for (int ci : cands) {
                    if (ci == bi) {
                        continue;
                    }
                    if (marginals[ci] >= config.minHomM()
                            || (hasRegret && regret[ci] <= 14.0f)
                            || phi[ci] >= bestPhi - 12.0f) {
                        ranked.add(ci);
                    }
                }
                ranked.sort((a, b) -> {
                    int cmp;
                    if (hasRegret) {
                        cmp = Float.compare(regret[a], regret[b]);
                        if (cmp != 0) {
                            return cmp;
                        }
                        cmp = Float.compare(marginals[b], marginals[a]);
                        return cmp != 0 ? cmp : Integer.compare(a, b);
                    }
                    cmp = Float.compare(marginals[b], marginals[a]);
                    if (cmp != 0) {
                        return cmp;
                    }
                    cmp = Float.compare(phi[b], phi[a]);
                    return cmp != 0 ? cmp : Integer.compare(a, b);
                });

                int spanExtra;
                if (bestIsHira && bestAttn >= 0.99f) {
                    spanExtra = Math.min(2, extraPerSpan);
                } else if (bestAttn >= 0.99f) {
                    spanExtra = Math.min(4, extraPerSpan);
                } else if (!bestIsHira && spanLen <= 4 && cands.size() >= 8) {
                    spanExtra = Math.max(extraPerSpan, 8);
                } else {
                    spanExtra = extraPerSpan;
                }

                for (int rk = 0; rk < ranked.size(); rk++) {
                    int ci = ranked.get(rk);
                    boolean keepIt;
                    if (rk < spanExtra) {
                        keepIt = true;
                    } else if (bestAttn < 0.55f && rk < 18) {
                        keepIt = marginals[ci] >= config.tau()
                                && (!hasRegret || regret[ci] <= config.maxRegret());
                    } else {
                        keepIt = false;
                    }
                    if (!keepIt) {
                        if (rk >= spanExtra && bestAttn >= 0.55f) {
                            break;
                        }
                        continue;
                    }
                    keep[ci] = true;
                    isProtected[ci] = true;
                }
            }
        }

        // 2b. Alternative-span segmentation & homophone protection
        if (hasRegret) {
            for (Map.Entry<Long, List<Integer>> entry : alternativeSpans.entrySet()) {
                long key = entry.getKey();
                int s = (int) (key >>> 32);
                int e = (int) key;
                int slen = Math.max(0, e - s);
                List<Integer> list = entry.getValue();
                list.sort((a, b) -> {
                    int cmp = Float.compare(regret[a], regret[b]);
                    if (cmp != 0) {
                        return cmp;
                    }
                    cmp = Float.compare(marginals[b], marginals[a]);
                    return cmp != 0 ? cmp : Integer.compare(a, b);
                });
                float minR = regret[list.get(0)];
                if (minR <= 6.5f) {
                    int top0 = list.get(0);
                    keep[top0] = true;
                    isProtected[top0] = true;
                }
                if (slen >= 2 && minR <= 5.5f) {
                    for (int i = 1; i < Math.min(3, list.size()); i++) {
                        int idx = list.get(i);
                        if (regret[idx] - minR <= 6.5f) {
                            keep[idx] = true;
                            isProtected[idx] = true;
                        }
                    }
                }
                if (minR <= 5.0f) {
                    List<Integer> byPhi = new ArrayList<>();
                    for (int idx : list) {
                        if (marginals[idx] >= config.tau() && regret[idx] <= 9.0f) {
                            byPhi.add(idx);
                        }
                    }
                    byPhi.sort((a, b) -> {
                        int cmp = Float.compare(phi[b], phi[a]);
                        return cmp != 0 ? cmp : Float.compare(regret[a], regret[b]);
                    });
                    for (int i = 0; i < Math.min(5, byPhi.size()); i++) {
                        int idx = byPhi.get(i);
                        keep[idx] = true;
                        isProtected[idx] = true;
                    }
                }
            }
        }

        // 3. Enforce max_epc cap on non-protected edges
        int protectedCount = 0;
        int keepCount = 0;
        for (int i = 0; i < eCount; i++) {
            if (isProtected[i]) {
                protectedCount++;
            }
            if (keep[i]) {
                keepCount++;
            }
        }
        int minSegBudget = Math.max(n / 2, 6);
        int cap = Math.max(protectedCount + minSegBudget, Math.round(config.maxEpc() * n));
        if (keepCount > cap) {
            List<Integer> extras = new ArrayList<>(keepCount - protectedCount);
            for (int i = 0; i < eCount; i++) {
                if (keep[i] && !isProtected[i]) {
                    extras.add(i);
                }
            }
            Comparator<Integer> comp = hasRegret
                    ? (a, b) -> {
                        int cmp = Float.compare(regret[a], regret[b]);
                        return cmp != 0 ? cmp : Integer.compare(a, b);
                    }
                    : (a, b) -> {
                        int cmp = Float.compare(marginals[b], marginals[a]);
                        return cmp != 0 ? cmp : Integer.compare(a, b);
                    };
            extras.sort(comp);
            int allowExtras = Math.max(0, cap - protectedCount);
            for (int i = allowExtras; i < extras.size(); i++) {
                keep[extras.get(i)] = false;
            }
        }

        // 4. Exact 0 -> n connectedness filter
        @SuppressWarnings("unchecked")
        List<Integer>[] byS = new List[n + 1];
        @SuppressWarnings("unchecked")
        List<Integer>[] byE = new List[n + 1];
        for (int i = 0; i <= n; i++) {
            byS[i] = new ArrayList<>();
            byE[i] = new ArrayList<>();
        }
        for (int i = 0; i < eCount; i++) {
            if (keep[i]) {
                int s = edges[i].start();
                int t = edges[i].end();
                if (s >= 0 && t <= n && s < t) {
                    byS[s].add(t);
                    byE[t].add(s);
                }
            }
        }
        boolean[] fwd = new boolean[n + 1];
        fwd[0] = true;
        for (int p = 0; p < n; p++) {
            if (fwd[p]) {
                for (int t : byS[p]) {
                    fwd[t] = true;
                }
            }
        }
        boolean[] bwd = new boolean[n + 1];
        bwd[n] = true;
        for (int p = n; p >= 1; p--) {
            if (bwd[p]) {
                for (int s : byE[p]) {
                    bwd[s] = true;
                }
            }
        }

        // Compact surviving connected edges and align score arrays
        int keptCount = 0;
        for (int i = 0; i < eCount; i++) {
            int s = edges[i].start();
            int t = edges[i].end();
            if (keep[i] && s >= 0 && t <= n && s < t && fwd[s] && bwd[t]) {
                keptCount++;
            } else {
                keep[i] = false;
            }
        }

        LatticeEdge[] keptEdges = new LatticeEdge[keptCount];
        float[] keptPruneM = new float[keptCount];
        float[] keptAttnM = new float[keptCount];
        float[] keptPhi = new float[keptCount];
        float[] keptLeft = new float[keptCount * rank];
        float[] keptRight = new float[keptCount * rank];

        float[] srcLeft = scores.leftFactor();
        float[] srcRight = scores.rightFactor();
        int dst = 0;
        for (int i = 0; i < eCount; i++) {
            if (!keep[i]) {
                continue;
            }
            LatticeEdge e = edges[i];
            keptEdges[dst] = new LatticeEdge(
                    e.start(), e.end(), e.surface(), e.cost(), e.lid(), e.rid(), e.flags(), phi[i]);
            keptPruneM[dst] = marginals[i];
            keptAttnM[dst] = (attnMarginals != null && i < attnMarginals.length) ? attnMarginals[i] : marginals[i];
            keptPhi[dst] = phi[i];
            if (rank > 0) {
                System.arraycopy(srcLeft, i * rank, keptLeft, dst * rank, rank);
                System.arraycopy(srcRight, i * rank, keptRight, dst * rank, rank);
            }
            dst++;
        }

        return new PrunedDag(
                reading, n, keptEdges, keptPruneM, keptAttnM,
                keptPhi, keptLeft, keptRight, rank, scores.bos().clone(), scores.eos().clone());
    }

    private static long spanKey(int start, int end) {
        return (((long) start) << 32) | (end & 0xFFFFFFFFL);
    }
}
