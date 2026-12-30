package io.github.motchii709.hoshichat.engine.mitsume.crf;

import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunerScores;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;

/**
 * Exact Semi-Markov CRF inference over low-rank edge potentials matching upstream
 * {@code mitsume-core/src/self_cond.rs} and {@code mitsume-core/src/kbest.rs}.
 *
 * <p>Path score (with {@code scale = 1 / sqrt(rank)}):
 * <pre>{@code
 * S(e_0..e_{m-1}) = dot(rp[e_0], bos) * scale
 *                 + sum_i phi[e_i]
 *                 + sum_i dot(lp[e_i], rp[e_{i+1}]) * scale
 *                 + dot(lp[e_{m-1}], eos) * scale
 * }</pre>
 */
public final class SemiMarkovCrf {
    private static final double NEG_INF = Double.NEGATIVE_INFINITY;
    private static final int MAX_BEAM = 1 << 12;

    private SemiMarkovCrf() {
    }

    /** Dual-temperature marginals sharing the same precomputed transitions. */
    public record DualMarginals(float[] pruneMarginals, float[] attnMarginals) {
    }

    /** A complete {@code 0 -> n} lattice path and its exact CRF score. */
    public record PathResult(float score, int[] edgeIndices) {
    }

    /** Computes exact CRF edge marginals at temperature {@code 1.0f}. */
    public static float[] marginals(PrunerScores scores, LatticeEdge[] edges, int readingLength) {
        return marginalsWithTemp(scores, edges, readingLength, 1.0f);
    }

    /** Computes exact CRF edge marginals at temperature {@code temp} in {@code double} log-space. */
    public static float[] marginalsWithTemp(
            PrunerScores scores, LatticeEdge[] edges, int readingLength, float temp) {
        Objects.requireNonNull(scores, "scores");
        Objects.requireNonNull(edges, "edges");
        int[] starts = new int[edges.length];
        int[] ends = new int[edges.length];
        for (int i = 0; i < edges.length; i++) {
            starts[i] = edges[i].start();
            ends[i] = edges[i].end();
        }
        return marginalsWithTemp(
                scores.phi(), scores.leftFactor(), scores.rightFactor(), scores.rank(),
                scores.bos(), scores.eos(), starts, ends, readingLength, temp);
    }

    /**
     * Exact forward-backward marginals in {@code double} log-space over raw lattice arrays.
     * Unreachable edges receive {@code 0.0f}. Marginals at every cut sum to {@code 1.0}.
     */
    public static float[] marginalsWithTemp(
            float[] phi, float[] leftFactor, float[] rightFactor, int rank,
            float[] bos, float[] eos, int[] starts, int[] ends, int n, float temp) {
        int eCount = phi.length;
        if (eCount == 0 || n <= 0) {
            return new float[eCount];
        }
        GraphIndex graph = GraphIndex.build(starts, ends, n);
        double invT = normalizeInvTemp(temp);
        double scale = rankScale(rank);
        return computeMarginals(graph, phi, leftFactor, rightFactor, rank, bos, eos, n, invT, scale);
    }

    /** Computes both {@code T_prune} and {@code T_attn} marginals over the same lattice graph. */
    public static DualMarginals dualMarginals(
            PrunerScores scores, LatticeEdge[] edges, int n, float tempPrune, float tempAttn) {
        Objects.requireNonNull(scores, "scores");
        Objects.requireNonNull(edges, "edges");
        int eCount = edges.length;
        if (eCount == 0 || n <= 0) {
            return new DualMarginals(new float[eCount], new float[eCount]);
        }
        int[] starts = new int[eCount];
        int[] ends = new int[eCount];
        for (int i = 0; i < eCount; i++) {
            starts[i] = edges[i].start();
            ends[i] = edges[i].end();
        }
        GraphIndex graph = GraphIndex.build(starts, ends, n);
        double scale = rankScale(scores.rank());
        float[] pruneM = computeMarginals(
                graph, scores.phi(), scores.leftFactor(), scores.rightFactor(), scores.rank(),
                scores.bos(), scores.eos(), n, normalizeInvTemp(tempPrune), scale);
        float[] attnM;
        if (Math.abs(tempPrune - tempAttn) < 1e-4f) {
            attnM = pruneM.clone();
        } else {
            attnM = computeMarginals(
                    graph, scores.phi(), scores.leftFactor(), scores.rightFactor(), scores.rank(),
                    scores.bos(), scores.eos(), n, normalizeInvTemp(tempAttn), scale);
        }
        return new DualMarginals(pruneM, attnM);
    }

    /**
     * Exact Viterbi 1-best {@code 0 -> n} path and score.
     * Returns an empty path with {@link Float#NEGATIVE_INFINITY} if disconnected.
     */
    public static PathResult viterbi1Best(PrunerScores scores, LatticeEdge[] edges, int n) {
        List<PathResult> paths = kBestPaths(scores, edges, n, 1);
        if (paths.isEmpty()) {
            return new PathResult(Float.NEGATIVE_INFINITY, new int[0]);
        }
        return paths.get(0);
    }

    /**
     * Exact K-best {@code 0 -> n} paths ordered descending by CRF score (stable tie-breaking by
     * previous edge index and rank, matching upstream {@code kbest.rs}).
     */
    public static List<PathResult> kBestPaths(PrunerScores scores, LatticeEdge[] edges, int n, int k) {
        Objects.requireNonNull(scores, "scores");
        Objects.requireNonNull(edges, "edges");
        int[] starts = new int[edges.length];
        int[] ends = new int[edges.length];
        for (int i = 0; i < edges.length; i++) {
            starts[i] = edges[i].start();
            ends[i] = edges[i].end();
        }
        return kBestPaths(
                scores.phi(), scores.leftFactor(), scores.rightFactor(), scores.rank(),
                scores.bos(), scores.eos(), starts, ends, n, k);
    }

    /** Exact K-best {@code 0 -> n} paths over raw lattice arrays. */
    public static List<PathResult> kBestPaths(
            float[] phi, float[] leftFactor, float[] rightFactor, int rank,
            float[] bos, float[] eos, int[] starts, int[] ends, int n, int k) {
        int eCount = phi.length;
        int beam = Math.min(Math.max(k, 0), MAX_BEAM);
        if (eCount == 0 || n <= 0 || beam == 0) {
            return List.of();
        }
        GraphIndex graph = GraphIndex.build(starts, ends, n);
        double scale = rankScale(rank);

        int[] counts = new int[eCount];
        double[] dpScores = new double[eCount * beam];
        int[] backEdge = new int[eCount * beam];
        int[] backRank = new int[eCount * beam];
        Arrays.fill(backEdge, -1);
        Arrays.fill(backRank, -1);

        // Start edges at position 0
        for (int idx = graph.startAt[0]; idx < graph.startAt[1]; idx++) {
            int e = graph.byStart[idx];
            double bosTerm = (bos != null && rank > 0) ? dotDouble(rightFactor, e * rank, bos, 0, rank) * scale : 0.0;
            dpScores[e * beam] = phi[e] + bosTerm;
            counts[e] = 1;
        }

        // Inner positions 1..n-1
        List<BeamCandidate> candidates = new ArrayList<>();
        for (int pos = 1; pos < n; pos++) {
            int incFrom = graph.endAt[pos];
            int incTo = graph.endAt[pos + 1];
            int outFrom = graph.startAt[pos];
            int outTo = graph.startAt[pos + 1];
            if (incFrom == incTo || outFrom == outTo) {
                continue;
            }
            for (int oi = outFrom; oi < outTo; oi++) {
                int e = graph.byStart[oi];
                candidates.clear();
                for (int pi = incFrom; pi < incTo; pi++) {
                    int p = graph.byEnd[pi];
                    int pc = counts[p];
                    if (pc == 0) {
                        continue;
                    }
                    double tr = transitionScore(leftFactor, p, rightFactor, e, rank, scale);
                    double add = tr + phi[e];
                    int pBase = p * beam;
                    for (int r = 0; r < pc; r++) {
                        candidates.add(new BeamCandidate(dpScores[pBase + r] + add, p, r));
                    }
                }
                if (candidates.isEmpty()) {
                    continue;
                }
                candidates.sort(CANDIDATE_ORDER);
                int take = Math.min(beam, candidates.size());
                int eBase = e * beam;
                for (int r = 0; r < take; r++) {
                    BeamCandidate c = candidates.get(r);
                    dpScores[eBase + r] = c.score;
                    backEdge[eBase + r] = c.prevEdge;
                    backRank[eBase + r] = c.prevRank;
                }
                counts[e] = take;
            }
        }

        // Collect complete paths ending at position n
        List<BeamCandidate> finals = new ArrayList<>();
        for (int ei = graph.endAt[n]; ei < graph.endAt[n + 1]; ei++) {
            int e = graph.byEnd[ei];
            int ec = counts[e];
            if (ec == 0) {
                continue;
            }
            double eosTerm = (eos != null && rank > 0) ? dotDouble(leftFactor, e * rank, eos, 0, rank) * scale : 0.0;
            int eBase = e * beam;
            for (int r = 0; r < ec; r++) {
                finals.add(new BeamCandidate(dpScores[eBase + r] + eosTerm, e, r));
            }
        }
        finals.sort(CANDIDATE_ORDER);
        int take = Math.min(k, finals.size());
        List<PathResult> results = new ArrayList<>(take);
        for (int i = 0; i < take; i++) {
            BeamCandidate f = finals.get(i);
            int[] path = tracePath(f.prevEdge, f.prevRank, beam, backEdge, backRank);
            results.add(new PathResult((float) f.score, path));
        }
        return results;
    }

    /**
     * Exact Viterbi max-marginal regret for every edge:
     * {@code regret[e] = best_total_score - max_{0 -> n path containing e} score(path)}
     * ({@code >= 0.0f}; {@link Float#POSITIVE_INFINITY} if unreachable).
     */
    public static float[] maxMarginalRegret(PrunerScores scores, LatticeEdge[] edges, int n) {
        Objects.requireNonNull(scores, "scores");
        Objects.requireNonNull(edges, "edges");
        int eCount = edges.length;
        float[] regret = new float[eCount];
        Arrays.fill(regret, Float.POSITIVE_INFINITY);
        if (eCount == 0 || n <= 0) {
            return regret;
        }
        int[] starts = new int[eCount];
        int[] ends = new int[eCount];
        for (int i = 0; i < eCount; i++) {
            starts[i] = edges[i].start();
            ends[i] = edges[i].end();
        }
        return maxMarginalRegret(
                scores.phi(), scores.leftFactor(), scores.rightFactor(), scores.rank(),
                scores.bos(), scores.eos(), starts, ends, n);
    }

    /** Exact Viterbi max-marginal regret over raw lattice arrays. */
    public static float[] maxMarginalRegret(
            float[] phi, float[] leftFactor, float[] rightFactor, int rank,
            float[] bos, float[] eos, int[] starts, int[] ends, int n) {
        int eCount = phi.length;
        float[] regret = new float[eCount];
        Arrays.fill(regret, Float.POSITIVE_INFINITY);
        if (eCount == 0 || n <= 0) {
            return regret;
        }
        GraphIndex graph = GraphIndex.build(starts, ends, n);
        double scale = rankScale(rank);

        // Forward max (alpha includes phi[e])
        double[] alpha = new double[eCount];
        Arrays.fill(alpha, NEG_INF);
        for (int idx = graph.startAt[0]; idx < graph.startAt[1]; idx++) {
            int e = graph.byStart[idx];
            double bosTerm = (bos != null && rank > 0) ? dotDouble(rightFactor, e * rank, bos, 0, rank) * scale : 0.0;
            alpha[e] = phi[e] + bosTerm;
        }
        for (int pos = 1; pos < n; pos++) {
            int incFrom = graph.endAt[pos];
            int incTo = graph.endAt[pos + 1];
            int outFrom = graph.startAt[pos];
            int outTo = graph.startAt[pos + 1];
            if (incFrom == incTo || outFrom == outTo) {
                continue;
            }
            for (int oi = outFrom; oi < outTo; oi++) {
                int e = graph.byStart[oi];
                double best = NEG_INF;
                for (int pi = incFrom; pi < incTo; pi++) {
                    int p = graph.byEnd[pi];
                    if (Double.isFinite(alpha[p])) {
                        double cand = alpha[p] + transitionScore(leftFactor, p, rightFactor, e, rank, scale);
                        if (cand > best) {
                            best = cand;
                        }
                    }
                }
                if (Double.isFinite(best)) {
                    alpha[e] = best + phi[e];
                }
            }
        }

        // Backward max (beta excludes phi[e])
        double[] beta = new double[eCount];
        Arrays.fill(beta, NEG_INF);
        for (int idx = graph.endAt[n]; idx < graph.endAt[n + 1]; idx++) {
            int e = graph.byEnd[idx];
            if (Double.isFinite(alpha[e])) {
                double eosTerm = (eos != null && rank > 0) ? dotDouble(leftFactor, e * rank, eos, 0, rank) * scale : 0.0;
                beta[e] = eosTerm;
            }
        }
        for (int pos = n - 1; pos >= 1; pos--) {
            int incFrom = graph.endAt[pos];
            int incTo = graph.endAt[pos + 1];
            int outFrom = graph.startAt[pos];
            int outTo = graph.startAt[pos + 1];
            if (incFrom == incTo || outFrom == outTo) {
                continue;
            }
            for (int pi = incFrom; pi < incTo; pi++) {
                int p = graph.byEnd[pi];
                if (!Double.isFinite(alpha[p])) {
                    continue;
                }
                double best = NEG_INF;
                for (int oi = outFrom; oi < outTo; oi++) {
                    int o = graph.byStart[oi];
                    if (Double.isFinite(beta[o])) {
                        double cand = transitionScore(leftFactor, p, rightFactor, o, rank, scale) + phi[o] + beta[o];
                        if (cand > best) {
                            best = cand;
                        }
                    }
                }
                beta[p] = best;
            }
        }

        double bestTotal = NEG_INF;
        for (int idx = graph.endAt[n]; idx < graph.endAt[n + 1]; idx++) {
            int e = graph.byEnd[idx];
            if (Double.isFinite(alpha[e]) && Double.isFinite(beta[e])) {
                double total = alpha[e] + beta[e];
                if (total > bestTotal) {
                    bestTotal = total;
                }
            }
        }
        if (!Double.isFinite(bestTotal)) {
            return regret;
        }
        for (int e = 0; e < eCount; e++) {
            if (Double.isFinite(alpha[e]) && Double.isFinite(beta[e])) {
                regret[e] = (float) Math.max(0.0, bestTotal - (alpha[e] + beta[e]));
            }
        }
        return regret;
    }

    /**
     * Spreads per-edge marginals over reading positions {@code [positions, E]} row-major, matching
     * upstream {@code self_cond.rs::coverage}.
     */
    public static float[] coverage(float[] marginals, int[] starts, int[] ends, int positions) {
        int eCount = marginals.length;
        float[] out = new float[positions * eCount];
        for (int e = 0; e < eCount; e++) {
            float m = marginals[e];
            if (m == 0.0f) {
                continue;
            }
            int s = Math.max(0, starts[e]);
            int t = Math.min(ends[e], positions);
            for (int pos = s; pos < t; pos++) {
                out[pos * eCount + e] = m;
            }
        }
        return out;
    }

    /** Computes {@code log(exp(a) + exp(b))} stably in {@code double} precision. */
    public static double logAddExp(double a, double b) {
        if (a == NEG_INF) {
            return b;
        }
        if (b == NEG_INF) {
            return a;
        }
        if (a >= b) {
            return a + Math.log1p(Math.exp(b - a));
        }
        return b + Math.log1p(Math.exp(a - b));
    }

    private static float[] computeMarginals(
            GraphIndex graph, float[] phi, float[] lp, float[] rp, int rank,
            float[] bos, float[] eos, int n, double invT, double scale) {
        int eCount = phi.length;
        double scaledT = scale * invT;

        double[] alpha = new double[eCount];
        Arrays.fill(alpha, NEG_INF);
        for (int idx = graph.startAt[0]; idx < graph.startAt[1]; idx++) {
            int e = graph.byStart[idx];
            double bosTerm = (bos != null && rank > 0) ? dotDouble(rp, e * rank, bos, 0, rank) * scaledT : 0.0;
            alpha[e] = phi[e] * invT + bosTerm;
        }

        for (int pos = 1; pos < n; pos++) {
            int incFrom = graph.endAt[pos];
            int incTo = graph.endAt[pos + 1];
            int outFrom = graph.startAt[pos];
            int outTo = graph.startAt[pos + 1];
            if (incFrom == incTo || outFrom == outTo) {
                continue;
            }
            for (int oi = outFrom; oi < outTo; oi++) {
                int e = graph.byStart[oi];
                double max = NEG_INF;
                for (int pi = incFrom; pi < incTo; pi++) {
                    int p = graph.byEnd[pi];
                    if (Double.isFinite(alpha[p])) {
                        double v = alpha[p] + transitionScore(lp, p, rp, e, rank, scaledT);
                        if (v > max) {
                            max = v;
                        }
                    }
                }
                if (max == NEG_INF) {
                    continue;
                }
                double sum = 0.0;
                for (int pi = incFrom; pi < incTo; pi++) {
                    int p = graph.byEnd[pi];
                    if (Double.isFinite(alpha[p])) {
                        sum += Math.exp((alpha[p] + transitionScore(lp, p, rp, e, rank, scaledT)) - max);
                    }
                }
                alpha[e] = phi[e] * invT + max + Math.log(sum);
            }
        }

        double[] beta = new double[eCount];
        Arrays.fill(beta, NEG_INF);
        for (int idx = graph.endAt[n]; idx < graph.endAt[n + 1]; idx++) {
            int e = graph.byEnd[idx];
            double eosTerm = (eos != null && rank > 0) ? dotDouble(lp, e * rank, eos, 0, rank) * scaledT : 0.0;
            beta[e] = eosTerm;
        }

        for (int pos = n - 1; pos >= 1; pos--) {
            int incFrom = graph.endAt[pos];
            int incTo = graph.endAt[pos + 1];
            int outFrom = graph.startAt[pos];
            int outTo = graph.startAt[pos + 1];
            if (incFrom == incTo || outFrom == outTo) {
                continue;
            }
            for (int pi = incFrom; pi < incTo; pi++) {
                int p = graph.byEnd[pi];
                double max = NEG_INF;
                for (int oi = outFrom; oi < outTo; oi++) {
                    int o = graph.byStart[oi];
                    if (Double.isFinite(beta[o])) {
                        double v = transitionScore(lp, p, rp, o, rank, scaledT) + phi[o] * invT + beta[o];
                        if (v > max) {
                            max = v;
                        }
                    }
                }
                if (max == NEG_INF) {
                    continue;
                }
                double sum = 0.0;
                for (int oi = outFrom; oi < outTo; oi++) {
                    int o = graph.byStart[oi];
                    if (Double.isFinite(beta[o])) {
                        sum += Math.exp((transitionScore(lp, p, rp, o, rank, scaledT) + phi[o] * invT + beta[o]) - max);
                    }
                }
                beta[p] = max + Math.log(sum);
            }
        }

        double maxZ = NEG_INF;
        for (int idx = graph.endAt[n]; idx < graph.endAt[n + 1]; idx++) {
            int e = graph.byEnd[idx];
            double v = alpha[e] + beta[e];
            if (Double.isFinite(v) && v > maxZ) {
                maxZ = v;
            }
        }
        float[] marginals = new float[eCount];
        if (maxZ == NEG_INF) {
            return marginals;
        }
        double sumZ = 0.0;
        for (int idx = graph.endAt[n]; idx < graph.endAt[n + 1]; idx++) {
            int e = graph.byEnd[idx];
            double v = alpha[e] + beta[e];
            if (Double.isFinite(v)) {
                sumZ += Math.exp(v - maxZ);
            }
        }
        double logZ = maxZ + Math.log(sumZ);
        for (int e = 0; e < eCount; e++) {
            double v = alpha[e] + beta[e];
            if (Double.isFinite(v)) {
                marginals[e] = (float) Math.exp(v - logZ);
            }
        }
        return marginals;
    }

    private static double transitionScore(
            float[] lp, int prev, float[] rp, int next, int rank, double scale) {
        if (rank <= 0 || lp == null || rp == null) {
            return 0.0;
        }
        return dotDouble(lp, prev * rank, rp, next * rank, rank) * scale;
    }

    private static double dotDouble(float[] a, int aOff, float[] b, int bOff, int len) {
        double sum = 0.0;
        for (int i = 0; i < len; i++) {
            sum += (double) a[aOff + i] * (double) b[bOff + i];
        }
        return sum;
    }

    private static double normalizeInvTemp(float temp) {
        return (temp > 0.0f && Float.isFinite(temp)) ? 1.0 / (double) temp : 1.0;
    }

    private static double rankScale(int rank) {
        return rank > 0 ? 1.0 / Math.sqrt(rank) : 1.0;
    }

    private static int[] tracePath(int endEdge, int endRank, int beam, int[] backEdge, int[] backRank) {
        List<Integer> rev = new ArrayList<>();
        int e = endEdge;
        int r = endRank;
        while (e >= 0) {
            rev.add(e);
            int slot = e * beam + r;
            e = backEdge[slot];
            r = backRank[slot];
        }
        int[] path = new int[rev.size()];
        for (int i = 0; i < rev.size(); i++) {
            path[i] = rev.get(rev.size() - 1 - i);
        }
        return path;
    }

    private static final Comparator<BeamCandidate> CANDIDATE_ORDER = (a, b) -> {
        int cmp = Double.compare(b.score, a.score);
        if (cmp != 0) {
            return cmp;
        }
        cmp = Integer.compare(a.prevEdge, b.prevEdge);
        return cmp != 0 ? cmp : Integer.compare(a.prevRank, b.prevRank);
    };

    private record BeamCandidate(double score, int prevEdge, int prevRank) {
    }

    /** Counting-sorted edge adjacency grouped by start and end positions inside {@code [0, n]}. */
    private static final class GraphIndex {
        final int[] startAt;
        final int[] byStart;
        final int[] endAt;
        final int[] byEnd;

        private GraphIndex(int[] startAt, int[] byStart, int[] endAt, int[] byEnd) {
            this.startAt = startAt;
            this.byStart = byStart;
            this.endAt = endAt;
            this.byEnd = byEnd;
        }

        static GraphIndex build(int[] starts, int[] ends, int n) {
            int eCount = starts.length;
            int[] startAt = new int[n + 2];
            int[] endAt = new int[n + 2];
            for (int e = 0; e < eCount; e++) {
                int s = starts[e];
                int t = ends[e];
                if (s >= 0 && t <= n && s < t) {
                    startAt[s + 1]++;
                    endAt[t + 1]++;
                }
            }
            for (int i = 0; i <= n; i++) {
                startAt[i + 1] += startAt[i];
                endAt[i + 1] += endAt[i];
            }
            int[] startFill = startAt.clone();
            int[] endFill = endAt.clone();
            int[] byStart = new int[startAt[n + 1]];
            int[] byEnd = new int[endAt[n + 1]];
            for (int e = 0; e < eCount; e++) {
                int s = starts[e];
                int t = ends[e];
                if (s >= 0 && t <= n && s < t) {
                    byStart[startFill[s]++] = e;
                    byEnd[endFill[t]++] = e;
                }
            }
            return new GraphIndex(startAt, byStart, endAt, byEnd);
        }
    }
}
