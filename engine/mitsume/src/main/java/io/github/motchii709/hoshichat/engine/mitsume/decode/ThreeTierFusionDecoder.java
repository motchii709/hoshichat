package io.github.motchii709.hoshichat.engine.mitsume.decode;

import io.github.motchii709.hoshichat.engine.api.ConversionCandidate;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeVocab;
import io.github.motchii709.hoshichat.engine.mitsume.lm.CharLmBackend;
import io.github.motchii709.hoshichat.engine.mitsume.lm.CharLmRunner;
import io.github.motchii709.hoshichat.engine.mitsume.lm.DagLmPlan;
import io.github.motchii709.hoshichat.engine.mitsume.lm.DagPotentials;
import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunedDag;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Exact 3-Tier CharLM + Semi-Markov CRF fusion decoder over a {@link PrunedDag}, matching
 * {@code mitsume-core/src/lm_plan.rs::run_three_tier} and
 * {@code mitsume-core/src/engine.rs::fuse_dag_lm}.
 *
 * <ul>
 *   <li><b>Tier 1</b>: Forward DAG-CharLM potentials fused with CRF ({@code phi + low-rank trans})
 *       via exact K-best Semi-Markov DP in {@code double} log-space (with {@code logaddexp}
 *       forward-backward marginals).</li>
 *   <li><b>Tier 2</b>: Conditional Reverse DAG-CharLM (when bidirectional and
 *       {@code top1 - top2 < revGate}) accumulated with weight {@code rw} and re-fused.</li>
 *   <li><b>Tier 3</b>: Exact Prefix-Trie verification when {@code top1 - top2 < verifyGate}:
 *       uses {@code F_exact + exactPrunerWeight * P_CRF} for {@code nano} ({@code 0.45f}) or
 *       {@code fwd_lp + eff_rw * rev_out + rc * rev_ctx + priorWeight * (score - basePrior)} for
 *       {@code xsmall}/{@code small}/{@code medium}.</li>
 * </ul>
 *
 * <p>When {@code lm == null}, falls back cleanly to exact Pruner/CRF-only K-best Semi-Markov DP.
 */
public final class ThreeTierFusionDecoder {
    private static final int MIN_BEAM = 16;
    private static final int MAX_BEAM = 64;
    private static final int LONG_SENTENCE_LEN = 20;
    private static final int LONG_MAX_FINALISTS = 12;
    private static final float LONG_FINALIST_GAP = 8.0f;
    private static final float EMPTY_CTX_MIN_RW = 0.55f;
    private static final float CARTESIAN_MARGINAL_MIN = 0.06f;

    private final CharLmBackend lm;
    private final DagLmPlan.VocabAdapter vocab;
    private final ThreeTierConfig config;

    /**
     * Creates a decoder from a nullable {@link CharLmBackend} (e.g. {@link CharLmRunner}),
     * vocabulary, and explicit {@link ThreeTierConfig}.
     */
    public ThreeTierFusionDecoder(CharLmBackend lm, MitsumeVocab vocab, ThreeTierConfig config) {
        this.lm = lm;
        this.vocab = vocab != null ? new DagLmPlan.VocabAdapter(vocab) : null;
        this.config = Objects.requireNonNull(config, "config");
    }

    /** Creates a decoder deriving {@link ThreeTierConfig} from {@code lm.config()} when available. */
    public ThreeTierFusionDecoder(CharLmRunner lm, MitsumeVocab vocab) {
        this(lm, vocab, lm != null ? ThreeTierConfig.fromConfig(lm.config()) : ThreeTierConfig.defaults());
    }

    /** Decodes with empty left context. */
    public List<ConversionCandidate> decode(PrunedDag dag, int maxCandidates) {
        return decode(dag, "", maxCandidates);
    }

    /** Runs full 3-Tier fusion decoding (or Pruner/CRF fallback when {@code lm == null}). */
    public List<ConversionCandidate> decode(PrunedDag dag, String context, int maxCandidates) {
        Objects.requireNonNull(dag, "dag");
        if (maxCandidates <= 0) {
            return List.of();
        }
        LatticeEdge[] edges = dag.edges();
        int latticeLen = dag.readingLength();
        if (edges == null || edges.length == 0 || latticeLen <= 0) {
            return List.of();
        }
        if (lm == null || vocab == null) {
            return decodePrunerOnly(dag, maxCandidates);
        }
        if (DagLmPlan.canEarlyExit(edges, dag.attnMarginals(), latticeLen)) {
            return decodePrunerOnly(dag, maxCandidates);
        }

        String ctx = context != null ? context : "";
        DagLmPlan.BridgePrefix bridge = DagLmPlan.findUnanimousBridgePrefix(edges, latticeLen);
        boolean hasBridge = !bridge.isEmpty() && bridge.cutPos() < latticeLen;

        String effContext;
        LatticeEdge[] activeEdges;
        float[] activeAttn;
        int activeLen;
        int[] subToFull;
        if (hasBridge) {
            int cut = bridge.cutPos();
            effContext = ctx + bridge.surface();
            List<LatticeEdge> subEdgeList = new ArrayList<>(edges.length);
            List<Float> subAttnList = new ArrayList<>(edges.length);
            List<Integer> mapList = new ArrayList<>(edges.length);
            float[] origAttn = dag.attnMarginals();
            for (int i = 0; i < edges.length; i++) {
                LatticeEdge e = edges[i];
                if (e.start() >= cut && e.end() <= latticeLen) {
                    subEdgeList.add(new LatticeEdge(
                            e.start() - cut,
                            e.end() - cut,
                            e.surface(),
                            e.cost(),
                            e.lid(),
                            e.rid(),
                            e.flags(),
                            e.prunerPhi()));
                    subAttnList.add(origAttn != null && i < origAttn.length ? origAttn[i] : 1.0f);
                    mapList.add(i);
                }
            }
            activeEdges = subEdgeList.toArray(new LatticeEdge[0]);
            activeAttn = new float[subAttnList.size()];
            subToFull = new int[mapList.size()];
            for (int i = 0; i < activeAttn.length; i++) {
                activeAttn[i] = subAttnList.get(i);
                subToFull[i] = mapList.get(i);
            }
            activeLen = latticeLen - cut;
        } else {
            effContext = ctx;
            activeEdges = edges;
            activeAttn = dag.attnMarginals();
            activeLen = latticeLen;
            subToFull = null;
        }

        double[] posMap = DagLmPlan.expectedPositions(activeEdges, activeAttn, activeLen);

        // Tier 1: Forward DAG-CharLM
        DagLmPlan.ForwardPlan fplan = DagLmPlan.buildForward(
                vocab, effContext, lm.maxContext(), activeEdges, activeAttn, activeLen, posMap);
        DagPotentials subPot;
        if (fplan.isEmpty()) {
            subPot = DagPotentials.empty(activeEdges.length);
        } else {
            float[] fGathered = lm.evalDagForward(fplan);
            subPot = fplan.reduce(fGathered);
        }

        boolean isLong = activeLen >= LONG_SENTENCE_LEN;
        int effMaxFinalists = isLong ? Math.max(config.maxFinalists(), LONG_MAX_FINALISTS) : config.maxFinalists();
        float effFinalistGap = isLong ? Math.max(config.finalistGap(), LONG_FINALIST_GAP) : config.finalistGap();
        float effRw = (effContext.isEmpty() && config.rw() > 0.0f)
                ? Math.max(config.rw(), EMPTY_CTX_MIN_RW)
                : config.rw();

        int kFuse = Math.max(maxCandidates, Math.max(effMaxFinalists, 5));
        boolean hasRev = lm.hasReverse() && effRw != 0.0f;
        boolean hasExact = config.verifyGate() > 0.0f;

        List<FusedCandidate> fused;
        float[] fusedMarginals;
        if (hasRev && Float.isFinite(config.revGate())) {
            FuseResult fwdRes = runFuse(dag, subPot, hasBridge, bridge, activeEdges, subToFull, kFuse);
            double fwdMargin = fwdRes.candidates.size() >= 2
                    ? fwdRes.candidates.get(0).score() - fwdRes.candidates.get(1).score()
                    : Double.POSITIVE_INFINITY;
            if (fwdMargin < config.revGate()) {
                // Tier 2: Conditional Reverse DAG-CharLM
                DagPotentials rpot = evalReversePotentials(activeEdges, activeAttn, activeLen, posMap);
                subPot.addReverse(rpot, effRw);
                FuseResult biRes = runFuse(dag, subPot, hasBridge, bridge, activeEdges, subToFull, kFuse);
                fused = biRes.candidates;
                fusedMarginals = biRes.marginals;
            } else {
                fused = fwdRes.candidates;
                fusedMarginals = fwdRes.marginals;
                return toConversionCandidates(fused, maxCandidates);
            }
        } else {
            if (hasRev) {
                DagPotentials rpot = evalReversePotentials(activeEdges, activeAttn, activeLen, posMap);
                subPot.addReverse(rpot, effRw);
            }
            FuseResult biRes = runFuse(dag, subPot, hasBridge, bridge, activeEdges, subToFull, kFuse);
            fused = biRes.candidates;
            fusedMarginals = biRes.marginals;
        }

        double biMargin = fused.size() >= 2
                ? fused.get(0).score() - fused.get(1).score()
                : Double.POSITIVE_INFINITY;
        if (hasExact && biMargin < config.verifyGate() && fused.size() >= 2) {
            fused = runTier3(
                    dag, ctx, effContext, hasBridge ? bridge.surface() : "",
                    fused, fusedMarginals, isLong, effMaxFinalists, effFinalistGap, effRw);
        }

        return toConversionCandidates(fused, maxCandidates);
    }

    /**
     * Pruner/CRF-only fallback using exact K-best Semi-Markov DP over {@code dag}'s unary and
     * low-rank transition potentials (no CharLM required).
     */
    public List<ConversionCandidate> decodePrunerOnly(PrunedDag dag, int maxCandidates) {
        Objects.requireNonNull(dag, "dag");
        if (maxCandidates <= 0 || dag.edges() == null || dag.edges().length == 0 || dag.readingLength() <= 0) {
            return List.of();
        }
        FuseResult res = fuseDagLm(dag, null, 1.0f, maxCandidates);
        return toConversionCandidates(res.candidates, maxCandidates);
    }

    /**
     * Raw Pruner CRF path score ({@code bos + sum(phi) + sum(trans) + eos}) in {@code double}
     * precision, matching {@code mitsume-core/src/engine.rs::crf_path_score}.
     */
    public double crfPathScore(PrunedDag dag, int[] path) {
        if (path == null || path.length == 0) {
            return 0.0;
        }
        LatticeEdge[] edges = dag.edges();
        int rank = dag.rank();
        double scale = rank > 0 ? 1.0 / Math.sqrt(rank) : 0.0;
        float[] bos = dag.bos();
        float[] eos = dag.eos();
        float[] left = dag.leftFactor();
        float[] right = dag.rightFactor();

        int first = path[0];
        if (first < 0 || first >= edges.length) {
            return 0.0;
        }
        double score = 0.0;
        if (rank > 0 && right != null && bos != null) {
            score += dotDouble(right, first * rank, bos, 0, rank) * scale;
        }
        for (int i = 0; i < path.length; i++) {
            int e = path[i];
            if (e < 0 || e >= edges.length) {
                return 0.0;
            }
            score += edgePhi(dag, e);
            if (i + 1 < path.length) {
                int next = path[i + 1];
                if (next < 0 || next >= edges.length) {
                    return 0.0;
                }
                if (rank > 0 && left != null && right != null) {
                    score += dotDouble(left, e * rank, right, next * rank, rank) * scale;
                }
            }
        }
        int last = path[path.length - 1];
        if (rank > 0 && left != null && eos != null) {
            score += dotDouble(left, last * rank, eos, 0, rank) * scale;
        }
        return score;
    }

    /**
     * Exact K-best Semi-Markov DP + forward-backward edge marginals in {@code double} log-space,
     * matching {@code mitsume-core/src/engine.rs::fuse_dag_lm}.
     *
     * <p>When {@code lmPot == null}, evaluates purely on the Pruner CRF potentials (with
     * {@code prunerWeight} applied).
     */
    FuseResult fuseDagLm(PrunedDag dag, DagPotentials lmPot, float prunerWeight, int k) {
        LatticeEdge[] edges = dag.edges();
        int d = edges.length;
        int n = dag.readingLength();
        if (d == 0 || n == 0 || k <= 0) {
            return new FuseResult(List.of(), new float[d]);
        }

        boolean useLm = lmPot != null;
        int rank = dag.rank();
        double scale = rank > 0 ? 1.0 / Math.sqrt(rank) : 0.0;
        float[] bosVec = dag.bos();
        float[] eosVec = dag.eos();
        float[] left = dag.leftFactor();
        float[] right = dag.rightFactor();
        double pw = prunerWeight;

        List<List<Integer>> byStart = new ArrayList<>(n + 1);
        List<List<Integer>> byEnd = new ArrayList<>(n + 1);
        for (int p = 0; p <= n; p++) {
            byStart.add(new ArrayList<>());
            byEnd.add(new ArrayList<>());
        }

        double[] unary = new double[d];
        double[] bosS = new double[d];
        double[] eosS = new double[d];
        Arrays.fill(bosS, Double.NEGATIVE_INFINITY);
        Arrays.fill(eosS, Double.NEGATIVE_INFINITY);

        for (int a = 0; a < d; a++) {
            LatticeEdge e = edges[a];
            int s = e.start();
            int t = e.end();
            if (s < 0 || t < 0 || s > n || t > n || t <= s) {
                continue;
            }
            byStart.get(s).add(a);
            byEnd.get(t).add(a);
            double phi = edgePhi(dag, a);
            unary[a] = (useLm ? lmPot.unary()[a] : 0.0) + pw * phi;
            if (s == 0) {
                double s1Bos = (rank > 0 && right != null && bosVec != null)
                        ? dotDouble(right, a * rank, bosVec, 0, rank) * scale
                        : 0.0;
                double lmBos = useLm ? lmPot.bos()[a] : 0.0;
                bosS[a] = lmBos + pw * s1Bos;
            }
            if (t == n) {
                double s1Eos = (rank > 0 && left != null && eosVec != null)
                        ? dotDouble(left, a * rank, eosVec, 0, rank) * scale
                        : 0.0;
                double lmEos = useLm ? lmPot.eos()[a] : 0.0;
                eosS[a] = lmEos + pw * s1Eos;
            }
        }

        // Index incoming LM transitions by destination edge (newest-first, matching engine.rs).
        int[] firstIn = null;
        int[] nextIn = null;
        int[] inTag = null;
        double[] inScore = null;
        int[] tFrom = useLm ? lmPot.transFrom() : null;
        int[] tTo = useLm ? lmPot.transTo() : null;
        float[] tScore = useLm ? lmPot.transScore() : null;
        if (useLm) {
            firstIn = new int[d];
            Arrays.fill(firstIn, -1);
            nextIn = new int[tFrom.length];
            inTag = new int[d];
            Arrays.fill(inTag, -1);
            inScore = new double[d];
            for (int i = 0; i < tFrom.length; i++) {
                int v = tTo[i];
                if (v >= 0 && v < d) {
                    nextIn[i] = firstIn[v];
                    firstIn[v] = i;
                }
            }
        }

        int beam = Math.min(MAX_BEAM, Math.max(k, MIN_BEAM));
        List<List<BeamEntry>> dp = new ArrayList<>(d);
        for (int i = 0; i < d; i++) {
            dp.add(null);
        }
        double[] alpha = new double[d];
        Arrays.fill(alpha, Double.NEGATIVE_INFINITY);

        for (int a : byStart.get(0)) {
            double sc = bosS[a] + unary[a];
            if (Double.isFinite(sc)) {
                List<BeamEntry> row = new ArrayList<>(1);
                row.add(new BeamEntry(sc, -1, -1));
                dp.set(a, row);
                alpha[a] = sc;
            }
        }

        List<FbTrans> fbTrans = new ArrayList<>(useLm ? tFrom.length : d * 2);
        List<BeamEntry> candsBuf = new ArrayList<>();

        for (int pos = 1; pos < n; pos++) {
            List<Integer> ending = byEnd.get(pos);
            List<Integer> starting = byStart.get(pos);
            if (ending.isEmpty() || starting.isEmpty()) {
                continue;
            }
            for (int b : starting) {
                candsBuf.clear();
                if (useLm) {
                    int ti = firstIn[b];
                    while (ti != -1) {
                        int u = tFrom[ti];
                        if (u >= 0 && u < d && inTag[u] != b) {
                            inTag[u] = b;
                            inScore[u] = tScore[ti];
                        }
                        ti = nextIn[ti];
                    }
                }
                for (int a : ending) {
                    List<BeamEntry> prevRow = dp.get(a);
                    if (prevRow == null || prevRow.isEmpty()) {
                        continue;
                    }
                    if (useLm && inTag[a] != b) {
                        continue;
                    }
                    double lmTr = useLm ? inScore[a] : 0.0;
                    double s1Tr = (rank > 0 && left != null && right != null)
                            ? dotDouble(left, a * rank, right, b * rank, rank) * scale
                            : 0.0;
                    double tr = lmTr + pw * s1Tr + unary[b];
                    if (!Double.isFinite(tr)) {
                        continue;
                    }
                    fbTrans.add(new FbTrans(a, b, tr));
                    if (Double.isFinite(alpha[a])) {
                        alpha[b] = logAddExp(alpha[b], alpha[a] + tr);
                    }
                    for (int r = 0; r < prevRow.size(); r++) {
                        candsBuf.add(new BeamEntry(prevRow.get(r).score + tr, a, r));
                    }
                }
                if (!candsBuf.isEmpty()) {
                    candsBuf.sort(BEAM_COMPARATOR);
                    int keep = Math.min(candsBuf.size(), beam);
                    dp.set(b, new ArrayList<>(candsBuf.subList(0, keep)));
                }
            }
        }

        // Exact backward pass in double log-space for fused marginals.
        double logZ = Double.NEGATIVE_INFINITY;
        double[] beta = new double[d];
        Arrays.fill(beta, Double.NEGATIVE_INFINITY);
        for (int a : byEnd.get(n)) {
            if (Double.isFinite(eosS[a])) {
                beta[a] = eosS[a];
                if (Double.isFinite(alpha[a])) {
                    logZ = logAddExp(logZ, alpha[a] + beta[a]);
                }
            }
        }
        for (int i = fbTrans.size() - 1; i >= 0; i--) {
            FbTrans ft = fbTrans.get(i);
            double bb = beta[ft.to];
            if (Double.isFinite(bb)) {
                beta[ft.from] = logAddExp(beta[ft.from], ft.score + bb);
            }
        }
        float[] fusedMarginals = new float[d];
        if (Double.isFinite(logZ)) {
            for (int a = 0; a < d; a++) {
                if (Double.isFinite(alpha[a]) && Double.isFinite(beta[a])) {
                    double m = Math.exp(alpha[a] + beta[a] - logZ);
                    fusedMarginals[a] = (float) Math.max(0.0, Math.min(1.0, m));
                }
            }
        }

        List<FinalEntry> finals = new ArrayList<>();
        for (int a : byEnd.get(n)) {
            if (!Double.isFinite(eosS[a]) || dp.get(a) == null) {
                continue;
            }
            List<BeamEntry> row = dp.get(a);
            for (int r = 0; r < row.size(); r++) {
                finals.add(new FinalEntry(row.get(r).score + eosS[a], a, r));
            }
        }
        finals.sort((x, y) -> Double.compare(y.score, x.score));

        List<FusedCandidate> out = new ArrayList<>(Math.min(k, finals.size()));
        Set<String> seen = new HashSet<>();
        for (FinalEntry f : finals) {
            if (out.size() == k) {
                break;
            }
            int[] path = reconstructPath(dp, f.edge, f.rank);
            String text = pathText(edges, path);
            if (seen.add(text)) {
                out.add(new FusedCandidate(text, f.score, path));
            }
        }
        return new FuseResult(out, fusedMarginals);
    }

    private DagPotentials evalReversePotentials(
            LatticeEdge[] activeEdges, float[] activeAttn, int activeLen, double[] posMap) {
        DagLmPlan.ReversePlan rplan = DagLmPlan.buildReverse(
                vocab, lm.revBos(), activeEdges, activeAttn, activeLen, posMap);
        if (rplan.isEmpty()) {
            return DagPotentials.empty(activeEdges.length);
        }
        float[] rGathered = lm.evalDagReverse(rplan);
        return rplan.reduce(rGathered);
    }

    private FuseResult runFuse(
            PrunedDag dag,
            DagPotentials subPot,
            boolean hasBridge,
            DagLmPlan.BridgePrefix bridge,
            LatticeEdge[] activeEdges,
            int[] subToFull,
            int kFuse) {
        DagPotentials fullPot = hasBridge
                ? liftPotentials(subPot, dag.edges().length, bridge, activeEdges, subToFull)
                : subPot;
        return fuseDagLm(dag, fullPot, config.prunerWeight(), kFuse);
    }

    private static DagPotentials liftPotentials(
            DagPotentials subPot,
            int fullEdgeCount,
            DagLmPlan.BridgePrefix bridge,
            LatticeEdge[] activeEdges,
            int[] subToFull) {
        DagPotentials full = DagPotentials.empty(fullEdgeCount);
        int[] chain = bridge.edgeIndices();
        if (chain.length > 0) {
            full.bos()[chain[0]] = 0.0f;
        }
        List<Integer> tf = new ArrayList<>();
        List<Integer> tt = new ArrayList<>();
        List<Float> ts = new ArrayList<>();
        for (int i = 0; i + 1 < chain.length; i++) {
            tf.add(chain[i]);
            tt.add(chain[i + 1]);
            ts.add(0.0f);
        }
        int lastBridge = chain[chain.length - 1];
        for (int si = 0; si < subToFull.length; si++) {
            int fi = subToFull[si];
            full.unary()[fi] = subPot.unary()[si];
            full.eos()[fi] = subPot.eos()[si];
            if (activeEdges[si].start() == 0 && Float.isFinite(subPot.bos()[si])) {
                tf.add(lastBridge);
                tt.add(fi);
                ts.add(subPot.bos()[si]);
            }
        }
        int[] stf = subPot.transFrom();
        int[] stt = subPot.transTo();
        float[] sts = subPot.transScore();
        for (int i = 0; i < stf.length; i++) {
            tf.add(subToFull[stf[i]]);
            tt.add(subToFull[stt[i]]);
            ts.add(sts[i]);
        }
        int[] outFrom = new int[tf.size()];
        int[] outTo = new int[tt.size()];
        float[] outScore = new float[ts.size()];
        for (int i = 0; i < outFrom.length; i++) {
            outFrom[i] = tf.get(i);
            outTo[i] = tt.get(i);
            outScore[i] = ts.get(i);
        }
        return new DagPotentials(full.bos(), full.unary(), full.eos(), outFrom, outTo, outScore);
    }

    private List<FusedCandidate> runTier3(
            PrunedDag dag,
            String originalContext,
            String effContext,
            String bridgeSurface,
            List<FusedCandidate> biFused,
            float[] fusedMarginals,
            boolean isLong,
            int effMaxFinalists,
            float effFinalistGap,
            float effRw) {
        int capN = Math.min(biFused.size(), Math.max(effMaxFinalists, 2));
        double topScore = biFused.get(0).score();
        int n = 2;
        while (n < capN && (topScore - biFused.get(n).score()) <= effFinalistGap) {
            n++;
        }

        List<FusedCandidate> working = new ArrayList<>(biFused);

        // Long-sentence uncertain-span Cartesian product augmentation (matches lm_plan.rs).
        if (isLong && working.get(0).path().length > 0 && fusedMarginals != null) {
            LatticeEdge[] edges = dag.edges();
            int[] topPath = working.get(0).path();
            List<int[]> spanAlts = new ArrayList<>();
            List<Float> spanAltM = new ArrayList<>();
            for (int pIdx = 0; pIdx < topPath.length; pIdx++) {
                int bestE = topPath[pIdx];
                int bs = edges[bestE].start();
                int be = edges[bestE].end();
                int altE = -1;
                float altM = -1.0f;
                for (int di = 0; di < edges.length; di++) {
                    if (di == bestE) {
                        continue;
                    }
                    if (edges[di].start() == bs && edges[di].end() == be
                            && fusedMarginals[di] >= CARTESIAN_MARGINAL_MIN
                            && fusedMarginals[di] > altM) {
                        altE = di;
                        altM = fusedMarginals[di];
                    }
                }
                if (altE >= 0) {
                    spanAlts.add(new int[]{pIdx, altE});
                    spanAltM.add(altM);
                }
            }
            if (!spanAlts.isEmpty()) {
                List<Integer> orderIdx = new ArrayList<>();
                for (int i = 0; i < spanAlts.size(); i++) {
                    orderIdx.add(i);
                }
                orderIdx.sort((a, b) -> Float.compare(spanAltM.get(b), spanAltM.get(a)));
                int m = Math.min(3, orderIdx.size());
                int maxPool = Math.max(effMaxFinalists, LONG_MAX_FINALISTS);
                Set<String> seen = new HashSet<>();
                for (int i = 0; i < n; i++) {
                    seen.add(working.get(i).text());
                }
                List<FusedCandidate> injected = new ArrayList<>();
                for (int mask = 1; mask < (1 << m); mask++) {
                    if (n + injected.size() >= maxPool) {
                        break;
                    }
                    int[] p = topPath.clone();
                    for (int bit = 0; bit < m; bit++) {
                        if ((mask & (1 << bit)) != 0) {
                            int[] alt = spanAlts.get(orderIdx.get(bit));
                            p[alt[0]] = alt[1];
                        }
                    }
                    String txt = pathText(edges, p);
                    if (seen.add(txt)) {
                        injected.add(new FusedCandidate(txt, topScore - 1.0, p));
                    }
                }
                if (!injected.isEmpty()) {
                    List<FusedCandidate> tail = new ArrayList<>(working.subList(n, working.size()));
                    tail.removeIf(c -> seen.contains(c.text()));
                    working = new ArrayList<>(working.subList(0, n));
                    working.addAll(injected);
                    n = working.size();
                    working.addAll(tail);
                }
            }
        }

        boolean allHaveBridge = !bridgeSurface.isEmpty();
        if (allHaveBridge) {
            for (int i = 0; i < n; i++) {
                if (!working.get(i).text().startsWith(bridgeSurface)) {
                    allHaveBridge = false;
                    break;
                }
            }
        }

        String t3Ctx = allHaveBridge ? effContext : originalContext;
        List<String> texts = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            String t = working.get(i).text();
            texts.add(allHaveBridge ? t.substring(bridgeSurface.length()) : t);
        }

        DagLmPlan.ExactForwardPlan efPlan = DagLmPlan.buildExactForward(vocab, t3Ctx, lm.maxContext(), texts);
        float[] fwdLp = lm.evalExactForward(efPlan);

        float[] revOut = new float[n];
        float[] revCtx = new float[n];
        if (lm.hasReverse() && (effRw != 0.0f || config.rc() != 0.0f)) {
            DagLmPlan.ExactReversePlan erPlan = DagLmPlan.buildExactReverse(
                    vocab, t3Ctx, lm.revMaxContext(), lm.revBos(), texts);
            if (erPlan.seqLen() > 0) {
                float[][] revRes = lm.evalExactReverse(erPlan);
                revOut = revRes[0];
                revCtx = revRes[1];
            }
        }

        double basePrior = working.get(0).score();
        Float exactPrunerWeight = config.exactPrunerWeight();
        List<ScoredIndex> scored = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            double priorTerm;
            if (exactPrunerWeight != null) {
                double epw = exactPrunerWeight;
                priorTerm = (epw == 0.0 || working.get(i).path().length == 0)
                        ? 0.0
                        : epw * crfPathScore(dag, working.get(i).path());
            } else {
                priorTerm = config.priorWeight() * (working.get(i).score() - basePrior);
            }
            double sc = fwdLp[i] + (double) effRw * revOut[i] + (double) config.rc() * revCtx[i] + priorTerm;
            scored.add(new ScoredIndex(i, sc));
        }
        scored.sort((a, b) -> Double.compare(b.score, a.score));

        List<FusedCandidate> out = new ArrayList<>(working.size());
        for (ScoredIndex si : scored) {
            FusedCandidate c = working.get(si.index);
            out.add(new FusedCandidate(c.text(), si.score, c.path()));
        }
        if (working.size() > n) {
            double floor = (out.isEmpty() ? 0.0 : out.get(out.size() - 1).score()) - 1.0;
            for (int off = 0; off < working.size() - n; off++) {
                FusedCandidate rem = working.get(n + off);
                out.add(new FusedCandidate(rem.text(), floor - off * 0.01, rem.path()));
            }
        }
        return out;
    }

    private static List<ConversionCandidate> toConversionCandidates(
            List<FusedCandidate> candidates, int maxCandidates) {
        Map<String, Double> best = new LinkedHashMap<>();
        for (FusedCandidate c : candidates) {
            Double prev = best.get(c.text());
            if (prev == null || c.score() > prev) {
                best.put(c.text(), c.score());
            }
        }
        List<ConversionCandidate> out = new ArrayList<>(Math.min(maxCandidates, best.size()));
        for (Map.Entry<String, Double> entry : best.entrySet()) {
            out.add(new ConversionCandidate(entry.getKey(), entry.getValue().floatValue()));
        }
        out.sort((a, b) -> Float.compare(b.score(), a.score()));
        if (out.size() > maxCandidates) {
            return List.copyOf(out.subList(0, maxCandidates));
        }
        return List.copyOf(out);
    }

    private static int[] reconstructPath(List<List<BeamEntry>> dp, int edge, int rank) {
        List<Integer> rev = new ArrayList<>();
        int a = edge;
        int r = rank;
        while (a >= 0) {
            rev.add(a);
            BeamEntry entry = dp.get(a).get(r);
            a = entry.prevEdge;
            r = entry.prevRank;
        }
        int[] path = new int[rev.size()];
        for (int i = 0; i < path.length; i++) {
            path[i] = rev.get(path.length - 1 - i);
        }
        return path;
    }

    private static String pathText(LatticeEdge[] edges, int[] path) {
        StringBuilder sb = new StringBuilder();
        for (int e : path) {
            sb.append(edges[e].surface());
        }
        return sb.toString();
    }

    private static float edgePhi(PrunedDag dag, int idx) {
        float[] phi = dag.phi();
        if (phi != null && idx < phi.length) {
            return phi[idx];
        }
        return dag.edges()[idx].prunerPhi();
    }

    private static double dotDouble(float[] a, int aOff, float[] b, int bOff, int len) {
        double sum = 0.0;
        for (int i = 0; i < len; i++) {
            sum += (double) a[aOff + i] * (double) b[bOff + i];
        }
        return sum;
    }

    static double logAddExp(double a, double b) {
        if (a == Double.NEGATIVE_INFINITY) {
            return b;
        }
        if (b == Double.NEGATIVE_INFINITY) {
            return a;
        }
        double m = Math.max(a, b);
        return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
    }

    private static final Comparator<BeamEntry> BEAM_COMPARATOR = (x, y) -> {
        int c = Double.compare(y.score, x.score);
        if (c != 0) {
            return c;
        }
        c = Integer.compare(x.prevEdge, y.prevEdge);
        if (c != 0) {
            return c;
        }
        return Integer.compare(x.prevRank, y.prevRank);
    };

    record FusedCandidate(String text, double score, int[] path) {
    }

    record FuseResult(List<FusedCandidate> candidates, float[] marginals) {
    }

    private record BeamEntry(double score, int prevEdge, int prevRank) {
    }

    private record FinalEntry(double score, int edge, int rank) {
    }

    private record FbTrans(int from, int to, double score) {
    }

    private record ScoredIndex(int index, double score) {
    }
}
