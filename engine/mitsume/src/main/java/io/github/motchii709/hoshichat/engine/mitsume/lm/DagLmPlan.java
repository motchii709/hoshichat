package io.github.motchii709.hoshichat.engine.mitsume.lm;

import io.github.motchii709.hoshichat.engine.mitsume.MitsumeVocab;
import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * CharLM DAG-Trie planner, attention mask builder, early-exit/bridge helpers, and exact
 * verification planners, matching {@code mitsume-core/src/lm_plan.rs} and
 * {@code mitsume-core/src/features.rs}.
 */
public final class DagLmPlan {
    // Upstream special token IDs when vocab.json contains only plain character entries.
    public static final int PAD = 0;
    public static final int UNK = 1;
    public static final int BOS = 2;
    public static final int SEP = 3;
    public static final int EOS = 4;
    public static final int SPECIAL_TOKEN_COUNT = 5;

    public static final int MAX_POSITION = 1023;
    public static final float MIN_ATTN_MARGINAL = 1e-4f;
    public static final double MIN_POS_MARGINAL = 1e-6;
    public static final float EARLY_EXIT_MARGINAL = 0.992f;

    private DagLmPlan() {
    }

    /**
     * Bridges {@link MitsumeVocab} to upstream CharLM token IDs.
     *
     * <p>Real {@code mitsume-v1} {@code vocab.json} files contain no special tokens, so upstream
     * reserves {@code PAD=0, UNK=1, BOS=2, SEP=3, EOS=4} and shifts characters by {@code +5}.
     * Synthetic test vocabularies that explicitly define special tokens keep their own IDs.
     */
    public static final class VocabAdapter {
        private final MitsumeVocab vocab;
        private final boolean shifted;
        private final int padId;
        private final int unkId;
        private final int bosId;
        private final int sepId;
        private final int eosId;
        private final int outputVocabSize;

        public VocabAdapter(MitsumeVocab vocab) {
            this.vocab = Objects.requireNonNull(vocab, "vocab");
            boolean hasEmbeddedSpecials = vocab.bosId() != MitsumeVocab.NO_TOKEN
                    || vocab.eosId() != MitsumeVocab.NO_TOKEN
                    || vocab.padId() != MitsumeVocab.NO_TOKEN
                    || vocab.unkId() != MitsumeVocab.NO_TOKEN;
            if (!hasEmbeddedSpecials) {
                this.shifted = true;
                this.padId = PAD;
                this.unkId = UNK;
                this.bosId = BOS;
                this.sepId = SEP;
                this.eosId = EOS;
                this.outputVocabSize = vocab.size() + SPECIAL_TOKEN_COUNT;
            } else {
                this.shifted = false;
                this.padId = vocab.padId() >= 0 ? vocab.padId() : PAD;
                this.unkId = vocab.unkId() >= 0 ? vocab.unkId() : UNK;
                this.bosId = vocab.bosId() >= 0 ? vocab.bosId() : BOS;
                int sep = vocab.idOfOrDefault("<sep>", MitsumeVocab.NO_TOKEN);
                if (sep < 0) {
                    sep = vocab.idOfOrDefault("[SEP]", MitsumeVocab.NO_TOKEN);
                }
                if (sep < 0) {
                    sep = vocab.idOfOrDefault("SEP", MitsumeVocab.NO_TOKEN);
                }
                this.sepId = sep >= 0 ? sep : this.bosId;
                this.eosId = vocab.eosId() >= 0 ? vocab.eosId() : EOS;
                this.outputVocabSize = vocab.size();
            }
        }

        public int padId() {
            return padId;
        }

        public int unkId() {
            return unkId;
        }

        public int bosId() {
            return bosId;
        }

        public int sepId() {
            return sepId;
        }

        public int eosId() {
            return eosId;
        }

        public int outputVocabSize() {
            return outputVocabSize;
        }

        public int resolveRevBos(Integer configuredRevBos) {
            if (configuredRevBos != null) {
                return configuredRevBos;
            }
            if (vocab.revBosId() >= 0) {
                return vocab.revBosId();
            }
            return bosId;
        }

        public int tokenId(int codePoint) {
            String s = new String(Character.toChars(codePoint));
            int raw = vocab.idOfOrDefault(s, MitsumeVocab.NO_TOKEN);
            if (raw < 0) {
                return unkId;
            }
            return shifted ? raw + SPECIAL_TOKEN_COUNT : raw;
        }

        public int[] encode(String text) {
            int count = text.codePointCount(0, text.length());
            int[] ids = new int[count];
            int pos = 0;
            for (int i = 0; i < count; i++) {
                int cp = text.codePointAt(pos);
                pos += Character.charCount(cp);
                ids[i] = tokenId(cp);
            }
            return ids;
        }
    }

    /** Longest unanimous leading single-path prefix promoted into effective left context. */
    public record BridgePrefix(int cutPos, String surface, int[] edgeIndices) {
        public static final BridgePrefix NONE = new BridgePrefix(0, "", new int[0]);

        public boolean isEmpty() {
            return cutPos <= 0;
        }
    }

    /** Returns the trailing {@code maxChars} Unicode code points of {@code context}. */
    public static String tailContext(String context, int maxChars) {
        if (maxChars <= 0 || context == null || context.isEmpty()) {
            return "";
        }
        int total = context.codePointCount(0, context.length());
        if (total <= maxChars) {
            return context;
        }
        int startIndex = context.offsetByCodePoints(0, total - maxChars);
        return context.substring(startIndex);
    }

    /** Encodes {@code [<bos>] + tail(context, maxContext) + [<sep>]}. */
    public static int[] encodeForwardPrefix(MitsumeVocab vocab, String context, int maxContext) {
        return encodeForwardPrefix(new VocabAdapter(vocab), context, maxContext);
    }

    public static int[] encodeForwardPrefix(VocabAdapter vocab, String context, int maxContext) {
        String slice = tailContext(context, maxContext);
        int[] ctxIds = vocab.encode(slice);
        int[] prefix = new int[ctxIds.length + 2];
        prefix[0] = vocab.bosId();
        System.arraycopy(ctxIds, 0, prefix, 1, ctxIds.length);
        prefix[prefix.length - 1] = vocab.sepId();
        return prefix;
    }

    /**
     * Early-exit check matching {@code mitsume-core/src/lm_plan.rs::can_early_exit}.
     * Skips CharLM when the DAG has only one outgoing edge per position, or a full-span path of
     * {@code attnMarginal >= 0.992} with no competing Kanji/ASCII-alphanumeric edges.
     */
    public static boolean canEarlyExit(LatticeEdge[] edges, float[] attnMarginals, int latticeLen) {
        if (edges == null || edges.length == 0 || latticeLen <= 0) {
            return true;
        }
        int[] outCounts = new int[latticeLen];
        boolean singlePath = true;
        for (LatticeEdge e : edges) {
            int s = e.start();
            if (s >= 0 && s < latticeLen) {
                outCounts[s]++;
                if (outCounts[s] > 1) {
                    singlePath = false;
                    break;
                }
            }
        }
        if (singlePath) {
            return true;
        }
        boolean[] reach = new boolean[latticeLen + 1];
        reach[0] = true;
        boolean hasCompetingContent = false;
        for (int i = 0; i < edges.length; i++) {
            LatticeEdge e = edges[i];
            float m = attnMarginals != null && i < attnMarginals.length ? attnMarginals[i] : 1.0f;
            if (m >= EARLY_EXIT_MARGINAL) {
                if (e.start() >= 0 && e.end() <= latticeLen && reach[e.start()]) {
                    reach[e.end()] = true;
                }
            } else if (hasContentChar(e.surface())) {
                hasCompetingContent = true;
            }
        }
        return reach[latticeLen] && !hasCompetingContent;
    }

    private static boolean hasContentChar(String surface) {
        if (surface == null) {
            return false;
        }
        for (int i = 0; i < surface.length(); ) {
            int cp = surface.codePointAt(i);
            i += Character.charCount(cp);
            if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x30 && cp < 0x80)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Finds the longest leading prefix {@code [0, cutPos)} covered strictly by one unique edge chain,
     * leaving at least one active span in the remaining DAG.
     */
    public static BridgePrefix findUnanimousBridgePrefix(LatticeEdge[] edges, int latticeLen) {
        if (edges == null || edges.length == 0 || latticeLen <= 1) {
            return BridgePrefix.NONE;
        }
        int[] cover = new int[latticeLen];
        int[] byStart = new int[latticeLen];
        Arrays.fill(byStart, -1);
        for (int i = 0; i < edges.length; i++) {
            LatticeEdge e = edges[i];
            if (e.start() >= 0 && e.start() < e.end() && e.end() <= latticeLen) {
                byStart[e.start()] = i;
                for (int p = e.start(); p < e.end(); p++) {
                    cover[p]++;
                }
            }
        }
        int pos = 0;
        StringBuilder surface = new StringBuilder();
        List<Integer> chain = new ArrayList<>();
        while (pos < latticeLen) {
            int ei = byStart[pos];
            if (ei < 0) {
                break;
            }
            LatticeEdge e = edges[ei];
            if (e.end() >= latticeLen) {
                break;
            }
            boolean unique = true;
            for (int p = e.start(); p < e.end(); p++) {
                if (cover[p] != 1) {
                    unique = false;
                    break;
                }
            }
            if (!unique) {
                break;
            }
            surface.append(e.surface());
            chain.add(ei);
            pos = e.end();
        }
        if (pos == 0) {
            return BridgePrefix.NONE;
        }
        int[] indices = new int[chain.size()];
        for (int i = 0; i < chain.size(); i++) {
            indices[i] = chain.get(i);
        }
        return new BridgePrefix(pos, surface.toString(), indices);
    }

    /**
     * Computes expected surface character position at each lattice index {@code 0..latticeLen}
     * weighted by sharp ({@code T_attn = 1.0}) attention marginals.
     */
    public static double[] expectedPositions(LatticeEdge[] edges, float[] attnMarginals, int latticeLen) {
        double[] posMap = new double[latticeLen + 1];
        if (edges == null || latticeLen <= 0) {
            return posMap;
        }
        double[] wSum = new double[latticeLen + 1];
        double[] acc = new double[latticeLen + 1];
        // Group starts by end to preserve topological propagation order.
        List<List<int[]>> byEnd = new ArrayList<>(latticeLen + 1);
        List<List<Double>> byEndW = new ArrayList<>(latticeLen + 1);
        for (int p = 0; p <= latticeLen; p++) {
            byEnd.add(new ArrayList<>());
            byEndW.add(new ArrayList<>());
        }
        for (int i = 0; i < edges.length; i++) {
            LatticeEdge e = edges[i];
            if (e.end() > e.start() && e.start() >= 0 && e.end() <= latticeLen) {
                int surfLen = e.surface().codePointCount(0, e.surface().length());
                double w = Math.max(attnMarginals != null && i < attnMarginals.length ? attnMarginals[i] : 1.0,
                        MIN_POS_MARGINAL);
                byEnd.get(e.end()).add(new int[]{e.start(), surfLen});
                byEndW.get(e.end()).add(w);
            }
        }
        for (int p = 1; p <= latticeLen; p++) {
            List<int[]> incoming = byEnd.get(p);
            if (!incoming.isEmpty()) {
                List<Double> ws = byEndW.get(p);
                for (int j = 0; j < incoming.size(); j++) {
                    int[] info = incoming.get(j);
                    double w = ws.get(j);
                    wSum[p] += w;
                    acc[p] += (posMap[info[0]] + info[1]) * w;
                }
                posMap[p] = acc[p] / wSum[p];
            } else {
                posMap[p] = posMap[p - 1] + 1.0;
            }
        }
        return posMap;
    }

    /** Builds a 1-pass Forward DAG-CharLM execution plan. */
    public static ForwardPlan buildForward(
            MitsumeVocab vocab,
            String context,
            int maxContext,
            LatticeEdge[] edges,
            float[] attnMarginals,
            int latticeLen,
            double[] posMap) {
        return buildForward(new VocabAdapter(vocab), context, maxContext, edges, attnMarginals, latticeLen, posMap);
    }

    public static ForwardPlan buildForward(
            VocabAdapter vocab,
            String context,
            int maxContext,
            LatticeEdge[] edges,
            float[] attnMarginals,
            int latticeLen,
            double[] posMap) {
        Objects.requireNonNull(vocab, "vocab");
        Objects.requireNonNull(edges, "edges");
        int[] prefixIds = encodeForwardPrefix(vocab, context, maxContext);
        int pLen = prefixIds.length;
        int eCount = edges.length;
        if (eCount == 0 || latticeLen <= 0) {
            int[] bosIdx = new int[eCount];
            int[] eosIdx = new int[eCount];
            Arrays.fill(bosIdx, -1);
            Arrays.fill(eosIdx, -1);
            return new ForwardPlan(prefixIds, new int[0], new int[0], 0, 0, new float[0],
                    new int[0], new int[0], eCount, bosIdx, eosIdx, new int[eCount], new int[eCount],
                    new int[0], new int[0], new int[0]);
        }

        IntList dagToks = new IntList(eCount * 2);
        IntList dagPos = new IntList(eCount * 2);
        IntList nodeStart = new IntList(eCount * 2);
        IntList nodeParent = new IntList(eCount * 2);
        List<TrieOwners> nodeOwners = new ArrayList<>(eCount * 2);
        Map<TrieKey, Integer> trieMap = new HashMap<>(eCount * 4);
        int[][] edgeNodes = new int[eCount][];
        List<List<Integer>> byStart = new ArrayList<>(latticeLen + 1);
        for (int p = 0; p <= latticeLen; p++) {
            byStart.add(new ArrayList<>());
        }

        for (int i = 0; i < eCount; i++) {
            LatticeEdge edge = edges[i];
            if (edge.start() >= 0 && edge.start() <= latticeLen) {
                byStart.get(edge.start()).add(i);
            }
            String surface = edge.surface();
            if (surface == null || surface.isEmpty()) {
                edgeNodes[i] = new int[0];
                continue;
            }
            float rawM = attnMarginals != null && i < attnMarginals.length ? attnMarginals[i] : 1.0f;
            float cm = Math.max(rawM, MIN_ATTN_MARGINAL);
            float logCm = (float) Math.log(cm);
            int clampedStart = Math.max(0, Math.min(edge.start(), latticeLen));
            int basePos = pLen + (int) Math.round(posMap[clampedStart]);
            int cpCount = surface.codePointCount(0, surface.length());
            int[] nodes = new int[cpCount];
            int parent = -1;
            int offset = 0;
            for (int a = 0; a < cpCount; a++) {
                int cp = surface.codePointAt(offset);
                offset += Character.charCount(cp);
                int tok = vocab.tokenId(cp);
                TrieKey key = new TrieKey(edge.start(), parent, tok);
                Integer existing = trieMap.get(key);
                int node;
                if (existing != null) {
                    node = existing;
                } else {
                    node = dagToks.size();
                    trieMap.put(key, node);
                    dagToks.add(tok);
                    dagPos.add(Math.min(basePos + a, MAX_POSITION));
                    nodeStart.add(edge.start());
                    nodeParent.add(parent);
                    nodeOwners.add(new TrieOwners());
                }
                nodeOwners.get(node).add(edge.end(), cm, logCm);
                nodes[a] = node;
                parent = node;
            }
            edgeNodes[i] = nodes;
        }

        int mLen = dagToks.size();
        if (mLen == 0) {
            int[] bosIdx = new int[eCount];
            int[] eosIdx = new int[eCount];
            Arrays.fill(bosIdx, -1);
            Arrays.fill(eosIdx, -1);
            return new ForwardPlan(prefixIds, new int[0], new int[0], 0, 0, new float[0],
                    new int[0], new int[0], eCount, bosIdx, eosIdx, new int[eCount], new int[eCount],
                    new int[0], new int[0], new int[0]);
        }

        int tLen = pLen + mLen;
        float[] mask = new float[tLen * tLen];
        Arrays.fill(mask, Float.NEGATIVE_INFINITY);
        // Causal mask over prefix tokens [0..pLen)
        for (int p = 0; p < pLen; p++) {
            int rowOff = p * tLen;
            for (int k = 0; k <= p; k++) {
                mask[rowOff + k] = 0.0f;
            }
        }
        // Every DAG token attends unconditionally to the full prefix [0..pLen)
        for (int r = pLen; r < tLen; r++) {
            int rowOff = r * tLen;
            for (int p = 0; p < pLen; p++) {
                mask[rowOff + p] = 0.0f;
            }
        }
        // Within DAG: ancestor chain has bias 0; predecessor edges have log(sum visible attnMarginals)
        List<List<Integer>> nodesByStart = new ArrayList<>(latticeLen + 1);
        for (int p = 0; p <= latticeLen; p++) {
            nodesByStart.add(new ArrayList<>());
        }
        for (int q = 0; q < mLen; q++) {
            int ts = nodeStart.get(q);
            if (ts >= 0 && ts <= latticeLen) {
                nodesByStart.get(ts).add(q);
            }
            int rowOff = (pLen + q) * tLen;
            int cur = q;
            while (cur >= 0) {
                mask[rowOff + pLen + cur] = 0.0f;
                cur = nodeParent.get(cur);
            }
        }
        for (int ts = 0; ts <= latticeLen; ts++) {
            List<Integer> qs = nodesByStart.get(ts);
            if (qs.isEmpty()) {
                continue;
            }
            final int boundaryTs = ts;
            for (int k = 0; k < mLen; k++) {
                Float bias = nodeOwners.get(k).bias(boundaryTs, true);
                if (bias != null) {
                    float b = bias;
                    for (int q : qs) {
                        mask[(pLen + q) * tLen + pLen + k] = b;
                    }
                }
            }
        }

        // Bridge-edge & unique-boundary query skipping (constant offsets cancel across paths)
        int[] cover = new int[latticeLen];
        int[] inDeg = new int[latticeLen + 1];
        int[] outDeg = new int[latticeLen + 1];
        for (LatticeEdge e : edges) {
            if (e.start() >= 0 && e.end() > e.start() && e.end() <= latticeLen) {
                for (int p = e.start(); p < e.end(); p++) {
                    cover[p]++;
                }
                outDeg[e.start()]++;
                inDeg[e.end()]++;
            }
        }
        boolean[] isBridge = new boolean[eCount];
        for (int i = 0; i < eCount; i++) {
            LatticeEdge e = edges[i];
            if (e.start() >= 0 && e.end() > e.start() && e.end() <= latticeLen) {
                boolean b = true;
                for (int p = e.start(); p < e.end(); p++) {
                    if (cover[p] != 1) {
                        b = false;
                        break;
                    }
                }
                isBridge[i] = b;
            }
        }

        IntList qRows = new IntList(eCount * 2);
        IntList qToks = new IntList(eCount * 2);
        int[] bosIdx = new int[eCount];
        int[] eosIdx = new int[eCount];
        Arrays.fill(bosIdx, -1);
        Arrays.fill(eosIdx, -1);
        int[] unaryStart = new int[eCount];
        int[] unaryCount = new int[eCount];
        IntList transFrom = new IntList(eCount * 2);
        IntList transTo = new IntList(eCount * 2);
        IntList transIdx = new IntList(eCount * 2);

        for (int i = 0; i < eCount; i++) {
            int[] nodes = edgeNodes[i];
            if (nodes.length == 0) {
                continue;
            }
            LatticeEdge e = edges[i];
            if (e.start() == 0) {
                if (outDeg[0] > 1) {
                    bosIdx[i] = qRows.size();
                    qRows.add(pLen - 1); // last prefix row (<sep>)
                    qToks.add(dagToks.get(nodes[0]));
                } else {
                    bosIdx[i] = -2;
                }
            }
            if (nodes.length > 1 && !isBridge[i]) {
                unaryStart[i] = qRows.size();
                unaryCount[i] = nodes.length - 1;
                for (int a = 1; a < nodes.length; a++) {
                    qRows.add(pLen + nodes[a - 1]);
                    qToks.add(dagToks.get(nodes[a]));
                }
            }
            if (e.end() == latticeLen) {
                if (inDeg[latticeLen] > 1) {
                    eosIdx[i] = qRows.size();
                    qRows.add(pLen + nodes[nodes.length - 1]);
                    qToks.add(vocab.eosId());
                } else {
                    eosIdx[i] = -2;
                }
            }
        }
        for (int i = 0; i < eCount; i++) {
            int[] nodes = edgeNodes[i];
            LatticeEdge e = edges[i];
            if (nodes.length == 0 || e.end() < 0 || e.end() > latticeLen) {
                continue;
            }
            int lastRow = pLen + nodes[nodes.length - 1];
            for (int j : byStart.get(e.end())) {
                int[] nodesJ = edgeNodes[j];
                if (nodesJ.length > 0) {
                    transFrom.add(i);
                    transTo.add(j);
                    if (isBridge[i] && isBridge[j]) {
                        transIdx.add(-1);
                    } else {
                        transIdx.add(qRows.size());
                        qRows.add(lastRow);
                        qToks.add(dagToks.get(nodesJ[0]));
                    }
                }
            }
        }

        return new ForwardPlan(
                prefixIds,
                dagToks.toArray(),
                dagPos.toArray(),
                tLen,
                tLen,
                mask,
                qRows.toArray(),
                qToks.toArray(),
                eCount,
                bosIdx,
                eosIdx,
                unaryStart,
                unaryCount,
                transFrom.toArray(),
                transTo.toArray(),
                transIdx.toArray());
    }

    /** Builds a 1-pass Reverse DAG-CharLM execution plan. */
    public static ReversePlan buildReverse(
            MitsumeVocab vocab,
            int revBos,
            LatticeEdge[] edges,
            float[] attnMarginals,
            int latticeLen,
            double[] posMap) {
        return buildReverse(new VocabAdapter(vocab), revBos, edges, attnMarginals, latticeLen, posMap);
    }

    public static ReversePlan buildReverse(
            VocabAdapter vocab,
            int revBos,
            LatticeEdge[] edges,
            float[] attnMarginals,
            int latticeLen,
            double[] posMap) {
        Objects.requireNonNull(vocab, "vocab");
        Objects.requireNonNull(edges, "edges");
        int eCount = edges.length;
        if (eCount == 0 || latticeLen <= 0) {
            int[] bosIdx = new int[eCount];
            int[] eosIdx = new int[eCount];
            Arrays.fill(bosIdx, -1);
            Arrays.fill(eosIdx, -1);
            return new ReversePlan(new int[0], new int[0], new float[0],
                    new int[0], new int[0], eCount, bosIdx, eosIdx,
                    new int[eCount], new int[eCount], new int[0], new int[0], new int[0]);
        }

        double totalLen = posMap[latticeLen];
        IntList toks = new IntList(eCount * 2 + 1);
        IntList pos = new IntList(eCount * 2 + 1);
        IntList nodeEnd = new IntList(eCount * 2 + 1);
        IntList nodeParent = new IntList(eCount * 2 + 1);
        List<TrieOwners> nodeOwners = new ArrayList<>(eCount * 2 + 1);
        toks.add(revBos);
        pos.add(0);
        nodeEnd.add(-1);
        nodeParent.add(-1);
        nodeOwners.add(new TrieOwners());

        Map<TrieKey, Integer> trieMap = new HashMap<>(eCount * 4);
        int[][] edgeNodes = new int[eCount][];
        List<List<Integer>> byStart = new ArrayList<>(latticeLen + 1);
        for (int p = 0; p <= latticeLen; p++) {
            byStart.add(new ArrayList<>());
        }

        for (int i = 0; i < eCount; i++) {
            LatticeEdge edge = edges[i];
            if (edge.start() >= 0 && edge.start() <= latticeLen) {
                byStart.get(edge.start()).add(i);
            }
            String surface = edge.surface();
            if (surface == null || surface.isEmpty()) {
                edgeNodes[i] = new int[0];
                continue;
            }
            float rawM = attnMarginals != null && i < attnMarginals.length ? attnMarginals[i] : 1.0f;
            float cm = Math.max(rawM, MIN_ATTN_MARGINAL);
            float logCm = (float) Math.log(cm);
            int clampedEnd = Math.max(0, Math.min(edge.end(), latticeLen));
            int basePos = 1 + (int) Math.round(Math.max(0.0, totalLen - posMap[clampedEnd]));

            int[] cps = surface.codePoints().toArray();
            int[] nodes = new int[cps.length];
            int parent = 0; // root is revBos
            for (int a = 0; a < cps.length; a++) {
                int tok = vocab.tokenId(cps[cps.length - 1 - a]);
                TrieKey key = new TrieKey(edge.end(), parent, tok);
                Integer existing = trieMap.get(key);
                int node;
                if (existing != null) {
                    node = existing;
                } else {
                    node = toks.size();
                    trieMap.put(key, node);
                    toks.add(tok);
                    pos.add(Math.min(basePos + a, MAX_POSITION));
                    nodeEnd.add(edge.end());
                    nodeParent.add(parent);
                    nodeOwners.add(new TrieOwners());
                }
                nodeOwners.get(node).add(edge.start(), cm, logCm);
                nodes[a] = node;
                parent = node;
            }
            edgeNodes[i] = nodes;
        }

        int tLen = toks.size();
        if (tLen <= 1) {
            int[] bosIdx = new int[eCount];
            int[] eosIdx = new int[eCount];
            Arrays.fill(bosIdx, -1);
            Arrays.fill(eosIdx, -1);
            return new ReversePlan(toks.toArray(), pos.toArray(), new float[0],
                    new int[0], new int[0], eCount, bosIdx, eosIdx,
                    new int[eCount], new int[eCount], new int[0], new int[0], new int[0]);
        }

        float[] mask = new float[tLen * tLen];
        Arrays.fill(mask, Float.NEGATIVE_INFINITY);
        for (int r = 0; r < tLen; r++) {
            mask[r * tLen] = 0.0f; // revBos column
        }
        List<List<Integer>> nodesByEnd = new ArrayList<>(latticeLen + 1);
        for (int p = 0; p <= latticeLen; p++) {
            nodesByEnd.add(new ArrayList<>());
        }
        for (int q = 1; q < tLen; q++) {
            int te = nodeEnd.get(q);
            if (te >= 0 && te <= latticeLen) {
                nodesByEnd.get(te).add(q);
            }
            int rowOff = q * tLen;
            int cur = q;
            while (cur > 0) {
                mask[rowOff + cur] = 0.0f;
                cur = nodeParent.get(cur);
            }
        }
        for (int te = 0; te <= latticeLen; te++) {
            List<Integer> qs = nodesByEnd.get(te);
            if (qs.isEmpty()) {
                continue;
            }
            final int boundaryTe = te;
            for (int k = 1; k < tLen; k++) {
                Float bias = nodeOwners.get(k).bias(boundaryTe, false);
                if (bias != null) {
                    float b = bias;
                    for (int q : qs) {
                        mask[q * tLen + k] = b;
                    }
                }
            }
        }

        IntList qRows = new IntList(eCount * 2);
        IntList qToks = new IntList(eCount * 2);
        int[] bosIdx = new int[eCount];
        int[] eosIdx = new int[eCount];
        Arrays.fill(bosIdx, -1);
        Arrays.fill(eosIdx, -1);
        int[] unaryStart = new int[eCount];
        int[] unaryCount = new int[eCount];
        IntList transFrom = new IntList(eCount * 2);
        IntList transTo = new IntList(eCount * 2);
        IntList transIdx = new IntList(eCount * 2);

        for (int i = 0; i < eCount; i++) {
            int[] nodes = edgeNodes[i];
            if (nodes.length == 0) {
                continue;
            }
            LatticeEdge e = edges[i];
            if (e.end() == latticeLen) {
                eosIdx[i] = qRows.size();
                qRows.add(0);
                qToks.add(toks.get(nodes[0]));
            }
            if (nodes.length > 1) {
                unaryStart[i] = qRows.size();
                unaryCount[i] = nodes.length - 1;
                for (int a = 1; a < nodes.length; a++) {
                    qRows.add(nodes[a - 1]);
                    qToks.add(toks.get(nodes[a]));
                }
            }
            if (e.start() == 0) {
                bosIdx[i] = qRows.size();
                qRows.add(nodes[nodes.length - 1]);
                qToks.add(vocab.sepId());
            }
        }
        for (int i = 0; i < eCount; i++) {
            int[] nodes = edgeNodes[i];
            LatticeEdge e = edges[i];
            if (nodes.length == 0 || e.end() < 0 || e.end() > latticeLen) {
                continue;
            }
            int targetTok = toks.get(nodes[0]);
            for (int j : byStart.get(e.end())) {
                int[] nodesJ = edgeNodes[j];
                if (nodesJ.length > 0) {
                    transFrom.add(i);
                    transTo.add(j);
                    transIdx.add(qRows.size());
                    qRows.add(nodesJ[nodesJ.length - 1]);
                    qToks.add(targetTok);
                }
            }
        }

        return new ReversePlan(
                toks.toArray(),
                pos.toArray(),
                mask,
                qRows.toArray(),
                qToks.toArray(),
                eCount,
                bosIdx,
                eosIdx,
                unaryStart,
                unaryCount,
                transFrom.toArray(),
                transTo.toArray(),
                transIdx.toArray());
    }

    /** Builds a batched exact forward verification plan: {@code log p(cand <eos> | <bos> context <sep>)}. */
    public static ExactForwardPlan buildExactForward(
            MitsumeVocab vocab,
            String context,
            int maxContext,
            List<String> candidates) {
        return buildExactForward(new VocabAdapter(vocab), context, maxContext, candidates);
    }

    public static ExactForwardPlan buildExactForward(
            VocabAdapter vocab,
            String context,
            int maxContext,
            List<String> candidates) {
        Objects.requireNonNull(vocab, "vocab");
        Objects.requireNonNull(candidates, "candidates");
        int[] prefixIds = encodeForwardPrefix(vocab, context, maxContext);
        int nCands = candidates.size();
        int maxC = 0;
        int[][] encoded = new int[nCands][];
        for (int r = 0; r < nCands; r++) {
            encoded[r] = vocab.encode(candidates.get(r));
            maxC = Math.max(maxC, encoded[r].length + 1);
        }
        int[] targets = new int[nCands * maxC];
        Arrays.fill(targets, vocab.padId());
        float[] keep = new float[nCands * maxC];
        for (int r = 0; r < nCands; r++) {
            int rowOff = r * maxC;
            int[] ids = encoded[r];
            for (int t = 0; t < ids.length; t++) {
                targets[rowOff + t] = ids[t];
                keep[rowOff + t] = 1.0f;
            }
            targets[rowOff + ids.length] = vocab.eosId();
            keep[rowOff + ids.length] = 1.0f;
        }
        return new ExactForwardPlan(prefixIds, nCands, maxC, targets, keep);
    }

    /**
     * Builds a batched exact reverse + Bayesian context likelihood plan:
     * {@code [revBos] + rev(cand) + [<sep>] (+ rev(ctx) + [<eos>])}.
     */
    public static ExactReversePlan buildExactReverse(
            MitsumeVocab vocab,
            String context,
            int revMaxContext,
            int revBos,
            List<String> candidates) {
        return buildExactReverse(new VocabAdapter(vocab), context, revMaxContext, revBos, candidates);
    }

    public static ExactReversePlan buildExactReverse(
            VocabAdapter vocab,
            String context,
            int revMaxContext,
            int revBos,
            List<String> candidates) {
        Objects.requireNonNull(vocab, "vocab");
        Objects.requireNonNull(candidates, "candidates");
        int[] ctxRev;
        if (revMaxContext > 0 && context != null && !context.isEmpty()) {
            int[] ctxFwd = vocab.encode(tailContext(context, revMaxContext));
            ctxRev = new int[ctxFwd.length];
            for (int i = 0; i < ctxFwd.length; i++) {
                ctxRev[i] = ctxFwd[ctxFwd.length - 1 - i];
            }
        } else {
            ctxRev = new int[0];
        }
        int nCands = candidates.size();
        int ctxLen = ctxRev.length == 0 ? 0 : ctxRev.length + 1;
        int[][] encoded = new int[nCands][];
        int seqLen = 0;
        for (int r = 0; r < nCands; r++) {
            encoded[r] = vocab.encode(candidates.get(r));
            seqLen = Math.max(seqLen, encoded[r].length + 1 + ctxLen);
        }
        int[] inputs = new int[nCands * seqLen];
        int[] targets = new int[nCands * seqLen];
        Arrays.fill(inputs, vocab.padId());
        Arrays.fill(targets, vocab.padId());
        float[] outMask = new float[nCands * seqLen];
        float[] ctxMask = new float[nCands * seqLen];

        for (int r = 0; r < nCands; r++) {
            int start = r * seqLen;
            int end = start;
            int[] ids = encoded[r];
            for (int i = ids.length - 1; i >= 0; i--) {
                targets[end++] = ids[i];
            }
            targets[end++] = vocab.sepId();
            Arrays.fill(outMask, start, end, 1.0f);
            if (ctxLen > 0) {
                System.arraycopy(ctxRev, 0, targets, end, ctxRev.length);
                targets[end + ctxRev.length] = vocab.eosId();
                Arrays.fill(ctxMask, end, end + ctxLen, 1.0f);
                end += ctxLen;
            }
            inputs[start] = revBos;
            if (end - start > 1) {
                System.arraycopy(targets, start, inputs, start + 1, end - start - 1);
            }
        }
        return new ExactReversePlan(nCands, seqLen, inputs, targets, outMask, ctxMask);
    }

    /** Execution plan for 1-pass Forward DAG-CharLM scoring. */
    public static final class ForwardPlan {
        private final int[] prefixIds;
        private final int[] dagToks;
        private final int[] dagPos;
        private final int maskRows;
        private final int maskCols;
        private final float[] mask;
        private final int[] qRows;
        private final int[] qToks;
        private final int edgeCount;
        private final int[] bosIdx;
        private final int[] eosIdx;
        private final int[] unaryStart;
        private final int[] unaryCount;
        private final int[] transFrom;
        private final int[] transTo;
        private final int[] transIdx;

        ForwardPlan(
                int[] prefixIds,
                int[] dagToks,
                int[] dagPos,
                int maskRows,
                int maskCols,
                float[] mask,
                int[] qRows,
                int[] qToks,
                int edgeCount,
                int[] bosIdx,
                int[] eosIdx,
                int[] unaryStart,
                int[] unaryCount,
                int[] transFrom,
                int[] transTo,
                int[] transIdx) {
            this.prefixIds = prefixIds;
            this.dagToks = dagToks;
            this.dagPos = dagPos;
            this.maskRows = maskRows;
            this.maskCols = maskCols;
            this.mask = mask;
            this.qRows = qRows;
            this.qToks = qToks;
            this.edgeCount = edgeCount;
            this.bosIdx = bosIdx;
            this.eosIdx = eosIdx;
            this.unaryStart = unaryStart;
            this.unaryCount = unaryCount;
            this.transFrom = transFrom;
            this.transTo = transTo;
            this.transIdx = transIdx;
        }

        public int[] prefixIds() {
            return prefixIds;
        }

        public int[] dagToks() {
            return dagToks;
        }

        public int[] dagPos() {
            return dagPos;
        }

        public int maskRows() {
            return maskRows;
        }

        public int maskCols() {
            return maskCols;
        }

        public float[] mask() {
            return mask;
        }

        public int[] qRows() {
            return qRows;
        }

        public int[] qToks() {
            return qToks;
        }

        public boolean isEmpty() {
            return dagToks.length == 0;
        }

        /** Scatters gathered query log-probs into per-edge {@link DagPotentials}. */
        public DagPotentials reduce(float[] gathered) {
            float[] bos = new float[edgeCount];
            float[] unary = new float[edgeCount];
            float[] eos = new float[edgeCount];
            Arrays.fill(bos, Float.NEGATIVE_INFINITY);
            Arrays.fill(eos, Float.NEGATIVE_INFINITY);
            for (int i = 0; i < edgeCount; i++) {
                if (bosIdx[i] >= 0) {
                    bos[i] = gathered[bosIdx[i]];
                } else if (bosIdx[i] == -2) {
                    bos[i] = 0.0f;
                }
                if (eosIdx[i] >= 0) {
                    eos[i] = gathered[eosIdx[i]];
                } else if (eosIdx[i] == -2) {
                    eos[i] = 0.0f;
                }
                int cnt = unaryCount[i];
                if (cnt > 0) {
                    int st = unaryStart[i];
                    float sum = 0.0f;
                    for (int k = 0; k < cnt; k++) {
                        sum += gathered[st + k];
                    }
                    unary[i] = sum;
                }
            }
            float[] transScore = new float[transIdx.length];
            for (int i = 0; i < transIdx.length; i++) {
                int qi = transIdx[i];
                if (qi >= 0) {
                    transScore[i] = gathered[qi];
                }
            }
            return new DagPotentials(bos, unary, eos, transFrom.clone(), transTo.clone(), transScore);
        }
    }

    /** Execution plan for 1-pass Reverse DAG-CharLM scoring. */
    public static final class ReversePlan {
        private final int[] toks;
        private final int[] pos;
        private final float[] mask;
        private final int[] qRows;
        private final int[] qToks;
        private final int edgeCount;
        private final int[] bosIdx;
        private final int[] eosIdx;
        private final int[] unaryStart;
        private final int[] unaryCount;
        private final int[] transFrom;
        private final int[] transTo;
        private final int[] transIdx;

        ReversePlan(
                int[] toks,
                int[] pos,
                float[] mask,
                int[] qRows,
                int[] qToks,
                int edgeCount,
                int[] bosIdx,
                int[] eosIdx,
                int[] unaryStart,
                int[] unaryCount,
                int[] transFrom,
                int[] transTo,
                int[] transIdx) {
            this.toks = toks;
            this.pos = pos;
            this.mask = mask;
            this.qRows = qRows;
            this.qToks = qToks;
            this.edgeCount = edgeCount;
            this.bosIdx = bosIdx;
            this.eosIdx = eosIdx;
            this.unaryStart = unaryStart;
            this.unaryCount = unaryCount;
            this.transFrom = transFrom;
            this.transTo = transTo;
            this.transIdx = transIdx;
        }

        public int[] toks() {
            return toks;
        }

        public int[] pos() {
            return pos;
        }

        public float[] mask() {
            return mask;
        }

        public int[] qRows() {
            return qRows;
        }

        public int[] qToks() {
            return qToks;
        }

        public boolean isEmpty() {
            return toks.length <= 1;
        }

        public DagPotentials reduce(float[] gathered) {
            float[] bos = new float[edgeCount];
            float[] unary = new float[edgeCount];
            float[] eos = new float[edgeCount];
            Arrays.fill(bos, Float.NEGATIVE_INFINITY);
            Arrays.fill(eos, Float.NEGATIVE_INFINITY);
            for (int i = 0; i < edgeCount; i++) {
                if (bosIdx[i] >= 0) {
                    bos[i] = gathered[bosIdx[i]];
                }
                if (eosIdx[i] >= 0) {
                    eos[i] = gathered[eosIdx[i]];
                }
                int cnt = unaryCount[i];
                if (cnt > 0) {
                    int st = unaryStart[i];
                    float sum = 0.0f;
                    for (int k = 0; k < cnt; k++) {
                        sum += gathered[st + k];
                    }
                    unary[i] = sum;
                }
            }
            float[] transScore = new float[transIdx.length];
            for (int i = 0; i < transIdx.length; i++) {
                transScore[i] = gathered[transIdx[i]];
            }
            return new DagPotentials(bos, unary, eos, transFrom.clone(), transTo.clone(), transScore);
        }
    }

    /** Batched exact forward verification plan. */
    public record ExactForwardPlan(int[] prefixIds, int nCands, int maxC, int[] targets, float[] keep) {
    }

    /** Batched exact reverse verification plan. */
    public record ExactReversePlan(int nCands, int seqLen, int[] inputs, int[] targets, float[] outMask, float[] ctxMask) {
    }

    private record TrieKey(int boundary, int parent, int token) {
    }

    /** Accumulates owner attention marginals for a trie node (fast-path for single/same-boundary owner). */
    private static final class TrieOwners {
        private int boundary;
        private float weight;
        private float logWeight;
        private List<int[]> otherBoundary; // [boundary, Float.floatToRawIntBits(weight)]

        void add(int boundary, float weight, float logWeight) {
            if (this.weight == 0.0f) {
                this.boundary = boundary;
                this.weight = weight;
                this.logWeight = logWeight;
            } else if (otherBoundary == null && this.boundary == boundary) {
                this.weight += weight;
                this.logWeight = (float) Math.log(this.weight);
            } else {
                if (otherBoundary == null) {
                    otherBoundary = new ArrayList<>(2);
                }
                otherBoundary.add(new int[]{boundary, Float.floatToRawIntBits(weight)});
            }
        }

        Float bias(int queryBoundary, boolean isForward) {
            if (weight == 0.0f) {
                return null;
            }
            boolean firstVisible = isForward ? (boundary <= queryBoundary) : (boundary >= queryBoundary);
            if (otherBoundary == null) {
                return firstVisible ? logWeight : null;
            }
            float sum = firstVisible ? weight : 0.0f;
            for (int[] entry : otherBoundary) {
                boolean vis = isForward ? (entry[0] <= queryBoundary) : (entry[0] >= queryBoundary);
                if (vis) {
                    sum += Float.intBitsToFloat(entry[1]);
                }
            }
            return sum > 0.0f ? (float) Math.log(sum) : null;
        }
    }

    private static final class IntList {
        private int[] data;
        private int size;

        IntList(int initialCapacity) {
            this.data = new int[Math.max(4, initialCapacity)];
        }

        void add(int value) {
            if (size == data.length) {
                data = Arrays.copyOf(data, data.length * 2);
            }
            data[size++] = value;
        }

        int get(int index) {
            return data[index];
        }

        int size() {
            return size;
        }

        int[] toArray() {
            return Arrays.copyOf(data, size);
        }
    }
}
