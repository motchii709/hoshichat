package io.github.motchii709.hoshichat.engine.mitsume.pruner;

import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConfig;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeVocab;
import io.github.motchii709.hoshichat.engine.mitsume.lattice.MitsumeConstants;
import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Builds the exact input feature tensors for {@link MitsumePruner}, matching upstream
 * {@code mitsume-core/src/features.rs} ({@code make_inputs}) and
 * {@code mitsume-core/src/pruner_plan.rs} ({@code surface_lengths}, {@code surface_word_buckets}).
 */
public final class PrunerInputBuilder {
    public static final int PAD = 0;
    public static final int UNK = 1;
    public static final int BOS = 2;
    public static final int SEP = 3;
    public static final int EOS = 4;
    public static final int VOCAB_OFFSET = 5;

    public static final int MAX_SURFACE_CHARS = 12;
    public static final int EDGE_FEATURES = 7;
    public static final int MAX_SPAN_EMBED = 16;
    public static final int MAX_CONTEXT = 120;
    public static final int DEFAULT_MAX_TOKENS = 256;

    private PrunerInputBuilder() {
    }

    /** Prepared input batch for one conversion passed into {@link MitsumePruner}. */
    public record PrunerInputs(
            int[] tokens,
            int[] segments,
            int[] readPositions,
            int readingLength,
            int[] edgeStarts,
            int[] edgeEnds,
            int[] edgeFeatures,
            int[] uniqueSurfaces,
            int uniqueCount,
            int[] surfLengths,
            int[] wordBuckets,
            int[] edgeSurfaceIndex,
            byte[] style,
            int styleWidth,
            byte[] history,
            int historyWidth
    ) {
    }

    /** Builds Pruner inputs with no style/history overrides. */
    public static PrunerInputs build(
            MitsumeVocab vocab,
            MitsumeConfig.PrunerConfig prunerConfig,
            String leftContext,
            String reading,
            LatticeEdge[] edges) {
        return build(vocab, prunerConfig, leftContext, reading, edges, null, 0, null, 0);
    }

    /**
     * Builds Pruner inputs matching {@code features.rs::make_inputs} and
     * {@code pruner_plan.rs}. Optional {@code style} ({@code [E * styleWidth]}) and
     * {@code history} ({@code [E * historyWidth]}) arrays may be {@code null}.
     */
    public static PrunerInputs build(
            MitsumeVocab vocab,
            MitsumeConfig.PrunerConfig prunerConfig,
            String leftContext,
            String reading,
            LatticeEdge[] edges,
            byte[] style,
            int styleWidth,
            byte[] history,
            int historyWidth) {
        Objects.requireNonNull(vocab, "vocab");
        Objects.requireNonNull(prunerConfig, "prunerConfig");
        Objects.requireNonNull(reading, "reading");
        Objects.requireNonNull(edges, "edges");

        int maxTokens = prunerConfig.maxTokens() > 0 ? prunerConfig.maxTokens() : DEFAULT_MAX_TOKENS;
        int[] ctxCp = (leftContext == null || leftContext.isEmpty())
                ? new int[0]
                : leftContext.codePoints().toArray();
        int[] readCp = reading.isEmpty()
                ? new int[0]
                : reading.codePoints().toArray();
        int n = readCp.length;

        // Long readings trim left context so BOS + ctx + SEP + reading + EOS <= maxTokens.
        int room = Math.min(MAX_CONTEXT, Math.max(0, maxTokens - (n + 3)));
        int ctxStart = Math.max(0, ctxCp.length - room);
        int ctxLen = ctxCp.length - ctxStart;
        int sep = 1 + ctxLen;

        int totalTokens = sep + n + 2;
        int[] tokens = new int[totalTokens];
        int[] segments = new int[totalTokens];
        tokens[0] = BOS;
        for (int i = 0; i < ctxLen; i++) {
            tokens[1 + i] = charTokenId(vocab, ctxCp[ctxStart + i]);
        }
        tokens[sep] = SEP;
        int[] readPositions = new int[n];
        for (int i = 0; i < n; i++) {
            tokens[sep + 1 + i] = charTokenId(vocab, readCp[i]);
            readPositions[i] = sep + 1 + i;
        }
        tokens[sep + 1 + n] = EOS;
        Arrays.fill(segments, 0, sep, 0);
        Arrays.fill(segments, sep, totalTokens, 1);

        int eCount = edges.length;
        int[] edgeStarts = new int[eCount];
        int[] edgeEnds = new int[eCount];
        int[] edgeFeatures = new int[eCount * EDGE_FEATURES];
        int[] edgeSurfaceIndex = new int[eCount];

        Map<SurfaceKey, Integer> uniqueMap = new HashMap<>(eCount + 1);
        List<int[]> uniqueList = new ArrayList<>();

        for (int e = 0; e < eCount; e++) {
            LatticeEdge edge = edges[e];
            edgeStarts[e] = edge.start();
            edgeEnds[e] = edge.end();

            int kind = edge.flags() & MitsumeConstants.KIND_MASK;
            int mozcRank = MitsumeConstants.unpackMozcRank(edge.lid());
            int sudachiRank = MitsumeConstants.unpackSudachiRank(edge.lid());
            int mozcCost = (mozcRank < MitsumeConstants.NO_RANK) ? edge.cost() : -1;
            int sudachiCost = (mozcRank < MitsumeConstants.NO_RANK)
                    ? edge.rid()
                    : ((sudachiRank < MitsumeConstants.NO_RANK) ? edge.cost() : -1);
            int scaledSudachi = sudachiCost >= 0 ? sudachiCost / 2 : -1;
            int bestRank = Math.min(mozcRank, sudachiRank);
            int spanLen = Math.min(Math.max(0, edge.end() - edge.start()), MAX_SPAN_EMBED);

            int base = e * EDGE_FEATURES;
            edgeFeatures[base] = edge.start();
            edgeFeatures[base + 1] = edge.end();
            edgeFeatures[base + 2] = kind;
            edgeFeatures[base + 3] = MitsumeConstants.rankBucket(bestRank);
            edgeFeatures[base + 4] = MitsumeConstants.costBucket(mozcCost);
            edgeFeatures[base + 5] = MitsumeConstants.costBucket(scaledSudachi);
            edgeFeatures[base + 6] = spanLen;

            int[] surfRow = encodeSurface(vocab, edge.surface());
            SurfaceKey key = new SurfaceKey(surfRow);
            Integer idx = uniqueMap.get(key);
            if (idx == null) {
                idx = uniqueList.size();
                uniqueMap.put(key, idx);
                uniqueList.add(surfRow);
            }
            edgeSurfaceIndex[e] = idx;
        }

        int uniqueCount = uniqueList.size();
        int[] uniqueSurfaces = new int[uniqueCount * MAX_SURFACE_CHARS];
        int[] surfLengths = new int[uniqueCount];
        for (int u = 0; u < uniqueCount; u++) {
            int[] row = uniqueList.get(u);
            System.arraycopy(row, 0, uniqueSurfaces, u * MAX_SURFACE_CHARS, MAX_SURFACE_CHARS);
            int len = 0;
            while (len < MAX_SURFACE_CHARS && row[len] != PAD) {
                len++;
            }
            surfLengths[u] = len;
        }

        int buckets = prunerConfig.surfaceBuckets() != null ? prunerConfig.surfaceBuckets() : 0;
        long[][] wordHash = prunerConfig.wordHash();
        int[] wordBuckets = computeWordBuckets(uniqueSurfaces, uniqueCount, wordHash, buckets);

        return new PrunerInputs(
                tokens,
                segments,
                readPositions,
                n,
                edgeStarts,
                edgeEnds,
                edgeFeatures,
                uniqueSurfaces,
                uniqueCount,
                surfLengths,
                wordBuckets,
                edgeSurfaceIndex,
                style != null ? style : new byte[0],
                style != null ? styleWidth : 0,
                history != null ? history : new byte[0],
                history != null ? historyWidth : 0
        );
    }

    /**
     * Maps a Unicode code point to Pruner's token ID space ({@code 0..4} special tokens,
     * {@code 5 + vocabIndex} for characters in {@code vocab.json}, else {@link #UNK}).
     */
    public static int charTokenId(MitsumeVocab vocab, int codePoint) {
        String s = new String(Character.toChars(codePoint));
        int id = vocab.idOfOrDefault(s, MitsumeVocab.NO_TOKEN);
        return id >= 0 ? VOCAB_OFFSET + id : UNK;
    }

    /**
     * Two-stream hashed word-embedding bucket indices {@code [U * 2]} matching
     * {@code pruner_plan.rs::surface_word_buckets}: {@code (sum_j id_j * mult_j) mod buckets}.
     */
    public static int[] computeWordBuckets(int[] uniqueSurfaces, int uniqueCount, long[][] wordHash, int buckets) {
        if (buckets <= 0 || uniqueCount == 0 || wordHash == null || wordHash.length < 2) {
            return new int[0];
        }
        long[] h0Mult = wordHash[0];
        long[] h1Mult = wordHash[1];
        int width = Math.min(MAX_SURFACE_CHARS, Math.min(h0Mult.length, h1Mult.length));
        long b = buckets;
        int[] out = new int[uniqueCount * 2];
        for (int u = 0; u < uniqueCount; u++) {
            long h0 = 0L;
            long h1 = 0L;
            int base = u * MAX_SURFACE_CHARS;
            for (int j = 0; j < width; j++) {
                long id = uniqueSurfaces[base + j];
                h0 += id * h0Mult[j];
                h1 += id * h1Mult[j];
            }
            out[u * 2] = (int) (h0 % b);
            out[u * 2 + 1] = (int) (h1 % b);
        }
        return out;
    }

    private static int[] encodeSurface(MitsumeVocab vocab, String surface) {
        int[] row = new int[MAX_SURFACE_CHARS];
        if (surface == null || surface.isEmpty()) {
            return row;
        }
        int pos = 0;
        int slot = 0;
        while (pos < surface.length() && slot < MAX_SURFACE_CHARS) {
            int cp = surface.codePointAt(pos);
            pos += Character.charCount(cp);
            row[slot++] = charTokenId(vocab, cp);
        }
        return row;
    }

    private static final class SurfaceKey {
        final int[] ids;
        final int hash;

        SurfaceKey(int[] ids) {
            this.ids = ids;
            this.hash = Arrays.hashCode(ids);
        }

        @Override
        public int hashCode() {
            return hash;
        }

        @Override
        public boolean equals(Object obj) {
            return this == obj || (obj instanceof SurfaceKey other && Arrays.equals(this.ids, other.ids));
        }
    }
}
