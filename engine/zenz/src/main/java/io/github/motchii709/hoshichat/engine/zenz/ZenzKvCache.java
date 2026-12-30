package io.github.motchii709.hoshichat.engine.zenz;

import java.util.Objects;

/**
 * Reusable per-sequence KV cache and token history buffer for {@code zenz_hc4} causal decoding.
 *
 * <p>Call {@link #reset()} between independent conversions to reuse allocations without GC churn.
 */
public final class ZenzKvCache {
    private final int numLayers;
    private final int maxSeqLen;
    private final int kvHiddenSize;
    private final float[][] kCache;
    private final float[][] vCache;
    private final int[] tokenHistory;
    private int length;

    public ZenzKvCache(ZenzConfig config) {
        this(
                Objects.requireNonNull(config, "config").numHiddenLayers(),
                config.maxPositionEmbeddings(),
                config.kvHiddenSize()
        );
    }

    public ZenzKvCache(int numLayers, int maxSeqLen, int kvHiddenSize) {
        if (numLayers <= 0 || maxSeqLen <= 0 || kvHiddenSize <= 0) {
            throw new IllegalArgumentException(
                    "Invalid KV cache dimensions: numLayers=" + numLayers
                            + ", maxSeqLen=" + maxSeqLen
                            + ", kvHiddenSize=" + kvHiddenSize
            );
        }
        this.numLayers = numLayers;
        this.maxSeqLen = maxSeqLen;
        this.kvHiddenSize = kvHiddenSize;
        this.kCache = new float[numLayers][maxSeqLen * kvHiddenSize];
        this.vCache = new float[numLayers][maxSeqLen * kvHiddenSize];
        this.tokenHistory = new int[maxSeqLen];
        this.length = 0;
    }

    /**
     * Clears the sequence length so cached buffers can be overwritten by the next prompt.
     */
    public void reset() {
        this.length = 0;
    }

    /**
     * Appends a token ID to the history and returns its 0-based position.
     */
    public int appendToken(int tokenId) {
        if (length >= maxSeqLen) {
            throw new IllegalStateException("KV cache full at maxSeqLen=" + maxSeqLen);
        }
        int pos = length;
        tokenHistory[pos] = tokenId;
        length = pos + 1;
        return pos;
    }

    /**
     * Stores rotated {@code k} and raw {@code v} projections for {@code (layer, pos)}.
     */
    public void storeKv(int layer, int pos, float[] k, float[] v) {
        int off = pos * kvHiddenSize;
        System.arraycopy(k, 0, kCache[layer], off, kvHiddenSize);
        System.arraycopy(v, 0, vCache[layer], off, kvHiddenSize);
    }

    public float[] keysForLayer(int layer) {
        return kCache[layer];
    }

    public float[] valuesForLayer(int layer) {
        return vCache[layer];
    }

    public int[] tokenHistory() {
        return tokenHistory;
    }

    public int numLayers() {
        return numLayers;
    }

    public int maxSeqLen() {
        return maxSeqLen;
    }

    public int kvHiddenSize() {
        return kvHiddenSize;
    }

    public int length() {
        return length;
    }
}
