package io.github.motchii709.hoshichat.engine.zenz;

import io.github.motchii709.hoshichat.engine.safetensors.TensorOps;
import io.github.motchii709.hoshichat.engine.safetensors.TensorOpsProvider;

import java.util.Objects;

/**
 * Stateless Pure Java 17 forward pass implementing {@code ZenzHCForCausalLM}
 * from {@code modeling_zenz_hc.py} over {@link ZenzWeights} INT8 quantized matrices.
 *
 * <p>Supports both incremental KV-cached decoding ({@link #prefill} / {@link #forwardToken})
 * and uncached full-sequence evaluation ({@link #forwardFullNoCache} / {@link #forwardFullNoCacheAllPositions})
 * for numerical parity verification.
 */
public final class ZenzForward {
    public static final float RMS_NORM_EPS = 1e-6f;
    private static final int ENGRAM_LAYER_INDEX = 1;

    private final ZenzWeights weights;
    private final ZenzConfig config;
    private final ZenzEngramHash engramHash;
    private final TensorOps ops;
    private final int threads;
    private final float attnScale;
    private final float engramScale;

    /**
     * Reusable per-call scratch buffers to avoid allocations inside decode loops.
     */
    public static final class Scratch {
        final float[] residual;
        final float[] routerNormed;
        final float[] routerGates;
        final float[] writeGains;
        final float[] hidden;
        final float[] normed;
        final float[] q;
        final float[] k;
        final float[] v;
        final float[] attnScores;
        final float[] attended;
        final float[] branchOut;
        final float[] mlpGate;
        final float[] mlpUp;
        final float[] mlpInner;
        final float[] moeScores;
        final float[] engramMemory;
        final float[] engramValue;
        final float[] engramQRaw;
        final float[] engramQ;
        final float[] engramKRaw;
        final float[] engramK;
        final int[] engramSlots;
        final float[] finalMean;
        final float[] finalNormed;

        Scratch(ZenzConfig config, ZenzWeights weights) {
            int hiddenSize = config.hiddenSize();
            int interSize = config.intermediateSize();
            int kvHidden = config.kvHiddenSize();
            int streams = config.numStreams();
            int routerIn = streams * hiddenSize;
            int gateOut = streams * 2;
            int engramMemDim = weights.engramMemDim();
            int engramGateDim = weights.engramGateDim();

            this.residual = new float[routerIn];
            this.routerNormed = new float[routerIn];
            this.routerGates = new float[gateOut];
            this.writeGains = new float[streams];
            this.hidden = new float[hiddenSize];
            this.normed = new float[hiddenSize];
            this.q = new float[hiddenSize];
            this.k = new float[kvHidden];
            this.v = new float[kvHidden];
            this.attnScores = new float[config.maxPositionEmbeddings()];
            this.attended = new float[hiddenSize];
            this.branchOut = new float[hiddenSize];
            this.mlpGate = new float[interSize];
            this.mlpUp = new float[interSize];
            this.mlpInner = new float[interSize];
            this.moeScores = new float[config.numLocalExperts()];
            this.engramMemory = new float[engramMemDim];
            this.engramValue = new float[hiddenSize];
            this.engramQRaw = new float[engramGateDim];
            this.engramQ = new float[engramGateDim];
            this.engramKRaw = new float[engramGateDim];
            this.engramK = new float[engramGateDim];
            this.engramSlots = new int[3];
            this.finalMean = new float[hiddenSize];
            this.finalNormed = new float[hiddenSize];
        }
    }

    public ZenzForward(ZenzWeights weights, ZenzEngramHash engramHash) {
        this(weights, engramHash, TensorOpsProvider.get(), 0);
    }

    public ZenzForward(ZenzWeights weights, ZenzEngramHash engramHash, int threads) {
        this(weights, engramHash, TensorOpsProvider.get(), threads);
    }

    public ZenzForward(ZenzWeights weights, ZenzEngramHash engramHash, TensorOps ops) {
        this(weights, engramHash, ops, 0);
    }

    public ZenzForward(ZenzWeights weights, ZenzEngramHash engramHash, TensorOps ops, int threads) {
        this.weights = Objects.requireNonNull(weights, "weights");
        this.config = weights.config();
        this.engramHash = Objects.requireNonNull(engramHash, "engramHash");
        this.ops = Objects.requireNonNull(ops, "ops");
        if (threads < 0) {
            throw new IllegalArgumentException("threads must be >= 0, got: " + threads);
        }
        this.threads = threads;
        this.attnScale = 1.0f / (float) Math.sqrt(config.headDim());
        this.engramScale = 1.0f / (float) Math.sqrt(weights.engramGateDim());
    }

    public Scratch createScratch() {
        return new Scratch(config, weights);
    }

    /**
     * Resets {@code cache}, prefills all tokens in {@code promptTokenIds}, and writes the final
     * position logits into {@code logitsOut}.
     */
    public void prefill(int[] promptTokenIds, ZenzKvCache cache, float[] logitsOut, Scratch scratch) {
        Objects.requireNonNull(promptTokenIds, "promptTokenIds");
        Objects.requireNonNull(cache, "cache");
        Objects.requireNonNull(logitsOut, "logitsOut");
        Objects.requireNonNull(scratch, "scratch");
        if (promptTokenIds.length == 0) {
            throw new IllegalArgumentException("promptTokenIds must not be empty");
        }
        if (promptTokenIds.length > config.maxPositionEmbeddings()) {
            throw new IllegalArgumentException(
                    "prompt length (" + promptTokenIds.length + ") exceeds max_position_embeddings ("
                            + config.maxPositionEmbeddings() + ")"
            );
        }

        cache.reset();
        int last = promptTokenIds.length - 1;
        for (int i = 0; i < last; i++) {
            forwardToken(promptTokenIds[i], cache, null, scratch);
        }
        forwardToken(promptTokenIds[last], cache, logitsOut, scratch);
    }

    /**
     * Advances {@code cache} by one token and optionally computes next-token logits into
     * {@code logitsOut} (pass {@code null} during intermediate prefill tokens to skip the LM head).
     */
    public void forwardToken(int tokenId, ZenzKvCache cache, float[] logitsOut, Scratch scratch) {
        Objects.requireNonNull(cache, "cache");
        Objects.requireNonNull(scratch, "scratch");
        if (tokenId < 0 || tokenId >= config.vocabSize()) {
            throw new IllegalArgumentException("tokenId out of range [0, " + config.vocabSize() + "): " + tokenId);
        }

        int hiddenSize = config.hiddenSize();
        int numStreams = config.numStreams();
        int pos = cache.appendToken(tokenId);

        // Initialize stream 0 from Q8 embedding table and replicate to streams 1..S-1.
        weights.embedTokens().dequantizeRow(tokenId, scratch.residual, 0);
        for (int s = 1; s < numStreams; s++) {
            System.arraycopy(scratch.residual, 0, scratch.residual, s * hiddenSize, hiddenSize);
        }

        for (int layerIdx = 0; layerIdx < config.numHiddenLayers(); layerIdx++) {
            ZenzWeights.LayerWeights layer = weights.layer(layerIdx);

            // 1. Pre-attention StreamRouter read/write gates.
            streamRouterRead(layer.attnRouter, scratch);

            // 2. Engram injection on layer 1 (after StreamRouter read, before input_layernorm).
            if (layerIdx == ENGRAM_LAYER_INDEX) {
                engramHash.computeSlotAt(cache.tokenHistory(), pos, scratch.engramSlots);
                applyEngram(scratch.engramSlots[0], scratch.engramSlots[1], scratch.engramSlots[2], scratch);
            }

            // 3. input_layernorm -> Q/K/V -> RoPE -> causal GQA -> o_proj.
            ops.rmsNorm(scratch.hidden, layer.inputLayernorm, RMS_NORM_EPS, scratch.normed);
            ops.matvecQ8(layer.qProj, scratch.normed, scratch.q);
            ops.matvecQ8(layer.kProj, scratch.normed, scratch.k);
            ops.matvecQ8(layer.vProj, scratch.normed, scratch.v);

            applyRope(scratch.q, config.numAttentionHeads(), pos);
            applyRope(scratch.k, config.numKeyValueHeads(), pos);
            cache.storeKv(layerIdx, pos, scratch.k, scratch.v);

            computeCausalGqa(layerIdx, pos, cache, scratch);
            ops.matvecQ8(layer.oProj, scratch.attended, scratch.branchOut);
            streamRouterWrite(scratch.residual, scratch.writeGains, scratch.branchOut, numStreams, hiddenSize);

            // 4. Pre-FFN StreamRouter read/write gates.
            streamRouterRead(layer.ffnRouter, scratch);

            // 5. post_attention_layernorm -> Dense SwiGLU or Top-1 MoE.
            ops.rmsNorm(scratch.hidden, layer.postAttentionLayernorm, RMS_NORM_EPS, scratch.normed);
            if (layer.isMoe()) {
                runTop1Moe(layer.moeMlp, scratch);
            } else {
                runSwiGlu(layer.denseMlp, scratch.normed, scratch.branchOut, scratch);
            }
            streamRouterWrite(scratch.residual, scratch.writeGains, scratch.branchOut, numStreams, hiddenSize);
        }

        if (logitsOut != null) {
            computeFinalLogits(scratch.residual, logitsOut, scratch);
        }
    }

    /**
     * Uncached full-sequence forward pass returning logits for the final position only.
     */
    public float[] forwardFullNoCache(int[] tokenIds) {
        float[][] all = forwardFullNoCacheAllPositions(tokenIds);
        return all[all.length - 1];
    }

    /**
     * Uncached full-sequence forward pass matching {@code ZenzHCForCausalLM.forward} layer by layer.
     * Used primarily to verify numerical parity with incremental KV-cached decoding.
     */
    public float[][] forwardFullNoCacheAllPositions(int[] tokenIds) {
        Objects.requireNonNull(tokenIds, "tokenIds");
        int seqLen = tokenIds.length;
        if (seqLen == 0) {
            throw new IllegalArgumentException("tokenIds must not be empty");
        }
        if (seqLen > config.maxPositionEmbeddings()) {
            throw new IllegalArgumentException(
                    "seqLen (" + seqLen + ") exceeds max_position_embeddings ("
                            + config.maxPositionEmbeddings() + ")"
            );
        }

        int hiddenSize = config.hiddenSize();
        int kvHidden = config.kvHiddenSize();
        int numStreams = config.numStreams();
        int routerIn = numStreams * hiddenSize;

        Scratch scratch = createScratch();
        float[][] residuals = new float[seqLen][routerIn];
        for (int t = 0; t < seqLen; t++) {
            int tokenId = tokenIds[t];
            if (tokenId < 0 || tokenId >= config.vocabSize()) {
                throw new IllegalArgumentException("tokenId out of range [0, " + config.vocabSize() + "): " + tokenId);
            }
            weights.embedTokens().dequantizeRow(tokenId, residuals[t], 0);
            for (int s = 1; s < numStreams; s++) {
                System.arraycopy(residuals[t], 0, residuals[t], s * hiddenSize, hiddenSize);
            }
        }

        ZenzEngramHash.EngramSlots allSlots = engramHash.computeSlots(tokenIds);
        float[][] qAll = new float[seqLen][hiddenSize];
        float[][] kAll = new float[seqLen][kvHidden];
        float[][] vAll = new float[seqLen][kvHidden];
        float[][] attnWrites = new float[seqLen][numStreams];

        for (int layerIdx = 0; layerIdx < config.numHiddenLayers(); layerIdx++) {
            ZenzWeights.LayerWeights layer = weights.layer(layerIdx);

            // Attention sublayer across all positions
            for (int t = 0; t < seqLen; t++) {
                System.arraycopy(residuals[t], 0, scratch.residual, 0, routerIn);
                streamRouterRead(layer.attnRouter, scratch);
                System.arraycopy(scratch.writeGains, 0, attnWrites[t], 0, numStreams);

                if (layerIdx == ENGRAM_LAYER_INDEX) {
                    applyEngram(allSlots.slot2()[t], allSlots.slot3()[t], allSlots.slot4()[t], scratch);
                }

                ops.rmsNorm(scratch.hidden, layer.inputLayernorm, RMS_NORM_EPS, scratch.normed);
                ops.matvecQ8(layer.qProj, scratch.normed, qAll[t]);
                ops.matvecQ8(layer.kProj, scratch.normed, kAll[t]);
                ops.matvecQ8(layer.vProj, scratch.normed, vAll[t]);
                applyRope(qAll[t], config.numAttentionHeads(), t);
                applyRope(kAll[t], config.numKeyValueHeads(), t);
            }

            int numHeads = config.numAttentionHeads();
            int groupSize = numHeads / config.numKeyValueHeads();
            int headDim = config.headDim();
            for (int t = 0; t < seqLen; t++) {
                for (int h = 0; h < numHeads; h++) {
                    int qOff = h * headDim;
                    int kh = h / groupSize;
                    int kvOff = kh * headDim;
                    for (int s = 0; s <= t; s++) {
                        scratch.attnScores[s] = ops.dot(qAll[t], qOff, kAll[s], kvOff, headDim) * attnScale;
                    }
                    ops.softmaxInPlace(scratch.attnScores, 0, t + 1);
                    for (int d = 0; d < headDim; d++) {
                        double sum = 0.0;
                        for (int s = 0; s <= t; s++) {
                            sum += (double) scratch.attnScores[s] * (double) vAll[s][kvOff + d];
                        }
                        scratch.attended[qOff + d] = (float) sum;
                    }
                }
                ops.matvecQ8(layer.oProj, scratch.attended, scratch.branchOut);
                streamRouterWrite(residuals[t], attnWrites[t], scratch.branchOut, numStreams, hiddenSize);
            }

            // FFN / MoE sublayer across all positions
            for (int t = 0; t < seqLen; t++) {
                System.arraycopy(residuals[t], 0, scratch.residual, 0, routerIn);
                streamRouterRead(layer.ffnRouter, scratch);
                ops.rmsNorm(scratch.hidden, layer.postAttentionLayernorm, RMS_NORM_EPS, scratch.normed);
                if (layer.isMoe()) {
                    runTop1Moe(layer.moeMlp, scratch);
                } else {
                    runSwiGlu(layer.denseMlp, scratch.normed, scratch.branchOut, scratch);
                }
                streamRouterWrite(residuals[t], scratch.writeGains, scratch.branchOut, numStreams, hiddenSize);
            }
        }

        float[][] allLogits = new float[seqLen][config.vocabSize()];
        for (int t = 0; t < seqLen; t++) {
            computeFinalLogits(residuals[t], allLogits[t], scratch);
        }
        return allLogits;
    }

    private void streamRouterRead(ZenzWeights.StreamRouterWeights router, Scratch scratch) {
        int numStreams = config.numStreams();
        int hiddenSize = config.hiddenSize();
        int routerIn = numStreams * hiddenSize;
        int gateOut = numStreams * 2;

        ops.rmsNorm(scratch.residual, null, RMS_NORM_EPS, scratch.routerNormed);
        ops.matvec(router.weight, gateOut, routerIn, scratch.routerNormed, scratch.routerGates);
        for (int i = 0; i < gateOut; i++) {
            scratch.routerGates[i] += router.bias[i];
        }

        ops.softmaxInPlace(scratch.routerGates, 0, numStreams);
        for (int s = 0; s < numStreams; s++) {
            scratch.writeGains[s] = 2.0f * sigmoid(scratch.routerGates[numStreams + s]);
        }

        for (int d = 0; d < hiddenSize; d++) {
            double sum = 0.0;
            for (int s = 0; s < numStreams; s++) {
                sum += (double) scratch.routerGates[s] * (double) scratch.residual[s * hiddenSize + d];
            }
            scratch.hidden[d] = (float) sum;
        }
    }

    private static void streamRouterWrite(
            float[] residual,
            float[] writeGains,
            float[] branchOut,
            int numStreams,
            int hiddenSize
    ) {
        for (int s = 0; s < numStreams; s++) {
            float w = writeGains[s];
            int base = s * hiddenSize;
            for (int d = 0; d < hiddenSize; d++) {
                residual[base + d] += w * branchOut[d];
            }
        }
    }

    private void applyEngram(int slot2, int slot3, int slot4, Scratch scratch) {
        int hiddenSize = config.hiddenSize();
        int memDim = weights.engramMemDim();
        int gateDim = weights.engramGateDim();

        weights.lookupEngramMemory(slot2, slot3, slot4, scratch.engramMemory);
        ops.matvecQ8(weights.engramValue(), scratch.engramMemory, scratch.engramValue);

        ops.matvec(weights.engramQuery(), gateDim, hiddenSize, scratch.hidden, scratch.engramQRaw);
        ops.rmsNorm(scratch.engramQRaw, null, RMS_NORM_EPS, scratch.engramQ);

        ops.matvec(weights.engramKey(), gateDim, memDim, scratch.engramMemory, scratch.engramKRaw);
        ops.rmsNorm(scratch.engramKRaw, null, RMS_NORM_EPS, scratch.engramK);

        float score = ops.dot(scratch.engramQ, 0, scratch.engramK, 0, gateDim) * engramScale;
        float gate = 2.0f * sigmoid(score);
        for (int d = 0; d < hiddenSize; d++) {
            scratch.hidden[d] += gate * scratch.engramValue[d];
        }
    }

    private void applyRope(float[] vec, int numHeads, int pos) {
        int headDim = config.headDim();
        int half = headDim / 2;
        int ropeOff = pos * half;
        float[] cos = weights.ropeCos();
        float[] sin = weights.ropeSin();

        for (int h = 0; h < numHeads; h++) {
            int headOff = h * headDim;
            for (int i = 0; i < half; i++) {
                float first = vec[headOff + i];
                float second = vec[headOff + half + i];
                float c = cos[ropeOff + i];
                float s = sin[ropeOff + i];
                vec[headOff + i] = first * c - second * s;
                vec[headOff + half + i] = second * c + first * s;
            }
        }
    }

    private void computeCausalGqa(int layerIdx, int pos, ZenzKvCache cache, Scratch scratch) {
        int numHeads = config.numAttentionHeads();
        int numKvHeads = config.numKeyValueHeads();
        int groupSize = numHeads / numKvHeads;
        int headDim = config.headDim();
        int kvHidden = config.kvHiddenSize();
        int seqLen = pos + 1;

        float[] kLayer = cache.keysForLayer(layerIdx);
        float[] vLayer = cache.valuesForLayer(layerIdx);

        for (int h = 0; h < numHeads; h++) {
            int qOff = h * headDim;
            int kh = h / groupSize;
            int khOff = kh * headDim;

            for (int t = 0; t < seqLen; t++) {
                int kOff = t * kvHidden + khOff;
                scratch.attnScores[t] = ops.dot(scratch.q, qOff, kLayer, kOff, headDim) * attnScale;
            }
            ops.softmaxInPlace(scratch.attnScores, 0, seqLen);

            for (int d = 0; d < headDim; d++) {
                double sum = 0.0;
                for (int t = 0; t < seqLen; t++) {
                    sum += (double) scratch.attnScores[t] * (double) vLayer[t * kvHidden + khOff + d];
                }
                scratch.attended[qOff + d] = (float) sum;
            }
        }
    }

    private void runSwiGlu(ZenzWeights.DenseMlpWeights mlp, float[] input, float[] out, Scratch scratch) {
        int interSize = config.intermediateSize();

        ops.matvecQ8(mlp.gateProj, input, scratch.mlpGate);
        ops.matvecQ8(mlp.upProj, input, scratch.mlpUp);
        for (int i = 0; i < interSize; i++) {
            scratch.mlpInner[i] = silu(scratch.mlpGate[i]) * scratch.mlpUp[i];
        }
        ops.matvecQ8(mlp.downProj, scratch.mlpInner, out);
    }

    private void runTop1Moe(ZenzWeights.MoeLayerWeights moe, Scratch scratch) {
        int numExperts = config.numLocalExperts();
        int hiddenSize = config.hiddenSize();

        ops.matvec(moe.routerWeight, numExperts, hiddenSize, scratch.normed, scratch.moeScores);
        int bestExpert = argmax(scratch.moeScores, numExperts);
        ops.softmaxInPlace(scratch.moeScores, 0, numExperts);
        float expertScale = scratch.moeScores[bestExpert];

        runSwiGlu(moe.experts[bestExpert], scratch.normed, scratch.branchOut, scratch);
        for (int d = 0; d < hiddenSize; d++) {
            scratch.branchOut[d] *= expertScale;
        }
    }

    private void computeFinalLogits(float[] residual, float[] logitsOut, Scratch scratch) {
        int hiddenSize = config.hiddenSize();
        int numStreams = config.numStreams();
        double invStreams = 1.0 / numStreams;

        for (int d = 0; d < hiddenSize; d++) {
            double sum = 0.0;
            for (int s = 0; s < numStreams; s++) {
                sum += residual[s * hiddenSize + d];
            }
            scratch.finalMean[d] = (float) (sum * invStreams);
        }
        ops.rmsNorm(scratch.finalMean, weights.finalNorm(), RMS_NORM_EPS, scratch.finalNormed);
        ops.matvecQ8Parallel(weights.embedTokens(), scratch.finalNormed, logitsOut, threads);
    }

    public ZenzWeights weights() {
        return weights;
    }

    public int threads() {
        return threads;
    }

    static int argmax(float[] values, int len) {
        int bestIdx = 0;
        float bestVal = values[0];
        for (int i = 1; i < len; i++) {
            float v = values[i];
            if (v > bestVal) {
                bestVal = v;
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    private static float sigmoid(float x) {
        if (x >= 0.0f) {
            float e = (float) Math.exp(-x);
            return 1.0f / (1.0f + e);
        }
        float e = (float) Math.exp(x);
        return e / (1.0f + e);
    }

    private static float silu(float x) {
        return x * sigmoid(x);
    }
}
