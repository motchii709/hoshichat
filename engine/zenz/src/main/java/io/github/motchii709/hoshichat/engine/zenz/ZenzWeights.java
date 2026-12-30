package io.github.motchii709.hoshichat.engine.zenz;

import io.github.motchii709.hoshichat.engine.safetensors.Q8Matrix;
import io.github.motchii709.hoshichat.engine.safetensors.SafeTensorsFile;

import java.util.Objects;

/**
 * In-memory quantized weights and precomputed RoPE tables for {@code zenz_hc4} inference.
 *
 * <p>Large 2D BF16 matrices (embedding/LM head, Engram tables/value, attention and FFN/MoE
 * projections) are streamed directly from {@link SafeTensorsFile} into per-row INT8
 * {@link Q8Matrix} instances without allocating giant intermediate {@code float[]} arrays.
 * Small precision-sensitive tensors (StreamRouters, MoE router, Engram Q/K, RMSNorms, biases,
 * and RoPE tables) remain in {@code float[]}.
 */
public final class ZenzWeights {
    public static final float ROPE_THETA = 10_000.0f;

    public static final class StreamRouterWeights {
        public final float[] weight; // [2 * numStreams, numStreams * hiddenSize]
        public final float[] bias;   // [2 * numStreams]

        public StreamRouterWeights(float[] weight, float[] bias) {
            this.weight = weight;
            this.bias = bias;
        }
    }

    public static final class DenseMlpWeights {
        public Q8Matrix gateProj; // [intermediateSize, hiddenSize]
        public Q8Matrix upProj;   // [intermediateSize, hiddenSize]
        public Q8Matrix downProj; // [hiddenSize, intermediateSize]

        public DenseMlpWeights(Q8Matrix gateProj, Q8Matrix upProj, Q8Matrix downProj) {
            this.gateProj = gateProj;
            this.upProj = upProj;
            this.downProj = downProj;
        }
    }

    public static final class MoeLayerWeights {
        public final float[] routerWeight;     // [numLocalExperts, hiddenSize]
        public final DenseMlpWeights[] experts;

        public MoeLayerWeights(float[] routerWeight, DenseMlpWeights[] experts) {
            this.routerWeight = routerWeight;
            this.experts = experts;
        }
    }

    public static final class LayerWeights {
        public final StreamRouterWeights attnRouter;
        public final StreamRouterWeights ffnRouter;
        public final float[] inputLayernorm;
        public final float[] postAttentionLayernorm;
        public final Q8Matrix qProj; // [hiddenSize, hiddenSize]
        public final Q8Matrix kProj; // [kvHiddenSize, hiddenSize]
        public final Q8Matrix vProj; // [kvHiddenSize, hiddenSize]
        public final Q8Matrix oProj; // [hiddenSize, hiddenSize]
        public final DenseMlpWeights denseMlp;
        public final MoeLayerWeights moeMlp;

        public LayerWeights(
                StreamRouterWeights attnRouter,
                StreamRouterWeights ffnRouter,
                float[] inputLayernorm,
                float[] postAttentionLayernorm,
                Q8Matrix qProj,
                Q8Matrix kProj,
                Q8Matrix vProj,
                Q8Matrix oProj,
                DenseMlpWeights denseMlp,
                MoeLayerWeights moeMlp
        ) {
            this.attnRouter = attnRouter;
            this.ffnRouter = ffnRouter;
            this.inputLayernorm = inputLayernorm;
            this.postAttentionLayernorm = postAttentionLayernorm;
            this.qProj = qProj;
            this.kProj = kProj;
            this.vProj = vProj;
            this.oProj = oProj;
            this.denseMlp = denseMlp;
            this.moeMlp = moeMlp;
        }

        public boolean isMoe() {
            return moeMlp != null;
        }
    }

    private final ZenzConfig config;
    private Q8Matrix embedTokens;
    private final Q8Matrix engramTable2;
    private final Q8Matrix engramTable3;
    private final Q8Matrix engramTable4;
    private final int engramDim2;
    private final int engramDim3;
    private final int engramMemDim;
    private final int engramGateDim;
    private Q8Matrix engramValue;
    private final float[] engramQuery;
    private final float[] engramKey;
    private final LayerWeights[] layers;
    private final float[] finalNorm;
    private final float[] ropeCos;
    private final float[] ropeSin;

    private ZenzWeights(
            ZenzConfig config,
            Q8Matrix embedTokens,
            Q8Matrix engramTable2,
            Q8Matrix engramTable3,
            Q8Matrix engramTable4,
            int engramDim2,
            int engramDim3,
            int engramDim4,
            int engramGateDim,
            Q8Matrix engramValue,
            float[] engramQuery,
            float[] engramKey,
            LayerWeights[] layers,
            float[] finalNorm,
            float[] ropeCos,
            float[] ropeSin
    ) {
        this.config = config;
        this.embedTokens = embedTokens;
        this.engramTable2 = engramTable2;
        this.engramTable3 = engramTable3;
        this.engramTable4 = engramTable4;
        this.engramDim2 = engramDim2;
        this.engramDim3 = engramDim3;
        this.engramMemDim = engramDim2 + engramDim3 + engramDim4;
        this.engramGateDim = engramGateDim;
        this.engramValue = engramValue;
        this.engramQuery = engramQuery;
        this.engramKey = engramKey;
        this.layers = layers;
        this.finalNorm = finalNorm;
        this.ropeCos = ropeCos;
        this.ropeSin = ropeSin;
    }

    public static ZenzWeights load(ZenzModelBundle bundle) {
        Objects.requireNonNull(bundle, "bundle");
        return load(bundle.weights(), bundle.config());
    }

    public static ZenzWeights load(SafeTensorsFile st, ZenzConfig config) {
        Objects.requireNonNull(st, "st");
        Objects.requireNonNull(config, "config");

        int vocab = config.vocabSize();
        int hidden = config.hiddenSize();
        int inter = config.intermediateSize();
        int kvHidden = config.kvHiddenSize();
        int headDim = config.headDim();
        int halfHeadDim = headDim / 2;
        int engramMemDim = headDim + halfHeadDim + halfHeadDim;

        Q8Matrix embedTokens = loadQ8(st, "embed_tokens.weight", vocab, hidden);

        Q8Matrix table2 = loadQ8(st, "engram.table2", config.engramTableRows(0), headDim);
        Q8Matrix table3 = loadQ8(st, "engram.table3", config.engramTableRows(1), halfHeadDim);
        Q8Matrix table4 = loadQ8(st, "engram.table4", config.engramTableRows(2), halfHeadDim);
        Q8Matrix engramValue = loadQ8(st, "engram.value", hidden, engramMemDim);
        float[] engramQuery = loadFloats(st, "engram.query");
        float[] engramKey = loadFloats(st, "engram.key");

        LayerWeights[] layers = new LayerWeights[config.numHiddenLayers()];
        for (int i = 0; i < config.numHiddenLayers(); i++) {
            String prefix = "layers." + i + ".";
            StreamRouterWeights attnRouter = new StreamRouterWeights(
                    loadFloats(st, prefix + "attn.router.weight"),
                    loadFloats(st, prefix + "attn.router.bias")
            );
            StreamRouterWeights ffnRouter = new StreamRouterWeights(
                    loadFloats(st, prefix + "ffn.router.weight"),
                    loadFloats(st, prefix + "ffn.router.bias")
            );
            float[] inputNorm = loadFloats(st, prefix + "input_layernorm.weight");
            float[] postAttnNorm = loadFloats(st, prefix + "post_attention_layernorm.weight");
            Q8Matrix qProj = loadQ8(st, prefix + "self_attn.q_proj.weight", hidden, hidden);
            Q8Matrix kProj = loadQ8(st, prefix + "self_attn.k_proj.weight", kvHidden, hidden);
            Q8Matrix vProj = loadQ8(st, prefix + "self_attn.v_proj.weight", kvHidden, hidden);
            Q8Matrix oProj = loadQ8(st, prefix + "self_attn.o_proj.weight", hidden, hidden);

            DenseMlpWeights denseMlp = null;
            MoeLayerWeights moeMlp = null;
            if (config.isMoeLayer(i)) {
                float[] routerWeight = loadFloats(st, prefix + "mlp.router.weight");
                DenseMlpWeights[] experts = new DenseMlpWeights[config.numLocalExperts()];
                for (int e = 0; e < config.numLocalExperts(); e++) {
                    String expertPrefix = prefix + "mlp.experts." + e + ".";
                    experts[e] = new DenseMlpWeights(
                            loadQ8(st, expertPrefix + "gate_proj.weight", inter, hidden),
                            loadQ8(st, expertPrefix + "up_proj.weight", inter, hidden),
                            loadQ8(st, expertPrefix + "down_proj.weight", hidden, inter)
                    );
                }
                moeMlp = new MoeLayerWeights(routerWeight, experts);
            } else {
                denseMlp = new DenseMlpWeights(
                        loadQ8(st, prefix + "mlp.gate_proj.weight", inter, hidden),
                        loadQ8(st, prefix + "mlp.up_proj.weight", inter, hidden),
                        loadQ8(st, prefix + "mlp.down_proj.weight", hidden, inter)
                );
            }

            layers[i] = new LayerWeights(
                    attnRouter,
                    ffnRouter,
                    inputNorm,
                    postAttnNorm,
                    qProj,
                    kProj,
                    vProj,
                    oProj,
                    denseMlp,
                    moeMlp
            );
        }

        float[] finalNorm = loadFloats(st, "norm.weight");

        int maxPos = config.maxPositionEmbeddings();
        float[] ropeCos = new float[maxPos * halfHeadDim];
        float[] ropeSin = new float[maxPos * halfHeadDim];
        precomputeRope(maxPos, headDim, ropeCos, ropeSin);

        return new ZenzWeights(
                config,
                embedTokens,
                table2,
                table3,
                table4,
                headDim,
                halfHeadDim,
                halfHeadDim,
                headDim,
                engramValue,
                engramQuery,
                engramKey,
                layers,
                finalNorm,
                ropeCos,
                ropeSin
        );
    }

    /**
     * Looks up and dequantizes the 3 Engram rows into {@code outMemory[0..engramMemDim)}.
     */
    public void lookupEngramMemory(int slot2, int slot3, int slot4, float[] outMemory) {
        engramTable2.dequantizeRow(slot2, outMemory, 0);
        engramTable3.dequantizeRow(slot3, outMemory, engramDim2);
        engramTable4.dequantizeRow(slot4, outMemory, engramDim2 + engramDim3);
    }

    /**
     * Returns the estimated in-memory size of all quantized matrices, float arrays, and RoPE tables.
     */
    public long estimatedWeightMemoryBytes() {
        long bytes = 0L;
        bytes += embedTokens.memoryBytes();
        bytes += engramTable2.memoryBytes();
        bytes += engramTable3.memoryBytes();
        bytes += engramTable4.memoryBytes();
        bytes += engramValue.memoryBytes();
        bytes += (long) engramQuery.length * Float.BYTES;
        bytes += (long) engramKey.length * Float.BYTES;

        for (LayerWeights layer : layers) {
            bytes += (long) layer.attnRouter.weight.length * Float.BYTES;
            bytes += (long) layer.attnRouter.bias.length * Float.BYTES;
            bytes += (long) layer.ffnRouter.weight.length * Float.BYTES;
            bytes += (long) layer.ffnRouter.bias.length * Float.BYTES;
            bytes += (long) layer.inputLayernorm.length * Float.BYTES;
            bytes += (long) layer.postAttentionLayernorm.length * Float.BYTES;
            bytes += layer.qProj.memoryBytes();
            bytes += layer.kProj.memoryBytes();
            bytes += layer.vProj.memoryBytes();
            bytes += layer.oProj.memoryBytes();

            if (layer.isMoe()) {
                bytes += (long) layer.moeMlp.routerWeight.length * Float.BYTES;
                for (DenseMlpWeights expert : layer.moeMlp.experts) {
                    bytes += expert.gateProj.memoryBytes();
                    bytes += expert.upProj.memoryBytes();
                    bytes += expert.downProj.memoryBytes();
                }
            } else {
                bytes += layer.denseMlp.gateProj.memoryBytes();
                bytes += layer.denseMlp.upProj.memoryBytes();
                bytes += layer.denseMlp.downProj.memoryBytes();
            }
        }

        bytes += (long) finalNorm.length * Float.BYTES;
        bytes += (long) ropeCos.length * Float.BYTES;
        bytes += (long) ropeSin.length * Float.BYTES;
        return bytes;
    }

    public ZenzConfig config() {
        return config;
    }

    public Q8Matrix embedTokens() {
        return embedTokens;
    }

    void setEmbedTokens(Q8Matrix embedTokens) {
        this.embedTokens = Objects.requireNonNull(embedTokens, "embedTokens");
    }

    public Q8Matrix engramTable2() {
        return engramTable2;
    }

    public Q8Matrix engramTable3() {
        return engramTable3;
    }

    public Q8Matrix engramTable4() {
        return engramTable4;
    }

    public int engramMemDim() {
        return engramMemDim;
    }

    public int engramGateDim() {
        return engramGateDim;
    }

    public Q8Matrix engramValue() {
        return engramValue;
    }

    void setEngramValue(Q8Matrix engramValue) {
        this.engramValue = Objects.requireNonNull(engramValue, "engramValue");
    }

    public float[] engramQuery() {
        return engramQuery;
    }

    public float[] engramKey() {
        return engramKey;
    }

    public LayerWeights layer(int index) {
        return layers[index];
    }

    public float[] finalNorm() {
        return finalNorm;
    }

    public float[] ropeCos() {
        return ropeCos;
    }

    public float[] ropeSin() {
        return ropeSin;
    }

    private static Q8Matrix loadQ8(SafeTensorsFile st, String name, int rows, int cols) {
        return Q8Matrix.quantizeFromTensor(st.tensor(name), rows, cols);
    }

    private static float[] loadFloats(SafeTensorsFile st, String name) {
        return st.tensor(name).copyToFloatArray();
    }

    private static void precomputeRope(int maxPos, int headDim, float[] cosOut, float[] sinOut) {
        int half = headDim / 2;
        double[] omega = new double[half];
        for (int i = 0; i < half; i++) {
            omega[i] = Math.pow(ROPE_THETA, -(2.0 * i) / headDim);
        }
        for (int pos = 0; pos < maxPos; pos++) {
            int rowOff = pos * half;
            for (int i = 0; i < half; i++) {
                double angle = pos * omega[i];
                cosOut[rowOff + i] = (float) Math.cos(angle);
                sinOut[rowOff + i] = (float) Math.sin(angle);
            }
        }
    }
}
