package io.github.motchii709.hoshichat.engine.zenz;

import io.github.motchii709.hoshichat.engine.safetensors.DType;
import io.github.motchii709.hoshichat.engine.safetensors.SafeTensorsFile;
import io.github.motchii709.hoshichat.engine.safetensors.TensorInfo;
import io.github.motchii709.hoshichat.engine.safetensors.TensorView;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Validated bundle holding a {@code zenz_hc4} safetensors file, config, tokenizer, and Engram hasher.
 */
public final class ZenzModelBundle implements AutoCloseable {
    public static final String CONFIG_FILE = "config.json";
    public static final String VOCAB_FILE = "vocab.json";
    public static final String MERGES_FILE = "merges.txt";
    public static final String WEIGHTS_FILE = "model.safetensors";

    private final ZenzConfig config;
    private final ZenzTokenizer tokenizer;
    private final ZenzEngramHash engramHash;
    private final SafeTensorsFile weights;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    private ZenzModelBundle(
            ZenzConfig config,
            ZenzTokenizer tokenizer,
            ZenzEngramHash engramHash,
            SafeTensorsFile weights
    ) {
        this.config = config;
        this.tokenizer = tokenizer;
        this.engramHash = engramHash;
        this.weights = weights;
    }

    public static ZenzModelBundle open(Path modelDir) throws IOException {
        Objects.requireNonNull(modelDir, "modelDir");
        return open(
                modelDir.resolve(CONFIG_FILE),
                modelDir.resolve(VOCAB_FILE),
                modelDir.resolve(MERGES_FILE),
                modelDir.resolve(WEIGHTS_FILE)
        );
    }

    public static ZenzModelBundle open(
            Path configPath,
            Path vocabPath,
            Path mergesPath,
            Path weightsPath
    ) throws IOException {
        Objects.requireNonNull(configPath, "configPath");
        Objects.requireNonNull(vocabPath, "vocabPath");
        Objects.requireNonNull(mergesPath, "mergesPath");
        Objects.requireNonNull(weightsPath, "weightsPath");

        ZenzConfig config = ZenzConfig.fromPath(configPath);
        int reservedOutput = Math.min(
                ZenzTokenizer.DEFAULT_RESERVED_OUTPUT_TOKENS,
                Math.max(0, config.maxPositionEmbeddings() - 1)
        );
        ZenzTokenizer tokenizer = ZenzTokenizer.load(
                vocabPath,
                mergesPath,
                config.maxPositionEmbeddings(),
                reservedOutput
        );
        if (tokenizer.vocabSize() != config.vocabSize()) {
            throw new IOException(
                    "Tokenizer vocab size (" + tokenizer.vocabSize()
                            + ") does not match config vocab_size (" + config.vocabSize() + ")"
            );
        }

        ZenzEngramHash engramHash = new ZenzEngramHash(config);
        SafeTensorsFile weights = SafeTensorsFile.open(weightsPath);
        try {
            validateWeights(weights, config);
        } catch (RuntimeException | IOException e) {
            try {
                weights.close();
            } catch (Exception closeError) {
                e.addSuppressed(closeError);
            }
            throw e;
        }
        return new ZenzModelBundle(config, tokenizer, engramHash, weights);
    }

    /**
     * Validates that all required {@code zenz_hc4} BF16 tensors exist with the expected shapes.
     */
    public static void validateWeights(SafeTensorsFile weights, ZenzConfig config) throws IOException {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(config, "config");

        long vocab = config.vocabSize();
        long hidden = config.hiddenSize();
        long inter = config.intermediateSize();
        long kvHidden = config.kvHiddenSize();
        long headDim = config.headDim();
        long halfHeadDim = headDim / 2;
        long engramMemDim = headDim + halfHeadDim + halfHeadDim;
        long streams = config.numStreams();
        long gateOut = streams * 2;
        long routerIn = streams * hidden;
        long numExperts = config.numLocalExperts();

        // Embedding (also reused as LM head)
        requireBf16Tensor(weights, "embed_tokens.weight", new long[]{vocab, hidden});

        // Engram lookup tables and projections
        requireBf16Tensor(weights, "engram.table2", new long[]{config.engramTableRows(0), headDim});
        requireBf16Tensor(weights, "engram.table3", new long[]{config.engramTableRows(1), halfHeadDim});
        requireBf16Tensor(weights, "engram.table4", new long[]{config.engramTableRows(2), halfHeadDim});
        requireBf16Tensor(weights, "engram.value", new long[]{hidden, engramMemDim});
        requireBf16Tensor(weights, "engram.query", new long[]{headDim, hidden});
        requireBf16Tensor(weights, "engram.key", new long[]{headDim, engramMemDim});

        // Decoder layers
        for (int i = 0; i < config.numHiddenLayers(); i++) {
            String prefix = "layers." + i + ".";

            requireBf16Tensor(weights, prefix + "self_attn.q_proj.weight", new long[]{hidden, hidden});
            requireBf16Tensor(weights, prefix + "self_attn.k_proj.weight", new long[]{kvHidden, hidden});
            requireBf16Tensor(weights, prefix + "self_attn.v_proj.weight", new long[]{kvHidden, hidden});
            requireBf16Tensor(weights, prefix + "self_attn.o_proj.weight", new long[]{hidden, hidden});

            requireBf16Tensor(weights, prefix + "attn.router.weight", new long[]{gateOut, routerIn});
            requireBf16Tensor(weights, prefix + "attn.router.bias", new long[]{gateOut});
            requireBf16Tensor(weights, prefix + "ffn.router.weight", new long[]{gateOut, routerIn});
            requireBf16Tensor(weights, prefix + "ffn.router.bias", new long[]{gateOut});

            requireBf16Tensor(weights, prefix + "input_layernorm.weight", new long[]{hidden});
            requireBf16Tensor(weights, prefix + "post_attention_layernorm.weight", new long[]{hidden});

            if (config.isMoeLayer(i)) {
                requireBf16Tensor(weights, prefix + "mlp.router.weight", new long[]{numExperts, hidden});
                for (int e = 0; e < config.numLocalExperts(); e++) {
                    String expertPrefix = prefix + "mlp.experts." + e + ".";
                    requireBf16Tensor(weights, expertPrefix + "gate_proj.weight", new long[]{inter, hidden});
                    requireBf16Tensor(weights, expertPrefix + "up_proj.weight", new long[]{inter, hidden});
                    requireBf16Tensor(weights, expertPrefix + "down_proj.weight", new long[]{hidden, inter});
                }
            } else {
                requireBf16Tensor(weights, prefix + "mlp.gate_proj.weight", new long[]{inter, hidden});
                requireBf16Tensor(weights, prefix + "mlp.up_proj.weight", new long[]{inter, hidden});
                requireBf16Tensor(weights, prefix + "mlp.down_proj.weight", new long[]{hidden, inter});
            }
        }

        // Final RMSNorm
        requireBf16Tensor(weights, "norm.weight", new long[]{hidden});
    }

    private static void requireBf16Tensor(SafeTensorsFile weights, String name, long[] expectedShape)
            throws IOException {
        if (!weights.hasTensor(name)) {
            throw new IOException("Missing required zenz_hc4 tensor: " + name);
        }
        TensorView view = weights.tensor(name);
        TensorInfo info = view.info();
        if (info.dtype() != DType.BF16) {
            throw new IOException(
                    "Tensor '" + name + "' must have dtype BF16, got " + info.dtype()
            );
        }
        if (!Arrays.equals(info.shape(), expectedShape)) {
            throw new IOException(
                    "Tensor '" + name + "' shape mismatch: expected " + Arrays.toString(expectedShape)
                            + ", got " + Arrays.toString(info.shape())
            );
        }
    }

    public ZenzConfig config() {
        return config;
    }

    public ZenzTokenizer tokenizer() {
        return tokenizer;
    }

    public ZenzEngramHash engramHash() {
        return engramHash;
    }

    public SafeTensorsFile weights() {
        return weights;
    }

    public boolean isOpen() {
        return !closed.get();
    }

    @Override
    public void close() throws IOException {
        if (closed.compareAndSet(false, true)) {
            weights.close();
        }
    }
}
