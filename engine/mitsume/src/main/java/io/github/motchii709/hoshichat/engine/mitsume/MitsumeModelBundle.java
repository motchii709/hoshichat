package io.github.motchii709.hoshichat.engine.mitsume;

import io.github.motchii709.hoshichat.engine.api.ModelFileSpec;
import io.github.motchii709.hoshichat.engine.api.ModelSpec;
import io.github.motchii709.hoshichat.engine.safetensors.SafeTensorsFile;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Validated bundle holding all loaded resources for a {@code mitsume-v1} model:
 * {@link MitsumeConfig}, {@link MitsumeVocab}, {@link MtsmDictReader}, {@link EnglishDatReader},
 * and {@link SafeTensorsFile}.
 */
public final class MitsumeModelBundle implements AutoCloseable {
    private static final List<String> REQUIRED_PRUNER_TENSORS = List.of(
            "pruner.pos_emb.weight",
            "pruner.word_emb.int8",
            "pruner.word_emb.scale",
            "pruner.word_proj.weight",
            "pruner.kind_emb.weight",
            "pruner.len_emb.weight",
            "pruner.mcost_emb.weight",
            "pruner.scost_emb.weight",
            "pruner.seg_emb.weight",
            "pruner.rank_emb.weight",
            "pruner.surf_len_emb.weight",
            "pruner.surf_proj.weight",
            "pruner.span_proj.weight",
            "pruner.inter_span_proj.weight",
            "pruner.cond_proj.weight",
            "pruner.enc_norm.weight",
            "pruner.edge_norm.weight",
            "pruner.out_norm.weight",
            "pruner.stack.memory_norm.weight",
            "pruner.unary.0.weight",
            "pruner.unary.1.weight",
            "pruner.unary.3.weight",
            "pruner.left.weight",
            "pruner.right.weight"
    );

    private final String modelId;
    private final MitsumeConfig config;
    private final MitsumeVocab vocab;
    private final MtsmDictReader lexicon;
    private final EnglishDatReader english;
    private SafeTensorsFile safeTensors;
    private volatile boolean closed;

    private MitsumeModelBundle(
            String modelId,
            MitsumeConfig config,
            MitsumeVocab vocab,
            MtsmDictReader lexicon,
            EnglishDatReader english,
            SafeTensorsFile safeTensors) {
        this.modelId = modelId;
        this.config = config;
        this.vocab = vocab;
        this.lexicon = lexicon;
        this.english = english;
        this.safeTensors = safeTensors;
    }

    /** Opens and validates a {@code mitsume-v1} bundle using paths resolved from {@code spec}. */
    public static MitsumeModelBundle open(ModelSpec spec, Path modelRootDir) throws IOException {
        Objects.requireNonNull(spec, "spec");
        Objects.requireNonNull(modelRootDir, "modelRootDir");

        Path configPath = null;
        Path vocabPath = null;
        Path lexiconPath = null;
        Path englishPath = null;
        Path safetensorsPath = null;

        for (ModelFileSpec file : spec.files()) {
            Path resolved = file.resolvePath(modelRootDir, spec.modelId());
            String name = resolved.getFileName().toString();
            switch (name) {
                case "config.json" -> configPath = resolved;
                case "vocab.json" -> vocabPath = resolved;
                case "lexicon.dict" -> lexiconPath = resolved;
                case "english.dat" -> englishPath = resolved;
                case "model.safetensors" -> safetensorsPath = resolved;
                default -> {
                    // Ignore auxiliary files not required by P0.
                }
            }
        }

        requireResolved(configPath, spec.modelId(), "config.json");
        requireResolved(vocabPath, spec.modelId(), "vocab.json");
        requireResolved(lexiconPath, spec.modelId(), "lexicon.dict");
        requireResolved(englishPath, spec.modelId(), "english.dat");
        requireResolved(safetensorsPath, spec.modelId(), "model.safetensors");

        return open(spec.modelId(), configPath, vocabPath, lexiconPath, englishPath, safetensorsPath);
    }

    /** Opens and validates a {@code mitsume-v1} bundle from explicit file paths. */
    public static MitsumeModelBundle open(
            String modelId,
            Path configPath,
            Path vocabPath,
            Path lexiconPath,
            Path englishPath,
            Path safetensorsPath) throws IOException {
        Objects.requireNonNull(modelId, "modelId");
        Objects.requireNonNull(configPath, "configPath");
        Objects.requireNonNull(vocabPath, "vocabPath");
        Objects.requireNonNull(lexiconPath, "lexiconPath");
        Objects.requireNonNull(englishPath, "englishPath");
        Objects.requireNonNull(safetensorsPath, "safetensorsPath");

        MitsumeConfig config = MitsumeConfig.open(configPath);
        MitsumeVocab vocab = MitsumeVocab.open(vocabPath).applyConfig(config);
        EnglishDatReader english = EnglishDatReader.open(englishPath);

        MtsmDictReader lexicon = null;
        SafeTensorsFile safeTensors = null;
        boolean success = false;
        try {
            lexicon = MtsmDictReader.open(lexiconPath);
            safeTensors = SafeTensorsFile.open(safetensorsPath);
            validateCoreTensors(modelId, config, safeTensors);
            success = true;
            return new MitsumeModelBundle(modelId, config, vocab, lexicon, english, safeTensors);
        } finally {
            if (!success) {
                if (safeTensors != null) {
                    closeQuietly(safeTensors);
                }
                if (lexicon != null) {
                    lexicon.close();
                }
            }
        }
    }

    static void validateCoreTensors(String modelId, MitsumeConfig config, SafeTensorsFile st) throws IOException {
        List<String> missing = new ArrayList<>();

        for (String name : REQUIRED_PRUNER_TENSORS) {
            if (!st.hasTensor(name)) {
                missing.add(name);
            }
        }

        boolean hasSingleCharEmb = st.hasTensor("pruner.char_emb.weight");
        boolean hasTwoBandCharEmb = st.hasTensor("pruner.char_emb_head.weight")
                && st.hasTensor("pruner.char_emb_tail.weight")
                && st.hasTensor("pruner.char_emb_tail_proj.weight");
        if (!hasSingleCharEmb && !hasTwoBandCharEmb) {
            missing.add("pruner.char_emb.weight (or pruner.char_emb_{head,tail,tail_proj}.weight)");
        }

        int encoderLayers = config.pruner().layers();
        for (int i = 0; i < encoderLayers; i++) {
            requireTensor(st, "pruner.encoder.layers." + i + ".self_attn.in_proj_weight", missing);
            requireTensor(st, "pruner.encoder.layers." + i + ".self_attn.out_proj.weight", missing);
            requireTensor(st, "pruner.encoder.layers." + i + ".linear1.weight", missing);
            requireTensor(st, "pruner.encoder.layers." + i + ".linear2.weight", missing);
        }

        MitsumeConfig.PrunerHeadConfig head = config.pruner().head();
        if (head != null) {
            for (int i = 0; i < head.layers(); i++) {
                requireTensor(st, "pruner.stack.layers." + i + ".self_attn.in_proj_weight", missing);
                requireTensor(st, "pruner.stack.layers." + i + ".cross_attn.in_proj_weight", missing);
            }
        }

        MitsumeConfig.LmSection lm = config.lm();
        if (lm != null) {
            if (lm.shared() != null) {
                validateCharLm(lm.shared(), "lm.shared", st, missing);
            }
            if (lm.fwd() != null) {
                validateCharLm(lm.fwd(), "lm.fwd", st, missing);
            }
            if (lm.rev() != null) {
                validateCharLm(lm.rev(), "lm.rev", st, missing);
            }
        }

        if (!missing.isEmpty()) {
            throw new IOException("Model \"" + modelId + "\" is missing required safetensors tensors: "
                    + String.join(", ", missing));
        }
    }

    private static void validateCharLm(
            MitsumeConfig.CharLmConfig lmCfg,
            String defaultPrefix,
            SafeTensorsFile st,
            List<String> missing) {
        String prefix = (lmCfg.name() != null && !lmCfg.name().isBlank()) ? lmCfg.name() : defaultPrefix;
        requireTensor(st, prefix + ".norm.weight", missing);

        boolean hasSingleEmb = st.hasTensor(prefix + ".emb.weight");
        boolean hasTwoBandEmb = st.hasTensor(prefix + ".emb_head.weight")
                && st.hasTensor(prefix + ".emb_tail.weight")
                && st.hasTensor(prefix + ".emb_tail_proj.weight");
        if (!hasSingleEmb && !hasTwoBandEmb) {
            missing.add(prefix + ".emb.weight (or " + prefix + ".emb_{head,tail,tail_proj}.weight)");
        }

        if (lmCfg.isDecoupledApexFwd()) {
            requireTensor(st, prefix + ".attns.0.qkv.weight", missing);
            requireTensor(st, prefix + ".ffns.0.fc_gate.weight", missing);
        } else {
            requireTensor(st, prefix + ".blocks.0.qkv.weight", missing);
        }
    }

    private static void requireTensor(SafeTensorsFile st, String name, List<String> missing) {
        if (!st.hasTensor(name)) {
            missing.add(name);
        }
    }

    private static void requireResolved(Path path, String modelId, String fileName) throws IOException {
        if (path == null) {
            throw new IOException("ModelSpec \"" + modelId + "\" is missing required file entry: " + fileName);
        }
    }

    private static void closeQuietly(AutoCloseable closeable) {
        try {
            closeable.close();
        } catch (Exception ignored) {
            // Preserve the primary failure.
        }
    }

    public String modelId() {
        return modelId;
    }

    public MitsumeConfig config() {
        return config;
    }

    public MitsumeVocab vocab() {
        return vocab;
    }

    public MtsmDictReader lexicon() {
        return lexicon;
    }

    public EnglishDatReader english() {
        return english;
    }

    public synchronized SafeTensorsFile safeTensors() {
        return safeTensors;
    }

    /**
     * Closes and releases the {@link SafeTensorsFile} handle early once weights have been
     * quantized into memory, keeping lexicon/english/config/vocab intact.
     */
    public synchronized void releaseSafeTensors() {
        if (safeTensors != null) {
            SafeTensorsFile st = safeTensors;
            safeTensors = null;
            closeQuietly(st);
        }
    }

    public boolean isClosed() {
        return closed;
    }

    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;
        releaseSafeTensors();
        lexicon.close();
    }
}
