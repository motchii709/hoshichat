package io.github.motchii709.hoshichat.engine.mitsume;

import io.github.motchii709.hoshichat.engine.api.ConversionEngine;
import io.github.motchii709.hoshichat.engine.api.EngineOptions;
import io.github.motchii709.hoshichat.engine.api.EngineProvider;
import io.github.motchii709.hoshichat.engine.api.ModelRegistry;
import io.github.motchii709.hoshichat.engine.api.ModelSpec;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

/**
 * {@link EngineProvider} for the {@code mitsume} engine family.
 * Opens and validates the {@link MitsumeModelBundle} and initializes the full Pure Java
 * {@link MitsumeConversionEngine} (LatticeBuilder -> Pruner -> DagPruner -> 3-Tier CharLM Decoder).
 */
public final class MitsumeEngineProvider implements EngineProvider {
    public static final String FAMILY_ID = "mitsume";

    @Override
    public String familyId() {
        return FAMILY_ID;
    }

    @Override
    public List<ModelSpec> supportedModels() {
        return ModelRegistry.byFamily(FAMILY_ID);
    }

    @Override
    public ConversionEngine load(ModelSpec spec, Path modelRootDir, EngineOptions options) throws IOException {
        Objects.requireNonNull(spec, "spec");
        Objects.requireNonNull(modelRootDir, "modelRootDir");
        MitsumeModelBundle bundle = MitsumeModelBundle.open(spec, modelRootDir);
        int threads = options != null ? options.threads() : 0;
        try {
            return MitsumeConversionEngine.open(bundle, threads);
        } catch (IOException | RuntimeException e) {
            try {
                bundle.close();
            } catch (Exception closeError) {
                e.addSuppressed(closeError);
            }
            throw e;
        }
    }
}
