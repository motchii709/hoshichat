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
 * In P0, {@link #load} opens and validates the full {@link MitsumeModelBundle} and returns a
 * {@link MitsumeP0ConversionEngine}.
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
        return new MitsumeP0ConversionEngine(bundle);
    }
}
