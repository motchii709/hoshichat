package io.github.motchii709.hoshichat.engine.zenz;

import io.github.motchii709.hoshichat.engine.api.ConversionEngine;
import io.github.motchii709.hoshichat.engine.api.EngineOptions;
import io.github.motchii709.hoshichat.engine.api.EngineProvider;
import io.github.motchii709.hoshichat.engine.api.ModelFileSpec;
import io.github.motchii709.hoshichat.engine.api.ModelRegistry;
import io.github.motchii709.hoshichat.engine.api.ModelSpec;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

/**
 * SPI {@link EngineProvider} for the {@code zenz} model family ({@code zenz_hc4}).
 */
public final class ZenzEngineProvider implements EngineProvider {
    public static final String FAMILY_ID = ZenzP0ConversionEngine.ENGINE_ID;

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
        if (!FAMILY_ID.equals(spec.familyId())) {
            throw new IllegalArgumentException(
                    "Unsupported model family for ZenzEngineProvider: '" + spec.familyId() + "'"
            );
        }

        Path configPath = resolveFile(spec, modelRootDir, ZenzModelBundle.CONFIG_FILE);
        Path vocabPath = resolveFile(spec, modelRootDir, ZenzModelBundle.VOCAB_FILE);
        Path mergesPath = resolveFile(spec, modelRootDir, ZenzModelBundle.MERGES_FILE);
        Path weightsPath = resolveFile(spec, modelRootDir, ZenzModelBundle.WEIGHTS_FILE);

        ZenzModelBundle bundle = ZenzModelBundle.open(configPath, vocabPath, mergesPath, weightsPath);
        try {
            return new ZenzConversionEngine(spec.modelId(), bundle);
        } catch (RuntimeException e) {
            try {
                bundle.close();
            } catch (Exception closeError) {
                e.addSuppressed(closeError);
            }
            throw e;
        }
    }

    private static Path resolveFile(ModelSpec spec, Path modelRootDir, String fileName) {
        if (spec.files() != null) {
            for (ModelFileSpec fileSpec : spec.files()) {
                String rel = fileSpec.relativePath();
                if (rel.equals(fileName) || rel.endsWith("/" + fileName)) {
                    return fileSpec.resolvePath(modelRootDir, spec.modelId());
                }
            }
        }
        return modelRootDir.resolve(spec.modelId()).resolve(fileName);
    }
}
