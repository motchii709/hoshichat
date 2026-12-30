package io.github.motchii709.hoshichat.engine.api;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

/**
 * Service provider interface (SPI) for registering conversion engine families.
 */
public interface EngineProvider {
    String familyId();

    List<ModelSpec> supportedModels();

    ConversionEngine load(ModelSpec spec, Path modelRootDir, EngineOptions options) throws IOException;
}
