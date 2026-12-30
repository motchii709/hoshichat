package io.github.motchii709.hoshichat.engine.api;

/**
 * Pure Java conversion engine contract implemented by neural, API, and fallback engines.
 */
public interface ConversionEngine extends AutoCloseable {
    String engineId();

    String modelId();

    boolean isReady();

    ConversionResult convert(ConversionRequest request);

    @Override
    void close();
}
