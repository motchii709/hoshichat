package io.github.motchii709.hoshichat.engine.mitsume;

import io.github.motchii709.hoshichat.engine.api.ConversionEngine;
import io.github.motchii709.hoshichat.engine.api.ConversionRequest;
import io.github.motchii709.hoshichat.engine.api.ConversionResult;
import io.github.motchii709.hoshichat.engine.api.EngineOptions;
import io.github.motchii709.hoshichat.engine.api.ModelRegistry;
import io.github.motchii709.hoshichat.engine.api.ModelSpec;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end verification against real {@code mitsume-v1} weights on CI
 * ({@code mitsume-v1-nano}, and {@code mitsume-v1-xsmall} if present).
 */
@EnabledIfEnvironmentVariable(named = "HOSHICHAT_REAL_MODEL_TESTS", matches = "true")
class MitsumeRealModelVerificationTest {
    private record TestCase(String reading, List<String> expectedSubstrings) {
    }

    private static final List<TestCase> CASES = List.of(
            new TestCase("きょうとではたらく", List.of("京都")),
            new TestCase("きょうはいいてんきですね", List.of("天気")),
            new TestCase("にほんごへんかん", List.of("日本語", "変換")),
            new TestCase("まいんくらふとであそぶ", List.of()),
            new TestCase("あしたはあめがふるかもしれません", List.of("雨"))
    );

    @Test
    void convertsRealJapaneseSentencesWithNanoAndXSmall() throws Exception {
        Path modelRoot = resolveModelRoot();
        System.out.println("[mitsume-real] Model root: " + modelRoot.toAbsolutePath());

        MitsumeEngineProvider provider = new MitsumeEngineProvider();
        int verifiedCount = 0;

        for (ModelSpec spec : List.of(ModelRegistry.MITSUME_NANO, ModelRegistry.MITSUME_XSMALL)) {
            if (!ModelRegistry.isDownloaded(spec, modelRoot)) {
                System.out.println("[mitsume-real] Skipping " + spec.modelId() + " (not downloaded under " + modelRoot + ")");
                continue;
            }
            verifyModel(provider, spec, modelRoot);
            verifiedCount++;
        }

        assertTrue(verifiedCount >= 1,
                "Expected at least mitsume-v1-nano or mitsume-v1-xsmall to be downloaded under " + modelRoot);
    }

    private static void verifyModel(MitsumeEngineProvider provider, ModelSpec spec, Path modelRoot) throws IOException {
        long loadStart = System.currentTimeMillis();
        try (ConversionEngine engine = provider.load(spec, modelRoot, EngineOptions.defaults())) {
            long loadMs = System.currentTimeMillis() - loadStart;
            System.out.printf("[mitsume-real] Loaded %s in %d ms (ready=%s)%n",
                    spec.modelId(), loadMs, engine.isReady());
            assertTrue(engine.isReady(), "Engine should be ready for " + spec.modelId());

            for (TestCase tc : CASES) {
                ConversionRequest request = new ConversionRequest(
                        tc.reading(),
                        "",
                        Map.of(),
                        Map.of(),
                        30_000L,
                        3
                );
                ConversionResult result = engine.convert(request);
                String text = result.topText().orElse("");
                System.out.printf(
                        "[mitsume-real][%s] '%s' -> '%s' (latency=%d ms, candidates=%d, fallback=%s, note=%s)%n",
                        spec.modelId(),
                        tc.reading(),
                        text,
                        result.latencyMs(),
                        result.candidates().size(),
                        result.fallbackUsed(),
                        result.note()
                );

                assertEquals("mitsume", result.engineId());
                assertEquals(spec.modelId(), result.modelId());
                assertFalse(result.fallbackUsed(),
                        "Expected real inference for " + spec.modelId() + ": " + tc.reading());
                assertFalse(text.isBlank(),
                        "Expected non-empty output for " + spec.modelId() + ": " + tc.reading());
                for (String expected : tc.expectedSubstrings()) {
                    assertTrue(
                            text.contains(expected),
                            "[" + spec.modelId() + "] Expected '" + text + "' (from '" + tc.reading()
                                    + "') to contain '" + expected + "'"
                    );
                }
            }
        }
    }

    private static Path resolveModelRoot() {
        String env = System.getenv("HOSHICHAT_MODEL_DIR");
        return (env == null || env.isBlank()) ? Path.of("models") : Path.of(env);
    }
}
