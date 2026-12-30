package io.github.motchii709.hoshichat.engine.api;

import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Function;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class EngineManagerTest {

    @Test
    void hotSwapReplacesActiveEngineAndClosesPrevious() {
        StubEngine first = new StubEngine("first", "m1", req -> "漢字1:" + req.readingHiragana());
        StubEngine second = new StubEngine("second", "m2", req -> "漢字2:" + req.readingHiragana());

        try (EngineManager manager = new EngineManager(first, null, 2, 1000L)) {
            ConversionResult r1 = manager.convert(ConversionRequest.simple("てすと"));
            assertEquals("first", r1.engineId());
            assertEquals("漢字1:てすと", r1.topText().orElseThrow());
            assertFalse(r1.fallbackUsed());
            assertFalse(first.isClosed());

            manager.hotSwap(second);
            assertTrue(first.isClosed());
            assertFalse(second.isClosed());

            ConversionResult r2 = manager.convert(ConversionRequest.simple("てすと"));
            assertEquals("second", r2.engineId());
            assertEquals("漢字2:てすと", r2.topText().orElseThrow());
            assertFalse(r2.fallbackUsed());
        }

        assertTrue(second.isClosed());
    }

    @Test
    void timeoutFallsBackToBackupEngine() {
        StubEngine slow = new StubEngine("slow", "m-slow", req -> {
            try {
                Thread.sleep(2000L);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("interrupted", e);
            }
            return "too-late";
        });
        StubEngine backup = new StubEngine("backup", "m-backup", req -> "予備:" + req.readingHiragana());

        try (EngineManager manager = new EngineManager(slow, backup, 1, 1000L)) {
            ConversionRequest request = new ConversionRequest("おはよ", "", Map.of(), Map.of(), 120L, 3);
            long start = System.nanoTime();
            ConversionResult result = manager.convert(request);
            long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - start);

            assertTrue(elapsedMs < 1000L, "Expected fast fallback, took " + elapsedMs + "ms");
            assertEquals("backup", result.engineId());
            assertEquals("予備:おはよ", result.topText().orElseThrow());
            assertTrue(result.fallbackUsed());
            assertTrue(result.note().contains("timed out"), "Unexpected note: " + result.note());
        }
    }

    @Test
    void exceptionAndNotReadyChainThroughFallbackToRomaji() {
        StubEngine broken = new StubEngine("broken", "m1", req -> {
            throw new IllegalStateException("boom");
        });
        StubEngine backup = new StubEngine("backup", "m2", req -> "成功");

        try (EngineManager manager = new EngineManager(broken, backup, 2, 500L)) {
            ConversionResult r1 = manager.convert(ConversionRequest.simple("あいう"));
            assertEquals("backup", r1.engineId());
            assertEquals("成功", r1.topText().orElseThrow());
            assertTrue(r1.fallbackUsed());
            assertTrue(r1.note().contains("boom"));

            StubEngine brokenBackup = new StubEngine("broken-backup", "m3", req -> {
                throw new RuntimeException("backup-boom");
            });
            manager.setFallbackEngine(brokenBackup);

            ConversionResult r2 = manager.convert(ConversionRequest.simple("かきく"));
            assertEquals(RomajiOnlyConversionEngine.ENGINE_ID, r2.engineId());
            assertEquals("かきく", r2.topText().orElseThrow());
            assertTrue(r2.fallbackUsed());
            assertTrue(r2.note().contains("boom"));
            assertTrue(r2.note().contains("backup-boom"));

            StubEngine unready = new StubEngine("unready", "m4", req -> "never", false);
            manager.hotSwap(unready);
            ConversionResult r3 = manager.convert(ConversionRequest.simple("さしす"));
            assertEquals(RomajiOnlyConversionEngine.ENGINE_ID, r3.engineId());
            assertEquals("さしす", r3.topText().orElseThrow());
            assertTrue(r3.fallbackUsed());
            assertTrue(r3.note().contains("not ready"));
        }
    }

    @Test
    void handlesConcurrentRequestsDuringHotSwap() throws Exception {
        StubEngine initial = new StubEngine("v1", "m1", req -> "v1:" + req.readingHiragana());
        StubEngine replacement = new StubEngine("v2", "m2", req -> "v2:" + req.readingHiragana());
        StubEngine backup = new StubEngine("backup", "mb", req -> "bk:" + req.readingHiragana());

        try (EngineManager manager = new EngineManager(initial, backup, 4, 1000L)) {
            ExecutorService callers = Executors.newFixedThreadPool(6);
            try {
                CountDownLatch startLatch = new CountDownLatch(1);
                List<Future<ConversionResult>> futures = new ArrayList<>();
                for (int i = 0; i < 24; i++) {
                    String reading = "かな" + i;
                    Callable<ConversionResult> task = () -> {
                        startLatch.await();
                        return manager.convert(ConversionRequest.simple(reading));
                    };
                    futures.add(callers.submit(task));
                }

                startLatch.countDown();
                manager.hotSwap(replacement);

                for (int i = 0; i < futures.size(); i++) {
                    ConversionResult result = futures.get(i).get(5, TimeUnit.SECONDS);
                    String expectedSuffix = "かな" + i;
                    String text = result.topText().orElseThrow();
                    assertTrue(text.endsWith(expectedSuffix), "Unexpected result: " + text);
                }
            } finally {
                callers.shutdownNow();
            }
        }
    }

    @Test
    void registersProvidersAndClosesCleanly() {
        StubEngine active = new StubEngine("a", "ma", ConversionRequest::readingHiragana);
        StubEngine backup = new StubEngine("b", "mb", ConversionRequest::readingHiragana);

        EngineManager manager = new EngineManager(active, backup, 2, 500L);
        EngineProvider provider = new EngineProvider() {
            @Override
            public String familyId() {
                return "custom";
            }

            @Override
            public List<ModelSpec> supportedModels() {
                return List.of();
            }

            @Override
            public ConversionEngine load(ModelSpec spec, Path modelRootDir, EngineOptions options) {
                return active;
            }
        };
        manager.registerProvider(provider);
        assertTrue(manager.findProvider("custom").isPresent());
        assertTrue(manager.findProvider("missing").isEmpty());
        assertTrue(manager.providers().contains(provider));

        manager.close();
        assertTrue(manager.isClosed());
        assertTrue(active.isClosed());
        assertTrue(backup.isClosed());

        // Idempotent close
        manager.close();

        StubEngine late = new StubEngine("late", "ml", ConversionRequest::readingHiragana);
        assertThrows(IllegalStateException.class, () -> manager.hotSwap(late));
        assertTrue(late.isClosed());

        ConversionResult afterClose = manager.convert(ConversionRequest.simple("てすと"));
        assertEquals(RomajiOnlyConversionEngine.ENGINE_ID, afterClose.engineId());
        assertEquals("てすと", afterClose.topText().orElseThrow());
        assertTrue(afterClose.fallbackUsed());
    }

    private static final class StubEngine implements ConversionEngine {
        private final String engineId;
        private final String modelId;
        private final Function<ConversionRequest, String> converter;
        private final boolean ready;
        private final AtomicBoolean closed = new AtomicBoolean(false);

        StubEngine(String engineId, String modelId, Function<ConversionRequest, String> converter) {
            this(engineId, modelId, converter, true);
        }

        StubEngine(String engineId, String modelId, Function<ConversionRequest, String> converter, boolean ready) {
            this.engineId = engineId;
            this.modelId = modelId;
            this.converter = converter;
            this.ready = ready;
        }

        @Override
        public String engineId() {
            return engineId;
        }

        @Override
        public String modelId() {
            return modelId;
        }

        @Override
        public boolean isReady() {
            return ready && !closed.get();
        }

        @Override
        public ConversionResult convert(ConversionRequest request) {
            String output = converter.apply(request);
            return new ConversionResult(
                    List.of(new ConversionCandidate(output, 1.0f)),
                    0L,
                    engineId,
                    modelId,
                    false,
                    ""
            );
        }

        @Override
        public void close() {
            closed.set(true);
        }

        boolean isClosed() {
            return closed.get();
        }
    }
}
