package io.github.motchii709.hoshichat.engine.api;

import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.ServiceLoader;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Coordinates conversion engine lifecycle, lock-free hot-swapping, bounded async execution,
 * request deadline enforcement, provider discovery, and fallback chaining:
 * active engine -> fallback engine -> romaji-only.
 */
public final class EngineManager implements AutoCloseable {
    public static final long DEFAULT_TIMEOUT_MS = 1500L;
    private static final int MAX_AUTO_THREADS = 4;

    private final AtomicReference<ConversionEngine> activeEngine = new AtomicReference<>();
    private final AtomicReference<ConversionEngine> fallbackEngine = new AtomicReference<>();
    private final ConcurrentHashMap<String, EngineProvider> providers = new ConcurrentHashMap<>();
    private final RomajiOnlyConversionEngine romajiFallback = new RomajiOnlyConversionEngine();
    private final ExecutorService executor;
    private final ExecutorService fallbackExecutor;
    private final long defaultTimeoutMs;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    public EngineManager() {
        this(null, null, defaultThreadCount(), DEFAULT_TIMEOUT_MS);
    }

    public EngineManager(int threads, long defaultTimeoutMs) {
        this(null, null, threads, defaultTimeoutMs);
    }

    public EngineManager(
            ConversionEngine initialEngine,
            ConversionEngine fallbackEngine,
            int threads,
            long defaultTimeoutMs
    ) {
        int poolSize = threads <= 0 ? defaultThreadCount() : threads;
        if (defaultTimeoutMs < 0L) {
            throw new IllegalArgumentException("defaultTimeoutMs must be >= 0, got: " + defaultTimeoutMs);
        }
        this.defaultTimeoutMs = defaultTimeoutMs;
        this.executor = Executors.newFixedThreadPool(poolSize, daemonThreadFactory("hoshichat-infer-"));
        this.fallbackExecutor = Executors.newSingleThreadExecutor(daemonThreadFactory("hoshichat-fallback-"));
        this.activeEngine.set(initialEngine);
        this.fallbackEngine.set(fallbackEngine);
        loadServiceProviders();
    }

    public void hotSwap(ConversionEngine next) {
        Objects.requireNonNull(next, "next engine must not be null");
        if (closed.get()) {
            safeClose(next);
            throw new IllegalStateException("EngineManager is closed");
        }
        ConversionEngine previous = activeEngine.getAndSet(next);
        if (previous != null && previous != next && previous != fallbackEngine.get() && previous != romajiFallback) {
            safeClose(previous);
        }
    }

    public void setFallbackEngine(ConversionEngine next) {
        if (closed.get()) {
            safeClose(next);
            throw new IllegalStateException("EngineManager is closed");
        }
        ConversionEngine previous = fallbackEngine.getAndSet(next);
        if (previous != null && previous != next && previous != activeEngine.get() && previous != romajiFallback) {
            safeClose(previous);
        }
    }

    public ConversionEngine activeEngine() {
        return activeEngine.get();
    }

    public ConversionEngine fallbackEngine() {
        return fallbackEngine.get();
    }

    public void registerProvider(EngineProvider provider) {
        Objects.requireNonNull(provider, "provider must not be null");
        String familyId = provider.familyId();
        if (familyId == null || familyId.isBlank()) {
            throw new IllegalArgumentException("provider familyId must not be blank");
        }
        providers.put(familyId, provider);
    }

    public Optional<EngineProvider> findProvider(String familyId) {
        if (familyId == null || familyId.isBlank()) {
            return Optional.empty();
        }
        return Optional.ofNullable(providers.get(familyId));
    }

    public List<EngineProvider> providers() {
        return List.copyOf(providers.values());
    }

    public int loadServiceProviders() {
        int loaded = 0;
        ServiceLoader<EngineProvider> loader = ServiceLoader.load(EngineProvider.class);
        for (EngineProvider provider : loader) {
            if (provider != null && provider.familyId() != null && !provider.familyId().isBlank()) {
                providers.putIfAbsent(provider.familyId(), provider);
                loaded++;
            }
        }
        return loaded;
    }

    public ConversionResult convert(ConversionRequest request) {
        Objects.requireNonNull(request, "request must not be null");
        long startNanos = System.nanoTime();
        long timeoutMs = resolveTimeoutMs(request);

        if (closed.get()) {
            return fallbackToRomaji(request, startNanos, "manager closed");
        }

        String failureReason = null;
        ConversionEngine active = activeEngine.get();
        if (active != null && active.isReady()) {
            Attempt attempt = executeWithTimeout(executor, active, request, timeoutMs);
            if (attempt.result != null && !attempt.result.candidates().isEmpty()) {
                return attempt.result;
            }
            failureReason = attempt.failureReason != null
                    ? attempt.failureReason
                    : describeEmptyResult(active.engineId(), attempt.result);
        } else if (active != null) {
            failureReason = "active engine not ready: " + active.engineId();
        } else {
            failureReason = "no active engine";
        }

        ConversionEngine fallback = fallbackEngine.get();
        if (fallback != null && fallback != active && fallback.isReady()) {
            Attempt fallbackAttempt = executeWithTimeout(fallbackExecutor, fallback, request, timeoutMs);
            if (fallbackAttempt.result != null && !fallbackAttempt.result.candidates().isEmpty()) {
                long elapsedMs = elapsedMillis(startNanos);
                String note = combineNotes(failureReason, fallbackAttempt.result.note());
                return new ConversionResult(
                        fallbackAttempt.result.candidates(),
                        elapsedMs,
                        fallbackAttempt.result.engineId(),
                        fallbackAttempt.result.modelId(),
                        true,
                        note
                );
            }
            String fallbackFailure = fallbackAttempt.failureReason != null
                    ? fallbackAttempt.failureReason
                    : describeEmptyResult(fallback.engineId(), fallbackAttempt.result);
            failureReason = combineNotes(failureReason, fallbackFailure);
        } else if (fallback != null && fallback != active) {
            failureReason = combineNotes(failureReason, "fallback engine not ready: " + fallback.engineId());
        }

        return fallbackToRomaji(request, startNanos, failureReason);
    }

    public boolean isClosed() {
        return closed.get();
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        executor.shutdownNow();
        fallbackExecutor.shutdownNow();
        ConversionEngine active = activeEngine.getAndSet(null);
        ConversionEngine fallback = fallbackEngine.getAndSet(null);
        safeClose(active);
        if (fallback != active) {
            safeClose(fallback);
        }
        safeClose(romajiFallback);
    }

    private Attempt executeWithTimeout(
            ExecutorService pool,
            ConversionEngine engine,
            ConversionRequest request,
            long timeoutMs
    ) {
        Future<ConversionResult> future;
        try {
            future = pool.submit(() -> engine.convert(request));
        } catch (RejectedExecutionException e) {
            return Attempt.failure("executor rejected task for " + engine.engineId());
        }

        try {
            ConversionResult result = timeoutMs > 0L
                    ? future.get(timeoutMs, TimeUnit.MILLISECONDS)
                    : future.get();
            if (result == null) {
                return Attempt.failure(engine.engineId() + " returned null");
            }
            return Attempt.success(result);
        } catch (TimeoutException e) {
            future.cancel(true);
            return Attempt.failure(engine.engineId() + " timed out after " + timeoutMs + "ms");
        } catch (InterruptedException e) {
            future.cancel(true);
            Thread.currentThread().interrupt();
            return Attempt.failure("interrupted while waiting for " + engine.engineId());
        } catch (ExecutionException e) {
            Throwable cause = e.getCause() != null ? e.getCause() : e;
            return Attempt.failure(engine.engineId() + " error: " + cause.getMessage());
        } catch (RuntimeException e) {
            return Attempt.failure(engine.engineId() + " error: " + e.getMessage());
        }
    }

    private ConversionResult fallbackToRomaji(ConversionRequest request, long startNanos, String reason) {
        long elapsedMs = elapsedMillis(startNanos);
        return new ConversionResult(
                List.of(new ConversionCandidate(request.readingHiragana(), 1.0f)),
                elapsedMs,
                RomajiOnlyConversionEngine.ENGINE_ID,
                RomajiOnlyConversionEngine.MODEL_ID,
                true,
                reason == null ? "" : reason
        );
    }

    private long resolveTimeoutMs(ConversionRequest request) {
        if (request.deadlineMs() > 0L) {
            return request.deadlineMs();
        }
        return defaultTimeoutMs;
    }

    private static String describeEmptyResult(String engineId, ConversionResult result) {
        if (result != null && !result.note().isEmpty()) {
            return engineId + " returned no candidates (" + result.note() + ")";
        }
        return engineId + " returned no candidates";
    }

    private static String combineNotes(String first, String second) {
        if (first == null || first.isBlank()) {
            return second == null ? "" : second;
        }
        if (second == null || second.isBlank()) {
            return first;
        }
        return first + "; " + second;
    }

    private static long elapsedMillis(long startNanos) {
        return Math.max(0L, TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNanos));
    }

    private static void safeClose(ConversionEngine engine) {
        if (engine == null) {
            return;
        }
        try {
            engine.close();
        } catch (RuntimeException ignored) {
            // Do not let a faulty engine block swap or shutdown
        }
    }

    private static int defaultThreadCount() {
        return Math.max(2, Math.min(MAX_AUTO_THREADS, Runtime.getRuntime().availableProcessors()));
    }

    private static ThreadFactory daemonThreadFactory(String prefix) {
        AtomicInteger counter = new AtomicInteger(1);
        return runnable -> {
            Thread thread = new Thread(runnable, prefix + counter.getAndIncrement());
            thread.setDaemon(true);
            return thread;
        };
    }

    private record Attempt(ConversionResult result, String failureReason) {
        static Attempt success(ConversionResult result) {
            return new Attempt(result, null);
        }

        static Attempt failure(String reason) {
            return new Attempt(null, reason);
        }
    }
}
