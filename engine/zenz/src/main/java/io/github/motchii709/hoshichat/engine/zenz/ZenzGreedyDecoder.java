package io.github.motchii709.hoshichat.engine.zenz;

import java.util.Arrays;
import java.util.Objects;

/**
 * Greedy autoregressive decoder for {@code zenz_hc4} using {@link ZenzForward} and {@link ZenzKvCache}.
 */
public final class ZenzGreedyDecoder {
    public static final int DEFAULT_MAX_NEW_TOKENS = 128;

    public record DecodeOutput(
            String text,
            int[] tokenIds,
            float avgLogitScore,
            long latencyMs,
            boolean timedOut,
            boolean truncated
    ) {
        public DecodeOutput {
            text = text == null ? "" : text;
            tokenIds = tokenIds == null ? new int[0] : tokenIds.clone();
            latencyMs = Math.max(0L, latencyMs);
        }
    }

    private final ZenzConfig config;
    private final ZenzTokenizer tokenizer;
    private final ZenzForward forward;

    public ZenzGreedyDecoder(ZenzConfig config, ZenzTokenizer tokenizer, ZenzForward forward) {
        this.config = Objects.requireNonNull(config, "config");
        this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer");
        this.forward = Objects.requireNonNull(forward, "forward");
    }

    /**
     * Builds the {@code zenz} prompt (no BOS, matching the HF reference), prefills it, and runs
     * greedy decoding until {@code eosTokenId}, {@code maxNewTokensLimit}, or {@code deadlineMs}.
     */
    public DecodeOutput decode(
            String readingHiragana,
            String leftContext,
            long deadlineMs,
            int maxNewTokensLimit,
            ZenzKvCache cache,
            ZenzForward.Scratch scratch
    ) {
        Objects.requireNonNull(readingHiragana, "readingHiragana");
        Objects.requireNonNull(cache, "cache");
        Objects.requireNonNull(scratch, "scratch");
        if (maxNewTokensLimit <= 0) {
            throw new IllegalArgumentException("maxNewTokensLimit must be positive, got " + maxNewTokensLimit);
        }

        long startNanos = System.nanoTime();
        boolean hasDeadline = deadlineMs > 0L && deadlineMs <= Long.MAX_VALUE / 1_000_000L;
        long budgetNanos = hasDeadline ? deadlineMs * 1_000_000L : Long.MAX_VALUE;

        int maxPos = config.maxPositionEmbeddings();
        int maxPromptBudget = Math.max(1, maxPos - 1);
        int effectiveMaxPrompt = Math.min(tokenizer.maxPromptTokens(), maxPromptBudget);
        String prompt = tokenizer.buildPrompt(readingHiragana, leftContext, effectiveMaxPrompt);
        int[] promptIds = tokenizer.encode(prompt);

        if (promptIds.length == 0 || promptIds.length >= maxPos) {
            return new DecodeOutput("", new int[0], 0.0f, elapsedMs(startNanos), false, promptIds.length >= maxPos);
        }

        int maxNewTokens = Math.min(maxNewTokensLimit, maxPos - promptIds.length);
        float[] logits = new float[config.vocabSize()];
        forward.prefill(promptIds, cache, logits, scratch);

        int[] generated = new int[maxNewTokens];
        int generatedCount = 0;
        float logitSum = 0.0f;
        int eosId = config.eosTokenId();
        boolean timedOut = false;
        boolean truncated = true;

        for (int step = 0; step < maxNewTokens; step++) {
            if (hasDeadline && (System.nanoTime() - startNanos) >= budgetNanos) {
                timedOut = true;
                truncated = false;
                break;
            }

            int nextToken = ZenzForward.argmax(logits, config.vocabSize());
            if (nextToken == eosId) {
                truncated = false;
                break;
            }

            generated[generatedCount++] = nextToken;
            logitSum += logits[nextToken];

            if (step + 1 < maxNewTokens) {
                forward.forwardToken(nextToken, cache, logits, scratch);
            }
        }

        int[] outputIds = Arrays.copyOf(generated, generatedCount);
        String decoded = tokenizer.decode(outputIds, true).replace('\u3000', ' ');
        float avgScore = generatedCount > 0 ? logitSum / generatedCount : 0.0f;
        return new DecodeOutput(decoded, outputIds, avgScore, elapsedMs(startNanos), timedOut, truncated);
    }

    private static long elapsedMs(long startNanos) {
        return Math.max(0L, (System.nanoTime() - startNanos) / 1_000_000L);
    }
}
