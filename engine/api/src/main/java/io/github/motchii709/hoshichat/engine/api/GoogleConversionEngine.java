package io.github.motchii709.hoshichat.engine.api;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonParseException;
import com.google.gson.JsonParser;

import java.io.IOException;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Conversion engine adapter backed by the Google CGI Transliterate API
 * (or a configurable compatible endpoint for offline testing).
 */
public final class GoogleConversionEngine implements ConversionEngine {
    public static final String ENGINE_ID = "google";
    public static final String MODEL_ID = "google-transliterate-v1";
    public static final String DEFAULT_ENDPOINT_URL = "https://www.google.com/transliterate";
    public static final long DEFAULT_TIMEOUT_MS = 1500L;

    private final HttpClient httpClient;
    private final URI endpointUri;
    private final long defaultTimeoutMs;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    public GoogleConversionEngine() {
        this(defaultHttpClient(), DEFAULT_ENDPOINT_URL, DEFAULT_TIMEOUT_MS);
    }

    public GoogleConversionEngine(HttpClient httpClient, String endpointUrl, long defaultTimeoutMs) {
        this(httpClient, URI.create(Objects.requireNonNull(endpointUrl, "endpointUrl must not be null")), defaultTimeoutMs);
    }

    public GoogleConversionEngine(HttpClient httpClient, URI endpointUri, long defaultTimeoutMs) {
        this.httpClient = Objects.requireNonNull(httpClient, "httpClient must not be null");
        this.endpointUri = Objects.requireNonNull(endpointUri, "endpointUri must not be null");
        if (defaultTimeoutMs < 0L) {
            throw new IllegalArgumentException("defaultTimeoutMs must be >= 0, got: " + defaultTimeoutMs);
        }
        this.defaultTimeoutMs = defaultTimeoutMs;
    }

    @Override
    public String engineId() {
        return ENGINE_ID;
    }

    @Override
    public String modelId() {
        return MODEL_ID;
    }

    @Override
    public boolean isReady() {
        return !closed.get();
    }

    @Override
    public ConversionResult convert(ConversionRequest request) {
        Objects.requireNonNull(request, "request must not be null");
        long startNanos = System.nanoTime();
        if (closed.get()) {
            return emptyResult(startNanos, "engine closed");
        }

        String reading = request.readingHiragana();
        if (reading.isEmpty()) {
            return new ConversionResult(
                    List.of(new ConversionCandidate("", 1.0f)),
                    elapsedMillis(startNanos),
                    ENGINE_ID,
                    MODEL_ID,
                    false,
                    ""
            );
        }

        long timeoutMs = resolveTimeoutMs(request);
        String[] parts = reading.split(" ", -1);
        List<String> primaryParts = new ArrayList<>(parts.length);
        List<String> singlePartExtras = List.of();
        int nonEmptyParts = 0;

        for (String part : parts) {
            if (part.isEmpty()) {
                primaryParts.add("");
                continue;
            }
            nonEmptyParts++;
            SegmentResponse segmentResponse;
            try {
                segmentResponse = querySegment(part, timeoutMs, request.maxCandidates());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return emptyResult(startNanos, "interrupted");
            } catch (IOException | JsonParseException | IllegalStateException | IllegalArgumentException e) {
                return emptyResult(startNanos, e.getMessage() != null ? e.getMessage() : e.getClass().getSimpleName());
            }
            if (segmentResponse.candidates.isEmpty()) {
                return emptyResult(startNanos, "empty response from google endpoint");
            }
            primaryParts.add(segmentResponse.candidates.get(0));
            if (nonEmptyParts == 1 && parts.length == 1) {
                singlePartExtras = segmentResponse.candidates;
            }
        }

        if (nonEmptyParts == 0) {
            return new ConversionResult(
                    List.of(new ConversionCandidate(reading, 1.0f)),
                    elapsedMillis(startNanos),
                    ENGINE_ID,
                    MODEL_ID,
                    false,
                    ""
            );
        }

        String primary = String.join(" ", primaryParts);
        List<ConversionCandidate> candidates = new ArrayList<>();
        Set<String> seen = new LinkedHashSet<>();
        if (seen.add(primary)) {
            candidates.add(new ConversionCandidate(primary, 1.0f));
        }
        if (parts.length == 1 && request.maxCandidates() > 1) {
            for (int i = 1; i < singlePartExtras.size() && candidates.size() < request.maxCandidates(); i++) {
                String extra = singlePartExtras.get(i);
                if (seen.add(extra)) {
                    candidates.add(new ConversionCandidate(extra, Math.max(0.0f, 1.0f - (0.01f * i))));
                }
            }
        }

        return new ConversionResult(
                candidates,
                elapsedMillis(startNanos),
                ENGINE_ID,
                MODEL_ID,
                false,
                ""
        );
    }

    @Override
    public void close() {
        closed.set(true);
    }

    private SegmentResponse querySegment(String hiragana, long timeoutMs, int maxCandidates)
            throws IOException, InterruptedException {
        URI uri = buildRequestUri(hiragana);
        HttpRequest.Builder builder = HttpRequest.newBuilder(uri)
                .GET()
                .header("User-Agent", "HoshiChat/1.0");
        if (timeoutMs > 0L) {
            builder.timeout(Duration.ofMillis(timeoutMs));
        }

        HttpResponse<String> response = httpClient.send(
                builder.build(),
                HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8)
        );
        if (response.statusCode() != 200) {
            throw new IOException("http_error: " + response.statusCode());
        }
        return parseResponse(response.body(), maxCandidates);
    }

    private URI buildRequestUri(String hiragana) {
        String encoded = URLEncoder.encode(hiragana, StandardCharsets.UTF_8);
        String base = endpointUri.toString();
        String separator = base.contains("?") ? "&" : "?";
        return URI.create(base + separator + "langpair=ja-Hira%7Cja&text=" + encoded);
    }

    static SegmentResponse parseResponse(String jsonBody, int maxCandidates) {
        JsonElement root = JsonParser.parseString(jsonBody);
        if (!root.isJsonArray()) {
            throw new JsonParseException("Expected top-level JSON array");
        }
        JsonArray segments = root.getAsJsonArray();
        if (segments.size() == 0) {
            return new SegmentResponse(List.of());
        }

        StringBuilder primaryBuilder = new StringBuilder();
        List<String> singleSegmentCandidates = new ArrayList<>();
        for (JsonElement element : segments) {
            if (!element.isJsonArray()) {
                throw new JsonParseException("Expected segment JSON array");
            }
            JsonArray pair = element.getAsJsonArray();
            if (pair.size() < 2 || !pair.get(1).isJsonArray()) {
                throw new JsonParseException("Expected [source, [candidates...]] segment");
            }
            JsonArray candidateArray = pair.get(1).getAsJsonArray();
            if (candidateArray.size() == 0) {
                String fallback = pair.get(0).isJsonPrimitive() ? pair.get(0).getAsString() : "";
                primaryBuilder.append(toHalfWidthAscii(fallback));
                if (segments.size() == 1) {
                    singleSegmentCandidates.add(toHalfWidthAscii(fallback));
                }
                continue;
            }
            String first = toHalfWidthAscii(candidateArray.get(0).getAsString());
            primaryBuilder.append(first);
            if (segments.size() == 1) {
                int limit = Math.max(1, maxCandidates);
                for (int i = 0; i < candidateArray.size() && singleSegmentCandidates.size() < limit; i++) {
                    singleSegmentCandidates.add(toHalfWidthAscii(candidateArray.get(i).getAsString()));
                }
            }
        }

        if (segments.size() == 1 && !singleSegmentCandidates.isEmpty()) {
            return new SegmentResponse(singleSegmentCandidates);
        }
        return new SegmentResponse(List.of(primaryBuilder.toString()));
    }

    static String toHalfWidthAscii(String input) {
        StringBuilder out = new StringBuilder(input.length());
        for (int i = 0; i < input.length(); i++) {
            char c = input.charAt(i);
            if (c >= '\uFF01' && c <= '\uFF5E') {
                out.append((char) (c - 0xFEE0));
            } else {
                out.append(c);
            }
        }
        return out.toString();
    }

    private ConversionResult emptyResult(long startNanos, String note) {
        return new ConversionResult(
                List.of(),
                elapsedMillis(startNanos),
                ENGINE_ID,
                MODEL_ID,
                false,
                note
        );
    }

    private long resolveTimeoutMs(ConversionRequest request) {
        if (request.deadlineMs() > 0L) {
            return request.deadlineMs();
        }
        return defaultTimeoutMs;
    }

    private static long elapsedMillis(long startNanos) {
        return Math.max(0L, TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNanos));
    }

    private static HttpClient defaultHttpClient() {
        return HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.NORMAL)
                .connectTimeout(Duration.ofSeconds(5))
                .build();
    }

    record SegmentResponse(List<String> candidates) {
    }
}
