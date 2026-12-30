package io.github.motchii709.hoshichat.engine.api;

import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.http.HttpClient;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GoogleAndRomajiEngineTest {
    private HttpServer server;
    private String endpointUrl;
    private AtomicInteger statusCode;
    private AtomicReference<String> responseBody;
    private List<String> capturedQueries;

    @BeforeEach
    void setUp() throws IOException {
        statusCode = new AtomicInteger(200);
        responseBody = new AtomicReference<>("[[\"きょう\",[\"今日\",\"京\",\"強\"]]]");
        capturedQueries = new CopyOnWriteArrayList<>();

        server = HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        server.createContext("/transliterate", exchange -> {
            capturedQueries.add(exchange.getRequestURI().getRawQuery());
            byte[] bytes = responseBody.get().getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().set("Content-Type", "application/json; charset=UTF-8");
            exchange.sendResponseHeaders(statusCode.get(), bytes.length);
            try (OutputStream out = exchange.getResponseBody()) {
                out.write(bytes);
            }
        });
        server.start();
        endpointUrl = "http://127.0.0.1:" + server.getAddress().getPort() + "/transliterate";
    }

    @AfterEach
    void tearDown() {
        if (server != null) {
            server.stop(0);
        }
    }

    @Test
    void romajiOnlyReturnsReadingUnchanged() {
        try (RomajiOnlyConversionEngine engine = new RomajiOnlyConversionEngine()) {
            assertEquals("romaji_only", engine.engineId());
            assertEquals("builtin", engine.modelId());
            assertTrue(engine.isReady());

            ConversionResult result = engine.convert(ConversionRequest.simple("こんにちは"));
            assertEquals("こんにちは", result.topText().orElseThrow());
            assertEquals(1.0f, result.candidates().get(0).score());
            assertFalse(result.fallbackUsed());

            engine.close();
            assertFalse(engine.isReady());
            assertTrue(engine.convert(ConversionRequest.simple("こんにちは")).candidates().isEmpty());
        }
    }

    @Test
    void googleEngineParsesCandidatesAndEncodesQuery() {
        try (GoogleConversionEngine engine = new GoogleConversionEngine(HttpClient.newHttpClient(), endpointUrl, 1000L)) {
            assertEquals("google", engine.engineId());
            assertEquals("google-transliterate-v1", engine.modelId());
            assertTrue(engine.isReady());

            ConversionRequest req = new ConversionRequest("きょう", "", Map.of(), Map.of(), 1000L, 2);
            ConversionResult result = engine.convert(req);

            assertEquals(2, result.candidates().size());
            assertEquals("今日", result.candidates().get(0).text());
            assertEquals("京", result.candidates().get(1).text());
            assertTrue(result.candidates().get(0).score() > result.candidates().get(1).score());
            assertFalse(result.fallbackUsed());
            assertEquals(1, capturedQueries.size());
            String query = capturedQueries.get(0);
            assertTrue(query.contains("langpair=ja-Hira%7Cja"), "Unexpected query: " + query);
            assertTrue(query.contains("text=%E3%81%8D%E3%82%87%E3%81%86"), "Unexpected query: " + query);
        }
    }

    @Test
    void googleEngineNormalizesFullWidthAsciiAndHandlesSpaces() {
        responseBody.set("[[\"てすと\",[\"テスト\",\"ＴＥＳＴ\"]],[\"いち\",[\"１２３！\"]]]");
        try (GoogleConversionEngine engine = new GoogleConversionEngine(HttpClient.newHttpClient(), endpointUrl, 1000L)) {
            ConversionResult result = engine.convert(ConversionRequest.simple("てすと いち"));
            assertEquals("テスト123! テスト123!", result.topText().orElseThrow());
            assertEquals(2, capturedQueries.size());
        }
        assertEquals("ABC123!", GoogleConversionEngine.toHalfWidthAscii("ＡＢＣ１２３！"));
    }

    @Test
    void googleEngineHandlesHttpErrorsAndMalformedJson() {
        try (GoogleConversionEngine engine = new GoogleConversionEngine(HttpClient.newHttpClient(), endpointUrl, 1000L)) {
            statusCode.set(500);
            responseBody.set("internal error");
            ConversionResult httpErr = engine.convert(ConversionRequest.simple("てすと"));
            assertTrue(httpErr.candidates().isEmpty());
            assertTrue(httpErr.note().contains("500"), "Unexpected note: " + httpErr.note());

            statusCode.set(200);
            responseBody.set("{not-json");
            ConversionResult parseErr = engine.convert(ConversionRequest.simple("てすと"));
            assertTrue(parseErr.candidates().isEmpty());
            assertFalse(parseErr.note().isEmpty());

            // Empty input skips HTTP call
            int before = capturedQueries.size();
            ConversionResult empty = engine.convert(ConversionRequest.simple(""));
            assertEquals("", empty.topText().orElseThrow());
            assertEquals(before, capturedQueries.size());
        }
    }

    @Test
    void googleEngineFailureFallsBackToRomajiInManager() {
        statusCode.set(503);
        responseBody.set("unavailable");

        GoogleConversionEngine google = new GoogleConversionEngine(HttpClient.newHttpClient(), endpointUrl, 1000L);
        try (EngineManager manager = new EngineManager(google, null, 2, 1000L)) {
            ConversionResult result = manager.convert(ConversionRequest.simple("ほしちゃん"));
            assertEquals(RomajiOnlyConversionEngine.ENGINE_ID, result.engineId());
            assertEquals("ほしちゃん", result.topText().orElseThrow());
            assertTrue(result.fallbackUsed());
            assertTrue(result.note().contains("503"), "Unexpected note: " + result.note());
        }
    }
}
