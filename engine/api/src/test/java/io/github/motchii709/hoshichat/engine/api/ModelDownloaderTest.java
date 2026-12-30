package io.github.motchii709.hoshichat.engine.api;

import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ModelDownloaderTest {
    private HttpServer server;
    private URI baseUri;
    private Map<String, byte[]> payloads;
    private Map<String, AtomicInteger> requestCounts;
    private ModelDownloader downloader;

    @BeforeEach
    void setUp() throws IOException {
        payloads = new ConcurrentHashMap<>();
        requestCounts = new ConcurrentHashMap<>();
        server = HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        server.createContext("/", exchange -> {
            String path = exchange.getRequestURI().getPath();
            requestCounts.computeIfAbsent(path, k -> new AtomicInteger()).incrementAndGet();
            byte[] data = payloads.get(path);
            if (data == null) {
                exchange.sendResponseHeaders(404, -1);
                exchange.close();
                return;
            }
            exchange.sendResponseHeaders(200, data.length);
            try (OutputStream out = exchange.getResponseBody()) {
                out.write(data);
            }
        });
        server.start();
        int port = server.getAddress().getPort();
        baseUri = URI.create("http://127.0.0.1:" + port);
        downloader = new ModelDownloader(HttpClient.newHttpClient(), baseUri);
    }

    @AfterEach
    void tearDown() {
        if (server != null) {
            server.stop(0);
        }
    }

    @Test
    void downloadsVerifiesReportsProgressAndSkipsExisting(@TempDir Path root) throws IOException {
        byte[] weights = "dummy-model-weights-data".getBytes(StandardCharsets.UTF_8);
        byte[] sharedVocab = "{\"a\":1}".getBytes(StandardCharsets.UTF_8);
        payloads.put("/org/m1/model.bin", weights);
        payloads.put("/org/shared/vocab.json", sharedVocab);

        ModelSpec spec = new ModelSpec(
                "m1",
                "test",
                "Test Model 1",
                "Apache-2.0",
                "Test",
                List.of(
                        new ModelFileSpec(
                                "model.bin",
                                "https://huggingface.co/org/m1/model.bin",
                                weights.length,
                                sha256(weights),
                                null
                        ),
                        new ModelFileSpec(
                                "vocab.json",
                                "https://huggingface.co/org/shared/vocab.json",
                                sharedVocab.length,
                                sha256(sharedVocab),
                                "test/vocab.json"
                        )
                )
        );

        List<String> progressPaths = new ArrayList<>();
        downloader.downloadModel(spec, root, (modelId, rel, done, total, idx, count) -> {
            assertEquals("m1", modelId);
            assertEquals(2, count);
            progressPaths.add(rel + ":" + done + "/" + total);
        });

        Path weightsPath = root.resolve("m1/model.bin");
        Path vocabPath = root.resolve("shared/test/vocab.json");
        assertArrayEquals(weights, Files.readAllBytes(weightsPath));
        assertArrayEquals(sharedVocab, Files.readAllBytes(vocabPath));
        assertFalse(Files.exists(weightsPath.resolveSibling("model.bin.part")));
        assertFalse(Files.exists(vocabPath.resolveSibling("vocab.json.part")));
        assertTrue(progressPaths.contains("model.bin:" + weights.length + "/" + weights.length));
        assertTrue(progressPaths.contains("vocab.json:" + sharedVocab.length + "/" + sharedVocab.length));
        assertEquals(1, requestCounts.get("/org/m1/model.bin").get());
        assertEquals(1, requestCounts.get("/org/shared/vocab.json").get());

        // Second download skips both verified files without hitting the server
        downloader.downloadModel(spec, root);
        assertEquals(1, requestCounts.get("/org/m1/model.bin").get());
        assertEquals(1, requestCounts.get("/org/shared/vocab.json").get());

        // A second model sharing the same vocab only downloads its own weights
        byte[] weights2 = "second-model-weights".getBytes(StandardCharsets.UTF_8);
        payloads.put("/org/m2/model.bin", weights2);
        ModelSpec spec2 = new ModelSpec(
                "m2",
                "test",
                "Test Model 2",
                "Apache-2.0",
                "Test",
                List.of(
                        new ModelFileSpec(
                                "model.bin",
                                "https://huggingface.co/org/m2/model.bin",
                                weights2.length,
                                sha256(weights2),
                                null
                        ),
                        new ModelFileSpec(
                                "vocab.json",
                                "https://huggingface.co/org/shared/vocab.json",
                                sharedVocab.length,
                                sha256(sharedVocab),
                                "test/vocab.json"
                        )
                )
        );
        downloader.downloadModel(spec2, root);
        assertEquals(1, requestCounts.get("/org/m2/model.bin").get());
        assertEquals(1, requestCounts.get("/org/shared/vocab.json").get());
    }

    @Test
    void rejectsSha256MismatchAndCleansUpPartFile(@TempDir Path root) {
        byte[] body = "corrupted-payload".getBytes(StandardCharsets.UTF_8);
        payloads.put("/org/bad/model.bin", body);

        ModelSpec spec = new ModelSpec(
                "bad",
                "test",
                "Bad Model",
                "Apache-2.0",
                "Test",
                List.of(new ModelFileSpec(
                        "model.bin",
                        "https://huggingface.co/org/bad/model.bin",
                        body.length,
                        "0".repeat(64),
                        null
                ))
        );

        IOException ex = assertThrows(IOException.class, () -> downloader.downloadModel(spec, root));
        assertTrue(ex.getMessage().contains("SHA-256 mismatch"), "Unexpected message: " + ex.getMessage());

        Path target = root.resolve("bad/model.bin");
        assertFalse(Files.exists(target));
        assertFalse(Files.exists(target.resolveSibling("model.bin.part")));
    }

    @Test
    void rejectsSizeMismatchAndCleansUpPartFile(@TempDir Path root) {
        byte[] body = "short".getBytes(StandardCharsets.UTF_8);
        payloads.put("/org/short/model.bin", body);

        ModelSpec spec = new ModelSpec(
                "short",
                "test",
                "Short Model",
                "Apache-2.0",
                "Test",
                List.of(new ModelFileSpec(
                        "model.bin",
                        "https://huggingface.co/org/short/model.bin",
                        body.length + 10L,
                        sha256(body),
                        null
                ))
        );

        IOException ex = assertThrows(IOException.class, () -> downloader.downloadModel(spec, root));
        assertTrue(ex.getMessage().contains("Size mismatch"), "Unexpected message: " + ex.getMessage());

        Path target = root.resolve("short/model.bin");
        assertFalse(Files.exists(target));
        assertFalse(Files.exists(target.resolveSibling("model.bin.part")));
    }

    @Test
    void handlesHttp404AndRedownloadsCorruptedExistingFile(@TempDir Path root) throws IOException {
        ModelSpec missingSpec = new ModelSpec(
                "missing",
                "test",
                "Missing Model",
                "Apache-2.0",
                "Test",
                List.of(new ModelFileSpec(
                        "missing.bin",
                        "https://huggingface.co/org/missing/missing.bin",
                        4L,
                        "f".repeat(64),
                        null
                ))
        );
        IOException ex = assertThrows(IOException.class, () -> downloader.downloadModel(missingSpec, root));
        assertTrue(ex.getMessage().contains("404"), "Unexpected message: " + ex.getMessage());
        assertFalse(Files.exists(root.resolve("missing/missing.bin.part")));

        byte[] good = "abcd".getBytes(StandardCharsets.UTF_8);
        payloads.put("/org/fix/data.bin", good);
        ModelSpec fixSpec = new ModelSpec(
                "fix",
                "test",
                "Fix Model",
                "Apache-2.0",
                "Test",
                List.of(new ModelFileSpec(
                        "data.bin",
                        "https://huggingface.co/org/fix/data.bin",
                        good.length,
                        sha256(good),
                        null
                ))
        );
        Path target = root.resolve("fix/data.bin");
        Files.createDirectories(target.getParent());
        Files.write(target, "XXXX".getBytes(StandardCharsets.UTF_8)); // same size, wrong SHA-256

        downloader.downloadModel(fixSpec, root);
        assertArrayEquals(good, Files.readAllBytes(target));
        assertEquals(1, requestCounts.get("/org/fix/data.bin").get());
    }

    private static String sha256(byte[] data) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            return HexFormat.of().formatHex(md.digest(data));
        } catch (NoSuchAlgorithmException e) {
            throw new AssertionError(e);
        }
    }
}
