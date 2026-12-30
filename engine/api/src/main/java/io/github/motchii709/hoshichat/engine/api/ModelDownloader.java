package io.github.motchii709.hoshichat.engine.api;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Set;

/**
 * Downloads model files with streaming SHA-256 verification, atomic rename,
 * and automatic reuse of verified shared files.
 */
public final class ModelDownloader {
    private static final int BUFFER_SIZE = 64 * 1024;
    private static final long PROGRESS_STEP_BYTES = 256 * 1024;
    private static final Duration DEFAULT_CONNECT_TIMEOUT = Duration.ofSeconds(15);
    private static final Duration DEFAULT_REQUEST_TIMEOUT = Duration.ofMinutes(5);

    private final HttpClient httpClient;
    private final URI baseUriOverride;
    private final Duration requestTimeout;

    @FunctionalInterface
    public interface DownloadProgressListener {
        void onProgress(
                String modelId,
                String relativePath,
                long downloadedBytes,
                long totalBytes,
                int fileIndex,
                int totalFiles
        );
    }

    public ModelDownloader() {
        this(defaultHttpClient(), null, DEFAULT_REQUEST_TIMEOUT);
    }

    public ModelDownloader(HttpClient httpClient) {
        this(httpClient, null, DEFAULT_REQUEST_TIMEOUT);
    }

    public ModelDownloader(HttpClient httpClient, URI baseUriOverride) {
        this(httpClient, baseUriOverride, DEFAULT_REQUEST_TIMEOUT);
    }

    public ModelDownloader(HttpClient httpClient, URI baseUriOverride, Duration requestTimeout) {
        this.httpClient = Objects.requireNonNull(httpClient, "httpClient must not be null");
        this.baseUriOverride = baseUriOverride;
        this.requestTimeout = Objects.requireNonNull(requestTimeout, "requestTimeout must not be null");
    }

    public void downloadModel(ModelSpec spec, Path modelRootDir) throws IOException {
        downloadModel(spec, modelRootDir, null);
    }

    public void downloadModel(
            ModelSpec spec,
            Path modelRootDir,
            DownloadProgressListener listener
    ) throws IOException {
        Objects.requireNonNull(spec, "spec must not be null");
        Objects.requireNonNull(modelRootDir, "modelRootDir must not be null");
        List<ModelFileSpec> files = spec.files();
        Set<Path> processedTargets = new HashSet<>();
        int totalFiles = files.size();
        for (int i = 0; i < totalFiles; i++) {
            ModelFileSpec file = files.get(i);
            Path target = file.resolvePath(modelRootDir, spec.modelId()).toAbsolutePath().normalize();
            if (!processedTargets.add(target)) {
                reportProgress(listener, spec.modelId(), file.relativePath(), file.sizeBytes(), file.sizeBytes(), i, totalFiles);
                continue;
            }
            downloadFile(spec, file, modelRootDir, i, totalFiles, listener);
        }
    }

    public Path downloadFile(
            ModelSpec spec,
            ModelFileSpec file,
            Path modelRootDir,
            int fileIndex,
            int totalFiles,
            DownloadProgressListener listener
    ) throws IOException {
        Objects.requireNonNull(spec, "spec must not be null");
        Objects.requireNonNull(file, "file must not be null");
        Objects.requireNonNull(modelRootDir, "modelRootDir must not be null");

        Path target = file.resolvePath(modelRootDir, spec.modelId());
        Path parent = target.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }

        if (Files.isRegularFile(target) && verifyFile(target, file.sizeBytes(), file.sha256())) {
            long verifiedSize = Files.size(target);
            reportProgress(listener, spec.modelId(), file.relativePath(), verifiedSize, verifiedSize, fileIndex, totalFiles);
            return target;
        }

        Path partFile = target.resolveSibling(target.getFileName().toString() + ".part");
        URI requestUri = resolveRequestUri(file.url());
        HttpRequest request = HttpRequest.newBuilder(requestUri)
                .GET()
                .timeout(requestTimeout)
                .header("User-Agent", "HoshiChat-ModelDownloader/1.0")
                .build();

        try {
            HttpResponse<InputStream> response = httpClient.send(request, HttpResponse.BodyHandlers.ofInputStream());
            int statusCode = response.statusCode();
            try (InputStream body = response.body()) {
                if (statusCode != 200) {
                    throw new IOException("Unexpected HTTP status " + statusCode + " downloading " + requestUri);
                }

                long expectedTotal = file.sizeBytes() > 0L
                        ? file.sizeBytes()
                        : response.headers().firstValueAsLong("Content-Length").orElse(-1L);

                MessageDigest digest = newSha256Digest();
                long downloaded = 0L;
                long lastReported = 0L;
                byte[] buffer = new byte[BUFFER_SIZE];

                try (OutputStream out = Files.newOutputStream(partFile)) {
                    reportProgress(listener, spec.modelId(), file.relativePath(), 0L, expectedTotal, fileIndex, totalFiles);
                    int read;
                    while ((read = body.read(buffer)) != -1) {
                        out.write(buffer, 0, read);
                        digest.update(buffer, 0, read);
                        downloaded += read;
                        if (downloaded - lastReported >= PROGRESS_STEP_BYTES) {
                            reportProgress(
                                    listener,
                                    spec.modelId(),
                                    file.relativePath(),
                                    downloaded,
                                    expectedTotal,
                                    fileIndex,
                                    totalFiles
                            );
                            lastReported = downloaded;
                        }
                    }
                    out.flush();
                }

                if (file.sizeBytes() > 0L && downloaded != file.sizeBytes()) {
                    throw new IOException(
                            "Size mismatch for " + file.relativePath()
                                    + ": expected " + file.sizeBytes() + " bytes, got " + downloaded
                    );
                }

                String actualSha256 = HexFormat.of().formatHex(digest.digest());
                String expectedSha256 = file.sha256().toLowerCase(Locale.ROOT);
                if (!actualSha256.equals(expectedSha256)) {
                    throw new IOException(
                            "SHA-256 mismatch for " + file.relativePath()
                                    + ": expected " + expectedSha256 + ", got " + actualSha256
                    );
                }

                moveAtomically(partFile, target);
                reportProgress(
                        listener,
                        spec.modelId(),
                        file.relativePath(),
                        downloaded,
                        downloaded,
                        fileIndex,
                        totalFiles
                );
                return target;
            }
        } catch (InterruptedException e) {
            deleteQuietly(partFile);
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted while downloading " + requestUri, e);
        } catch (IOException | RuntimeException e) {
            deleteQuietly(partFile);
            if (e instanceof IOException ioe) {
                throw ioe;
            }
            throw new IOException("Failed to download " + requestUri + ": " + e.getMessage(), e);
        }
    }

    public static boolean verifyFile(Path file, long expectedSizeBytes, String expectedSha256) throws IOException {
        Objects.requireNonNull(file, "file must not be null");
        Objects.requireNonNull(expectedSha256, "expectedSha256 must not be null");
        if (!Files.isRegularFile(file)) {
            return false;
        }
        if (expectedSizeBytes > 0L && Files.size(file) != expectedSizeBytes) {
            return false;
        }
        String actual = sha256Hex(file);
        return actual.equals(expectedSha256.toLowerCase(Locale.ROOT));
    }

    public static String sha256Hex(Path file) throws IOException {
        Objects.requireNonNull(file, "file must not be null");
        MessageDigest digest = newSha256Digest();
        byte[] buffer = new byte[BUFFER_SIZE];
        try (InputStream in = new DigestInputStream(Files.newInputStream(file), digest)) {
            while (in.read(buffer) != -1) {
                // DigestInputStream updates digest as bytes are read
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    private URI resolveRequestUri(String originalUrl) {
        URI original = URI.create(originalUrl);
        if (baseUriOverride == null) {
            return original;
        }
        String base = baseUriOverride.toString();
        if (base.endsWith("/")) {
            base = base.substring(0, base.length() - 1);
        }
        String path = original.getRawPath();
        if (path == null || path.isEmpty()) {
            path = "/";
        } else if (!path.startsWith("/")) {
            path = "/" + path;
        }
        String query = original.getRawQuery();
        String combined = query == null || query.isEmpty() ? base + path : base + path + "?" + query;
        return URI.create(combined);
    }

    private static void moveAtomically(Path source, Path target) throws IOException {
        try {
            Files.move(source, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } catch (AtomicMoveNotSupportedException ignored) {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static void deleteQuietly(Path file) {
        if (file == null) {
            return;
        }
        try {
            Files.deleteIfExists(file);
        } catch (IOException ignored) {
            // Best-effort cleanup for partial downloads
        }
    }

    private static void reportProgress(
            DownloadProgressListener listener,
            String modelId,
            String relativePath,
            long downloadedBytes,
            long totalBytes,
            int fileIndex,
            int totalFiles
    ) {
        if (listener != null) {
            listener.onProgress(modelId, relativePath, downloadedBytes, totalBytes, fileIndex, totalFiles);
        }
    }

    private static MessageDigest newSha256Digest() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 algorithm not available", e);
        }
    }

    private static HttpClient defaultHttpClient() {
        return HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.NORMAL)
                .connectTimeout(DEFAULT_CONNECT_TIMEOUT)
                .build();
    }
}
