package io.github.motchii709.hoshichat.engine.api;

import java.nio.file.Path;
import java.util.Locale;
import java.util.Objects;

/**
 * Metadata describing a single downloadable file belonging to a {@link ModelSpec}.
 */
public record ModelFileSpec(
        String relativePath,
        String url,
        long sizeBytes,
        String sha256,
        String sharedRelativePath
) {
    public ModelFileSpec {
        if (relativePath == null || relativePath.isBlank()) {
            throw new IllegalArgumentException("relativePath must not be blank");
        }
        if (url == null || url.isBlank()) {
            throw new IllegalArgumentException("url must not be blank");
        }
        if (sizeBytes < 0L) {
            throw new IllegalArgumentException("sizeBytes must be >= 0, got: " + sizeBytes);
        }
        if (sha256 == null || sha256.isBlank()) {
            throw new IllegalArgumentException("sha256 must not be blank");
        }
        sha256 = sha256.toLowerCase(Locale.ROOT);
        sharedRelativePath = (sharedRelativePath == null || sharedRelativePath.isBlank())
                ? null
                : sharedRelativePath;
    }

    public boolean isShared() {
        return sharedRelativePath != null && !sharedRelativePath.isBlank();
    }

    public Path resolvePath(Path modelRootDir, String modelId) {
        Objects.requireNonNull(modelRootDir, "modelRootDir must not be null");
        Path normalizedRoot = modelRootDir.toAbsolutePath().normalize();
        Path resolved;
        if (sharedRelativePath != null && !sharedRelativePath.isBlank()) {
            resolved = modelRootDir.resolve("shared").resolve(sharedRelativePath);
        } else {
            Objects.requireNonNull(modelId, "modelId must not be null");
            if (modelId.isBlank()) {
                throw new IllegalArgumentException("modelId must not be blank");
            }
            resolved = modelRootDir.resolve(modelId).resolve(relativePath);
        }
        if (!resolved.toAbsolutePath().normalize().startsWith(normalizedRoot)) {
            throw new IllegalArgumentException("Resolved model file path escapes modelRootDir: " + resolved);
        }
        return resolved;
    }
}
