package io.github.motchii709.hoshichat.engine.api;

import java.util.List;

/**
 * Metadata describing a complete model artifact set and its licensing terms.
 */
public record ModelSpec(
        String modelId,
        String familyId,
        String displayName,
        String licenseId,
        String attribution,
        List<ModelFileSpec> files
) {
    public ModelSpec {
        if (modelId == null || modelId.isBlank()) {
            throw new IllegalArgumentException("modelId must not be blank");
        }
        if (familyId == null || familyId.isBlank()) {
            throw new IllegalArgumentException("familyId must not be blank");
        }
        displayName = (displayName == null || displayName.isBlank()) ? modelId : displayName;
        licenseId = licenseId == null ? "" : licenseId;
        attribution = attribution == null ? "" : attribution;
        files = files == null ? List.of() : List.copyOf(files);
    }

    public long totalSizeBytes() {
        long total = 0L;
        for (ModelFileSpec file : files) {
            total += file.sizeBytes();
        }
        return total;
    }
}
