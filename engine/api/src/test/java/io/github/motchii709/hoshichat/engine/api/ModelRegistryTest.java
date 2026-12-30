package io.github.motchii709.hoshichat.engine.api;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ModelRegistryTest {
    private static final Pattern SHA256_HEX = Pattern.compile("^[0-9a-f]{64}$");

    @Test
    void containsAllFiveExpectedModels() {
        List<ModelSpec> all = ModelRegistry.all();
        assertEquals(5, all.size());
        Set<String> ids = all.stream().map(ModelSpec::modelId).collect(Collectors.toSet());
        assertEquals(
                Set.of(
                        "mitsume-v1-nano",
                        "mitsume-v1-xsmall",
                        "mitsume-v1-small",
                        "mitsume-v1-medium",
                        "zenz-v3.5-xsmall"
                ),
                ids
        );
        assertEquals(4, ModelRegistry.byFamily("mitsume").size());
        assertEquals(1, ModelRegistry.byFamily("zenz").size());
        assertTrue(ModelRegistry.byFamily("unknown").isEmpty());
        assertTrue(ModelRegistry.byFamily(null).isEmpty());
        assertTrue(ModelRegistry.findById("mitsume-v1-xsmall").isPresent());
        assertTrue(ModelRegistry.findById("zenz-v3.5-xsmall").isPresent());
        assertTrue(ModelRegistry.findById("nonexistent").isEmpty());
        assertTrue(ModelRegistry.findById("").isEmpty());
    }

    @Test
    void allFilesHaveValidSha256SizesAndUrls() {
        for (ModelSpec spec : ModelRegistry.all()) {
            assertFalse(spec.files().isEmpty(), spec.modelId() + " should have files");
            assertFalse(spec.licenseId().isBlank(), spec.modelId() + " should have licenseId");
            assertFalse(spec.attribution().isBlank(), spec.modelId() + " should have attribution");
            long sum = 0L;
            for (ModelFileSpec file : spec.files()) {
                assertTrue(SHA256_HEX.matcher(file.sha256()).matches(),
                        "Invalid SHA-256 for " + spec.modelId() + "/" + file.relativePath() + ": " + file.sha256());
                assertTrue(file.sizeBytes() > 0L,
                        "Expected positive size for " + spec.modelId() + "/" + file.relativePath());
                assertTrue(file.url().startsWith("https://huggingface.co/"),
                        "Unexpected URL: " + file.url());
                sum += file.sizeBytes();
            }
            assertEquals(sum, spec.totalSizeBytes());
        }
    }

    @Test
    void mitsumeModelsShareDictionaryAndVocabFiles(@TempDir Path root) {
        List<ModelSpec> mitsumeModels = ModelRegistry.byFamily("mitsume");
        assertEquals(4, mitsumeModels.size());

        Set<Path> expectedShared = Set.of(
                root.resolve("shared").resolve("mitsume-v1/lexicon.dict"),
                root.resolve("shared").resolve("mitsume-v1/english.dat"),
                root.resolve("shared").resolve("mitsume-v1/vocab.json")
        );

        for (ModelSpec spec : mitsumeModels) {
            assertEquals(5, spec.files().size());
            Set<Path> actualShared = spec.files().stream()
                    .filter(ModelFileSpec::isShared)
                    .map(file -> file.resolvePath(root, spec.modelId()))
                    .collect(Collectors.toSet());
            assertEquals(expectedShared, actualShared, "Shared paths mismatch for " + spec.modelId());

            Path modelWeights = spec.files().get(0).resolvePath(root, spec.modelId());
            assertEquals(root.resolve(spec.modelId()).resolve("model.safetensors"), modelWeights);
        }

        assertEquals(6, ModelRegistry.ZENZ_V35_XSMALL.files().size());
        assertTrue(ModelRegistry.ZENZ_V35_XSMALL.files().stream().noneMatch(ModelFileSpec::isShared));
    }

    @Test
    void resolvePathRejectsTraversal(@TempDir Path root) {
        ModelFileSpec escapingModelFile = new ModelFileSpec(
                "../../evil.bin",
                "https://huggingface.co/example/evil.bin",
                10L,
                "0".repeat(64),
                null
        );
        assertThrows(IllegalArgumentException.class, () -> escapingModelFile.resolvePath(root, "m1"));

        ModelFileSpec escapingSharedFile = new ModelFileSpec(
                "evil.bin",
                "https://huggingface.co/example/evil.bin",
                10L,
                "0".repeat(64),
                "../../evil.bin"
        );
        assertThrows(IllegalArgumentException.class, () -> escapingSharedFile.resolvePath(root, "m1"));
    }

    @Test
    void detectsMissingAndDownloadedFiles(@TempDir Path root) throws IOException {
        ModelFileSpec localFile = new ModelFileSpec(
                "model.bin",
                "https://example.invalid/model.bin",
                5L,
                "a".repeat(64),
                null
        );
        ModelFileSpec sharedFile = new ModelFileSpec(
                "vocab.json",
                "https://example.invalid/vocab.json",
                3L,
                "b".repeat(64),
                "shared-fam/vocab.json"
        );
        ModelSpec spec = new ModelSpec("test-model", "test", "Test", "MIT", "Test", List.of(localFile, sharedFile));

        assertFalse(ModelRegistry.isDownloaded(spec, root));
        assertEquals(2, ModelRegistry.missingFiles(spec, root).size());

        Path localPath = localFile.resolvePath(root, spec.modelId());
        Files.createDirectories(localPath.getParent());
        Files.write(localPath, new byte[]{1, 2, 3}); // wrong size

        assertEquals(2, ModelRegistry.missingFiles(spec, root).size());

        Files.write(localPath, new byte[]{1, 2, 3, 4, 5});
        assertEquals(1, ModelRegistry.missingFiles(spec, root).size());

        Path sharedPath = sharedFile.resolvePath(root, spec.modelId());
        Files.createDirectories(sharedPath.getParent());
        Files.write(sharedPath, new byte[]{7, 8, 9});

        assertTrue(ModelRegistry.isDownloaded(spec, root));
        assertTrue(ModelRegistry.missingFiles(spec, root).isEmpty());
    }
}
