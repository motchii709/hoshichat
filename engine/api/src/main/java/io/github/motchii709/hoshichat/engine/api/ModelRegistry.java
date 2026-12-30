package io.github.motchii709.hoshichat.engine.api;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Registry of verified, pre-measured model artifacts supported by HoshiChat.
 */
public final class ModelRegistry {
    private static final String MITSUME_FAMILY = "mitsume";
    private static final String MITSUME_LICENSE = "Apache-2.0";
    private static final String MITSUME_ATTRIBUTION =
            "mitsume-v1 by sizumita (Apache-2.0); dictionary incorporates Mozc (BSD-3-Clause), "
                    + "SudachiDict (Apache-2.0), and Unicode data (Unicode License v3).";

    private static final String ZENZ_FAMILY = "zenz";
    private static final String ZENZ_LICENSE = "CC-BY-SA-4.0";
    private static final String ZENZ_ATTRIBUTION =
            "zenz-v3.5-xsmall by Keita Miwa / azooKey (CC-BY-SA 4.0) "
                    + "https://huggingface.co/Miwa-Keita/zenz-v3.5-xsmall";

    private static final String MITSUME_SHARED_BASE =
            "https://huggingface.co/sizumita/mitsume-v1-xsmall/resolve/main/";
    private static final String ZENZ_BASE =
            "https://huggingface.co/Miwa-Keita/zenz-v3.5-xsmall/resolve/main/";

    private static final ModelFileSpec MITSUME_SHARED_LEXICON = new ModelFileSpec(
            "lexicon.dict",
            MITSUME_SHARED_BASE + "lexicon.dict",
            157521310L,
            "d4bc2913c05dc6ef3133aea5f803853003175331b14c408ed58cc01d8feec583",
            "mitsume-v1/lexicon.dict"
    );
    private static final ModelFileSpec MITSUME_SHARED_ENGLISH = new ModelFileSpec(
            "english.dat",
            MITSUME_SHARED_BASE + "english.dat",
            5660506L,
            "53247a324f0baeb0da71999aabc991f364fc407209b1587fc9ab28263114e7e3",
            "mitsume-v1/english.dat"
    );
    private static final ModelFileSpec MITSUME_SHARED_VOCAB = new ModelFileSpec(
            "vocab.json",
            MITSUME_SHARED_BASE + "vocab.json",
            51838L,
            "14cc2904402d95ee037070133d0964663d34145d189dbc9997950d4d8c577bb7",
            "mitsume-v1/vocab.json"
    );

    public static final ModelSpec MITSUME_NANO = new ModelSpec(
            "mitsume-v1-nano",
            MITSUME_FAMILY,
            "mitsume v1 Nano",
            MITSUME_LICENSE,
            MITSUME_ATTRIBUTION,
            List.of(
                    new ModelFileSpec(
                            "model.safetensors",
                            "https://huggingface.co/sizumita/mitsume-v1-nano/resolve/main/model.safetensors",
                            19763268L,
                            "1033a6026f485999dbfff62eac9aed7956bcdbcb2ab6f8a6eace09eb7d6f9a79",
                            null
                    ),
                    new ModelFileSpec(
                            "config.json",
                            "https://huggingface.co/sizumita/mitsume-v1-nano/resolve/main/config.json",
                            5399L,
                            "4eb058ebef9c0089b3802c73b163e7cd06eeaf9b7590e7e19475766f7349f2ca",
                            null
                    ),
                    MITSUME_SHARED_LEXICON,
                    MITSUME_SHARED_ENGLISH,
                    MITSUME_SHARED_VOCAB
            )
    );

    public static final ModelSpec MITSUME_XSMALL = new ModelSpec(
            "mitsume-v1-xsmall",
            MITSUME_FAMILY,
            "mitsume v1 XSmall",
            MITSUME_LICENSE,
            MITSUME_ATTRIBUTION,
            List.of(
                    new ModelFileSpec(
                            "model.safetensors",
                            "https://huggingface.co/sizumita/mitsume-v1-xsmall/resolve/main/model.safetensors",
                            53345328L,
                            "7ad55a616891d16557354505facf59e7f1e813d2ef75c2c0a4d465bc506f7db2",
                            null
                    ),
                    new ModelFileSpec(
                            "config.json",
                            "https://huggingface.co/sizumita/mitsume-v1-xsmall/resolve/main/config.json",
                            5096L,
                            "55a6a722ab99d289b2ffdd864b3979d3dbde20c9e514b3042efc857224fd193a",
                            null
                    ),
                    MITSUME_SHARED_LEXICON,
                    MITSUME_SHARED_ENGLISH,
                    MITSUME_SHARED_VOCAB
            )
    );

    public static final ModelSpec MITSUME_SMALL = new ModelSpec(
            "mitsume-v1-small",
            MITSUME_FAMILY,
            "mitsume v1 Small",
            MITSUME_LICENSE,
            MITSUME_ATTRIBUTION,
            List.of(
                    new ModelFileSpec(
                            "model.safetensors",
                            "https://huggingface.co/sizumita/mitsume-v1-small/resolve/main/model.safetensors",
                            87601584L,
                            "2efa5698c2ae8cbb483230132d7db03fbbe52d3f8993caa9270c4b27ec3a0157",
                            null
                    ),
                    new ModelFileSpec(
                            "config.json",
                            "https://huggingface.co/sizumita/mitsume-v1-small/resolve/main/config.json",
                            5107L,
                            "bc4045353563f5b1aa564cdec2a80f16209df70a2666ef2437c121dbc995add4",
                            null
                    ),
                    MITSUME_SHARED_LEXICON,
                    MITSUME_SHARED_ENGLISH,
                    MITSUME_SHARED_VOCAB
            )
    );

    public static final ModelSpec MITSUME_MEDIUM = new ModelSpec(
            "mitsume-v1-medium",
            MITSUME_FAMILY,
            "mitsume v1 Medium",
            MITSUME_LICENSE,
            MITSUME_ATTRIBUTION,
            List.of(
                    new ModelFileSpec(
                            "model.safetensors",
                            "https://huggingface.co/sizumita/mitsume-v1-medium/resolve/main/model.safetensors",
                            442977872L,
                            "672ab473614efece38238f03e98df313440d09c7c424b7c693aba9372316f85b",
                            null
                    ),
                    new ModelFileSpec(
                            "config.json",
                            "https://huggingface.co/sizumita/mitsume-v1-medium/resolve/main/config.json",
                            5219L,
                            "f01c1af6daf9289586228464d5ac788912e57901ae71af11856d1b3ec7d75aec",
                            null
                    ),
                    MITSUME_SHARED_LEXICON,
                    MITSUME_SHARED_ENGLISH,
                    MITSUME_SHARED_VOCAB
            )
    );

    public static final ModelSpec ZENZ_V35_XSMALL = new ModelSpec(
            "zenz-v3.5-xsmall",
            ZENZ_FAMILY,
            "zenz v3.5 XSmall",
            ZENZ_LICENSE,
            ZENZ_ATTRIBUTION,
            List.of(
                    new ModelFileSpec(
                            "model.safetensors",
                            ZENZ_BASE + "model.safetensors",
                            62409640L,
                            "63e6a354f3b51808221ab8165417f9d8800810c6c75c1cef922ba3aea80a43e9",
                            null
                    ),
                    new ModelFileSpec(
                            "config.json",
                            ZENZ_BASE + "config.json",
                            802L,
                            "af158f991f814b915562deb0d6a635a472f40943d7c59dda0def2793ee2d5e04",
                            null
                    ),
                    new ModelFileSpec(
                            "vocab.json",
                            ZENZ_BASE + "vocab.json",
                            104544L,
                            "67fd752abb091e649a9bb08bcb2b52b27cd6e3893ff5ee6e391e5555c0a90e0f",
                            null
                    ),
                    new ModelFileSpec(
                            "merges.txt",
                            ZENZ_BASE + "merges.txt",
                            44804L,
                            "dde8cf4cc72f4d6eb7461a1c7dde6847916f0ad405395238aaf67501e2803ca7",
                            null
                    ),
                    new ModelFileSpec(
                            "tokenizer_config.json",
                            ZENZ_BASE + "tokenizer_config.json",
                            1030L,
                            "6991de1d31cfc9dc8b3c98012a6a5d672f5df8e04bbd4ffef26df6f979d80fce",
                            null
                    ),
                    new ModelFileSpec(
                            "special_tokens_map.json",
                            ZENZ_BASE + "special_tokens_map.json",
                            548L,
                            "8824f125aa522027bdd92cd6ca33f51f716e2eef3664689d4168b40f47d3560f",
                            null
                    )
            )
    );

    private static final List<ModelSpec> ALL_MODELS = List.of(
            MITSUME_NANO,
            MITSUME_XSMALL,
            MITSUME_SMALL,
            MITSUME_MEDIUM,
            ZENZ_V35_XSMALL
    );

    private static final Map<String, ModelSpec> BY_ID;

    static {
        Map<String, ModelSpec> map = new LinkedHashMap<>();
        for (ModelSpec spec : ALL_MODELS) {
            map.put(spec.modelId(), spec);
        }
        BY_ID = Collections.unmodifiableMap(map);
    }

    private ModelRegistry() {
    }

    public static List<ModelSpec> all() {
        return ALL_MODELS;
    }

    public static List<ModelSpec> byFamily(String familyId) {
        if (familyId == null || familyId.isBlank()) {
            return List.of();
        }
        List<ModelSpec> matches = new ArrayList<>();
        for (ModelSpec spec : ALL_MODELS) {
            if (spec.familyId().equals(familyId)) {
                matches.add(spec);
            }
        }
        return List.copyOf(matches);
    }

    public static Optional<ModelSpec> findById(String modelId) {
        if (modelId == null || modelId.isBlank()) {
            return Optional.empty();
        }
        return Optional.ofNullable(BY_ID.get(modelId));
    }

    public static boolean isDownloaded(ModelSpec spec, Path modelRootDir) {
        return missingFiles(spec, modelRootDir).isEmpty();
    }

    public static List<ModelFileSpec> missingFiles(ModelSpec spec, Path modelRootDir) {
        Objects.requireNonNull(spec, "spec must not be null");
        Objects.requireNonNull(modelRootDir, "modelRootDir must not be null");
        List<ModelFileSpec> missing = new ArrayList<>();
        for (ModelFileSpec file : spec.files()) {
            Path resolved = file.resolvePath(modelRootDir, spec.modelId());
            if (!Files.isRegularFile(resolved)) {
                missing.add(file);
                continue;
            }
            try {
                long actualSize = Files.size(resolved);
                if (file.sizeBytes() > 0L && actualSize != file.sizeBytes()) {
                    missing.add(file);
                }
            } catch (IOException e) {
                missing.add(file);
            }
        }
        return List.copyOf(missing);
    }
}
