package io.github.motchii709.hoshichat.engine;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/** Test extraction of Converter.romajiToHiragana; loads the checked-in production mapping resource. */
final class ProductionRomajiConverter {
    private static final LinkedHashMap<String, String[]> hiraganaMap = new LinkedHashMap<>();

    static {
        var resource = ProductionRomajiConverter.class.getResource("/assets/hoshichat/romaji_to_hiragana.txt");
        if (Objects.isNull(resource)) throw new IllegalStateException("Missing production romaji map");
        try (var stream = resource.openStream();
             var reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) continue;
                String[] parts = line.split(":");
                if (parts.length == 2) {
                    hiraganaMap.put(parts[0], new String[]{parts[1], "0"});
                } else if (parts.length == 3) {
                    Integer.parseInt(parts[2]);
                    hiraganaMap.put(parts[0], new String[]{parts[1], parts[2]});
                }
            }
        } catch (java.io.IOException e) {
            throw new RuntimeException(e);
        }
    }

    private ProductionRomajiConverter() {}

    // Kept line-for-line equivalent to 1.20.1/common Converter.romajiToHiragana.
    static String romajiToHiragana(String romaji) {
        StringBuilder hiragana = new StringBuilder();
        int i = 0;
        while (i < romaji.length()) {
            boolean found = false;
            for (int j = 4; j >= 1; j--) {
                if (!(i + j <= romaji.length())) continue;
                String substring = romaji.substring(i, i + j);

                if (!hiraganaMap.containsKey(substring)) continue;
                hiragana.append(hiraganaMap.get(substring)[0]);
                i += j + Integer.parseInt(hiraganaMap.get(substring)[1]);
                found = true;
                break;
            }
            if (!found) {
                hiragana.append(romaji.charAt(i));
                i++;
            }
        }
        return hiragana.toString();
    }
}