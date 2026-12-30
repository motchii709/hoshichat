package io.github.motchii709.hoshichat.engine.mitsume;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class EnglishDatReaderTest {

    @TempDir
    Path tempDir;

    private static final String SAMPLE_ENGLISH_DAT =
            "mitsume-english 1\r\n"
                    + "#words\r\n"
                    + "id\t262702\tID\r\n"
                    + "cm\t146577\tcm\tCM\r\n"
                    + "github\t9000\tGitHub\tgithub\r\n"
                    + "#en grams 1\r\n"
                    + "^^^g\t10.0\r\n"
                    + "^^gi\t10.0\r\n"
                    + "^git\t10.0\r\n"
                    + "gith\t10.0\r\n"
                    + "ithu\t10.0\r\n"
                    + "thub\t10.0\r\n"
                    + "hub$\t10.0\r\n"
                    + "#en contexts 1\r\n"
                    + "^^^\t10.0\r\n"
                    + "^^g\t10.0\r\n"
                    + "^gi\t10.0\r\n"
                    + "git\t10.0\r\n"
                    + "ith\t10.0\r\n"
                    + "thu\t10.0\r\n"
                    + "hub\t10.0\r\n"
                    + "#ja grams 0\r\n"
                    + "k\t20.0\r\n"
                    + "a\t20.0\r\n"
                    + "ka\t15.0\r\n"
                    + "n\t20.0\r\n"
                    + "an\t15.0\r\n"
                    + "kan\t12.0\r\n"
                    + "#ja contexts 0\r\n"
                    + "\t100.0\r\n"
                    + "k\t20.0\r\n"
                    + "a\t20.0\r\n"
                    + "ka\t15.0\r\n";

    @Test
    void parsesMultiSectionFileAndLooksUpWords() throws IOException {
        Path file = tempDir.resolve("english.dat");
        Files.writeString(file, SAMPLE_ENGLISH_DAT, StandardCharsets.UTF_8);

        EnglishDatReader reader = EnglishDatReader.open(file);
        assertEquals(3, reader.wordCount());
        assertFalse(reader.isEmpty());
        assertEquals(6, reader.maxLen());
        assertTrue(reader.isAscii());
        assertTrue(reader.englishModel().hasBounds());
        assertFalse(reader.japaneseModel().hasBounds());

        Optional<EnglishDatReader.WordEntry> id = reader.lookup("ID");
        assertTrue(id.isPresent());
        assertEquals(262702L, id.get().count());
        assertEquals(List.of("ID"), id.get().surfaces());

        Optional<EnglishDatReader.WordEntry> cm = reader.lookup("cm");
        assertTrue(cm.isPresent());
        assertEquals(146577L, cm.get().count());
        assertEquals(List.of("cm", "CM"), cm.get().surfaces());

        Optional<EnglishDatReader.WordEntry> github = reader.lookup("GitHub");
        assertTrue(github.isPresent());
        assertEquals(9000L, github.get().count());
        assertEquals(List.of("GitHub", "github"), github.get().surfaces());

        assertTrue(reader.lookup("missing").isEmpty());
    }

    @Test
    void computesFourGramLogProbAndTypedScore() throws IOException {
        EnglishDatReader reader = EnglishDatReader.parse(SAMPLE_ENGLISH_DAT);

        // Verify exact formula for "github" under the English model (7 bounded positions, all seen 10/10)
        double expectedStep = Math.log((10.0 + 0.1) / (10.0 + 0.1 * 28.0));
        assertEquals(7.0 * expectedStep, reader.englishModel().logp("github"), 1e-12);

        // Verify empty-context unigram backoff on Japanese model for "k"
        double expectedJaK = Math.log((20.0 + 0.1) / (100.0 + 0.1 * 28.0));
        assertEquals(expectedJaK, reader.japaneseModel().logp("k"), 1e-12);

        // English word should score strongly positive; Japanese romaji "kan" should score negative
        assertTrue(reader.typedScore("github") > 0.0);
        assertTrue(reader.typedScore("kan") < 0.0);
        assertEquals(0.0, reader.typedScore(""));
    }

    @Test
    void rejectsInvalidHeadersSectionsAndMissingModels() {
        assertThrows(IOException.class, () -> EnglishDatReader.parse("wrong header\n"));
        assertThrows(IOException.class, () -> EnglishDatReader.parse("mitsume-english 1\nfoo\t1\n"));
        assertThrows(IOException.class, () -> EnglishDatReader.parse("mitsume-english 1\n#bogus section\n"));
        assertThrows(IOException.class, () -> EnglishDatReader.parse(
                "mitsume-english 1\n#words\nid\t1\tID\n#en grams 1\na\t1.0\n#en contexts 1\n\t1.0\n"));
        assertThrows(IOException.class, () -> EnglishDatReader.parse(
                "mitsume-english 1\n#words\nid\tnotanumber\tID\n"));
    }
}
