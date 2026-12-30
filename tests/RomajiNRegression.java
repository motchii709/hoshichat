import io.github.motchii709.hoshichat.engine.HoshiChatEngineService;
import io.github.motchii709.hoshichat.util.Converter;
import java.nio.file.Path;
import java.util.Map;

/** Standalone source regression. Run with each version's actual resource directory on classpath. */
public final class RomajiNRegression {
    private record Case(String input, String direct, String service) {}
    private static final Case[] CASES = {
        new Case("konnichiwa", "こんにちわ", "こんにちわ"),
        new Case("konnichiha", "こんにちは", "こんにちは"),
        new Case("annai", "あんない", "あんない"),
        new Case("kanna", "かんな", "かんな"),
        new Case("kanni", "かんに", "かんに"),
        new Case("kannu", "かんぬ", "かんぬ"),
        new Case("kanne", "かんね", "かんね"),
        new Case("kanno", "かんの", "かんの"),
        new Case("kannya", "かんにゃ", "かんにゃ"),
        new Case("kannyi", "かんにぃ", "かんにぃ"),
        new Case("kannyu", "かんにゅ", "かんにゅ"),
        new Case("kannye", "かんにぇ", "かんにぇ"),
        new Case("kannyo", "かんにょ", "かんにょ"),
        new Case("kann", "かん", "かん"),
        new Case("kannk", "かんk", "かんk"),
        new Case("kanny", "かんy", "かんy"),
        new Case("kannka", "かんか", "かんか"),
        new Case("kanka", "かんか", "かんか"),
        new Case("kanpai", "かんぱい", "かんぱい"),
        new Case("kani", "かに", "かに"),
        new Case("kanya", "かにゃ", "かにゃ"),
        new Case("kan'ni", "かんに", "かん'に"),
        new Case("ohayou sekai", "おはよう せかい", "おはよう せかい"),
        new Case("arigatou", "ありがとう", "ありがとう"),
        new Case("watashi wa genki desu", "わたし わ げんき です", "わたし わ げんき です"),
        new Case("modoru", "もどる", "もどる"),
        new Case("Minecraftmodoru", null, "Minecraftもどる"),
        new Case("Minecrafttaberu", null, "Minecraftたべる"),
        new Case("Konnichiwa", null, "Konnichiwa"),
        new Case("sharesite", null, "shareして"),
        new Case("https://example.com", null, "https://example.com")
    };
    public static void main(String[] args) {
        var service = HoshiChatEngineService.get();
        service.setSettingsSupplier(() -> new HoshiChatEngineService.EngineSettings(
                HoshiChatEngineService.ENGINE_ROMAJI_ONLY, null, false, 1, 1500, false, Path.of(".source-qa-models")));
        service.start();
        int checks = 0, failures = 0;
        try {
            for (Case c : CASES) {
                String direct = Converter.romajiToHiragana(c.input());
                String converted = service.convertRomajiSegmented(c.input(), Map.of(), Map.of(),
                        Converter::romajiToHiragana, (h, ctx) -> service.convertHiragana(h, ctx, Map.of(), Map.of()));
                boolean okDirect = c.direct()==null || c.direct().equals(direct);
                boolean okService = c.service()==null || c.service().equals(converted);
                checks += (c.direct()==null?0:1) + (c.service()==null?0:1);
                failures += (okDirect?0:1) + (okService?0:1);
                System.out.printf("%s %s => direct=%s | service=%s%n", okDirect && okService ? "PASS":"FAIL",
                        c.input(), direct, converted);
            }
        } finally {
            service.shutdown();
        }
        System.out.printf("RESULT %d/%d passed%n", checks-failures, checks);
        if (failures != 0) System.exit(1);
    }
}
