package io.github.motchii709.hoshichat.commands;

import com.mojang.brigadier.Command;
import com.mojang.brigadier.context.CommandContext;
import io.github.motchii709.hoshichat.config.CommonConfigs;
import io.github.motchii709.hoshichat.engine.HoshiChatEngineService;
import io.github.motchii709.hoshichat.util.Converter;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.server.MinecraftServer;

public class EngineCommand {
    public static int status(CommandContext<CommandSourceStack> ctx) {
        String report = HoshiChatEngineService.get().statusReport();
        ctx.getSource().sendSuccess(() -> HoshiChatCommand.getComponent(report), false);
        return Command.SINGLE_SUCCESS;
    }

    public static int list(CommandContext<CommandSourceStack> ctx) {
        String report = HoshiChatEngineService.get().listModelsReport();
        ctx.getSource().sendSuccess(() -> HoshiChatCommand.getComponent(report), false);
        return Command.SINGLE_SUCCESS;
    }

    public static int download(CommandContext<CommandSourceStack> ctx) {
        String modelId = ctx.getArgument("modelId", String.class);
        CommandSourceStack source = ctx.getSource();
        MinecraftServer server = source.getServer();
        HoshiChatEngineService.EngineActionResult result = HoshiChatEngineService.get().downloadAsync(
                modelId,
                msg -> server.execute(() -> source.sendSuccess(() -> HoshiChatCommand.getComponent(msg), false))
        );
        if (result.success()) {
            source.sendSuccess(() -> HoshiChatCommand.getComponent(result.message()), true);
        } else {
            source.sendSuccess(() -> HoshiChatCommand.getErrorComponent(result.message()), false);
        }
        return Command.SINGLE_SUCCESS;
    }

    public static int set(CommandContext<CommandSourceStack> ctx) {
        String engineId = ctx.getArgument("engine", String.class);
        String modelId = null;
        try {
            modelId = ctx.getArgument("modelId", String.class);
        } catch (IllegalArgumentException ignored) {
            // Optional argument omitted.
        }
        HoshiChatEngineService service = HoshiChatEngineService.get();
        HoshiChatEngineService.EngineActionResult result = service.switchEngine(engineId, modelId);
        if (result.success()) {
            HoshiChatEngineService.EngineSettings applied = service.currentSettings();
            CommonConfigs.conversionEngine.set(applied.conversionEngine());
            CommonConfigs.neuralModelId.set(applied.neuralModelId());
            ctx.getSource().sendSuccess(() -> HoshiChatCommand.getComponent(result.message()), true);
        } else {
            ctx.getSource().sendSuccess(() -> HoshiChatCommand.getErrorComponent(result.message()), false);
        }
        return Command.SINGLE_SUCCESS;
    }

    public static int reload(CommandContext<CommandSourceStack> ctx) {
        HoshiChatEngineService.EngineActionResult result = HoshiChatEngineService.get().reload();
        if (result.success()) {
            ctx.getSource().sendSuccess(() -> HoshiChatCommand.getComponent(result.message()), true);
        } else {
            ctx.getSource().sendSuccess(() -> HoshiChatCommand.getErrorComponent(result.message()), false);
        }
        return Command.SINGLE_SUCCESS;
    }

    public static int bench(CommandContext<CommandSourceStack> ctx) {
        String romaji = ctx.getArgument("romaji", String.class);
        String hiragana = Converter.romajiToHiragana(romaji);
        CommandSourceStack source = ctx.getSource();
        MinecraftServer server = source.getServer();
        source.sendSuccess(() -> HoshiChatCommand.getComponent(
                "§7ベンチマーク実行中: §f" + romaji + " §7→ §f" + hiragana), false);
        HoshiChatEngineService.get().benchAsync(
                romaji,
                hiragana,
                msg -> server.execute(() -> source.sendSuccess(() -> HoshiChatCommand.getComponent(msg), false))
        );
        return Command.SINGLE_SUCCESS;
    }
}
