package io.github.motchii709.hoshichat.commands;

import com.mojang.brigadier.Command;
import com.mojang.brigadier.context.CommandContext;
import io.github.motchii709.hoshichat.config.CommonConfigs;
import net.minecraft.commands.CommandSourceStack;

public class PermissionCommand {
    public static int allowPersonalSettings(CommandContext<CommandSourceStack> ctx) {
        CommonConfigs.allowPersonalSettings.set(ctx.getArgument("value", Boolean.class));
        ctx.getSource().sendSuccess(() -> HoshiChatCommand.getComponent(
                "個人設定の変更を", CommonConfigs.allowPersonalSettings.get() ? "許可" : "禁止", "しました。"),
                true
        );
            return Command.SINGLE_SUCCESS;
    }

    public static int allowAddingServerDictionary(CommandContext<CommandSourceStack> ctx) {
        CommonConfigs.allowAddingServerDictionary.set(ctx.getArgument("value", Boolean.class));
        ctx.getSource().sendSuccess(() -> HoshiChatCommand.getComponent(
                "サーバー辞書への単語の追加を", CommonConfigs.allowAddingServerDictionary.get() ? "許可" : "禁止", "しました。"),
                true
        );
        return Command.SINGLE_SUCCESS;
    }

    public static int allowRemovingServerDictionary(CommandContext<CommandSourceStack> ctx) {
        CommonConfigs.allowRemovingServerDictionary.set(ctx.getArgument("value", Boolean.class));
        ctx.getSource().sendSuccess(() -> HoshiChatCommand.getComponent(
                "サーバー辞書からの単語の削除を", CommonConfigs.allowRemovingServerDictionary.get() ? "許可" : "禁止", "しました。"),
                true
        );
        return Command.SINGLE_SUCCESS;
    }
}
