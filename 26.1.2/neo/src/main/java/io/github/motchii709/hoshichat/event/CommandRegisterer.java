package io.github.motchii709.hoshichat.event;

import io.github.motchii709.hoshichat.commands.HoshiChatCommand;
import net.neoforged.neoforge.event.RegisterCommandsEvent;

public class CommandRegisterer {
    public static void registerCommands(RegisterCommandsEvent event) {
        HoshiChatCommand.register(event.getDispatcher());
    }
}
