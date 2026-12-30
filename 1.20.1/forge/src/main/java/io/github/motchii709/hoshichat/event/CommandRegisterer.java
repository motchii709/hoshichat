package io.github.motchii709.hoshichat.event;

import io.github.motchii709.hoshichat.commands.HoshiChatCommand;
import net.minecraftforge.event.RegisterCommandsEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;
import net.minecraftforge.fml.common.Mod;

@Mod.EventBusSubscriber
public class CommandRegisterer {
    @SubscribeEvent
    public static void registerCommands(RegisterCommandsEvent event) {
        HoshiChatCommand.register(event.getDispatcher());
    }
}
