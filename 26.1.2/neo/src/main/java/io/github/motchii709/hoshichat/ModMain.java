package io.github.motchii709.hoshichat;

import io.github.motchii709.hoshichat.config.CommonConfigs;
import io.github.motchii709.hoshichat.engine.HoshiChatEngineService;
import io.github.motchii709.hoshichat.event.CommandRegisterer;
import io.github.motchii709.hoshichat.event.PlayerCloneEvent;
import io.github.motchii709.hoshichat.event.ServerChat;
import net.neoforged.bus.api.EventPriority;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.fml.ModContainer;
import net.neoforged.fml.ModList;
import net.neoforged.fml.common.Mod;
import net.neoforged.fml.config.ModConfig;
import net.neoforged.fml.loading.FMLPaths;
import net.neoforged.neoforge.common.NeoForge;
import net.neoforged.neoforge.event.server.ServerStartingEvent;
import net.neoforged.neoforge.event.server.ServerStoppingEvent;

import java.util.ArrayList;
import java.util.List;

@Mod(Constants.MODID)
public class ModMain {
    public ModMain(IEventBus modEventBus, ModContainer modContainer) {
        Constants.LOGGER.debug(Constants.INITIALIZING, ModUtils.id("26.1.2-neo"));
        modContainer.registerConfig(ModConfig.Type.COMMON, CommonConfigs.COMMON_SPEC);
        HoshiChatEngineService.get().setSettingsSupplier(() -> new HoshiChatEngineService.EngineSettings(
                CommonConfigs.conversionEngine.get(),
                CommonConfigs.neuralModelId.get(),
                CommonConfigs.neuralAutoDownload.get(),
                CommonConfigs.neuralThreads.get(),
                CommonConfigs.neuralTimeoutMs.get(),
                CommonConfigs.neuralFallbackToGoogle.get(),
                FMLPaths.CONFIGDIR.get().resolve(Constants.MODID).resolve("models")
        ));
        NeoForge.EVENT_BUS.addListener(ModMain::onServerStarting);
        NeoForge.EVENT_BUS.addListener(ModMain::onServerStopping);
        NeoForge.EVENT_BUS.addListener(CommandRegisterer::registerCommands);
        NeoForge.EVENT_BUS.addListener(PlayerCloneEvent::onPlayerClone);
        NeoForge.EVENT_BUS.addListener(EventPriority.HIGHEST, ServerChat::onChat);
    }

    private static void onServerStarting(final ServerStartingEvent event) {
        if ("true".equalsIgnoreCase(System.getenv("HOSHICHAT_BENCHMARK_CAPTURE_MODLIST")) && ModList.get() != null) {
            for (var info : ModList.get().getMods()) {
                Constants.LOGGER.info(
                        "[chat-bench-modlist][neoforge-26.1.2] {}|{}", info.getModId(), info.getDisplayName());
            }
        }
        if (CommonConfigs.autoRegisterLoadedMods.get() && ModList.get() != null) {
            List<String> modNames = new ArrayList<>();
            for (var info : ModList.get().getMods()) {
                modNames.add(info.getDisplayName());
                modNames.add(info.getModId());
            }
            HoshiChatEngineService.get().setLoadedModNames(modNames);
        } else {
            HoshiChatEngineService.get().setLoadedModNames(List.of());
        }
        HoshiChatEngineService.get().start();
    }

    private static void onServerStopping(final ServerStoppingEvent event) {
        HoshiChatEngineService.get().shutdown();
    }
}
