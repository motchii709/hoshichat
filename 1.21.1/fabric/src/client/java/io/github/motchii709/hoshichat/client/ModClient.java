package io.github.motchii709.hoshichat.client;

import fuzs.forgeconfigapiport.fabric.api.neoforge.v4.client.ConfigScreenFactoryRegistry;
import net.fabricmc.api.ClientModInitializer;
import io.github.motchii709.hoshichat.Constants;
import io.github.motchii709.hoshichat.client.mdk.config.KeyedConfigScreen;
import net.neoforged.neoforge.client.gui.ConfigurationScreen;

public class ModClient implements ClientModInitializer {
    @Override
    public void onInitializeClient() {
        ConfigScreenFactoryRegistry.INSTANCE.register(Constants.MODID, (modId, parent) ->
                new ConfigurationScreen(modId, parent, KeyedConfigScreen::new)
        );
    }
}
