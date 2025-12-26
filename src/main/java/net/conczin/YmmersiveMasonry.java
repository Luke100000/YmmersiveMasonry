package net.conczin;

import com.hypixel.hytale.server.core.plugin.JavaPlugin;
import com.hypixel.hytale.server.core.plugin.JavaPluginInit;

import javax.annotation.Nonnull;


public class YmmersiveMasonry extends JavaPlugin {
    private static YmmersiveMasonry instance;

    public YmmersiveMasonry(@Nonnull JavaPluginInit init) {
        super(init);
        instance = this;
    }

    @Override
    protected void setup() {

    }

    public static YmmersiveMasonry getInstance() {
        return instance;
    }
}