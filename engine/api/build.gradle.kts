plugins {
    `java-library`
}

repositories {
    mavenCentral()
}

tasks.withType<JavaCompile>().configureEach {
    options.release = 17
}

dependencies {
    compileOnly(libs.gson)

    testImplementation(libs.gson)
    testImplementation(platform(libs.junit.bom))
    testImplementation(libs.junit.jupiter)
    testRuntimeOnly(libs.junit.platform.launcher)
}

val engineTestJavaVersion = providers.gradleProperty("engineTestJavaVersion").orElse("17").map(String::toInt)

tasks.test {
    useJUnitPlatform()
    javaLauncher.set(javaToolchains.launcherFor {
        languageVersion.set(engineTestJavaVersion.map(JavaLanguageVersion::of))
    })
}
