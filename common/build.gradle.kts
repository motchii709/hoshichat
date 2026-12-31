plugins {
    `java-library`
    id("common-config-conventions")
}

repositories {
    mavenCentral()
}

dependencies {
    api(project(":engine-api"))
    api(project(":engine-safetensors"))
    api(project(":engine-mitsume"))
    api(project(":engine-zenz"))
    compileOnly(libs.gson)
    // Match the oldest supported loader classpath: 1.18.2 resolves slf4j-api to 1.8.0-beta4.
    compileOnly(libs.slf4j.api)

    testImplementation(platform(libs.junit.bom))
    testImplementation(libs.junit.jupiter)
    testRuntimeOnly(libs.slf4j.api)
    testRuntimeOnly(libs.gson)
    testRuntimeOnly(libs.junit.platform.launcher)
}

sourceSets.test {
    resources.srcDir("../1.20.1/common/src/main/resources")
}

tasks.test {
    useJUnitPlatform()
    testLogging {
        events("passed", "skipped", "failed", "standard_out", "standard_error")
        showStandardStreams = true
    }
}

java.toolchain {
    languageVersion = JavaLanguageVersion.of(17)
}
