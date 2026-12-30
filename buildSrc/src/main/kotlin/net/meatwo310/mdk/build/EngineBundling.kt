package net.meatwo310.mdk.build

import org.gradle.api.DefaultTask
import org.gradle.api.Project
import org.gradle.api.file.ConfigurableFileCollection
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.provider.Property
import org.gradle.api.tasks.CacheableTask
import org.gradle.api.tasks.IgnoreEmptyDirectories
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.InputFiles
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.SourceSet
import org.gradle.api.tasks.SourceSetContainer
import org.gradle.api.tasks.TaskAction
import org.gradle.jvm.tasks.Jar
import org.gradle.kotlin.dsl.getByType
import org.gradle.kotlin.dsl.named
import org.gradle.kotlin.dsl.register
import java.util.TreeSet

const val ENGINE_SERVICE_PATH = "META-INF/services/io.github.motchii709.hoshichat.engine.api.EngineProvider"

val ENGINE_PROJECT_PATHS = listOf(
    ":engine-api",
    ":engine-safetensors",
    ":engine-mitsume",
    ":engine-zenz",
)

@CacheableTask
abstract class MergeEngineServicesTask : DefaultTask() {
    @get:InputFiles
    @get:IgnoreEmptyDirectories
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val serviceFiles: ConfigurableFileCollection

    @get:Input
    abstract val servicePath: Property<String>

    @get:OutputDirectory
    abstract val outputDirectory: DirectoryProperty

    @TaskAction
    fun merge() {
        val outRoot = outputDirectory.get().asFile
        outRoot.deleteRecursively()
        outRoot.mkdirs()

        val providers = TreeSet<String>()
        for (file in serviceFiles.files) {
            if (!file.isFile) continue
            file.readLines(Charsets.UTF_8)
                .map { it.substringBefore('#').trim() }
                .filter { it.isNotEmpty() }
                .forEach { providers.add(it) }
        }

        if (providers.isNotEmpty()) {
            val target = outRoot.resolve(servicePath.get())
            target.parentFile.mkdirs()
            target.writeText(providers.joinToString(separator = "\n", postfix = "\n"), Charsets.UTF_8)
        }
    }
}

fun Project.resolveEngineMainSourceSets(): List<SourceSet> =
    ENGINE_PROJECT_PATHS.map { projectPath ->
        evaluationDependsOn(projectPath)
        project(projectPath).extensions.getByType<SourceSetContainer>().getByName(SourceSet.MAIN_SOURCE_SET_NAME)
    }

fun Project.bundleEngineModulesIntoJar(engineSourceSets: List<SourceSet>) {
    val mergeEngineServices = tasks.register<MergeEngineServicesTask>("mergeEngineServices") {
        servicePath.set(ENGINE_SERVICE_PATH)
        outputDirectory.set(layout.buildDirectory.dir("generated/engineServices"))
        for (sourceSet in engineSourceSets) {
            serviceFiles.from(sourceSet.resources.matching {
                include(ENGINE_SERVICE_PATH)
            })
        }
    }

    tasks.named<Jar>("jar") {
        dependsOn(mergeEngineServices)
        from(mergeEngineServices)
        for (sourceSet in engineSourceSets) {
            from(sourceSet.output) {
                exclude(ENGINE_SERVICE_PATH)
            }
        }
        manifest.attributes(mapOf("Multi-Release" to "true"))
    }
}
