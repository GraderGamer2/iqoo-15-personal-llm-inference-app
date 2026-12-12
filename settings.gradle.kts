pluginManagement {
    repositories {
        google()
        if (System.getenv("IQOO_CENTRAL_MIRROR") == "1") {
            maven("https://maven-central.storage-download.googleapis.com/maven2/")
        } else {
            mavenCentral()
        }
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        if (System.getenv("IQOO_CENTRAL_MIRROR") == "1") {
            maven("https://maven-central.storage-download.googleapis.com/maven2/")
        } else {
            mavenCentral()
        }
    }
}
rootProject.name = "iqoo-llm"
include(":app")
