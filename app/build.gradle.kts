import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "app.iqoo.llm"
    compileSdk = 37

    defaultConfig {
        applicationId = "app.iqoo.llm"
        minSdk = 36                       // iQOO 15 ships Android 16
        targetSdk = 36
        versionCode = 10
        versionName = "0.5.3"
        ndk { abiFilters += "arm64-v8a" }  // the phone's only ABI
    }

    signingConfigs {
        create("release") {
            val path = System.getenv("KS_PATH")
            if (path != null) {
                storeFile = file(path)
                storePassword = System.getenv("KS_PASS")
                keyAlias = System.getenv("KS_ALIAS")
                keyPassword = System.getenv("KS_PASS")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            isDebuggable = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.getByName("release")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures { compose = true }

    androidResources { localeFilters += "en" }   // American English only: drop every other locale from libraries

    packaging {
        jniLibs {
            useLegacyPackaging = true             // libs must exist as real files: the NPU loads its skeleton from disk
            keepDebugSymbols += "**/*.so"         // already stripped in CI; also keeps the Hexagon ELF files untouched
        }
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
            // These tables are consumed only by Picnic and SIKE, outside the PDF reader's algorithms.
            excludes += "/org/bouncycastle/pqc/crypto/picnic/lowmc.properties"
            excludes += "/org/bouncycastle/pqc/crypto/sike/*.properties"
        }
    }

    dependenciesInfo {                            // no Google dependency-metadata blob inside the APK
        includeInApk = false
        includeInBundle = false
    }
}

kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
    implementation("androidx.core:core-ktx:1.16.0")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.compose.ui:ui:1.13.0")
    implementation("androidx.compose.foundation:foundation:1.13.0")
    implementation("androidx.compose.material3:material3:1.5.0")
    implementation("androidx.compose.material:material-icons-core:1.7.8")
    implementation("org.commonmark:commonmark:0.32.0")
    implementation("org.commonmark:commonmark-ext-gfm-tables:0.32.0")
    implementation("org.commonmark:commonmark-ext-gfm-strikethrough:0.32.0")
    implementation("com.tom-roush:pdfbox-android:2.0.27.0")   // PDF text extraction
}
