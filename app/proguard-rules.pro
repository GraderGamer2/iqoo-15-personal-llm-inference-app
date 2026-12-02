-keep class app.iqoo.llm.Llm { *; }
-keep class app.iqoo.llm.TokenSink { *; }
-keepclasseswithmembernames class * { native <methods>; }
# No logging anywhere in release builds, including from libraries.
-assumenosideeffects class android.util.Log {
    public static int v(...); public static int d(...); public static int i(...);
    public static int w(...); public static int e(...); public static int wtf(...);
    public static int println(...);
}

# PDF text extraction (PdfBox-Android): keep it intact and tolerate optional classes it references.
-keep class com.tom_roush.** { *; }
-dontwarn com.tom_roush.**
-dontwarn com.gemalto.jp2.**
-dontwarn org.bouncycastle.**
-dontwarn javax.xml.**
-ignorewarnings
-assumenosideeffects class android.util.Log {
    public static int v(...);
    public static int d(...);
    public static int i(...);
    public static int w(...);
    public static int e(...);
    public static int wtf(...);
}
