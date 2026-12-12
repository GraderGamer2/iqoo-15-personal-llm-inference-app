// Linux desktop replay only. No instrumentation or dependencies ship in the APK.
package app.iqoo.llm;

import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.Locale;
import java.util.Set;

public final class Llm {
    private static native int nativeInit(byte[] directory);
    private static native int nativeLoad(byte[] path, int backend, int context, int threads, int batch,
            boolean flash, int kv, boolean mmap, int sessions, boolean autoContext, int profile);
    private static native float[] nativeBenchmark(int profile);
    private static native void nativeUnload();

    private static final Path TASKS = Path.of("/proc/self/task");

    private static Set<Path> tasks() throws Exception {
        try (var stream = Files.list(TASKS)) {
            return new HashSet<>(stream.toList());
        }
    }

    private static long workerNanos(Set<Path> workers) throws Exception {
        long ns = 0;
        for (var worker : workers) {
            var stats = Files.readString(worker.resolve("schedstat"));
            ns += Long.parseLong(stats.substring(0, stats.indexOf(' ')));
        }
        return ns;
    }

    private static byte[] path(String name) {
        return Path.of(name).toAbsolutePath().toString().getBytes(StandardCharsets.UTF_8);
    }

    public static void main(String[] args) throws Exception {
        String version = args[0];
        int threads = Integer.parseInt(args[4]);
        int rounds = Integer.parseInt(args[5]);
        int idleSeconds = Integer.parseInt(args[6]);
        var os = (com.sun.management.OperatingSystemMXBean) ManagementFactory.getOperatingSystemMXBean();
        System.load(Path.of(args[1]).toAbsolutePath().toString());
        if (nativeInit(path(args[2])) < 0) throw new IllegalStateException("CPU backend missing");
        var baseline = tasks();
        int rc = nativeLoad(path(args[3]), 0, 4096, threads, 512, true, 0, true, 0, false, 1);
        if (rc != 0) throw new IllegalStateException("Load failed " + rc);
        var workers = tasks();
        workers.removeAll(baseline);
        try {
            for (int i = -1; i < rounds; i++) {
                long cpu = os.getProcessCpuTime();
                long start = System.nanoTime();
                var stats = nativeBenchmark(1);
                long elapsed = System.nanoTime() - start;
                long used = os.getProcessCpuTime() - cpu;
                if (stats == null || stats[0] != 512 || stats[2] != 64) {
                    throw new IllegalStateException("Incomplete replay");
                }
                System.out.printf(Locale.US, "%s,%d,%d,%.3f,%.3f,%.3f,%.3f%n", version, threads, i,
                        stats[1], stats[3], elapsed / 1e6, used / 1e6);
            }
            if (idleSeconds > 0 && !workers.isEmpty()) {
                // Exclude JVM work. Only observe threads that appeared during model load.
                Thread.sleep(1000);
                long before = workerNanos(workers);
                Thread.sleep(idleSeconds * 1000L);
                long used = workerNanos(workers) - before;
                System.err.printf("%s: %d new threads at load, %d ns CPU over %d idle seconds%n",
                        version, workers.size(), used, idleSeconds);
            }
        } finally {
            nativeUnload();
        }
        workers.retainAll(tasks());
        if (!workers.isEmpty()) throw new IllegalStateException("Check surviving threads " + workers);
    }
}
