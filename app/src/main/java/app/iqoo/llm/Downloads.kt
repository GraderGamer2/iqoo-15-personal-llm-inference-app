package app.iqoo.llm

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import java.util.concurrent.CancellationException
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

class Dl(val key: String, val title: String, val total: Long) {
    var done by mutableLongStateOf(0L)
    var state by mutableStateOf("Starting…")
    var finished by mutableStateOf(false)
    val cancel = AtomicBoolean(false)
}

/** Model downloads run on plain threads inside the app process and resume from ".part" files. */
object Downloads {
    val items = mutableStateListOf<Dl>()
    var version by mutableIntStateOf(0)   // bumps whenever a download ends, so lists can refresh

    fun start(repo: String, entry: HfEntry, dir: File) {
        val key = repo + "/" + entry.label
        if (items.any { it.key == key && !it.finished }) return
        items.removeAll { it.key == key }
        val dl = Dl(key, entry.label, entry.size)
        items.add(dl)
        thread {
            try {
                var base = 0L
                for ((i, f) in entry.files.withIndex()) {
                    dl.state = if (entry.files.size > 1) "Downloading part ${i + 1} of ${entry.files.size}" else "Downloading"
                    Hf.download(repo, f.path, dir, dl.cancel) { d -> dl.done = base + d }
                    base += f.size
                    dl.done = base
                }
                dl.state = "Done"
            } catch (e: CancellationException) {
                dl.state = "Paused. Tap Download to resume."
            } catch (e: HttpError) {
                dl.state = if (e.code == 401 || e.code == 403) "This model is gated and needs a Hugging Face login." else "Server error ${e.code}"
            } catch (e: Exception) {
                dl.state = "Failed: ${e.message ?: "network error"}. Tap Download to resume."
            }
            dl.finished = true
            version++
        }
    }
}
