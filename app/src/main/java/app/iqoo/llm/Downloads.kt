package app.iqoo.llm

import android.os.Handler
import android.os.Looper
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

enum class DownloadPhase(val active: Boolean = false) {
    Downloading(true), Pausing(true), Paused, Complete, Failed
}

class ModelDownload(val repo: String, val entry: HfEntry, val dir: File) {
    val key = Downloads.key(repo, entry)
    val total = entry.size.takeIf { entry.files.all { it.size > 0 } } ?: 0L
    var done by mutableLongStateOf(0L)
        internal set
    var part by mutableIntStateOf(1)
        internal set
    var phase by mutableStateOf(DownloadPhase.Downloading)
        internal set
    var error by mutableStateOf("")
        internal set
    internal val cancel = AtomicBoolean(false)
}

/** Model downloads run on plain threads inside the app process and resume from ".part" files. */
object Downloads {
    private val queue = mutableStateListOf<ModelDownload>()
    val items: List<ModelDownload> get() = queue
    var version by mutableIntStateOf(0)
        private set
    private val main = Handler(Looper.getMainLooper())

    fun key(repo: String, entry: HfEntry) = "$repo/${entry.files.first().path}"

    fun pause(download: ModelDownload) {
        if (download.phase != DownloadPhase.Downloading) return
        download.phase = DownloadPhase.Pausing
        download.cancel.set(true)
    }

    fun resume(download: ModelDownload) = start(download.repo, download.entry, download.dir)

    fun start(repo: String, entry: HfEntry, dir: File) {
        val download = ModelDownload(repo, entry, dir)
        if (queue.any { it.key == download.key && it.phase.active }) return
        val conflicting = queue.any { other ->
            other.phase.active && other.dir == dir &&
                other.entry.files.any { writing -> entry.files.any { it.localName == writing.localName } }
        }
        val previous = queue.firstOrNull { it.key == download.key }
        if (previous != null) {
            download.done = previous.done
            download.part = previous.part
            queue.remove(previous)
        }
        queue.add(0, download)
        if (conflicting) {
            download.error = "Another download is using the same filename."
            download.phase = DownloadPhase.Failed
            return
        }
        thread {
            var done = 0L
            var error = ""
            val newPhase = try {
                for ((index, file) in entry.files.withIndex()) {
                    if (download.cancel.get()) throw CancellationException()
                    val base = done
                    main.post { download.part = index + 1 }
                    val saved = Hf.download(repo, file, dir, download.cancel) { bytes ->
                        val count = base + bytes
                        main.post { download.done = count }
                    }
                    done = base + saved.length()
                    val count = done
                    main.post { download.done = count }
                }
                DownloadPhase.Complete
            } catch (_: CancellationException) {
                DownloadPhase.Paused
            } catch (e: Exception) {
                error = when (e) {
                    is HttpError -> when (e.code) {
                        401, 403 -> "This model is gated and needs a Hugging Face login."
                        429 -> "Hugging Face is rate limiting downloads. Try again in a minute."
                        else -> "Server error ${e.code}."
                    }
                    else -> e.message ?: "Could not download the model."
                }
                if (download.cancel.get()) DownloadPhase.Paused else DownloadPhase.Failed
            }
            main.post {
                download.error = error
                download.phase = newPhase
                version++
            }
        }
    }
}
