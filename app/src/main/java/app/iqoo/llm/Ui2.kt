package app.iqoo.llm

import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.produceState
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import java.util.Locale
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runInterruptible

private fun count(n: Long): String = when {
    n >= 1_000_000 -> "%.1fM".format(n / 1_000_000.0)
    n >= 1_000 -> "%.1fK".format(n / 1_000.0)
    else -> "$n"
}

private fun netError(e: Throwable): String = when {
    e is HttpError && e.code == 429 -> "Hugging Face is rate limiting requests. Try again in a minute."
    e is HttpError -> "Hugging Face returned error ${e.code}."
    else -> "Could not reach Hugging Face. Check your connection."
}

// ---------------------------------------------------------------- Hugging Face browser

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DiscoverScreen(go: (Screen) -> Unit) {
    var query by remember { mutableStateOf("") }
    var sort by remember { mutableStateOf("trendingScore") }
    var results by remember { mutableStateOf<List<HfModel>>(emptyList()) }
    var loading by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf<String?>(null) }
    var selected by remember { mutableStateOf<HfModel?>(null) }
    var entries by remember { mutableStateOf<List<HfEntry>?>(null) }
    var request by remember { mutableStateOf<Job?>(null) }
    val scope = rememberCoroutineScope()

    fun load(block: suspend () -> Unit) {
        request?.cancel()
        loading = true
        error = null
        request = scope.launch {
            try {
                block()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                error = netError(e)
            } finally {
                if (isActive) loading = false
            }
        }
    }

    fun runSearch() {
        val q = query
        val so = sort
        load { results = runInterruptible(Dispatchers.IO) { Hf.search(q, so) } }
    }

    fun open(m: HfModel) {
        selected = m
        entries = null
        load { entries = runInterruptible(Dispatchers.IO) { Hf.entries(m.id) } }
    }

    fun closeRepo() {
        request?.cancel()
        selected = null
        loading = false
        error = null
    }
    LaunchedEffect(Unit) { if (results.isEmpty()) runSearch() }
    BackHandler(enabled = selected != null, onBack = ::closeRepo)

    Scaffold(topBar = {
        TopAppBar(
            title = { Text(selected?.id ?: "Hugging Face", maxLines = 1, overflow = TextOverflow.Ellipsis) },
            navigationIcon = {
                IconButton({ if (selected != null) closeRepo() else go(Screen.Models) }) {
                    Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back")
                }
            },
        )
    }) { pad ->
        Column(Modifier.padding(pad).fillMaxSize()) {
            error?.let { Banner(it) }
            val sel = selected
            if (sel == null) {
                OutlinedTextField(
                    value = query, onValueChange = { query = it },
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp),
                    placeholder = { Text("Search GGUF models") }, singleLine = true,
                    shape = RoundedCornerShape(24.dp),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                    keyboardActions = KeyboardActions(onSearch = { runSearch() }),
                )
                Row(Modifier.horizontalScroll(rememberScrollState()).padding(12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf("Trending" to "trendingScore", "Downloads" to "downloads", "Likes" to "likes", "Recent" to "lastModified")
                        .forEach { (label, key) -> PlainChip(label, sort == key) { sort = key; runSearch() } }
                }
                if (loading) Text("Loading…", Modifier.padding(16.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
                LazyColumn(Modifier.fillMaxSize()) {
                    items(results, key = { it.id }) { m ->
                        Column(Modifier.fillMaxWidth().clickable { open(m) }.padding(horizontal = 16.dp, vertical = 12.dp)) {
                            Text(m.id, style = MaterialTheme.typography.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            Text("${count(m.downloads)} downloads · ${m.likes} likes", style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        HorizontalDivider()
                    }
                }
            } else {
                if (loading) Text("Loading files…", Modifier.padding(16.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
                val list = entries
                if (list != null && list.isEmpty()) {
                    Text("This repository has no downloadable GGUF files.", Modifier.padding(16.dp))
                }
                LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    items(list.orEmpty(), key = { Downloads.key(sel.id, it) }) { e -> EntryCard(sel.id, e) }
                }
            }
        }
    }
}

@Composable
private fun EntryCard(repo: String, e: HfEntry) {
    val key = Downloads.key(repo, e)
    val dir = Engine.store.modelsDir
    val dl = Downloads.items.firstOrNull { it.key == key }
    val onDisk = remember(Downloads.version, e) { e.onDisk(dir) }
    val partial = remember(Downloads.version, e) { !onDisk && e.canResume(repo, dir) }
    val gb = e.size / 1_073_741_824.0
    val fit = when {
        Engine.totalRamGb <= 0 -> ""
        gb <= Engine.totalRamGb * 0.55 -> "Fits comfortably"
        gb <= Engine.totalRamGb * 0.8 -> "Tight on memory"
        else -> "Too large for this phone"
    }
    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(20.dp), color = MaterialTheme.colorScheme.surfaceContainer) {
        Column(Modifier.padding(16.dp)) {
            Text(e.label, style = MaterialTheme.typography.titleSmall)
            Text("%.2f GB%s".format(gb, if (fit.isNotEmpty()) " · $fit" else ""),
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.height(10.dp))
            when {
                dl?.phase?.active == true -> DownloadProgress(dl)
                onDisk -> Text("Downloaded. Open it from Models.", color = MaterialTheme.colorScheme.primary)
                dl != null && dl.phase != DownloadPhase.Complete -> DownloadProgress(dl)
                else -> Button({ Downloads.start(repo, e, dir) }) {
                    Text(if (partial) "Resume download" else "Download")
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DownloadsScreen(go: (Screen) -> Unit) {
    Scaffold(topBar = {
        TopAppBar(title = { Text("Downloads") }, navigationIcon = {
            IconButton({ go(Screen.Models) }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") }
        })
    }) { pad ->
        val downloads = Downloads.items
        if (downloads.isEmpty()) {
            Column(Modifier.padding(pad).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Hint("Model downloads from Hugging Face will appear here.")
                OutlinedButton({ go(Screen.Discover) }) { Text("Browse Hugging Face") }
            }
        } else {
            LazyColumn(Modifier.padding(pad).fillMaxSize(), contentPadding = PaddingValues(16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)) {
                items(downloads, key = { it.key }) { download ->
                    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(20.dp),
                        color = MaterialTheme.colorScheme.surfaceContainer) {
                        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            Text(download.entry.label, style = MaterialTheme.typography.titleMedium)
                            Hint(download.repo)
                            DownloadProgress(download)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun DownloadProgress(download: ModelDownload) {
    val phase = download.phase
    val done = download.done
    val total = download.total
    val progress = if (total > 0L) (done.toDouble() / total).coerceIn(0.0, 1.0) else 0.0
    val status = when (phase) {
        DownloadPhase.Downloading -> if (download.entry.files.size > 1) {
            "Downloading part ${download.part} of ${download.entry.files.size}"
        } else "Downloading"
        DownloadPhase.Pausing -> "Pausing…"
        DownloadPhase.Paused -> "Paused"
        DownloadPhase.Complete -> "Saved in Models"
        DownloadPhase.Failed -> download.error
    }
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        if (total > 0L && (phase.active || done > 0L) && phase != DownloadPhase.Complete) {
            LinearProgressIndicator(progress = { progress.toFloat() }, modifier = Modifier.fillMaxWidth())
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(status, style = MaterialTheme.typography.bodyMedium,
                    color = if (phase == DownloadPhase.Failed) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface)
                if (total > 0L && phase != DownloadPhase.Complete) {
                    Hint("${downloadSize(done)} of ${downloadSize(total)} · ${(progress * 100).toInt()}%")
                } else if (done > 0L) {
                    Hint(downloadSize(done))
                }
            }
            when (phase) {
                DownloadPhase.Downloading -> TextButton({ Downloads.pause(download) }) { Text("Pause") }
                DownloadPhase.Paused -> TextButton({ Downloads.resume(download) }) { Text("Resume") }
                DownloadPhase.Failed -> TextButton({ Downloads.resume(download) }) { Text("Retry") }
                else -> Unit
            }
        }
    }
}

private fun downloadSize(bytes: Long): String = when {
    bytes >= 1_000_000_000L -> String.format(Locale.US, "%.2f GB", bytes / 1_000_000_000.0)
    bytes >= 1_000_000L -> String.format(Locale.US, "%.1f MB", bytes / 1_000_000.0)
    else -> String.format(Locale.US, "%.0f KB", bytes / 1_000.0)
}

// ---------------------------------------------------------------- documents

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DocsScreen(go: (Screen) -> Unit) {
    var confirm by remember { mutableStateOf<String?>(null) }
    val list by produceState<List<DocMeta>?>(null, Engine.docsVersion) {
        value = runInterruptible(Dispatchers.IO) { Engine.docs.list() }
    }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris -> Engine.importDocs(uris) }
    Scaffold(topBar = {
        TopAppBar(title = { Text("Documents") },
            navigationIcon = { IconButton({ go(Screen.Chat) }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } })
    }) { pad ->
        LazyColumn(Modifier.padding(pad).fillMaxSize(), contentPadding = PaddingValues(16.dp)) {
            item("doc-actions") {
                Button({ picker.launch(arrayOf("*/*")) }, modifier = Modifier.fillMaxWidth()) { Text("Add documents") }
                if (Engine.docsStatus.isNotEmpty()) Text(Engine.docsStatus, Modifier.padding(top = 8.dp), style = MaterialTheme.typography.bodySmall)
                Hint("PDF, Word, PowerPoint, Excel, web pages, and plain text or code files. For scans, attach a page image to a vision model. " +
                    "Turn on Docs in the chat and the app finds the passages that match your question. Enabled documents are searched.")
                Spacer(Modifier.height(12.dp))
                if (list?.isEmpty() == true) Text("No documents yet.", color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            items(list.orEmpty(), key = { it.id }) { d ->
                Surface(Modifier.fillMaxWidth().padding(bottom = 8.dp), shape = RoundedCornerShape(20.dp),
                    color = MaterialTheme.colorScheme.surfaceContainer) {
                    Column(Modifier.padding(16.dp)) {
                        Text(d.name, maxLines = 2, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.titleSmall)
                        Text("${d.chunks} passages · ${count(d.chars.toLong())} characters", style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Toggle("Use in chat", d.id in Engine.settings.enabledDocs) { Engine.toggleDoc(d.id) }
                        if (confirm == d.id) {
                            OutlinedButton({ Engine.deleteDoc(d.id); confirm = null }) { Text("Delete?") }
                        } else {
                            OutlinedButton({ confirm = d.id }) { Text("Delete") }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- search settings

@Composable
fun SearchSettings() {
    val s = Engine.settings
    val providers = s.searchProviders
    fun save(list: List<SearchProvider>) { Engine.set { it.copy(searchProviders = list) }; Engine.persistSettings() }

    Section("Web search")
    Hint("Providers are tried from the top. If one fails or is rate limited, the next one is used automatically.")
    providers.forEachIndexed { i, p ->
        Surface(Modifier.fillMaxWidth().padding(vertical = 4.dp), shape = RoundedCornerShape(16.dp),
            color = MaterialTheme.colorScheme.surfaceContainer) {
            Column(Modifier.padding(12.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(Search.label(p), Modifier.weight(1f), style = MaterialTheme.typography.titleSmall)
                    IconButton({ save(providers.toMutableList().also { l -> l.add(i - 1, l.removeAt(i)) }) }, enabled = i > 0) {
                        Icon(Icons.Filled.KeyboardArrowUp, "Move up")
                    }
                    IconButton({ save(providers.toMutableList().also { l -> l.add(i + 1, l.removeAt(i)) }) }, enabled = i < providers.size - 1) {
                        Icon(Icons.Filled.KeyboardArrowDown, "Move down")
                    }
                    IconButton({ save(providers.filterIndexed { j, _ -> j != i }) }) { Icon(Icons.Filled.Delete, "Remove") }
                }
                Toggle("Enabled", p.enabled) { save(providers.mapIndexed { j, q -> if (j == i) q.copy(enabled = it) else q }) }
                if (p.kind != SearchKind.DDG) {
                    OutlinedTextField(
                        value = p.key,
                        onValueChange = { v -> save(providers.mapIndexed { j, q -> if (j == i) q.copy(key = v.trim()) else q }) },
                        modifier = Modifier.fillMaxWidth(), singleLine = true,
                        placeholder = { Text(when (p.kind) {
                            SearchKind.KEENABLE -> "API key (empty = free keyless mode)"
                            SearchKind.CUSTOM -> "Header value, e.g. Bearer abc (optional)"
                            else -> "API key"
                        }) },
                        visualTransformation = PasswordVisualTransformation(),
                    )
                }
                if (p.kind == SearchKind.CUSTOM) {
                    OutlinedTextField(
                        value = p.url,
                        onValueChange = { v -> save(providers.mapIndexed { j, q -> if (j == i) q.copy(url = v.trim()) else q }) },
                        modifier = Modifier.fillMaxWidth().padding(top = 6.dp), singleLine = true,
                        placeholder = { Text("HTTPS URL containing {query}") },
                    )
                    OutlinedTextField(
                        value = p.header,
                        onValueChange = { v -> save(providers.mapIndexed { j, q -> if (j == i) q.copy(header = v.trim()) else q }) },
                        modifier = Modifier.fillMaxWidth().padding(top = 6.dp), singleLine = true,
                        placeholder = { Text("Header name (default Authorization)") },
                    )
                }
            }
        }
    }

    var pasted by remember { mutableStateOf("") }
    val detected = remember(pasted) { Search.detect(pasted) }
    Text("Add a provider", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 12.dp))
    OutlinedTextField(
        value = pasted, onValueChange = { pasted = it.trim() },
        modifier = Modifier.fillMaxWidth(), singleLine = true,
        placeholder = { Text("Paste an API key, or a search URL with {query}") },
        visualTransformation = PasswordVisualTransformation(),
    )
    if (pasted.isNotEmpty()) {
        if (detected != null) {
            Text("Recognized ${detected.kind.label}", Modifier.padding(vertical = 6.dp), color = MaterialTheme.colorScheme.primary)
            Button({ save(providers + detected); pasted = "" }) { Text("Add") }
        } else {
            Text("Select the provider for this key, or paste an HTTPS URL with {query}.", Modifier.padding(vertical = 6.dp),
                style = MaterialTheme.typography.bodySmall)
            Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(SearchKind.TAVILY, SearchKind.EXA, SearchKind.SERPER, SearchKind.BRAVE, SearchKind.KEENABLE).forEach { k ->
                    PlainChip(k.label, false) { save(providers + SearchProvider(k, key = pasted)); pasted = "" }
                }
            }
        }
    }
    if (providers.none { it.kind == SearchKind.DDG }) {
        TextButton({ save(providers + SearchProvider(SearchKind.DDG)) }) { Text("Add DuckDuckGo (no key)") }
    }
    if (providers.none { it.kind == SearchKind.KEENABLE && it.key.isBlank() }) {
        TextButton({ save(providers + SearchProvider(SearchKind.KEENABLE)) }) { Text("Add keyless Keenable") }
    }

    SliderRow("Results per search", s.webResults.toFloat(), 3f..10f, 6, "${s.webResults}", { Engine.set { st -> st.copy(webResults = it.toInt()) } })
    SliderRow("Pages to read", s.webPages.toFloat(), 1f..5f, 3, "${s.webPages}", { Engine.set { st -> st.copy(webPages = it.toInt()) } })
    SliderRow("Passages given to the model", s.passages.toFloat(), 2f..8f, 5, "${s.passages}", { Engine.set { st -> st.copy(passages = it.toInt()) } })
    Hint("More pages and passages give better answers but use more context and take longer on the phone.")
    OutlinedButton({ Engine.testSearch() }, enabled = Engine.searchTest != "Testing…") { Text("Test search") }
    if (Engine.searchTest.isNotEmpty()) Text(Engine.searchTest, Modifier.padding(top = 6.dp), style = MaterialTheme.typography.bodySmall)
}
