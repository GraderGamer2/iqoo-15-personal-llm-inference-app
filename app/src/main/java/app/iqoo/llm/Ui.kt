package app.iqoo.llm

import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material.icons.filled.Menu
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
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
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import java.io.File
import kotlin.concurrent.thread

enum class Screen { Chat, Chats, Models, Settings, Discover, Docs }

@Composable
fun App() {
    var screen by remember { mutableStateOf(Screen.Chat) }
    BackHandler(enabled = screen != Screen.Chat) {
        screen = if (screen == Screen.Discover) Screen.Models else Screen.Chat
    }
    when (screen) {
        Screen.Chat -> ChatScreen { screen = it }
        Screen.Chats -> ChatsScreen { screen = it }
        Screen.Models -> ModelsScreen { screen = it }
        Screen.Settings -> SettingsScreen { screen = it }
        Screen.Discover -> DiscoverScreen { screen = it }
        Screen.Docs -> DocsScreen { screen = it }
    }
}

// ---------------------------------------------------------------- chat

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(go: (Screen) -> Unit) {
    val msgs = Engine.messages
    val listState = rememberLazyListState()
    val lastLen = msgs.lastOrNull()?.content?.length ?: 0
    LaunchedEffect(msgs.size, lastLen) {
        if (msgs.isNotEmpty()) listState.scrollToItem(msgs.lastIndex, scrollOffset = 1_000_000)
    }
    var input by remember { mutableStateOf("") }

    Scaffold(
        modifier = Modifier.imePadding(),
        topBar = {
            TopAppBar(
                title = {
                    Column(Modifier.clickable { go(Screen.Models) }) {
                        Text(Engine.modelName ?: "No model", maxLines = 1, overflow = TextOverflow.Ellipsis,
                            style = MaterialTheme.typography.titleMedium)
                        Text(Engine.status, maxLines = 1, overflow = TextOverflow.Ellipsis,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                },
                navigationIcon = { IconButton({ go(Screen.Chats) }) { Icon(Icons.Filled.Menu, "Chats") } },
                actions = {
                    IconButton({ Engine.newChat() }) { Icon(Icons.Filled.Add, "New chat") }
                    IconButton({ go(Screen.Settings) }) { Icon(Icons.Filled.Settings, "Settings") }
                },
            )
        },
        bottomBar = {
          Column {
            Row(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                PlainChip("Web", Engine.settings.webOn) { Engine.set { st -> st.copy(webOn = !st.webOn) }; Engine.persistSettings() }
                PlainChip("Docs (${Engine.settings.enabledDocs.size})", Engine.settings.docsOn) {
                    Engine.set { st -> st.copy(docsOn = !st.docsOn) }; Engine.persistSettings()
                }
                PlainChip("Manage docs", false) { go(Screen.Docs) }
            }
            Row(Modifier.padding(horizontal = 12.dp, vertical = 8.dp), verticalAlignment = Alignment.Bottom) {
                OutlinedTextField(
                    value = input,
                    onValueChange = { input = it },
                    modifier = Modifier.weight(1f),
                    placeholder = { Text("Message") },
                    maxLines = 6,
                    shape = RoundedCornerShape(24.dp),
                )
                Spacer(Modifier.size(8.dp))
                if (Engine.generating) {
                    IconButton({ Engine.stop() }) { Icon(Icons.Filled.Close, "Stop") }
                } else {
                    IconButton(
                        onClick = { Engine.send(input); input = "" },
                        enabled = Engine.ready && input.isNotBlank(),
                    ) { Icon(Icons.AutoMirrored.Filled.Send, "Send") }
                }
            }
          }
        },
    ) { pad ->
        Column(Modifier.padding(pad).fillMaxSize()) {
            Engine.nativeError?.let { Banner(it) }
            if (msgs.isEmpty()) {
                Box(Modifier.weight(1f).fillMaxWidth().padding(24.dp), contentAlignment = Alignment.Center) {
                    Text(
                        if (Engine.modelName == null) "Open Models to import a GGUF file, then load it."
                        else "Ask anything. Everything runs on this phone.",
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            } else {
                LazyColumn(
                    state = listState,
                    modifier = Modifier.weight(1f).fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    items(msgs.size) { i -> Bubble(msgs[i], i == msgs.lastIndex) }
                    item {
                        if (Engine.statsLine.isNotEmpty())
                            Text(Engine.statsLine, Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
            }
        }
    }
}

@Composable
private fun Bubble(m: Msg, isLast: Boolean) {
    val user = m.role == "user"
    Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp),
        horizontalArrangement = if (user) Arrangement.End else Arrangement.Start) {
        Surface(
            modifier = Modifier.widthIn(max = 340.dp),
            shape = RoundedCornerShape(20.dp),
            color = if (user) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceContainerHigh,
            contentColor = if (user) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurface,
        ) {
            SelectionContainer {
                Column(Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
                    val placeholder = if (isLast && Engine.generating && Engine.phase.isNotEmpty()) Engine.phase else "…"
                    Text(m.content.ifEmpty { placeholder })
                    if (m.extra.isNotEmpty()) {
                        Spacer(Modifier.height(8.dp))
                        Text(m.extra, style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
            }
        }
    }
}

@Composable
fun Banner(text: String) {
    Surface(Modifier.fillMaxWidth().padding(12.dp), shape = RoundedCornerShape(16.dp),
        color = MaterialTheme.colorScheme.errorContainer, contentColor = MaterialTheme.colorScheme.onErrorContainer) {
        Text(text, Modifier.padding(12.dp))
    }
}

// ---------------------------------------------------------------- chats list

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatsScreen(go: (Screen) -> Unit) {
    var refresh by remember { mutableIntStateOf(0) }
    var confirm by remember { mutableStateOf<String?>(null) }
    val chats = remember(refresh) { Engine.store.listChats() }
    Scaffold(topBar = {
        TopAppBar(title = { Text("Chats") },
            navigationIcon = { IconButton({ go(Screen.Chat) }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } })
    }) { pad ->
        if (chats.isEmpty()) {
            Box(Modifier.padding(pad).fillMaxSize(), contentAlignment = Alignment.Center) {
                Text("No saved chats yet.", color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        } else LazyColumn(Modifier.padding(pad)) {
            items(chats, key = { it.id }) { c ->
                Row(Modifier.fillMaxWidth().clickable { Engine.openChat(c.id); go(Screen.Chat) }
                    .padding(horizontal = 16.dp, vertical = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(c.title, Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
                    if (confirm == c.id) {
                        TextButton({ Engine.store.deleteChat(c.id); if (Engine.chatId == c.id) Engine.newChat(); confirm = null; refresh++ }) { Text("Delete?") }
                    } else {
                        IconButton({ confirm = c.id }) { Icon(Icons.Filled.Delete, "Delete chat") }
                    }
                }
                HorizontalDivider()
            }
        }
    }
}

// ---------------------------------------------------------------- models

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelsScreen(go: (Screen) -> Unit) {
    var refresh by remember { mutableIntStateOf(0) }
    var importing by remember { mutableStateOf<String?>(null) }
    var message by remember { mutableStateOf<String?>(null) }
    var confirm by remember { mutableStateOf<String?>(null) }
    val files = remember(refresh, Downloads.version) { Engine.store.listModels() }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) {
            importing = "Importing… 0 MB"
            message = null
            thread {
                try {
                    Engine.store.importModel(uri) { bytes -> importing = "Importing… ${bytes shr 20} MB" }
                } catch (e: Exception) {
                    message = e.message ?: "Import failed."
                }
                importing = null
                refresh++
            }
        }
    }

    Scaffold(topBar = {
        TopAppBar(title = { Text("Models") },
            navigationIcon = { IconButton({ go(Screen.Chat) }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } })
    }) { pad ->
        Column(Modifier.padding(pad).fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp)) {
            Button({ go(Screen.Discover) }, modifier = Modifier.fillMaxWidth()) { Text("Browse Hugging Face") }
            Spacer(Modifier.height(8.dp))
            OutlinedButton({ picker.launch(arrayOf("*/*")) }, enabled = importing == null, modifier = Modifier.fillMaxWidth()) {
                Text(importing ?: "Import a GGUF file")
            }
            message?.let { Text(it, Modifier.padding(top = 8.dp), color = MaterialTheme.colorScheme.error) }
            Spacer(Modifier.height(8.dp))
            Text("Models are copied into the app's private folder and removed if you uninstall the app.",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.height(16.dp))
            if (files.isEmpty()) {
                Text("No models yet.", color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            files.forEach { f -> ModelCard(f, confirm == f.name, { confirm = it }, { refresh++ }, go) }
        }
    }
}

@Composable
private fun ModelCard(f: File, confirming: Boolean, setConfirm: (String?) -> Unit, changed: () -> Unit, go: (Screen) -> Unit) {
    val info = remember(f.path, f.length()) { Llm.ggufInfo(f.absolutePath) }
    val current = Engine.settings.lastModel == f.absolutePath && Engine.activeBackend != null
    Surface(Modifier.fillMaxWidth().padding(bottom = 12.dp), shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceContainer) {
        Column(Modifier.padding(16.dp)) {
            Text(f.name.removeSuffix(".gguf"), style = MaterialTheme.typography.titleMedium)
            val sizeGb = f.length() / 1_073_741_824.0
            val ctxK = info?.third?.takeIf { it > 0 }?.let { " · ${it / 1024}K trained context" } ?: ""
            Text("%.2f GB · %s%s".format(sizeGb, info?.second?.ifEmpty { "unknown" } ?: "unknown", ctxK),
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.height(12.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button({ Engine.loadModel(f); go(Screen.Chat) }, enabled = !Engine.loading && !Engine.generating) {
                    Text(if (current) "Reload" else "Load")
                }
                if (confirming) {
                    OutlinedButton({ Engine.store.deleteModel(f); setConfirm(null); changed() }) { Text("Delete?") }
                } else {
                    OutlinedButton({ setConfirm(f.name) }) { Text("Delete") }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- settings

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(go: (Screen) -> Unit) {
    val s = Engine.settings
    Scaffold(topBar = {
        TopAppBar(title = { Text("Settings") },
            navigationIcon = { IconButton({ Engine.persistSettings(); go(Screen.Chat) }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } })
    }) { pad ->
        Column(Modifier.padding(pad).fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp)) {
            Section("Inference engine")
            Text("Backend", style = MaterialTheme.typography.labelLarge)
            Choice(Backend.entries.toList(), s.backend, { it.name }) { Engine.set { st -> st.copy(backend = it) }; Engine.persistSettings() }
            Hint("NPU falls back to GPU, then CPU, if it is unavailable. Detected: " +
                (Engine.devices.joinToString { it.substringBefore('|') }.ifEmpty { "none yet" }))
            SliderRow("CPU threads", s.threads.toFloat(), 1f..8f, 6, "${s.threads}", { Engine.set { st -> st.copy(threads = it.toInt()) } })
            Text("Context length", style = MaterialTheme.typography.labelLarge)
            Choice(listOf(2048, 4096, 8192, 16384, 32768), s.contextLength, { "${it / 1024}K" }) { Engine.set { st -> st.copy(contextLength = it) }; Engine.persistSettings() }
            Text("Batch size", style = MaterialTheme.typography.labelLarge)
            Choice(listOf(128, 256, 512, 1024), s.batch, { "$it" }) { Engine.set { st -> st.copy(batch = it) }; Engine.persistSettings() }
            Toggle("Flash attention", s.flashAttn) { Engine.set { st -> st.copy(flashAttn = it) }; Engine.persistSettings() }
            Toggle("8-bit KV cache (saves memory)", s.q8Kv) { Engine.set { st -> st.copy(q8Kv = it) }; Engine.persistSettings() }
            Toggle("Memory-map model file", s.mmap) { Engine.set { st -> st.copy(mmap = it) }; Engine.persistSettings() }
            Hint("Engine changes apply the next time a model is loaded.")
            val file = File(s.lastModel)
            OutlinedButton({ if (file.isFile) Engine.loadModel(file) },
                enabled = file.isFile && !Engine.loading && !Engine.generating) { Text("Reload current model") }

            Section("Sampling")
            SliderRow("Temperature", s.temperature, 0f..2f, 39, "%.2f".format(s.temperature), { Engine.set { st -> st.copy(temperature = round2(it)) } })
            SliderRow("Top-k", s.topK.toFloat(), 0f..100f, 99, "${s.topK}", { Engine.set { st -> st.copy(topK = it.toInt()) } })
            SliderRow("Top-p", s.topP, 0.05f..1f, 18, "%.2f".format(s.topP), { Engine.set { st -> st.copy(topP = round2(it)) } })
            SliderRow("Min-p", s.minP, 0f..0.5f, 49, "%.2f".format(s.minP), { Engine.set { st -> st.copy(minP = round2(it)) } })
            SliderRow("Repeat penalty", s.repeatPenalty, 1f..2f, 19, "%.2f".format(s.repeatPenalty), { Engine.set { st -> st.copy(repeatPenalty = round2(it)) } })
            Text("Repeat window (tokens)", style = MaterialTheme.typography.labelLarge)
            Choice(listOf(0, 64, 128, 256), s.repeatLastN, { "$it" }) { Engine.set { st -> st.copy(repeatLastN = it) }; Engine.persistSettings() }
            Text("Max reply length (tokens)", style = MaterialTheme.typography.labelLarge)
            Choice(listOf(256, 512, 1024, 2048, 4096), s.maxTokens, { "$it" }) { Engine.set { st -> st.copy(maxTokens = it) }; Engine.persistSettings() }
            Hint("Temperature 0 means always pick the most likely token.")

            Section("Behavior")
            Toggle("Let the model think (reasoning models)", s.thinking) { Engine.set { st -> st.copy(thinking = it) }; Engine.persistSettings() }
            Text("System prompt", style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 8.dp))
            OutlinedTextField(s.systemPrompt, { Engine.set { st -> st.copy(systemPrompt = it) } },
                Modifier.fillMaxWidth(), minLines = 3, maxLines = 8)

            SearchSettings()

            Section("Privacy")
            Hint("No logging, no analytics, no accounts. The network is used only when you browse Hugging Face, turn on Web, or test search: " +
                "a Hugging Face request carries your search words, a web search sends your question to the provider you chose, " +
                "and pages are fetched directly from their sites. Chats, documents, models, and settings stay in the app's private folder.")
            Spacer(Modifier.height(24.dp))
        }
    }
}

private fun round2(v: Float) = Math.round(v * 100f) / 100f

@Composable
fun Section(title: String) {
    Spacer(Modifier.height(20.dp))
    Text(title, style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
    HorizontalDivider(Modifier.padding(vertical = 8.dp))
}

@Composable
fun Hint(text: String) =
    Text(text, Modifier.padding(vertical = 4.dp), style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant)

@Composable
fun SliderRow(label: String, value: Float, range: ClosedFloatingPointRange<Float>, steps: Int,
                      display: String, onChange: (Float) -> Unit) {
    Column {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(label, style = MaterialTheme.typography.labelLarge)
            Text(display, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
        }
        Slider(value, onChange, valueRange = range, steps = steps, onValueChangeFinished = { Engine.persistSettings() })
    }
}

@Composable
fun <T> Choice(options: List<T>, selected: T, label: (T) -> String, onSelect: (T) -> Unit) {
    SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().padding(vertical = 6.dp)) {
        options.forEachIndexed { i, o ->
            SegmentedButton(
                selected = o == selected,
                onClick = { onSelect(o) },
                shape = SegmentedButtonDefaults.itemShape(i, options.size),
                icon = {},
            ) { Text(label(o), maxLines = 1) }
        }
    }
}

/** A switch with no sliding animation. */
@Composable
fun Toggle(label: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth().clickable { onChange(!checked) }.padding(vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically) {
        Text(label, Modifier.weight(1f))
        Box(
            Modifier.size(width = 52.dp, height = 30.dp).clip(RoundedCornerShape(15.dp))
                .background(if (checked) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surfaceVariant)
                .padding(4.dp),
            contentAlignment = if (checked) Alignment.CenterEnd else Alignment.CenterStart,
        ) {
            Box(Modifier.size(22.dp).clip(CircleShape)
                .background(if (checked) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.outline))
        }
    }
}

/** A chip with no animation. */
@Composable
fun PlainChip(label: String, selected: Boolean, onClick: () -> Unit) {
    Box(
        Modifier.clip(RoundedCornerShape(16.dp))
            .background(if (selected) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceContainerHigh)
            .clickable { onClick() }
            .padding(horizontal = 14.dp, vertical = 8.dp),
    ) {
        Text(label, style = MaterialTheme.typography.labelLarge,
            color = if (selected) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurface)
    }
}
