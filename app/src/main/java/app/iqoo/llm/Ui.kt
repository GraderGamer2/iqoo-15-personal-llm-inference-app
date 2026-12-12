package app.iqoo.llm

import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.DragInteraction
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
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
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.foundation.selection.toggleable
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import java.io.File
import kotlin.concurrent.thread
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class Screen { Chat, Chats, Models, Settings, Discover, Downloads, Docs }

@Composable
fun App() {
    var screen by rememberSaveable { mutableStateOf(Screen.Chat) }
    var draft by rememberSaveable(Engine.chatId) { mutableStateOf("") }
    var image by rememberSaveable(Engine.chatId) { mutableStateOf<Uri?>(null) }

    fun go(next: Screen) {
        if (screen == Screen.Settings) Engine.persistSettings()
        screen = next
    }

    BackHandler(enabled = screen != Screen.Chats) {
        go(when (screen) {
            Screen.Chat -> Screen.Chats
            Screen.Discover, Screen.Downloads -> Screen.Models
            else -> Screen.Chat
        })
    }
    when (screen) {
        Screen.Chat -> ChatScreen(::go, draft, { draft = it }, image, { image = it })
        Screen.Chats -> ChatsScreen(::go)
        Screen.Models -> ModelsScreen(::go)
        Screen.Settings -> SettingsScreen(::go)
        Screen.Discover -> DiscoverScreen(::go)
        Screen.Downloads -> DownloadsScreen(::go)
        Screen.Docs -> DocsScreen(::go)
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ChatScreen(go: (Screen) -> Unit, input: String, setInput: (String) -> Unit,
                       image: Uri?, setImage: (Uri?) -> Unit) {
    val msgs = Engine.messages
    val chatId = Engine.chatId
    val listState = key(chatId) { rememberLazyListState() }
    val scope = rememberCoroutineScope()
    val active = Engine.activeBackend
    val hasProjector = remember(Engine.settings.lastModel, Engine.settings.projectors) { Engine.projector != null }
    var following by rememberSaveable(chatId) { mutableStateOf(true) }
    var expandedReasoning by rememberSaveable(chatId) { mutableStateOf(intArrayOf()) }
    val liveReasoning by remember { derivedStateOf { Engine.liveReply?.hasReasoning == true } }
    val reasoningTarget by remember(chatId) {
        derivedStateOf {
            val liveIndex = if (liveReasoning) msgs.lastIndex else -1
            expandedReasoning.lastOrNull { it == liveIndex || msgs.getOrNull(it)?.hasReasoning == true }
                ?: if (liveIndex >= 0) liveIndex else msgs.indexOfLast { it.hasReasoning }
        }
    }
    val canJumpToLatest by remember(listState) { derivedStateOf { listState.canScrollForward } }
    LaunchedEffect(listState, msgs.size) {
        if (following && msgs.isNotEmpty()) listState.scrollToItem(msgs.size)
    }
    LaunchedEffect(listState) {
        listState.interactionSource.interactions.collect { interaction ->
            if (interaction is DragInteraction.Start) following = false
        }
    }
    val imagePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) setImage(uri)
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column(Modifier.clickable { go(Screen.Models) }) {
                        Text(Engine.modelName ?: Engine.settings.lastModel.takeIf { it.isNotEmpty() }
                            ?.let { File(it).nameWithoutExtension } ?: "nkz's Inference", maxLines = 1, overflow = TextOverflow.Ellipsis,
                            style = MaterialTheme.typography.titleMedium)
                        val context = if (Engine.activeContext > 0) " · ${Engine.activeContext} context" else ""
                        val summary = when {
                            active == null || Engine.loading -> Engine.status
                            Engine.backendReport.isNotEmpty() -> "${Engine.activeBackendLabel}$context · fallback"
                            Engine.generating -> Engine.activeBackendLabel + context
                            else -> "${Engine.activeBackendLabel}$context · idle"
                        }
                        Text(summary, maxLines = 1, overflow = TextOverflow.Ellipsis,
                            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                },
                navigationIcon = { IconButton({ go(Screen.Chats) }) { Icon(Icons.Filled.Menu, "Chats") } },
                actions = {
                    IconButton({ Engine.newChat() }, enabled = !Engine.generating) { Icon(Icons.Filled.Add, "New chat") }
                    IconButton({ go(Screen.Settings) }) { Icon(Icons.Filled.Settings, "Settings") }
                },
            )
        },
        bottomBar = {
            Surface(color = MaterialTheme.colorScheme.surfaceContainerLow) {
                Column(Modifier.fillMaxWidth().navigationBarsPadding().imePadding().padding(top = 8.dp)) {
                    val target = reasoningTarget
                    val showLatest = canJumpToLatest && (!following || !Engine.settings.autoScroll)
                    if (target >= 0 || showLatest) {
                        Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp),
                            horizontalArrangement = Arrangement.SpaceBetween) {
                            if (target >= 0) {
                                TextButton({
                                    following = false
                                    scope.launch { listState.scrollToItem(target) }
                                }) {
                                    Icon(Icons.Filled.KeyboardArrowUp, null)
                                    Text("Jump to reasoning")
                                }
                            } else Spacer(Modifier.size(0.dp))
                            if (showLatest) {
                                TextButton({
                                    following = true
                                    scope.launch { listState.scrollToItem(msgs.size) }
                                }) {
                                    Icon(Icons.Filled.KeyboardArrowDown, null)
                                    Text("Latest")
                                }
                            }
                        }
                    }
                    Row(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        PlainChip("Web", Engine.settings.webOn) {
                            Engine.set { it.copy(webOn = !it.webOn) }; Engine.persistSettings()
                        }
                        PlainChip("Docs (${Engine.settings.enabledDocs.size})", Engine.settings.docsOn) {
                            Engine.set { it.copy(docsOn = !it.docsOn) }; Engine.persistSettings()
                        }
                        PlainChip("Manage docs", false) { go(Screen.Docs) }
                        PlainChip("Think", Engine.settings.thinking) {
                            Engine.set { it.copy(thinking = !it.thinking) }; Engine.persistSettings()
                        }
                        if (Engine.canSend && hasProjector) {
                            PlainChip("Image", image != null) { imagePicker.launch(arrayOf("image/*")) }
                        }
                    }
                    if (image != null) {
                        Row(Modifier.padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                            Text(if (!hasProjector) "The selected model needs an image projector." else "Image attached",
                                Modifier.weight(1f), style = MaterialTheme.typography.bodySmall)
                            TextButton({ setImage(null) }) { Text("Remove") }
                        }
                    }
                    Row(Modifier.padding(horizontal = 12.dp, vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                        OutlinedTextField(
                            value = input,
                            onValueChange = setInput,
                            modifier = Modifier.weight(1f),
                            placeholder = { Text("Message") },
                            maxLines = 6,
                            shape = RoundedCornerShape(24.dp),
                        )
                        Spacer(Modifier.size(8.dp))
                        if (Engine.generating) {
                            IconButton({ Engine.stop() }) { Icon(Icons.Filled.Close, "Stop response") }
                        } else {
                            IconButton(
                                onClick = {
                                    following = true
                                    Engine.send(input, image)
                                    setInput("")
                                    setImage(null)
                                },
                                enabled = Engine.canSend && input.isNotBlank() && (image == null || hasProjector),
                            ) { Icon(Icons.AutoMirrored.Filled.Send, "Send") }
                        }
                    }
                }
            }
        },
    ) { pad ->
        Column(Modifier.padding(pad).consumeWindowInsets(pad).fillMaxSize()) {
            Engine.nativeError?.let { Banner(it) }
            if (msgs.isEmpty()) {
                Box(Modifier.weight(1f).fillMaxWidth().padding(24.dp), contentAlignment = Alignment.Center) {
                    if (!Engine.hasModel && !Engine.loading) {
                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            Text("Choose a model to start", style = MaterialTheme.typography.headlineSmall)
                            Spacer(Modifier.height(12.dp))
                            Button({ go(Screen.Models) }) { Text("Open models") }
                        }
                    } else {
                        Text(if (Engine.loading) Engine.status else "Start a conversation",
                            style = MaterialTheme.typography.headlineSmall)
                    }
                }
            } else {
                LazyColumn(
                    state = listState,
                    modifier = Modifier.weight(1f).fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(18.dp),
                ) {
                    items(msgs.size, key = { "$chatId-$it" }, contentType = { msgs[it].role }) { i ->
                        val last = i == msgs.lastIndex
                        val trackHeight = if (last && Engine.settings.autoScroll) {
                            Modifier.onSizeChanged {
                                if (following && !listState.isScrollInProgress) listState.requestScrollToItem(msgs.size)
                            }
                        } else Modifier
                        val expanded = i in expandedReasoning
                        val message = if (last && Engine.generating) {
                            DisposableEffect(chatId, i, expanded) {
                                Engine.previewMode = if (expanded) Engine.Preview.EXPANDED else Engine.Preview.COLLAPSED
                                onDispose { Engine.previewMode = Engine.Preview.HIDDEN }
                            }
                            Engine.liveReply ?: msgs[i]
                        } else msgs[i]
                        Bubble(message, last, expanded, trackHeight) {
                            if (expanded) expandedReasoning = expandedReasoning.filter { it != i }.toIntArray()
                            else {
                                following = false
                                expandedReasoning += i
                            }
                        }
                    }
                    item("reply-footer") {
                        Text(Engine.statsLine, Modifier.padding(horizontal = 16.dp, vertical = 6.dp),
                            style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
            }
        }
    }
}

private val Msg.hasReasoning: Boolean get() = reasoning.isNotEmpty() || thinking

@Composable
private fun Bubble(m: Msg, isLast: Boolean, expanded: Boolean, modifier: Modifier, toggleReasoning: () -> Unit) {
    val user = m.role == "user"
    val running = isLast && Engine.generating
    Column(
        modifier.fillMaxWidth().padding(horizontal = 16.dp),
        horizontalAlignment = if (user) Alignment.End else Alignment.Start,
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        if (m.hasReasoning) {
            Surface(shape = RoundedCornerShape(16.dp), color = MaterialTheme.colorScheme.surfaceContainerLow) {
                Column(Modifier.widthIn(max = 360.dp)) {
                    Row(Modifier.fillMaxWidth().clickable(onClick = toggleReasoning).padding(12.dp),
                        verticalAlignment = Alignment.CenterVertically) {
                        Text(if (m.thinking && running) "Thinking…" else "Reasoning", Modifier.weight(1f),
                            style = MaterialTheme.typography.labelLarge)
                        Icon(if (expanded) Icons.Filled.KeyboardArrowUp else Icons.Filled.KeyboardArrowDown,
                            if (expanded) "Hide reasoning" else "Show reasoning")
                    }
                    if (expanded && m.reasoning.isNotEmpty()) {
                        SelectionContainer {
                            MessageText(m.reasoning, Modifier.padding(start = 12.dp, end = 12.dp, bottom = 12.dp),
                                streaming = running && m.thinking)
                        }
                    }
                }
            }
        }

        if (user) {
            Surface(
                Modifier.widthIn(max = 340.dp), shape = RoundedCornerShape(20.dp),
                color = MaterialTheme.colorScheme.primaryContainer, contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
            ) {
                SelectionContainer {
                    Column(Modifier.padding(horizontal = 14.dp, vertical = 10.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        if (m.image.isNotEmpty()) {
                            Text(m.image, style = MaterialTheme.typography.labelMedium)
                        }
                        Text(m.content, style = MaterialTheme.typography.bodyLarge)
                    }
                }
            }
        } else {
            SelectionContainer {
                Column(Modifier.fillMaxWidth().padding(vertical = 2.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    if (m.content.isNotBlank()) {
                        MessageText(m.content, style = MaterialTheme.typography.bodyLarge, streaming = running)
                    } else if (running && !m.thinking && Engine.phase.isNotEmpty()) {
                        Text(Engine.phase, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    if (m.extra.isNotEmpty()) ReplyDetails(m.extra)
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
    var opening by remember { mutableStateOf(false) }
    val scope = rememberCoroutineScope()
    val chats by produceState<List<ChatMeta>?>(null, refresh, Engine.chatsVersion) {
        value = withContext(Dispatchers.IO) { Engine.store.listChats() }
    }
    Scaffold(topBar = {
        TopAppBar(
            title = { Text("Chats") },
            navigationIcon = { IconButton({ go(Screen.Chat) }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Resume chat") } },
            actions = {
                IconButton({ Engine.newChat(); go(Screen.Chat) }, enabled = !Engine.generating && !opening) {
                    Icon(Icons.Filled.Add, "New chat")
                }
                IconButton({ go(Screen.Settings) }) { Icon(Icons.Filled.Settings, "Settings") }
            },
        )
    }) { pad ->
        val saved = chats
        val canEdit = !Engine.generating && !opening
        if (saved.isNullOrEmpty()) {
            Box(Modifier.padding(pad).fillMaxSize(), contentAlignment = Alignment.Center) {
                Text(if (saved == null) "Loading chats…" else "No saved chats yet.",
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        } else LazyColumn(Modifier.padding(pad)) {
            items(saved, key = { it.id }) { c ->
                Row(Modifier.fillMaxWidth().clickable(enabled = canEdit) {
                    opening = true
                    scope.launch {
                        val history = withContext(Dispatchers.IO) { Engine.store.loadChat(c.id) }
                        Engine.openChat(c.id, history)
                        go(Screen.Chat)
                    }
                }
                    .padding(horizontal = 16.dp, vertical = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(c.title, Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
                    if (confirm == c.id) {
                        TextButton({ Engine.store.deleteChat(c.id); if (Engine.chatId == c.id) Engine.newChat(); confirm = null; refresh++ }, enabled = canEdit) { Text("Delete?") }
                    } else {
                        IconButton({ confirm = c.id }, enabled = canEdit) { Icon(Icons.Filled.Delete, "Delete chat") }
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
    var projectorTarget by rememberSaveable { mutableStateOf<String?>(null) }
    val files by produceState(emptyList<File>(), refresh, Downloads.version) {
        value = withContext(Dispatchers.IO) { Engine.store.listModels() }
    }
    val activeDownloads by remember { derivedStateOf { Downloads.items.count { it.phase.active } } }

    fun importFrom(uri: Uri, target: File?) {
        importing = "Importing…"
        message = null
        thread {
            try {
                val progress: (Long) -> Unit = { bytes -> importing = "Importing… ${bytes shr 20} MB" }
                if (target != null) Engine.setProjector(target, Engine.store.importProjector(target, uri, progress))
                else Engine.store.importModel(uri, progress)
            } catch (e: Exception) {
                message = e.message ?: "Import failed."
            } finally {
                importing = null
                refresh++
            }
        }
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) importFrom(uri, null)
    }
    val projectorPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        val target = projectorTarget
        projectorTarget = null
        if (uri != null && target != null) importFrom(uri, File(target))
    }
    val busy = Engine.loading || Engine.generating || importing != null

    Scaffold(topBar = {
        TopAppBar(
            title = { Text("Models") },
            navigationIcon = { IconButton({ go(Screen.Chat) }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } },
            actions = {
                TextButton({ go(Screen.Downloads) }) {
                    Text(if (activeDownloads > 0) "Downloads ($activeDownloads)" else "Downloads")
                }
            },
        )
    }) { pad ->
        LazyColumn(Modifier.padding(pad).fillMaxSize(), contentPadding = PaddingValues(16.dp)) {
            item("model-actions") {
                Column {
                    if (Engine.hasModel) {
                        Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(20.dp),
                            color = MaterialTheme.colorScheme.secondaryContainer) {
                            Row(Modifier.padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
                                Column(Modifier.weight(1f)) {
                                    Text(Engine.modelName ?: File(Engine.settings.lastModel).nameWithoutExtension,
                                        style = MaterialTheme.typography.titleMedium,
                                        maxLines = 2, overflow = TextOverflow.Ellipsis)
                                    Text(if (Engine.ready) "${Engine.activeBackendLabel} · ${Engine.activeContext} context" else Engine.status,
                                        style = MaterialTheme.typography.bodySmall)
                                }
                                TextButton({ Engine.unload() }, enabled = !busy) {
                                    Text(if (Engine.ready) "Unload" else "Deselect")
                                }
                            }
                        }
                        Spacer(Modifier.height(12.dp))
                    }
                    Button({ go(Screen.Discover) }, modifier = Modifier.fillMaxWidth()) { Text("Browse Hugging Face") }
                    Spacer(Modifier.height(8.dp))
                    OutlinedButton({ picker.launch(arrayOf("*/*")) }, enabled = importing == null, modifier = Modifier.fillMaxWidth()) {
                        Text(importing ?: "Import a GGUF file")
                    }
                    message?.let { Text(it, Modifier.padding(top = 8.dp), color = MaterialTheme.colorScheme.error) }
                    Section("On this device")
                    if (files.isEmpty()) Hint("Import or download a GGUF model to get started.")
                }
            }
            items(files, key = { it.absolutePath }, contentType = { "gguf" }) { file ->
                val current = Engine.settings.lastModel == file.absolutePath && Engine.ready
                val projector = Engine.settings.projectors[file.name]
                ModelCard(file, current, confirm == file.name, busy, projector,
                    onLoad = { Engine.loadModel(file); go(Screen.Chat) },
                    onProjector = {
                        projectorTarget = file.absolutePath
                        projectorPicker.launch(arrayOf("*/*"))
                    },
                    onRemoveProjector = { Engine.setProjector(file, null) },
                    onDelete = {
                        if (confirm == file.name) {
                            Engine.store.deleteModel(file)
                            if (Engine.settings.lastModel == file.absolutePath) Engine.set { it.copy(lastModel = "") }
                            Engine.setProjector(file, null)
                            confirm = null
                            refresh++
                        } else confirm = file.name
                    })
            }
        }
    }
}

@Composable
private fun ModelCard(file: File, current: Boolean, confirming: Boolean, busy: Boolean, projector: String?,
                      onLoad: () -> Unit, onProjector: () -> Unit, onRemoveProjector: () -> Unit, onDelete: () -> Unit) {
    val initialized = Engine.initialized
    val details by produceState<Pair<Long, ModelInfo?>?>(null, file.absolutePath, file.lastModified(), initialized) {
        value = withContext(Dispatchers.IO) {
            val size = Engine.store.modelParts(file).sumOf { it.length() }
            size to if (initialized) Engine.store.modelInfo(file) else null
        }
    }
    val info = details?.second
    val size = details?.first?.let { String.format(java.util.Locale.US, "%.2f GB · ", it / 1_073_741_824.0) }.orEmpty()
    Surface(Modifier.fillMaxWidth().padding(bottom = 12.dp), shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceContainer) {
        Column(Modifier.padding(16.dp)) {
            Text(info?.name?.takeIf { it.isNotBlank() } ?: file.nameWithoutExtension,
                style = MaterialTheme.typography.titleMedium)
            val ctx = info?.context?.takeIf { it > 0 }?.let { " · $it trained context" } ?: ""
            Text(size + (info?.architecture?.ifBlank { "GGUF" } ?: "GGUF") + ctx,
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            projector?.let { Hint("Image projector · ${File(it).name}") }
            Spacer(Modifier.height(8.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onLoad, enabled = Engine.initialized && !busy) { Text(if (current) "Reload" else "Load") }
                OutlinedButton(onDelete, enabled = !current && !busy) { Text(if (confirming) "Delete model?" else "Delete") }
            }
            Row {
                TextButton(onProjector, enabled = !busy) { Text(if (projector == null) "Add image projector" else "Replace projector") }
                if (projector != null) TextButton(onRemoveProjector, enabled = !busy) { Text("Remove") }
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
            navigationIcon = { IconButton({ go(Screen.Chat) }) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } })
    }) { pad ->
        Column(Modifier.padding(pad).fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp)) {
            Section("Inference engine")
            Text("Backend", style = MaterialTheme.typography.labelLarge)
            val engineIdle = !Engine.loading && !Engine.generating
            Choice(Backend.entries, s.backend, { it.label }, enabled = engineIdle, onSelect = Engine::selectBackend)
            Hint("Auto uses your latest matching benchmark. Without a result it tries Hexagon, Adreno, then CPU.")
            for (backend in listOf(Backend.NPU, Backend.GPU, Backend.CPU)) {
                val device = Engine.devices.firstOrNull { it.backend == backend }
                val status = when {
                    backend == Backend.NPU -> Engine.npuStatus
                    device != null -> "Detected · ${device.description.ifBlank { device.name }}"
                    Engine.initialized -> "Unavailable"
                    else -> "Checking…"
                }
                Row(Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
                    Text(backend.label, Modifier.widthIn(min = 52.dp), style = MaterialTheme.typography.labelLarge)
                    Text(status, style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            if (Engine.backendReport.isNotEmpty()) Hint(Engine.backendReport)
            Text("Hexagon sessions", style = MaterialTheme.typography.labelLarge)
            Choice(listOf(0, 1, 2, 3), s.npuSessions, { if (it == 0) "Auto" else "$it" }, enabled = engineIdle) { count ->
                Engine.set { it.copy(npuSessions = count) }
                Engine.persistSettings()
            }
            Hint("Auto estimates how many virtual sessions fit the model and context. The app can retry with fewer sessions.")
            Text("NPU power profile", style = MaterialTheme.typography.labelLarge)
            Choice(NpuPowerProfile.entries, s.npuPowerProfile, { it.label }, enabled = engineIdle) { profile ->
                Engine.set { it.copy(npuPowerProfile = profile) }
                Engine.persistSettings()
            }
            Hint("${s.npuPowerProfile.description} Applies to the next Hexagon request.")
            BackendBenchmark()
            SliderRow("CPU threads", s.threads.toFloat(), 1f..8f, 6, "${s.threads}", { Engine.set { st -> st.copy(threads = it.toInt()) } })
            Toggle("Automatic context length", s.contextLength == 0) { auto ->
                Engine.set { it.copy(contextLength = if (auto) 0 else 4096) }
                Engine.persistSettings()
            }
            if (s.contextLength == 0) {
                val current = if (Engine.activeContext > 0) " Currently ${Engine.activeContext} tokens." else ""
                Hint("Uses available RAM, GGUF size, and model context limits.$current")
            } else {
                TokenLimit("Context length", s.contextLength, contextChoices) {
                    Engine.set { st -> st.copy(contextLength = it) }
                }
            }
            Text("Batch size", style = MaterialTheme.typography.labelLarge)
            Choice(listOf(128, 256, 512, 1024), s.batch, { "$it" }) { Engine.set { st -> st.copy(batch = it) }; Engine.persistSettings() }
            Toggle("Flash attention", s.flashAttn) { Engine.set { st -> st.copy(flashAttn = it) }; Engine.persistSettings() }
            Toggle("8-bit KV cache (saves memory)", s.q8Kv) { Engine.set { st -> st.copy(q8Kv = it) }; Engine.persistSettings() }
            if (s.q8Kv) Hint("This cache format requires flash attention. The selected model and backend must support it.")
            Toggle("Memory-map model file", s.mmap) { Engine.set { st -> st.copy(mmap = it) }; Engine.persistSettings() }
            Hint("Session count, context, and other model-loading options apply when you load or reload a model.")
            if (Engine.hasModel) {
                val file = File(s.lastModel)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton({ Engine.loadModel(file) }, enabled = Engine.initialized && engineIdle) {
                        Text(if (Engine.ready) "Reload model" else "Load model")
                    }
                    TextButton({ Engine.unload() }, enabled = engineIdle) {
                        Text(if (Engine.ready) "Unload model" else "Deselect model")
                    }
                }
            }

            Section("Sampling")
            SliderRow("Temperature", s.temperature, 0f..2f, 39, "%.2f".format(s.temperature), { Engine.set { st -> st.copy(temperature = round2(it)) } })
            SliderRow("Top-k", s.topK.toFloat(), 0f..100f, 99, "${s.topK}", { Engine.set { st -> st.copy(topK = it.toInt()) } })
            SliderRow("Top-p", s.topP, 0.05f..1f, 18, "%.2f".format(s.topP), { Engine.set { st -> st.copy(topP = round2(it)) } })
            SliderRow("Min-p", s.minP, 0f..0.5f, 49, "%.2f".format(s.minP), { Engine.set { st -> st.copy(minP = round2(it)) } })
            SliderRow("Repeat penalty", s.repeatPenalty, 1f..2f, 19, "%.2f".format(s.repeatPenalty), { Engine.set { st -> st.copy(repeatPenalty = round2(it)) } })
            Text("Repeat window (tokens)", style = MaterialTheme.typography.labelLarge)
            Choice(listOf(0, 64, 128, 256), s.repeatLastN, { "$it" }) { Engine.set { st -> st.copy(repeatLastN = it) }; Engine.persistSettings() }
            Hint("Temperature 0 means always pick the most likely token.")

            Section("Response length")
            TokenLimit("Max reply tokens", s.maxTokens, replyChoices) {
                Engine.set { st -> st.copy(maxTokens = it) }
            }
            TokenLimit("Max reasoning tokens", s.reasoningTokens, reasoningChoices) {
                Engine.set { st -> st.copy(reasoningTokens = it) }
            }
            Hint("Think has a separate budget. The loaded context must fit your chat, excerpts, reasoning, and reply.")

            Section("Behavior")
            Toggle("Auto-scroll while answering", s.autoScroll) {
                Engine.set { st -> st.copy(autoScroll = it) }
                Engine.persistSettings()
            }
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

@Composable
private fun BackendBenchmark() {
    Row(verticalAlignment = Alignment.CenterVertically) {
        OutlinedButton(Engine::benchmarkModel, enabled = Engine.canSend) { Text("Benchmark model") }
        if (Engine.benchmarking) TextButton(Engine::stopBenchmark) { Text("Stop benchmark") }
    }
    if (Engine.benchmarkMessage.isNotEmpty()) Hint(Engine.benchmarkMessage)
    for (row in Engine.benchmarkRows) {
        val result = row.timing?.let {
            String.format(java.util.Locale.US, "%.1f prompt · %.1f decode tok/s", it.promptTps, it.decodeTps)
        } ?: row.unavailable
        Hint("${row.choice.label} · $result")
    }
}

private fun round2(v: Float) = Math.round(v * 100f) / 100f

@Composable
private fun TokenLimit(label: String, value: Int, choices: List<Int>, onSelect: (Int) -> Unit) {
    val index = choices.indexOfLast { it <= value }.coerceAtLeast(0)
    SliderRow(label, index.toFloat(), 0f..choices.lastIndex.toFloat(), choices.size - 2, "$value", {
        onSelect(choices[Math.round(it).coerceIn(0, choices.lastIndex)])
    })
}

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
fun <T> Choice(options: List<T>, selected: T, label: (T) -> String, enabled: Boolean = true, onSelect: (T) -> Unit) {
    SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().padding(vertical = 6.dp)) {
        options.forEachIndexed { i, o ->
            SegmentedButton(
                selected = o == selected,
                onClick = { onSelect(o) },
                enabled = enabled,
                shape = SegmentedButtonDefaults.itemShape(i, options.size),
                icon = {},
            ) { Text(label(o), maxLines = 1) }
        }
    }
}

/** A switch with no sliding animation. */
@Composable
fun Toggle(label: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth().toggleable(checked, role = Role.Switch, onValueChange = onChange).padding(vertical = 10.dp),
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
