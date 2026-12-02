package app.iqoo.llm

import android.content.ClipData
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.LinkAnnotation
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLinkStyles
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withLink
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.conflate
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.commonmark.ext.gfm.tables.TableCell

@Composable
internal fun MessageText(text: String, modifier: Modifier = Modifier, style: TextStyle = MaterialTheme.typography.bodyMedium,
                         streaming: Boolean = false) {
    val latest by rememberUpdatedState(text to streaming)
    val blocks by produceState(emptyList<MarkdownBlock>()) {
        val parser = Markdown.Streaming()
        snapshotFlow { latest }.conflate().collect { (current, ongoing) ->
            value = withContext(Dispatchers.Default) { parser.parse(current, ongoing) }
        }
    }
    RenderBlocks(blocks, style, modifier)
}

@Composable
private fun RenderBlocks(blocks: List<MarkdownBlock>, style: TextStyle, modifier: Modifier = Modifier) {
    Column(modifier, verticalArrangement = Arrangement.spacedBy(12.dp)) {
        blocks.forEachIndexed { index, block ->
            key(index) {
                when (block) {
                    is MarkdownBlock.Prose -> {
                        val heading = when (block.heading) {
                            0 -> style
                            1 -> MaterialTheme.typography.headlineSmall
                            2 -> MaterialTheme.typography.titleLarge
                            3 -> MaterialTheme.typography.titleMedium
                            else -> style
                        }
                        val format = if (block.heading > 0) heading.copy(fontWeight = FontWeight.SemiBold) else heading
                        val layout = if (block.heading > 0) Modifier.padding(top = 8.dp).semantics { heading() } else Modifier
                        InlineText(block.spans, format, layout)
                    }
                    is MarkdownBlock.Quote -> Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(10.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerHighest,
                        contentColor = MaterialTheme.colorScheme.onSurfaceVariant,
                    ) {
                        val accent = MaterialTheme.colorScheme.outline
                        RenderBlocks(block.blocks, style, Modifier.fillMaxWidth().drawBehind {
                            drawLine(accent, Offset(2.dp.toPx(), 0f), Offset(2.dp.toPx(), size.height), 3.dp.toPx())
                        }.padding(start = 15.dp, end = 12.dp, top = 10.dp, bottom = 10.dp))
                    }
                    is MarkdownBlock.Items -> RenderList(block, style)
                    is MarkdownBlock.CodeSample -> CodeSample(block, style)
                    is MarkdownBlock.Table -> RenderTable(block)
                    MarkdownBlock.Rule -> HorizontalDivider()
                }
            }
        }
    }
}

@Composable
private fun RenderList(list: MarkdownBlock.Items, style: TextStyle) {
    val start = list.start
    val markerWidth = if (start == null) 14.dp else ((start + list.items.size).toString().length * 9 + 10).dp
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        list.items.forEachIndexed { index, item ->
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(if (start == null) "•" else "${start + index}.", Modifier.width(markerWidth),
                    style = style.copy(textAlign = TextAlign.End), color = MaterialTheme.colorScheme.primary)
                RenderBlocks(item, style, Modifier.weight(1f))
            }
        }
    }
}

@Composable
private fun CodeSample(block: MarkdownBlock.CodeSample, style: TextStyle) {
    val clipboard = LocalClipboard.current
    val scope = rememberCoroutineScope()
    val colors = MaterialTheme.colorScheme
    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(12.dp), color = colors.surfaceContainerHighest) {
        Column {
            Row(Modifier.fillMaxWidth().padding(start = 12.dp, end = 4.dp),
                verticalAlignment = Alignment.CenterVertically) {
                Text(block.language.ifBlank { "Code" }, Modifier.weight(1f), style = MaterialTheme.typography.labelMedium,
                    color = colors.onSurfaceVariant)
                TextButton({
                    scope.launch { clipboard.setClipEntry(ClipEntry(ClipData.newPlainText("Code", block.text))) }
                }) { Text("Copy") }
            }
            HorizontalDivider(color = colors.outlineVariant)
            Text(block.text, Modifier.horizontalScroll(rememberScrollState()).padding(12.dp),
                style = style.copy(fontFamily = FontFamily.Monospace), softWrap = false)
        }
    }
}

@Composable
private fun RenderTable(table: MarkdownBlock.Table) {
    val colors = MaterialTheme.colorScheme
    val widths = remember(table) {
        table.header.indices.map { index ->
            val heading = table.header[index].spans.sumOf { it.text.length }
            val longest = table.rows.maxOfOrNull { it.getOrNull(index)?.spans?.sumOf { span -> span.text.length } ?: 0 } ?: 0
            (maxOf(heading, longest).coerceIn(12, 29) * 7 + 20).dp
        }
    }
    val style = MaterialTheme.typography.bodySmall
    val total = widths.fold(0.dp) { sum, column -> sum + column }
    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(12.dp), color = colors.surfaceContainerLow) {
        BoxWithConstraints {
            val fill = if (widths.isNotEmpty()) (maxWidth - total).coerceAtLeast(0.dp) / widths.size else 0.dp
            Column(Modifier.horizontalScroll(rememberScrollState())) {
                val rows = listOf(table.header) + table.rows
                rows.forEachIndexed { index, cells ->
                    if (index != 0) HorizontalDivider(Modifier.width(total + fill * widths.size))
                    val header = index == 0
                    Row(Modifier.background(if (header) colors.surfaceContainerHighest else colors.surfaceContainerLow)) {
                        for ((column, width) in widths.withIndex()) {
                            val cell = cells.getOrNull(column)
                            val alignment = when (cell?.alignment) {
                                TableCell.Alignment.CENTER -> TextAlign.Center
                                TableCell.Alignment.RIGHT -> TextAlign.End
                                else -> TextAlign.Start
                            }
                            InlineText(cell?.spans.orEmpty(),
                                style.copy(textAlign = alignment, fontWeight = if (header) FontWeight.SemiBold else FontWeight.Normal),
                                Modifier.width(width + fill).padding(horizontal = 10.dp, vertical = 8.dp))
                        }
                    }
                }
            }
        }
    }
}

private val sourceLine = Regex("""^(\[\d+]) (.+?)(?: — (https://\S+))?$""")

@Composable
internal fun ReplyDetails(text: String) {
    val (notes, sources) = remember(text) {
        val lines = text.lines()
        val heading = lines.indexOf("Sources")
        val sourceRows = if (heading >= 0) lines.drop(heading + 1) else emptyList()
        val entries = sourceRows.mapNotNull { line -> sourceLine.matchEntire(line) }
        if (entries.isNotEmpty() && entries.size == sourceRows.size) lines.take(heading).joinToString("\n") to entries
        else text to emptyList()
    }
    val colors = MaterialTheme.colorScheme
    val style = MaterialTheme.typography.bodySmall
    if (sources.isEmpty()) {
        MessageText(notes, style = style)
        return
    }
    if (notes.isNotBlank()) Text(notes, style = style, color = colors.onSurfaceVariant)
    var expanded by rememberSaveable(text) { mutableStateOf(false) }
    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(12.dp), color = colors.surfaceContainerLow) {
        Column {
            Row(Modifier.fillMaxWidth().clickable { expanded = !expanded }.padding(10.dp),
                verticalAlignment = Alignment.CenterVertically) {
                Text("Sources (${sources.size})", Modifier.weight(1f), style = MaterialTheme.typography.labelLarge)
                Icon(if (expanded) Icons.Filled.KeyboardArrowUp else Icons.Filled.KeyboardArrowDown,
                    if (expanded) "Hide sources" else "Show sources")
            }
            if (expanded) Column(Modifier.padding(start = 12.dp, end = 12.dp, bottom = 12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)) {
                for (source in sources) {
                    val (number, title, url) = source.destructured
                    InlineText(remember(source) { listOf(MarkdownSpan("$number $title", url = url.ifEmpty { null })) }, style)
                }
            }
        }
    }
}

@Composable
private fun InlineText(spans: List<MarkdownSpan>, style: TextStyle, modifier: Modifier = Modifier) {
    val colors = MaterialTheme.colorScheme
    val text = remember(spans, colors.primary, colors.surfaceContainerHigh) {
        val links = TextLinkStyles(style = SpanStyle(color = colors.primary, textDecoration = TextDecoration.Underline))
        buildAnnotatedString {
            for (span in spans) {
                val format = SpanStyle(
                    fontWeight = if (span.bold) FontWeight.Bold else null,
                    fontStyle = if (span.italic) FontStyle.Italic else null,
                    fontFamily = if (span.code) FontFamily.Monospace else null,
                    background = if (span.code) colors.surfaceContainerHigh else Color.Unspecified,
                    textDecoration = if (span.strikethrough) TextDecoration.LineThrough else null,
                )
                withStyle(format) {
                    if (span.url == null) append(span.text)
                    else withLink(LinkAnnotation.Url(span.url, links)) { append(span.text) }
                }
            }
        }
    }
    Text(text, modifier, style = style)
}
