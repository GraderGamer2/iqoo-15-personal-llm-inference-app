package app.iqoo.llm

import android.content.ClipData
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.LocalClipboard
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
internal fun MessageText(text: String, modifier: Modifier = Modifier, style: TextStyle = MaterialTheme.typography.bodyMedium) {
    val latest by rememberUpdatedState(text)
    val blocks by produceState(emptyList<MarkdownBlock>()) {
        snapshotFlow { latest }.conflate().collect { current ->
            value = withContext(Dispatchers.Default) { Markdown.parse(current) }
        }
    }
    RenderBlocks(blocks, style, modifier)
}

@Composable
private fun RenderBlocks(blocks: List<MarkdownBlock>, style: TextStyle, modifier: Modifier = Modifier) {
    Column(modifier, verticalArrangement = Arrangement.spacedBy(8.dp)) {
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
                        InlineText(block.spans, format)
                    }
                    is MarkdownBlock.Quote -> Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(10.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerHighest,
                        contentColor = MaterialTheme.colorScheme.onSurfaceVariant,
                    ) {
                        RenderBlocks(block.blocks, style, Modifier.padding(12.dp))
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
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        list.items.forEachIndexed { index, item ->
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(if (start == null) "•" else "${start + index}.",
                    style = style, color = MaterialTheme.colorScheme.onSurfaceVariant)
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
    val width = widths.fold(0.dp) { total, column -> total + column }
    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(12.dp), color = colors.surfaceContainerLow) {
        Column(Modifier.horizontalScroll(rememberScrollState())) {
            val rows = listOf(table.header) + table.rows
            rows.forEachIndexed { index, cells ->
                if (index != 0) HorizontalDivider(Modifier.width(width))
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
                            Modifier.width(width).padding(horizontal = 10.dp, vertical = 8.dp))
                    }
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
