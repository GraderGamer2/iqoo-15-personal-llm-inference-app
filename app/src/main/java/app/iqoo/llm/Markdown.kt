package app.iqoo.llm

import org.commonmark.ext.gfm.strikethrough.Strikethrough
import org.commonmark.ext.gfm.strikethrough.StrikethroughExtension
import org.commonmark.ext.gfm.tables.TableBlock
import org.commonmark.ext.gfm.tables.TableCell
import org.commonmark.ext.gfm.tables.TablesExtension
import org.commonmark.node.BlockQuote
import org.commonmark.node.BulletList
import org.commonmark.node.Code
import org.commonmark.node.Emphasis
import org.commonmark.node.FencedCodeBlock
import org.commonmark.node.HardLineBreak
import org.commonmark.node.Heading
import org.commonmark.node.HtmlBlock
import org.commonmark.node.HtmlInline
import org.commonmark.node.IndentedCodeBlock
import org.commonmark.node.Link
import org.commonmark.node.Node
import org.commonmark.node.OrderedList
import org.commonmark.node.Paragraph
import org.commonmark.node.SoftLineBreak
import org.commonmark.node.StrongEmphasis
import org.commonmark.node.Text
import org.commonmark.node.ThematicBreak
import org.commonmark.parser.IncludeSourceSpans
import org.commonmark.parser.Parser

internal data class MarkdownSpan(
    val text: String = "",
    val bold: Boolean = false,
    val italic: Boolean = false,
    val code: Boolean = false,
    val strikethrough: Boolean = false,
    val url: String? = null,
)

internal sealed interface MarkdownBlock {
    data class Prose(val spans: List<MarkdownSpan>, val heading: Int = 0) : MarkdownBlock
    data class Quote(val blocks: List<MarkdownBlock>) : MarkdownBlock
    data class Items(val items: List<List<MarkdownBlock>>, val start: Int? = null) : MarkdownBlock
    data class CodeSample(val language: String, val text: String) : MarkdownBlock
    data class Cell(val spans: List<MarkdownSpan>, val alignment: TableCell.Alignment?)
    data class Table(val header: List<Cell>, val rows: List<List<Cell>>) : MarkdownBlock
    data object Rule : MarkdownBlock
}

/** Parses model text into immutable display data. No HTML rendering or remote images. */
internal object Markdown {
    private fun parser(spans: IncludeSourceSpans) = Parser.builder()
        .extensions(listOf(TablesExtension.create(), StrikethroughExtension.create()))
        .includeSourceSpans(spans)
        .build()
    private val finalParser = parser(IncludeSourceSpans.NONE)
    private val streamingParser = parser(IncludeSourceSpans.BLOCKS)
    private val bareUrl = Regex("""https?://[^\s<>"`]+""", RegexOption.IGNORE_CASE)

    fun parse(text: String): List<MarkdownBlock> = blocks(finalParser.parse(text))

    /** Retain completed top-level blocks and reparse the changing tail until the reply ends. */
    class Streaming {
        private var previous = ""
        private var offset = 0
        private var settled = emptyList<MarkdownBlock>()
        private val definition = Regex("] *:")

        fun parse(text: String): List<MarkdownBlock> {
            if (!text.startsWith(previous) || definition.containsMatchIn(text)) {
                previous = ""
                offset = 0
                settled = emptyList()
                return Markdown.parse(text)
            }
            if (text.length < 1024) return Markdown.parse(text)
            val nodes = streamingParser.parse(text.substring(offset)).children().toList()
            val tail = (nodes.size - 2).coerceAtLeast(0)
            val boundary = nodes.getOrNull(tail)?.sourceSpans?.firstOrNull()
            val rendered = nodes.map(::block)
            if (tail > 0 && boundary != null && boundary.inputIndex >= boundary.columnIndex) {
                val prefix = settled
                settled = prefix + rendered.take(tail).filterNotNull()
                offset += boundary.inputIndex - boundary.columnIndex
                previous = text
                return prefix + rendered.filterNotNull()
            }
            previous = text
            return settled + rendered.filterNotNull()
        }
    }

    private fun Node.children(): Sequence<Node> = generateSequence(firstChild) { it.next }

    private fun blocks(node: Node): List<MarkdownBlock> = node.children().mapNotNull(::block).toList()

    private fun block(child: Node): MarkdownBlock? = when (child) {
            is Paragraph -> MarkdownBlock.Prose(spans(child))
            is Heading -> MarkdownBlock.Prose(spans(child), child.level)
            is BlockQuote -> MarkdownBlock.Quote(blocks(child))
            is OrderedList -> MarkdownBlock.Items(child.children().map(::blocks).toList(), child.markerStartNumber ?: 1)
            is BulletList -> MarkdownBlock.Items(child.children().map(::blocks).toList())
            is FencedCodeBlock -> MarkdownBlock.CodeSample(child.info.orEmpty().substringBefore(' ').take(32),
                child.literal.removeSuffix("\n"))
            is IndentedCodeBlock -> MarkdownBlock.CodeSample("", child.literal.removeSuffix("\n"))
            is TableBlock -> table(child)
            is HtmlBlock -> MarkdownBlock.Prose(listOf(MarkdownSpan(child.literal)))
            is ThematicBreak -> MarkdownBlock.Rule
            else -> null
    }

    private fun table(node: TableBlock): MarkdownBlock.Table {
        val rows = node.children().flatMap { section -> section.children() }.map { row ->
            row.children().filterIsInstance<TableCell>().map { cell ->
                MarkdownBlock.Cell(spans(cell), cell.alignment)
            }.toList()
        }.toList()
        return MarkdownBlock.Table(rows.firstOrNull().orEmpty(), rows.drop(1))
    }

    private fun spans(parent: Node): List<MarkdownSpan> = buildList {
        fun visit(node: Node, style: MarkdownSpan) {
            when (node) {
                is Text -> if (style.url == null && !style.code) {
                    appendText(node.literal, style)
                } else add(style.copy(text = node.literal))
                is SoftLineBreak -> add(style.copy(text = " "))
                is HardLineBreak -> add(style.copy(text = "\n"))
                is Code -> add(style.copy(text = node.literal, code = true))
                is HtmlInline -> add(style.copy(text = node.literal))
                else -> {
                    val next = when (node) {
                        is Emphasis -> style.copy(italic = true)
                        is StrongEmphasis -> style.copy(bold = true)
                        is Strikethrough -> style.copy(strikethrough = true)
                        is Link -> style.copy(url = node.destination.takeIf { url ->
                            url.startsWith("https://", true) || url.startsWith("http://", true)
                        })
                        else -> style
                    }
                    node.children().forEach { visit(it, next) }
                }
            }
        }
        parent.children().forEach { visit(it, MarkdownSpan()) }
    }

    private fun MutableList<MarkdownSpan>.appendText(text: String, style: MarkdownSpan) {
        var start = 0
        for (match in bareUrl.findAll(text)) {
            val url = match.value.trimEnd('.', ',', ';', ':', '!', '?')
                .trimUnbalanced('(', ')').trimUnbalanced('[', ']')
            if (url.endsWith("://")) continue
            if (match.range.first > start) add(style.copy(text = text.substring(start, match.range.first)))
            add(style.copy(text = url, url = url))
            start = match.range.first + url.length
        }
        if (start < text.length) add(style.copy(text = text.substring(start)))
    }

    private fun String.trimUnbalanced(opening: Char, closing: Char): String {
        if (!endsWith(closing)) return this
        val surplus = count { it == closing } - count { it == opening }
        if (surplus <= 0) return this
        val trailing = reversed().takeWhile { it == closing }.length
        return dropLast(minOf(surplus, trailing))
    }
}
