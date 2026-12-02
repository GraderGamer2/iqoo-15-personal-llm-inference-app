package app.iqoo.llm

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.LinkAnnotation
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLinkStyles
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withLink
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp

private data class Block(val text: String, val code: Boolean, val language: String = "")

private fun blocks(text: String): List<Block> {
    val result = mutableListOf<Block>()
    val lines = mutableListOf<String>()
    var fence = ""
    var language = ""
    for (line in text.lineSequence()) {
        val trimmed = line.trimStart()
        val delimiter = trimmed.takeWhile { it == '`' }
        if (delimiter.length >= 3 && (fence.isEmpty() ||
                    (delimiter.length >= fence.length && trimmed.drop(delimiter.length).isBlank()))) {
            if (lines.isNotEmpty()) result.add(Block(lines.joinToString("\n"), fence.isNotEmpty(), language))
            lines.clear()
            if (fence.isEmpty()) {
                fence = delimiter
                language = trimmed.drop(delimiter.length).trim().take(24)
            } else {
                fence = ""
                language = ""
            }
        } else lines.add(line)
    }
    if (lines.isNotEmpty()) result.add(Block(lines.joinToString("\n"), fence.isNotEmpty(), language))
    return result
}

private val inline = Regex("""`([^`\n]+)`|\*\*([^*\n]+)\*\*|\[([^\]\n]+)]\((https://[^\s)]+)\)|(https://[^\s<>"`]+)""")
private val heading = Regex("""(?m)^(#{1,6})[ \t]+(.+)$""")

private fun richText(text: String, color: Color) = buildAnnotatedString {
    val rewritten = text.replace(heading) { "**${it.groupValues[2]}**" }
    val links = TextLinkStyles(style = SpanStyle(color = color, textDecoration = TextDecoration.Underline))
    var previous = 0
    for (m in inline.findAll(rewritten)) {
        append(rewritten, previous, m.range.first)
        val (code, bold, label, markdownUrl, bareUrl) = m.destructured
        when {
            code.isNotEmpty() -> withStyle(SpanStyle(fontFamily = FontFamily.Monospace)) { append(code) }
            bold.isNotEmpty() -> withStyle(SpanStyle(fontWeight = FontWeight.Bold)) { append(bold) }
            markdownUrl.isNotEmpty() -> withLink(LinkAnnotation.Url(markdownUrl, links)) { append(label) }
            else -> {
                val url = bareUrl.trimEnd('.', ',', ')', ']', ';', '!', '?')
                withLink(LinkAnnotation.Url(url, links)) { append(url) }
                append(bareUrl.drop(url.length))
            }
        }
        previous = m.range.last + 1
    }
    append(rewritten, previous, rewritten.length)
}

@Composable
internal fun MessageText(text: String, modifier: Modifier = Modifier, style: TextStyle = MaterialTheme.typography.bodyMedium) {
    val content = remember(text) { blocks(text) }
    val linkColor = MaterialTheme.colorScheme.primary
    Column(modifier, verticalArrangement = Arrangement.spacedBy(6.dp)) {
        for (block in content) {
            if (block.code) {
                Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(10.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerHighest) {
                    Column(Modifier.padding(12.dp)) {
                        if (block.language.isNotBlank())
                            Text(block.language, style = MaterialTheme.typography.labelSmall, modifier = Modifier.padding(bottom = 4.dp))
                        Text(block.text, Modifier.horizontalScroll(rememberScrollState()),
                            style = style.copy(fontFamily = FontFamily.Monospace), softWrap = false)
                    }
                }
            } else if (block.text.isNotBlank()) {
                Text(remember(block.text, linkColor) { richText(block.text, linkColor) }, style = style)
            }
        }
    }
}
