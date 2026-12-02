package app.iqoo.llm

import android.content.Context
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.net.Uri
import kotlin.math.roundToInt

internal data class ChatImage(val rgb: ByteArray, val width: Int, val height: Int) {
    companion object {
        private const val MAX_EDGE = 1024

        fun read(context: Context, uri: Uri): ChatImage {
            val source = ImageDecoder.createSource(context.contentResolver, uri)
            val bitmap = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                val width = info.size.width
                val height = info.size.height
                val edge = maxOf(width, height)
                if (edge > MAX_EDGE) {
                    val scale = MAX_EDGE.toFloat() / edge
                    decoder.setTargetSize((width * scale).roundToInt().coerceAtLeast(1),
                        (height * scale).roundToInt().coerceAtLeast(1))
                }
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
            }
            try {
                val width = bitmap.width
                val height = bitmap.height
                val pixels = IntArray(width * height)
                bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
                val rgb = ByteArray(pixels.size * 3)
                for (i in pixels.indices) {
                    val color = pixels[i]
                    rgb[3 * i] = (color ushr 16).toByte()
                    rgb[3 * i + 1] = (color ushr 8).toByte()
                    rgb[3 * i + 2] = color.toByte()
                }
                return ChatImage(rgb, width, height)
            } finally {
                bitmap.recycle()
            }
        }
    }
}
