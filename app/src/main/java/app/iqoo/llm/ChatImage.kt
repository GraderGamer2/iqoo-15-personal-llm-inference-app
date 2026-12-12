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
                // Convert in strips so a 1024-square input needs 128 KiB of ARGB scratch.
                val rows = minOf(height, 32)
                val pixels = IntArray(width * rows)
                val rgb = ByteArray(width * height * 3)
                var offset = 0
                for (y in 0 until height step rows) {
                    val count = minOf(rows, height - y)
                    bitmap.getPixels(pixels, 0, width, 0, y, width, count)
                    for (i in 0 until width * count) {
                        val color = pixels[i]
                        rgb[offset++] = (color ushr 16).toByte()
                        rgb[offset++] = (color ushr 8).toByte()
                        rgb[offset++] = color.toByte()
                    }
                }
                return ChatImage(rgb, width, height)
            } finally {
                bitmap.recycle()
            }
        }
    }
}
