package ly.anoma.hex.speech

import java.io.BufferedInputStream
import java.io.File
import java.io.InputStream

/** Reads a GGUF file's header (metadata and tensor table) without loading any weights, so an imported speech
 *  model is checked before transcribe.cpp ever sees it. Every count and length is bounded: the file comes from the
 *  person's storage and may be anything. Ported (in spirit) from the desktop app's src/transcription/gguf_header.rs. */
internal class GgufHeader(
    val version: Int,
    val architecture: String,
    val name: String?,
    /** The language codes the model declares (general.languages). */
    val languages: List<String>,
    /** The ggml tensor type ids the weights use, distinct, in order seen. */
    val tensorTypes: Set<Int>,
    /** Where the tensor data ends: the file must be at least this long. */
    val dataEnd: Long,
) {
    /** Whether a dictation (ASR) model family Hex Android can run. */
    val family get() = architecture
    val isAsr get() = architecture == "qwen3_asr" || architecture == "parakeet" || architecture == "whisper"

    /** Whether the weights use only the tensor types Android's ARM build runs on the CPU. */
    fun tensorTypesSupported() = tensorTypes.all { it in SUPPORTED }

    companion object {
        /** The ggml tensor types Hex Android runs on the CPU. */
        val SUPPORTED: Set<Int> = setOf(0 /*F32*/, 1 /*F16*/, 8 /*Q8_0*/)
        /** The dictation-model architectures Android's transcribe.cpp build keeps. */
        val FAMILIES = setOf("qwen3_asr", "parakeet")

        /** Reads and checks the header of [file]. Returns Ok only when the file is a GGUF v2/v3 dictation model Hex
         *  can run; otherwise Refused with a reason a person can read. Never loads weights. */
        fun check(file: File): GgufHeaderCheck = runCatching {
            BufferedInputStream(file.inputStream()).use { input ->
                val header = Reader(input).readHeader()
                // The tensors must fit in the file: a truncated one is refused before anything loads.
                if (header.dataEnd > file.length()) GgufHeaderCheck.Refused("the file is cut short") else GgufHeaderCheck.Ok(header)
            }
        }.getOrElse { e -> GgufHeaderCheck.Refused(e.message ?: "it isn't a GGUF file") }
    }
}

/** The outcome of checking a file's header. */
internal sealed interface GgufHeaderCheck {
    data class Ok(val header: GgufHeader) : GgufHeaderCheck
    /** [reason] is a human-readable reason the file can't be imported. */
    data class Refused(val reason: String) : GgufHeaderCheck
}

/** Reads one GGUF header, bounded. */
private class Reader(private val input: InputStream) {
    private var consumed = 0L

    fun readHeader(): GgufHeader {
        if (!readMagic()) throw IllegalArgumentException("it isn't a GGUF file")
        val version = readInt() ?: throw IllegalArgumentException("it isn't a GGUF file")
        if (version !in 2..3) throw IllegalArgumentException("it is GGUF version $version; Hex reads versions 2 and 3")
        val tensors = readLong() ?: throw IllegalArgumentException("it isn't a GGUF file")
        val keys = readLong() ?: throw IllegalArgumentException("it isn't a GGUF file")
        if (tensors > MAX_TENSORS || keys > MAX_KEYS) throw IllegalArgumentException("its header is too large to be a speech model")

        var architecture: String? = null
        var name: String? = null
        var languages: List<String>? = null
        // audio.cpp bundles the whole model in one GGUF under "audiocpp"; the model family is a separate key.
        var bundleFamily: String? = null
        repeat(keys.toInt()) {
            val key = readString() ?: throw IllegalArgumentException("its header is malformed")
            val type = readInt() ?: throw IllegalArgumentException("its header is malformed")
            when (key) {
                "general.architecture" -> architecture = readString()
                "general.name" -> name = readString()
                "audiocpp.model_spec.family" -> bundleFamily = readString()
                "general.languages" -> {
                    if (type != 9) throw IllegalArgumentException("general.languages isn't an array")
                    languages = readStringArray()
                }
                else -> skip(type)
            }
        }
        if (architecture == null) throw IllegalArgumentException("it isn't a dictation model")
        // Known Qwen3-ASR packagings that aren't the single-file qwen3_asr GGUF transcribe.cpp reads: refuse them with
        // what they are and what Hex needs, instead of the generic "can't run yet" (the model itself is one Hex runs).
        when (architecture) {
            "qwen3vl" -> throw IllegalArgumentException(
                "this is a Qwen3-ASR model in llama.cpp's qwen3vl format (the audio encoder is a separate mmproj file); " +
                    "Hex needs a single-file qwen3_asr GGUF of it")
            "audiocpp" -> throw IllegalArgumentException(
                if (bundleFamily == null) "this model is packaged for the audio.cpp app; Hex takes qwen3_asr or parakeet GGUFs"
                else "this is a $bundleFamily model packaged for the audio.cpp app; Hex needs a qwen3_asr GGUF of it")
            else -> if (architecture !in GgufHeader.FAMILIES)
                throw IllegalArgumentException("$architecture models can't run in Hex yet (it takes qwen3_asr or parakeet)")
        }

        val tensorTypes = LinkedHashSet<Int>()
        repeat(tensors.toInt()) {
            readString() ?: throw IllegalArgumentException("its tensor table is malformed")
            val dims = readInt() ?: throw IllegalArgumentException("its tensor table is malformed")
            if (dims < 0 || dims > 8) throw IllegalArgumentException("its tensor table is malformed")
            repeat(dims) { readInt() ?: throw IllegalArgumentException("its tensor table is malformed") }
            val type = readInt() ?: throw IllegalArgumentException("its tensor table is malformed")
            tensorTypes += type
            readLong() ?: throw IllegalArgumentException("its tensor table is malformed") // offset
        }

        return GgufHeader(version, architecture, name, languages.orEmpty(), tensorTypes, dataEnd = consumed)
    }

    private fun readStringArray(): List<String>? {
        val etype = readInt() ?: throw IllegalArgumentException("its header is malformed")
        if (etype != 8) throw IllegalArgumentException("general.languages isn't a string array")
        val count = readLong() ?: throw IllegalArgumentException("its header is malformed")
        if (count > MAX_ARRAY) throw IllegalArgumentException("its header is too large")
        val out = ArrayList<String>(count.toInt().coerceAtMost(1024))
        repeat(count.toInt()) { out += readString() ?: throw IllegalArgumentException("its header is malformed") }
        return out
    }

    /** Skips one GGUF metadata value of [type], recursing through arrays. */
    private fun skip(type: Int) {
        when (type) {
            0, 1, 7 -> skipBytes(1)
            2, 3 -> skipBytes(2)
            4, 5, 6 -> skipBytes(4)
            8 -> readString() ?: throw IllegalArgumentException("its header is malformed")
            9 -> { // array: element type + count + elements
                val etype = readInt() ?: throw IllegalArgumentException("its header is malformed")
                val count = readLong() ?: throw IllegalArgumentException("its header is malformed")
                if (count > MAX_ARRAY) throw IllegalArgumentException("its header is too large")
                repeat(count.toInt()) { skip(etype) }
            }
            10, 11, 12 -> skipBytes(8)
            else -> throw IllegalArgumentException("its header is malformed")
        }
    }

    private fun skipBytes(n: Int) {
        val b = ByteArray(n)
        if (!readFully(b)) throw IllegalArgumentException("its header is malformed")
        consumed += n
    }

    private fun readMagic(): Boolean {
        val b = ByteArray(4)
        if (!readFully(b)) return false
        consumed += 4
        return b[0] == 'G'.code.toByte() && b[1] == 'G'.code.toByte() && b[2] == 'U'.code.toByte() && b[3] == 'F'.code.toByte()
    }

    private fun readLong(): Long? {
        val b = ByteArray(8)
        if (!readFully(b)) return null
        consumed += 8
        return (0 until 8).fold(0L) { acc, i -> acc or ((b[i].toLong() and 0xFF) shl (8 * i)) }
    }

    private fun readInt(): Int? {
        val b = ByteArray(4)
        if (!readFully(b)) return null
        consumed += 4
        return (0 until 4).fold(0) { acc, i -> acc or ((b[i].toInt() and 0xFF) shl (8 * i)) }
    }

    private fun readString(): String? {
        val len = readLong() ?: return null
        if (len < 0 || len > MAX_STRING) return null
        val bytes = ByteArray(len.toInt())
        if (!readFully(bytes)) return null
        consumed += len
        return bytes.toString(Charsets.UTF_8)
    }

    private fun readFully(bytes: ByteArray): Boolean {
        var off = 0
        while (off < bytes.size) {
            val n = input.read(bytes, off, bytes.size - off)
            if (n < 0) return false
            off += n
        }
        return true
    }
}

private const val MAX_KEYS = 1L shl 20
private const val MAX_TENSORS = 1L shl 20
private const val MAX_STRING = 1 shl 24
private const val MAX_ARRAY = 1 shl 24