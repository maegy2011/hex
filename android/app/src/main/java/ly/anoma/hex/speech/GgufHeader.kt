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
    /** The family an audio.cpp bundle declares in its own spec key, when this file is such a bundle. */
    val bundleFamily: String? = null,
) {
    /** The dictation family Hex's native engine knows. Qwen3-ASR is also published in two other packagings: an
     *  audio.cpp bundle ("audiocpp", family in a spec key) and llama.cpp's qwen3vl decoder + mmproj pair. Both are
     *  the same qwen3_asr family to a person picking a model, so they're routed as one. */
    val family get() = when {
        architecture == "audiocpp" && bundleFamily != null -> bundleFamily
        architecture == "qwen3vl" -> "qwen3_asr"
        else -> architecture
    }
    val isAsr get() = family in ASR_FAMILIES

    /** Whether the weights use only the tensor types Android's ARM build runs on the CPU. */
    fun tensorTypesSupported() = tensorTypes.all { it in SUPPORTED }

    companion object {
        /** The ggml tensor types Hex Android runs on the CPU. Mirrors transcribe.cpp's TRANSCRIBE_QUANT_LINEAR_TYPES
         *  (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K); the Q4_K_M tier of transcribe-quantize
         *  keeps norms/bias F32 and conv kernels F16, so a properly quantized file runs on ARM. The native loader still
         *  checks each tensor's exact type and shape; this is only the first, cheap filter on import. */
        val SUPPORTED: Set<Int> = setOf(
            0 /*F32*/, 1 /*F16*/, 2 /*Q4_0*/, 3 /*Q4_1*/, 6 /*Q5_0*/, 7 /*Q5_1*/,
            8 /*Q8_0*/, 12 /*Q4_K*/, 13 /*Q5_K*/, 14 /*Q6_K*/, 30 /*BF16*/,
        )
        /** The dictation-model architectures Android's transcribe.cpp build keeps. */
        val FAMILIES = setOf("qwen3_asr", "parakeet")
        /** Families that are dictation models from a person's point of view. */
        val ASR_FAMILIES = FAMILIES + "whisper"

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
        // Qwen3-ASR ships in three wrappers: transcribe.cpp's single-file qwen3_asr, an audio.cpp bundle whose family
        // is a spec key, and llama.cpp's qwen3vl decoder (with a separate mmproj). All three are Qwen3-ASR models, so
        // let them in; the native load decides what it can actually run, with the usual fallback when it can't.
        when (architecture) {
            "qwen3vl" -> Unit
            "audiocpp" -> if (bundleFamily !in GgufHeader.FAMILIES)
                throw IllegalArgumentException("this audio.cpp bundle holds a ${bundleFamily ?: "non-dictation"} model, " +
                    "not a qwen3_asr or parakeet GGUF")
            else -> if (architecture !in GgufHeader.FAMILIES)
                throw IllegalArgumentException("$architecture models can't run in Hex yet (it takes qwen3_asr or parakeet)")
        }

        val tensorTypes = LinkedHashSet<Int>()
        repeat(tensors.toInt()) {
            readString() ?: throw IllegalArgumentException("its tensor table is malformed")
            val dims = readInt() ?: throw IllegalArgumentException("its tensor table is malformed")
            if (dims < 0 || dims > 8) throw IllegalArgumentException("its tensor table is malformed")
            // GGUF tensor dims are int64 (8 bytes), unlike n_dims and ggml_type which are uint32. Reading these as
            // 4-byte ints shifted the whole table after the first tensor and failed on real files.
            repeat(dims) { readLong() ?: throw IllegalArgumentException("its tensor table is malformed") }
            val type = readInt() ?: throw IllegalArgumentException("its tensor table is malformed")
            tensorTypes += type
            readLong() ?: throw IllegalArgumentException("its tensor table is malformed") // offset
        }

        return GgufHeader(version, architecture, name, languages.orEmpty(), tensorTypes, dataEnd = consumed,
            bundleFamily = bundleFamily)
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
            9 -> skipArray()
            10, 11, 12 -> skipBytes(8)
            else -> throw IllegalArgumentException("its header is malformed")
        }
    }

    /** Skips an array header and its elements. Fixed-width elements are skipped in one pass: audio.cpp bundles embed
     *  megabytes of tokenizer bytes as one uint8 array, and visiting them one at a time would stall the import. */
    private fun skipArray() {
        val etype = readInt() ?: throw IllegalArgumentException("its header is malformed")
        val count = readLong() ?: throw IllegalArgumentException("its header is malformed")
        if (count > MAX_ARRAY) throw IllegalArgumentException("its header is too large")
        when (etype) {
            0, 1, 7 -> skipBytes(count)
            2, 3 -> skipBytes(count * 2)
            4, 5, 6 -> skipBytes(count * 4)
            10, 11, 12 -> skipBytes(count * 8)
            8 -> repeat(count.toInt()) { readString() ?: throw IllegalArgumentException("its header is malformed") }
            9 -> repeat(count.toInt()) { skipArray() }
            else -> throw IllegalArgumentException("its header is malformed")
        }
    }

    private fun skipBytes(n: Long) {
        val buffer = ByteArray(64 * 1024)
        var left = n
        while (left > 0) {
            val want = left.coerceAtMost(buffer.size.toLong()).toInt()
            var off = 0
            while (off < want) {
                val got = input.read(buffer, off, want - off)
                if (got < 0) throw IllegalArgumentException("its header is malformed")
                off += got
            }
            left -= want
        }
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