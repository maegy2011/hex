package ly.anoma.hex.speech

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File

class GgufHeaderTest {
    /** Writes a little-endian GGUF header with [architecture], [languages] and [tensorTypes] to a temp file. */
    private fun gguf(architecture: String, languages: List<String> = emptyList(),
                     tensorTypes: List<Int> = emptyList(), tensorDims: List<List<Long>> = emptyList(),
                     version: Int = 3, magic: Boolean = true,
                     unknownKeys: List<Pair<String, Int>> = emptyList(),
                     stringKeys: List<Pair<String, String>> = emptyList(),
                     byteArrayKeys: List<Pair<String, Int>> = emptyList()): File {
        val out = ByteArrayOutputStream()
        fun u8(v: Int) = out.write(v)
        fun u32(v: Long) = (0..3).forEach { out.write(((v shr (8 * it)) and 0xFF).toInt()) }
        fun u64(v: Long) = (0..7).forEach { out.write(((v shr (8 * it)) and 0xFF).toInt()) }
        fun str(s: String) { u64(s.toByteArray().size.toLong()); out.write(s.toByteArray()) }
        if (magic) u32(0x46554747) else u32(0x12345678)
        u32(version.toLong())
        u64(tensorTypes.size.toLong()) // tensor_count
        val keyCount = 1 + (if (languages.isEmpty()) 0 else 1) + unknownKeys.size + stringKeys.size + byteArrayKeys.size
        u64(keyCount.toLong())
        fun key(name: String, type: Int, value: () -> Unit) { str(name); u32(type.toLong()); value() }
        key("general.architecture", 8) { str(architecture) }
        if (languages.isNotEmpty()) key("general.languages", 9) {
            u32(8) // element type: string
            u64(languages.size.toLong())
            languages.forEach { str(it) }
        }
        stringKeys.forEach { (name, value) -> key(name, 8) { str(value) } }
        byteArrayKeys.forEach { (name, size) -> key(name, 9) {
            u32(0) // element type: uint8, as in audiocpp.embedded_files.data
            u64(size.toLong())
            repeat(size) { u8(0) }
        } }
        unknownKeys.forEach { (name, type) -> key(name, type) { /* value bytes that match the size of `type` are unparsed */
            when (type) { 4, 5, 6 -> u32(0) ; 0, 1, 7 -> u8(0) ; 10, 11, 12 -> u64(0)} } }
        // Tensor table: n_dims and ggml_type are u32, but every dimension is int64 in GGUF.
        tensorTypes.forEachIndexed { index, type ->
            val dims = tensorDims.getOrNull(index) ?: listOf(0L)
            str("tensor_${type}_$index"); u32(dims.size.toLong())
            dims.forEach { u64(it) }
            u32(type.toLong()) // ggml_type
            u64(0) // offset
        }
        val f = File.createTempFile("gguf", ".gguf")
        f.writeBytes(out.toByteArray())
        return f
    }

    @Test fun acceptsAQwen3AsrHeader() {
        val file = gguf("qwen3_asr", languages = listOf("ar", "en"))
        val check = GgufHeader.check(file)
        assertTrue("expected Ok but got $check", check is GgufHeaderCheck.Ok)
        val header = (check as GgufHeaderCheck.Ok).header
        assertEquals("qwen3_asr", header.family)
        assertEquals(listOf("ar", "en"), header.languages)
        assertTrue(header.tensorTypesSupported())
        assertTrue(header.isAsr)
    }

    @Test fun acceptsQ8_0AndRefusesAnUnsupportedQuant() {
        assertTrue(GgufHeader.check(gguf("qwen3_asr", tensorTypes = listOf(8))).let {
            (it as GgufHeaderCheck.Ok).header.tensorTypesSupported()
        })
        // Q8_K (15) is a K-quant transcribe.cpp's linear allowlist doesn't include.
        val header = (GgufHeader.check(gguf("qwen3_asr", tensorTypes = listOf(15))) as GgufHeaderCheck.Ok).header
        assertEquals(setOf(15), header.tensorTypes)
        assertEquals(false, header.tensorTypesSupported())
    }

    @Test fun refusesWrongVersion() {
        val check = GgufHeader.check(gguf("qwen3_asr", version = 5))
        assertTrue(check is GgufHeaderCheck.Refused)
    }

    @Test fun refusesWrongMagic() {
        val check = GgufHeader.check(gguf("qwen3_asr", magic = false))
        assertTrue(check is GgufHeaderCheck.Refused)
    }

    @Test fun refusesAFamilyHexCantRun() {
        val check = GgufHeader.check(gguf("llama"))
        assertTrue(check is GgufHeaderCheck.Refused)
        assertTrue("unexpected reason $check", (check as GgufHeaderCheck.Refused)
            .reason.contains("can't run in Hex yet"))
    }

    @Test fun acceptsTheLlamaCppQwen3VlPackaging() {
        // ggml-org's official Qwen3-ASR GGUFs: a decoder-only qwen3vl file plus a separate mmproj.
        val check = GgufHeader.check(gguf("qwen3vl"))
        assertTrue("expected Ok but got $check", check is GgufHeaderCheck.Ok)
        val header = (check as GgufHeaderCheck.Ok).header
        assertEquals("qwen3_asr", header.family)
        assertTrue(header.isAsr)
    }

    @Test fun acceptsAnAudioCppQwen3AsrBundle() {
        // QwenCleo-ASR-GGUF and friends: the whole model under "audiocpp", family in a separate key.
        val check = GgufHeader.check(gguf("audiocpp", stringKeys = listOf("audiocpp.model_spec.family" to "qwen3_asr")))
        assertTrue("expected Ok but got $check", check is GgufHeaderCheck.Ok)
        val header = (check as GgufHeaderCheck.Ok).header
        assertEquals("qwen3_asr", header.family)
        assertTrue(header.isAsr)
    }

    @Test fun refusesAnAudioCppBundleOfAnotherFamily() {
        val check = GgufHeader.check(gguf("audiocpp", stringKeys = listOf("audiocpp.model_spec.family" to "llama")))
        assertTrue(check is GgufHeaderCheck.Refused)
        assertTrue("unexpected reason $check", (check as GgufHeaderCheck.Refused).reason.contains("llama"))
    }

    @Test fun acceptsBf16Weights() {
        val header = (GgufHeader.check(gguf("qwen3_asr", tensorTypes = listOf(30))) as GgufHeaderCheck.Ok).header
        assertEquals(setOf(30), header.tensorTypes)
        assertTrue(header.tensorTypesSupported())
    }

    @Test fun acceptsAQ4_K_MHeader() {
        // A Q4_K_M model keeps its norms/bias F32, conv kernels F16 and embeddings Q6_K; the rest is Q4_K.
        val check = GgufHeader.check(gguf("qwen3_asr", tensorTypes = listOf(12, 14, 0, 1)))
        assertTrue("expected Ok but got $check", check is GgufHeaderCheck.Ok)
        val header = (check as GgufHeaderCheck.Ok).header
        assertEquals(setOf(0, 1, 12, 14), header.tensorTypes)
        assertTrue(header.tensorTypesSupported())
    }

    @Test fun refusesQ2_KWeights() {
        // ggml's Q2_K / Q3_K aren't in transcribe.cpp's linear allowlist.
        val header = (GgufHeader.check(gguf("qwen3_asr", tensorTypes = listOf(10))) as GgufHeaderCheck.Ok).header
        assertEquals(false, header.tensorTypesSupported())
    }

    @Test fun readsInt64TensorDimensions() {
        // Real GGUFs store each dimension as 8 bytes. Reading them as 4 bytes desynchronised the table and produced
        // "its tensor table is malformed" on every file with more than one tensor.
        val file = gguf("qwen3_asr", tensorTypes = listOf(1, 12, 8),
            tensorDims = listOf(listOf(1024L, 256L), listOf(7L, 3L, 2L, 1L), listOf(151936L, 2048L)))
        val check = GgufHeader.check(file)
        assertTrue("expected Ok but got $check", check is GgufHeaderCheck.Ok)
        val header = (check as GgufHeaderCheck.Ok).header
        assertEquals(setOf(1, 12, 8), header.tensorTypes)
        assertEquals(file.length(), header.dataEnd)
    }

    @Test fun skipsEmbeddedByteArrayMetadata() {
        // audio.cpp bundles keep tokenizer bytes in one uint8 array before the tensor table.
        val file = gguf("audiocpp", stringKeys = listOf("audiocpp.model_spec.family" to "qwen3_asr"),
            byteArrayKeys = listOf("audiocpp.embedded_files.data" to 4096), tensorTypes = listOf(30))
        val check = GgufHeader.check(file)
        assertTrue("expected Ok but got $check", check is GgufHeaderCheck.Ok)
        assertEquals((check as GgufHeaderCheck.Ok).header.dataEnd, file.length())
    }
}