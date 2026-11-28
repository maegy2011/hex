package ly.anoma.hex.speech

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File

class GgufHeaderTest {
    /** Writes a little-endian GGUF header with [architecture], [languages] and [tensorTypes] to a temp file. */
    private fun gguf(architecture: String, languages: List<String> = emptyList(),
                     tensorTypes: List<Int> = emptyList(), version: Int = 3, magic: Boolean = true,
                     unknownKeys: List<Pair<String, Int>> = emptyList(),
                     stringKeys: List<Pair<String, String>> = emptyList()): File {
        val out = ByteArrayOutputStream()
        fun u8(v: Int) = out.write(v)
        fun u32(v: Long) = (0..3).forEach { out.write(((v shr (8 * it)) and 0xFF).toInt()) }
        fun u64(v: Long) = (0..7).forEach { out.write(((v shr (8 * it)) and 0xFF).toInt()) }
        fun str(s: String) { u64(s.toByteArray().size.toLong()); out.write(s.toByteArray()) }
        if (magic) u32(0x46554747) else u32(0x12345678)
        u32(version.toLong())
        u64(tensorTypes.size.toLong()) // tensor_count
        val keyCount = 1 + (if (languages.isEmpty()) 0 else 1) + unknownKeys.size + stringKeys.size
        u64(keyCount.toLong())
        fun key(name: String, type: Int, value: () -> Unit) { str(name); u32(type.toLong()); value() }
        key("general.architecture", 8) { str(architecture) }
        if (languages.isNotEmpty()) key("general.languages", 9) {
            u32(8) // element type: string
            u64(languages.size.toLong())
            languages.forEach { str(it) }
        }
        stringKeys.forEach { (name, value) -> key(name, 8) { str(value) } }
        unknownKeys.forEach { (name, type) -> key(name, type) { /* value bytes that match the size of `type` are unparsed */
            when (type) { 4, 5, 6 -> u32(0) ; 0, 1, 7 -> u8(0) ; 10, 11, 12 -> u64(0)} } }
        // Tensor table (empty of content, but names/dims/type/offset each).
        tensorTypes.forEach { type ->
            str("tensor_$type"); u32(1) // n_dims
            u32(0) // dim[0]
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
}