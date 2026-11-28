package ly.anoma.hex.speech

import android.content.Context
import android.net.Uri
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest

/** A person's own GGUF speech model, added with "Add model file…" and used for dictation in place of (or beside)
 *  the downloaded ones. Files are copied into the app's private, non-backed-up storage ([CustomModels.dir]) under
 *  their SHA-256 while being hashed, checked against the GGUF header before anything loads, and never modify the
 *  original. Only [CustomModels] manages this folder; nothing here hits the network. */
internal class ImportedModel(
    val id: String,
    val file: File,
    val name: String,
    val family: String,
    val languages: List<String>,
    val megabytes: Int,
)

/** What happened when a file was picked for import. */
internal sealed interface Imported {
    data class Ok(val model: ImportedModel) : Imported
    data class Refused(val reason: String) : Imported
}

/** The custom-model store: the imports a person added, which one is selected, and how they're verified for a dictation.
 *  The selected id is a preference; the model's own file is re-read (header only) whenever it's shown or verified, so
 *  nothing about a file is trusted from a previous run. */
internal object CustomModels {
    internal const val PREFS = "customModel"
    private const val SELECTED = "selected"

    /** The folder custom models live in, under the app's private non-backed-up storage. */
    fun dir(context: Context): File = File(context.noBackupFilesDir, "models/custom").apply { mkdirs() }

    /** The imports present, newest first, header-checked against each installed file. */
    fun list(context: Context): List<ImportedModel> {
        val dir = dir(context)
        if (!dir.isDirectory) return emptyList()
        return dir.listFiles { f -> f.isFile && f.extension == "gguf" }
            .orEmpty()
            .mapNotNull { file -> fromFile(file) }
            .sortedByDescending { it.file.lastModified() }
    }

    /** The selected import, or null when none is (or it was removed). Header-only: a full SHA-256 of a large file is
     *  done once, later, before a dictation ([verifiedHomeModel]). */
    fun selected(context: Context): ImportedModel? {
        val id = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(SELECTED, null) ?: return null
        return fromFile(File(dir(context), "$id.gguf"))
    }

    fun select(context: Context, id: String?) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(SELECTED, id).apply()
    }

    /** "Use Hex's model": no custom model selected. */
    fun useBuiltIn(context: Context) = select(context, null)

    /** One installed file as an [ImportedModel], read from its GGUF header only (no full hash, so a settings list of a
     *  multi-GiB model stays instant). A file that's gone, truncated, or no longer a runnable dictation model is
     *  ignored; the full SHA-256 check that guards its use happens in [verifiedHomeModel]. */
    private fun fromFile(file: File): ImportedModel? {
        if (!file.isFile) return null
        val header = (GgufHeader.check(file) as? GgufHeaderCheck.Ok)?.header ?: return null
        if (!header.isAsr || !header.tensorTypesSupported()) return null
        val id = file.name.substringBeforeLast(".")
        return ImportedModel(id, file, header.name ?: id, header.family, header.languages,
            ((file.length() + 500_000) / 1_000_000).toInt())
    }

    /** Copies [uri]'s content into [dir], hashing as it goes, and checks the header before anything installs. Never
     *  touches the original; a refused or failed import removes only its partial copy in [dir]. */
    fun importModel(context: Context, uri: Uri): Imported {
        val resolver = context.contentResolver
        val part = File(dir(context), ".part")
        val digest = MessageDigest.getInstance("SHA-256")
        try {
            resolver.openInputStream(uri)?.use { input ->
                FileOutputStream(part).use { output ->
                    val buffer = ByteArray(128 * 1024)
                    while (true) {
                        val n = input.read(buffer)
                        if (n < 0) break
                        digest.update(buffer, 0, n); output.write(buffer, 0, n)
                    }
                }
            } ?: return Imported.Refused("Hex couldn't read that file")
            if (part.length() == 0L) return Imported.Refused("that file is empty")
            val hex = digest.digest().joinToString("") { "%02x".format(it) }
            val header = when (val check = GgufHeader.check(part)) {
                is GgufHeaderCheck.Ok -> check.header
                is GgufHeaderCheck.Refused -> return Imported.Refused(check.reason)
            }
            if (!header.isAsr || header.family !in setOf("qwen3_asr", "parakeet"))
                return Imported.Refused("that file isn't a dictation model Hex can run")
            if (!header.tensorTypesSupported())
                return Imported.Refused("its weights use tensor types Hex can't run on this phone")
            val id = first16(hex)
            val final = File(dir(context), "$id.gguf")
            if (final.exists()) {
                // The same file again keeps the first import.
                part.delete()
                return Imported.Ok(ImportedModel(id, final, header.name ?: hex.take(12), header.family, header.languages,
                    ((final.length() + 500_000) / 1_000_000).toInt()))
            }
            if (!part.renameTo(final)) {
                // renameTo across the same directory is atomic here; a failure most often means the file already
                // exists (a race), which the exists() check above already handled, so nothing else is done.
                if (!final.exists()) { part.delete(); return Imported.Refused("that file couldn't be imported") }
            }
            return Imported.Ok(ImportedModel(id, final, header.name ?: hex.take(12), header.family, header.languages,
                ((final.length() + 500_000) / 1_000_000).toInt()))
        } catch (e: Exception) {
            part.delete()
            return Imported.Refused("that file couldn't be imported")
        }
    }

    /** Removes an import's copy (and its selection when it was selected). The original file is never touched. */
    fun remove(context: Context, id: String) {
        val file = File(dir(context), "$id.gguf")
        if (file.isFile) file.delete()
        verifiedKey = null
        if (context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(SELECTED, null) == id) useBuiltIn(context)
    }

    /** The verified path of the selected custom model, for a dictation: null when none is selected, installed, valid.
     *  A file is checked (header) and hashed once per process like the downloaded models; an unchanged file is trusted
     *  after that, so a 2 GiB model isn't read on every dictation. */
    fun verifiedHomeModel(context: Context): File? {
        val id = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(SELECTED, null) ?: return null
        val file = File(dir(context), "$id.gguf")
        if (!file.isFile) return null
        val key = Triple(id, file, file.length() to file.lastModified())
        if (verifiedKey == key) return file
        val ok = (sha256(file)?.startsWith(id) == true) && (GgufHeader.check(file) as? GgufHeaderCheck.Ok)?.header
            ?.let { it.isAsr && it.tensorTypesSupported() } == true
        if (ok) verifiedKey = key
        return if (ok) file else null
    }

    /** A process-level check of the last verified custom file, so it isn't re-hashed on every dictation. */
    @Volatile private var verifiedKey: Triple<String, File, Pair<Long, Long>>? = null

    fun first16(hex: String) = hex.take(16)

    private fun sha256(file: File): String? = runCatching {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(128 * 1024)
            while (true) { val n = input.read(buffer); if (n < 0) break; digest.update(buffer, 0, n) }
        }
        digest.digest().joinToString("") { "%02x".format(it) }
    }.getOrNull()
}