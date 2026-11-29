package ly.anoma.hex.keyboard

import ly.anoma.hex.speech.Spoken
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Labs › Keyboard › SwiftKey layout (#3021): SwiftKey's held letter symbols, its one-row period, and its 123 and
 * {&= pages, which still type every printable ASCII character and never draw a key twice. */
class SwiftKeyLayoutTest {
    private fun page(symbols: Boolean, more: Boolean = false, currency: Char? = null, swiftKey: Boolean = true,
                     language: Spoken = Spoken.English, kind: FieldKind = FieldKind.Text) =
        KeyboardPage(language, symbols, more, shifted = false, locked = false, enter = EnterKey(null, 0),
            kind = kind, currency = currency, swiftKey = swiftKey)

    @Test fun offThePagesAreGboardsAsBefore() {
        assertEquals(page(symbols = true, swiftKey = false).lines, KeyboardLetters.numbers())
        assertEquals(page(symbols = true, more = true, swiftKey = false).lines, KeyboardLetters.symbols())
        assertEquals("<", page(symbols = true, more = true, swiftKey = false).commaText)
        assertEquals("", page(symbols = true, more = true, swiftKey = false).bottomMarks)
        assertEquals('@', LetterFeedback.letterSymbol('a'))
        assertEquals(listOf("3", "e", "è", "é", "ê", "ë", "ē", "ė", "ę"), LetterFeedback.holds('e', "en", '3'))
    }

    @Test fun theLettersHoldSwiftKeysSymbols() {
        val home = "asdfghjkl".map { LetterFeedback.swiftKeySymbol(it) }.joinToString("")
        val bottom = "zxcvbnm".map { LetterFeedback.swiftKeySymbol(it) }.joinToString("")
        assertEquals("@#&*-+=()", home)
        assertEquals("_\$\"':;/", bottom)
        // The top row's only beside the number row; otherwise those letters keep their digit.
        assertNull(LetterFeedback.swiftKeySymbol('q'))
        assertEquals("%^~|[]<>{}", "qwertyuiop".map { LetterFeedback.swiftKeySymbol(it, topRow = true) }.joinToString(""))
        // A held letter offers its symbol first, then its accents; a digit still comes first where row 1 shows one.
        assertEquals(listOf("/"), LetterFeedback.holds('m', "en", null, swiftKey = true))
        assertEquals(listOf("@", "a", "à", "á", "â", "ä", "æ", "ã", "å", "ā"), LetterFeedback.holds('a', "en", null, swiftKey = true))
        assertEquals("3", LetterFeedback.holds('e', "en", '3', swiftKey = true, topRow = true).first())
        // A local currency takes $'s place on x, as on the 123 page.
        assertEquals('€', LetterFeedback.swiftKeySymbol('x', currency = '€'))
    }

    @Test fun thePeriodHoldsOneRowWithThePeriodUnderTheFinger() {
        val row = LetterFeedback.swiftKeyPeriodHolds
        assertEquals(listOf(listOf("!", ",", ".", "?")), row)
        assertEquals(".", row[0][LetterFeedback.SWIFTKEY_PERIOD_DEFAULT])
    }

    @Test fun thePagesAreSwiftKeys() {
        val numbers = page(symbols = true)
        assertEquals(listOf("1234567890", "@#\$&_-()=%", "\"*':/!?+"), numbers.lines)
        assertEquals(",", numbers.commaText)
        assertEquals(".", numbers.periodText)
        assertEquals("", numbers.bottomMarks)
        val more = page(symbols = true, more = true)
        assertEquals(listOf("£€¥¢©®™~¿", "\t[]{}<>^¡", "`;÷\\|¦¬"), more.lines)
        assertEquals("×§¶°", more.bottomMarks)
        // The letters keep the field's own mark and a period.
        assertEquals(",", page(symbols = false).commaText)
        assertEquals(".", page(symbols = false).periodText)
    }

    /** What the two pages and the letters type with SwiftKey layout on. */
    private fun typed(currency: Char?): Set<Char> {
        val out = LinkedHashSet<Char>()
        val letters = page(symbols = false, currency = currency)
        for ((index, line) in letters.lines.withIndex()) for ((position, c) in line.withIndex()) {
            out += c; out += c.uppercaseChar()
            out += LetterFeedback.holds(c, "en", letters.hint(index, position), swiftKey = true, topRow = index == 0,
                currency = currency).flatMap { it.toList() }
        }
        out += letters.commaText[0]; out += letters.periodText[0]
        out += LetterFeedback.swiftKeyPeriodHolds.flatten().flatMap { it.toList() }
        for (more in listOf(false, true)) {
            val shown = page(symbols = true, more = more, currency = currency)
            for (c in shown.lines.joinToString("") + shown.bottomMarks) {
                out += c; out += LetterFeedback.symbolHolds(c, currency).flatMap { it.toList() }
            }
            if (shown.bottomMarks.isEmpty()) { out += shown.commaText[0]; out += shown.periodText[0] }
        }
        return out
    }

    private val currencies = listOf("GBP", "EUR", "JPY", "INR", "USD", "CHF").map { LocalCurrency.symbol(it) }

    @Test fun everyPrintableAsciiCharacterStillTypes() {
        for (currency in currencies) {
            val missing = ('!'..'~').filter { it !in typed(currency) }
            assertTrue("with ${currency ?: '$'} cannot type $missing", missing.isEmpty())
            assertTrue("with ${currency ?: '$'} cannot type $", '$' in typed(currency))
        }
    }

    @Test fun noPageDrawsTheSameKeyTwice() {
        for (currency in currencies) for (more in listOf(false, true)) {
            val shown = page(symbols = true, more = more, currency = currency)
            val drawn = shown.lines.joinToString("") + shown.bottomMarks +
                if (shown.bottomMarks.isEmpty()) shown.commaText + shown.periodText else ""
            val twice = drawn.groupBy { it }.filterValues { it.size > 1 }.keys
            assertTrue("${shown.lines.joinToString(" ")} draws $twice twice", twice.isEmpty())
            if (more) assertTrue("{&= draws no \$ with $currency", '$' in drawn || currency == null)
        }
    }

    /** SwiftKey Arabic (العربية): its own letters, never the {&= marks; no separate diacritics key (the period
     * key holds the harakat); shift and delete a full letter and a half wide. */
    @Test fun swiftKeyArabicHasItsOwnLettersAndNoMarks() {
        val arabic = page(symbols = false, language = Spoken.Arabic)
        assertEquals(KeyboardLetters.SWIFTKEY_ARABIC, arabic.letterLayout)
        assertTrue(arabic.isSwiftKeyArabic)
        assertEquals(KeyboardLetters.rows("ar-swiftkey"), arabic.lines)
        assertEquals("", arabic.bottomMarks)
        // Its symbol pages keep Gboard's bottom row: no marks, so comma and period still show.
        assertEquals("", page(symbols = true, more = true, language = Spoken.Arabic).bottomMarks)
        // Off Labs › SwiftKey layout, Arabic keeps its plain keys.
        val plain = page(symbols = false, swiftKey = false, language = Spoken.Arabic)
        assertFalse(plain.isSwiftKeyArabic)
        assertEquals("ar", plain.letterLayout)
        // The harakat are offered on every letter, and the comma types Arabic's فاصلة «،», never Latin «,».
        assertEquals(8, LetterFeedback.ARABIC_DIACRITICS.size)
        assertTrue(LetterFeedback.holds('ب', "ar-swiftkey", null).containsAll(LetterFeedback.ARABIC_DIACRITICS.take(5)))
        assertEquals(ARABIC_COMMA, arabic.commaText)
    }

    /** The Egyptian Arabic panel, read right to left and stored left to right: a digit row, then ض…ج + چ,
     * ش س ئ ب ل ا ت ن م ك ط, ذ ء ؤ ر ى ة و ز ظ د; no shift (no case); every Arabic letter is a key or a hold. */
    @Test fun arabicEgyptianPanelOrderAndKeys() {
        for (layout in listOf("ar", KeyboardLetters.SWIFTKEY_ARABIC)) {
            val rows = KeyboardLetters.rows(layout)
            assertEquals(listOf("ضصثقفغعهخحجچ", "شسئيبلاتنمكط", "ذءؤرىةوزظد"), rows)
            assertEquals(12, rows[0].length); assertEquals(12, rows[1].length); assertEquals(10, rows[2].length)
        }
        // Every Arabic letter is typable: a key, or held on one; hamza forms held on ا, ي on ئ/ى, لا on ل.
        val rows = KeyboardLetters.rows("ar")
        val keys = rows.joinToString("").map { it.toString() }.toSet()
        val held = keys.flatMap { LetterFeedback.holds(it.single(), "ar", null) }.toSet()
        val letters = "ابتثجحخدذرزسشصضطظعغفقكلمنهويةءئؤأإآى"
        assertTrue("every Arabic letter is a key or a hold", letters.all { it.toString() in keys || it.toString() in held })
        // The picture's small symbol hints are keyed by letter.
        assertEquals('#', LetterFeedback.arabicSymbol('ش')); assertEquals('=', LetterFeedback.arabicSymbol('س'))
        assertEquals('\$', LetterFeedback.arabicSymbol('ل')); assertEquals('+', LetterFeedback.arabicSymbol('ة'))
        // The panel is NOT mirrored: letters are drawn in the order the Egyptian keyboard shows them.
        assertTrue(KeyboardLetters.rows("ar")[0].startsWith("ضصث"))
        assertTrue(LetterFeedback.arabicSymbolHolds('?').contains("؟"))
        assertTrue(LetterFeedback.arabicSymbolHolds(';').contains("؛"))
        assertTrue(LetterFeedback.arabicSymbolHolds(',').contains("،"))
    }

    /** The comma key types Arabic's فاصلة «،» on an Arabic letters page, Latin «,» in every other language,
     * and keeps @ in an email field and / in a URL. */
    @Test fun arabicCommaIsArabicEverywhereElseLatin() {
        val arabic = page(symbols = false, language = Spoken.Arabic)
        assertEquals("،", arabic.commaText)
        assertEquals("،", ARABIC_COMMA)
        assertEquals(",", page(symbols = false, language = Spoken.English).commaText)
        assertEquals(",", page(symbols = false, language = Spoken.Russian).commaText)
        assertEquals(",", page(symbols = false, language = Spoken.French).commaText)
        // Symbol pages unchanged.
        assertEquals(",", page(symbols = true, language = Spoken.Arabic).commaText)
        assertEquals("<", page(symbols = true, more = true, swiftKey = false, language = Spoken.Arabic).commaText)
        // An email field in Arabic keeps @; a URL field keeps /.
        assertEquals("@", page(symbols = false, language = Spoken.Arabic, kind = FieldKind.Email).commaText)
        assertEquals("/", page(symbols = false, language = Spoken.Arabic, kind = FieldKind.Url).commaText)
        assertEquals("@", page(symbols = false, language = Spoken.English, kind = FieldKind.Email).commaText)
    }
}
